//! LoRA / DoRA adapter loading and weight merging for Krea 2.
//!
//! Merges one or more `.safetensors` LoRA adapters directly into a
//! canonicalized Krea 2 transformer [`ComponentTensors`] before GPU upload, so
//! inference pays zero runtime overhead and works seamlessly on BF16, FP16,
//! FP8, scaled FP8, and GGUF base checkpoints.
//!
//! Supported adapter formats:
//! - Diffusers / PEFT / AI-Toolkit / SimpleTuner (`lora_A`/`lora_B`,
//!   `.default.` adapter segments, optional `.alpha`)
//! - Kohya / sd-scripts / ComfyUI / Musubi Tuner / LyCORIS (`lora_down`/
//!   `lora_up`, underscore-flattened keys under `lora_unet_`,
//!   `lora_transformer_`, `lycoris_`, `diffusion_model.`, `transformer.`, etc.)
//! - Both diffusers names (`transformer_blocks.0.attn.to_q`) and reference
//!   `mmdit.py` names (`blocks.0.attn.wq`)
//! - DoRA (`dora_scale` / `lora_magnitude_vector`) and direct weight/bias diffs
//!   (`.diff` / `.diff_b`)

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use safetensors::Dtype;

use super::names;
use crate::weight::loader::{f32_slice_to_bf16_bytes, ComponentTensors};
use crate::{DiffusionError, Result};

/// One LoRA file and its merge scale (`1.0` = full adapter strength).
#[derive(Debug, Clone, PartialEq)]
pub struct Krea2LoraSpec {
    pub path: PathBuf,
    pub strength: f32,
}

/// Parse a CLI / settings LoRA entry of the form `PATH` or `PATH:STRENGTH`.
///
/// Splits on the last `:` only when the right-hand side parses as a finite
/// `f32` (and the left-hand side is not a single-letter drive prefix), so
/// paths containing colons remain unambiguous.
pub fn parse_lora_spec(raw: &str) -> Result<Krea2LoraSpec> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(DiffusionError::Layout("empty Krea 2 LoRA path".into()));
    }
    if let Some((lhs, rhs)) = trimmed.rsplit_once(':') {
        let lhs_t = lhs.trim();
        let rhs_t = rhs.trim();
        if lhs_t.len() > 1 {
            if let Ok(strength) = rhs_t.parse::<f32>() {
                if strength.is_finite() {
                    return Ok(Krea2LoraSpec {
                        path: PathBuf::from(lhs_t),
                        strength,
                    });
                }
            }
        }
    }
    Ok(Krea2LoraSpec {
        path: PathBuf::from(trimmed),
        strength: 1.0,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoraPart {
    Down,
    Up,
    Alpha,
    DoraScale,
    DiffWeight,
    DiffBias,
}

fn classify_lora_key(key: &str) -> Option<(String, LoraPart)> {
    const EXACT_SUFFIXES: [(&str, LoraPart); 15] = [
        (".lora_down.weight", LoraPart::Down),
        (".lora_up.weight", LoraPart::Up),
        (".lora_A.weight", LoraPart::Down),
        (".lora_B.weight", LoraPart::Up),
        (".lora.down.weight", LoraPart::Down),
        (".lora.up.weight", LoraPart::Up),
        (".lora_linear_layer.down.weight", LoraPart::Down),
        (".lora_linear_layer.up.weight", LoraPart::Up),
        (".alpha", LoraPart::Alpha),
        (".dora_scale", LoraPart::DoraScale),
        (".lora_magnitude_vector.default.weight", LoraPart::DoraScale),
        (".lora_magnitude_vector.default", LoraPart::DoraScale),
        (".lora_magnitude_vector", LoraPart::DoraScale),
        (".diff", LoraPart::DiffWeight),
        (".diff_b", LoraPart::DiffBias),
    ];
    for (suffix, part) in EXACT_SUFFIXES {
        if let Some(stem) = key.strip_suffix(suffix) {
            return Some((stem.to_string(), part));
        }
    }
    // PEFT named-adapter variants: `<stem>.lora_A.<adapter>.weight`, etc.
    if let Some(without_weight) = key.strip_suffix(".weight") {
        for (marker, part) in [
            (".lora_A.", LoraPart::Down),
            (".lora_B.", LoraPart::Up),
            (".lora_magnitude_vector.", LoraPart::DoraScale),
        ] {
            if let Some((stem, adapter)) = without_weight.rsplit_once(marker) {
                if !adapter.is_empty() && !adapter.contains('.') {
                    return Some((stem.to_string(), part));
                }
            }
        }
    }
    None
}

fn strip_lora_prefixes(mut s: &str) -> &str {
    const PREFIXES: [&str; 8] = [
        "base_model.model.",
        "model.diffusion_model.",
        "diffusion_model.",
        "transformer.",
        "model.",
        "lora_unet_",
        "lora_transformer_",
        "lycoris_",
    ];
    loop {
        let mut stripped = false;
        for p in PREFIXES {
            if let Some(rest) = s.strip_prefix(p) {
                s = rest;
                stripped = true;
                break;
            }
        }
        if !stripped {
            return s;
        }
    }
}

struct TargetIndex {
    weights: HashMap<String, String>,
    biases: HashMap<String, String>,
}

impl TargetIndex {
    fn from_canonical(comp: &ComponentTensors) -> Self {
        let mut weights = HashMap::new();
        let mut biases = HashMap::new();
        for key in comp.tensors.keys() {
            if let Some(stem) = key.strip_suffix(".weight") {
                Self::insert_aliases(&mut weights, stem, key);
            } else if let Some(stem) = key.strip_suffix(".bias") {
                Self::insert_aliases(&mut biases, stem, key);
            } else {
                Self::insert_aliases(&mut weights, key, key);
            }
        }
        Self { weights, biases }
    }

    fn insert_aliases(map: &mut HashMap<String, String>, canon_stem: &str, full_key: &str) {
        map.entry(canon_stem.to_string()).or_insert_with(|| full_key.to_string());
        map.entry(canon_stem.replace('.', "_")).or_insert_with(|| full_key.to_string());
        // Also index reference `mmdit.py` spelling (dotted and underscored).
        let orig_full = names::diffusers_to_original(full_key);
        let orig_stem = orig_full
            .strip_suffix(".weight")
            .or_else(|| orig_full.strip_suffix(".bias"))
            .unwrap_or(&orig_full);
        map.entry(orig_stem.to_string()).or_insert_with(|| full_key.to_string());
        map.entry(orig_stem.replace('.', "_")).or_insert_with(|| full_key.to_string());
    }

    fn resolve(&self, raw_stem: &str, is_bias: bool) -> Option<&str> {
        let map = if is_bias { &self.biases } else { &self.weights };
        let stripped = strip_lora_prefixes(raw_stem);
        if let Some(hit) = map.get(stripped) {
            return Some(hit.as_str());
        }
        let underscored = stripped.replace('.', "_");
        if let Some(hit) = map.get(&underscored) {
            return Some(hit.as_str());
        }
        let suffix = if is_bias { ".bias" } else { ".weight" };
        let translated = names::original_to_diffusers(&format!("{stripped}{suffix}"));
        let trans_stem = translated.strip_suffix(suffix).unwrap_or(&translated);
        if let Some(hit) = map.get(trans_stem) {
            return Some(hit.as_str());
        }
        None
    }
}

#[derive(Default)]
struct RawModulePatch {
    down: Option<String>,
    up: Option<String>,
    alpha: Option<String>,
    dora_scale: Option<String>,
    diff_weight: Option<String>,
    diff_bias: Option<String>,
}

enum PatchOp {
    Lora {
        lora_idx: usize,
        strength: f32,
        down: String,
        up: String,
        alpha: Option<String>,
        dora_scale: Option<String>,
    },
    Diff {
        lora_idx: usize,
        strength: f32,
        tensor: String,
    },
}

fn squeeze_2d(shape: &[usize], name: &str) -> Result<(usize, usize)> {
    match shape {
        [r, c] => Ok((*r, *c)),
        [r, c, 1, 1] => Ok((*r, *c)),
        _ => Err(DiffusionError::ShapeMismatch {
            expected: format!("2D matrix in LoRA tensor {name}"),
            got: format!("{shape:?}"),
        }),
    }
}

/// Quick header-only check: true when `comp` looks like a Krea 2 LoRA/DoRA
/// adapter rather than a Flux / SDXL / SD 1.5 LoRA.
pub fn is_krea2_lora(comp: &ComponentTensors) -> bool {
    if names::is_krea2_transformer(comp) {
        return false;
    }
    let mut has_lora_pair = false;
    let mut has_krea2_target = false;
    let mut has_other_arch = false;
    for key in comp.tensors.keys() {
        let Some((stem, part)) = classify_lora_key(key) else { continue };
        if matches!(part, LoraPart::Down | LoraPart::Up) {
            has_lora_pair = true;
        }
        let s = strip_lora_prefixes(&stem);
        // Reject Flux / SD / SDXL / Wan unmistakable markers.
        if s.contains("double_blocks")
            || s.contains("single_blocks")
            || s.contains("down_blocks")
            || s.contains("up_blocks")
            || s.contains("mid_block")
            || s.contains("cross_attn")
        {
            has_other_arch = true;
        }
        // Krea 2 distinctive layers: gated single-stream attention (`to_gate` /
        // `attn.gate`), text fusion (`text_fusion` / `txtfusion`), `time_mod_proj` /
        // `tproj`, or `blocks.{i}.attn.{wq,wk,wv,wo}`.
        if s.contains("text_fusion")
            || s.contains("txtfusion")
            || s.contains("to_gate")
            || s.contains("attn.gate")
            || s.contains("attn_gate")
            || s.contains("time_mod_proj")
            || s.contains("tproj")
            || s.contains("attn.wq")
            || s.contains("attn_wq")
            || s.contains("attn.wo")
            || s.contains("attn_wo")
            || s.contains("transformer_blocks.")
            || s.contains("transformer_blocks_")
        {
            has_krea2_target = true;
        }
    }
    has_lora_pair && has_krea2_target && !has_other_arch
}

/// Merge all `loras` into canonicalized Krea 2 transformer `comp`.
///
/// Returns the number of distinct transformer weight tensors modified.
pub fn apply_loras(comp: &mut ComponentTensors, loras: &[Krea2LoraSpec]) -> Result<usize> {
    if loras.is_empty() {
        return Ok(0);
    }

    let index = TargetIndex::from_canonical(comp);
    let mut loaded_loras: Vec<ComponentTensors> = Vec::with_capacity(loras.len());
    // Group patches by canonical target tensor name so each touched weight is
    // dequantized, patched in f32 across all LoRAs, and re-encoded once.
    let mut per_target: BTreeMap<String, Vec<PatchOp>> = BTreeMap::new();

    for (lora_idx, spec) in loras.iter().enumerate() {
        if !spec.path.is_file() {
            return Err(DiffusionError::Layout(format!(
                "Krea 2 LoRA file not found: {}",
                spec.path.display()
            )));
        }
        let lora_comp = ComponentTensors::open_file(&spec.path)?;
        let mut grouped: BTreeMap<String, RawModulePatch> = BTreeMap::new();
        for key in lora_comp.tensors.keys() {
            if let Some((stem, part)) = classify_lora_key(key) {
                let entry = grouped.entry(stem).or_default();
                match part {
                    LoraPart::Down => entry.down = Some(key.clone()),
                    LoraPart::Up => entry.up = Some(key.clone()),
                    LoraPart::Alpha => entry.alpha = Some(key.clone()),
                    LoraPart::DoraScale => entry.dora_scale = Some(key.clone()),
                    LoraPart::DiffWeight => entry.diff_weight = Some(key.clone()),
                    LoraPart::DiffBias => entry.diff_bias = Some(key.clone()),
                }
            }
        }

        let mut matched = 0usize;
        let mut unmatched = 0usize;
        for (stem, patch) in grouped {
            let mut any_match = false;
            if let (Some(down), Some(up)) = (patch.down, patch.up) {
                if let Some(target) = index.resolve(&stem, false) {
                    any_match = true;
                    if spec.strength != 0.0 {
                        per_target.entry(target.to_string()).or_default().push(PatchOp::Lora {
                            lora_idx,
                            strength: spec.strength,
                            down,
                            up,
                            alpha: patch.alpha,
                            dora_scale: patch.dora_scale,
                        });
                    }
                }
            }
            if let Some(diff) = patch.diff_weight {
                if let Some(target) = index.resolve(&stem, false) {
                    any_match = true;
                    if spec.strength != 0.0 {
                        per_target.entry(target.to_string()).or_default().push(PatchOp::Diff {
                            lora_idx,
                            strength: spec.strength,
                            tensor: diff,
                        });
                    }
                }
            }
            if let Some(diff_b) = patch.diff_bias {
                if let Some(target) = index.resolve(&stem, true) {
                    any_match = true;
                    if spec.strength != 0.0 {
                        per_target.entry(target.to_string()).or_default().push(PatchOp::Diff {
                            lora_idx,
                            strength: spec.strength,
                            tensor: diff_b,
                        });
                    }
                }
            }
            if any_match {
                matched += 1;
            } else {
                unmatched += 1;
            }
        }

        if matched == 0 {
            return Err(DiffusionError::Layout(format!(
                "LoRA {} did not match any Krea 2 transformer weights ({unmatched} unmatched module(s))",
                spec.path.display()
            )));
        }
        tracing::info!(
            path = %spec.path.display(),
            strength = spec.strength,
            matched,
            unmatched,
            "krea2 LoRA matched"
        );
        loaded_loras.push(lora_comp);
    }

    let modified = per_target.len();
    for (target_name, ops) in per_target {
        let (shape, orig_dtype, orig_ggml) = {
            let r = comp
                .tensors
                .get(&target_name)
                .ok_or_else(|| DiffusionError::MissingTensor(target_name.clone()))?;
            (r.shape.clone(), r.dtype, r.ggml_type)
        };
        let mut w = comp.get_f32(&target_name)?;

        for op in ops {
            match op {
                PatchOp::Lora { lora_idx, strength, down, up, alpha, dora_scale } => {
                    let lc = &loaded_loras[lora_idx];
                    let down_shape = lc.shape(&down).unwrap_or(&[]);
                    let up_shape = lc.shape(&up).unwrap_or(&[]);
                    let (r_down, in_f) = squeeze_2d(down_shape, &down)?;
                    let (out_f, r_up) = squeeze_2d(up_shape, &up)?;
                    if r_down == 0 || r_down != r_up {
                        return Err(DiffusionError::ShapeMismatch {
                            expected: format!("matching non-zero LoRA rank for {target_name}"),
                            got: format!("down {down_shape:?}, up {up_shape:?}"),
                        });
                    }
                    if shape.len() != 2 || shape[0] != out_f || shape[1] != in_f {
                        return Err(DiffusionError::ShapeMismatch {
                            expected: format!("{target_name} shape [{out_f}, {in_f}]"),
                            got: format!("{shape:?}"),
                        });
                    }
                    let rank = r_down;
                    let down_f32 = lc.get_f32(&down)?;
                    let up_f32 = lc.get_f32(&up)?;
                    let alpha_val = match alpha {
                        Some(ref aname) => {
                            let v = lc.get_f32(aname)?;
                            *v.first().unwrap_or(&(rank as f32))
                        }
                        None => rank as f32,
                    };
                    let base_scale = alpha_val / (rank as f32);

                    if let Some(ref dname) = dora_scale {
                        let mag = lc.get_f32(dname)?;
                        if mag.len() != out_f {
                            return Err(DiffusionError::ShapeMismatch {
                                expected: format!("{out_f} elements in DoRA scale {dname}"),
                                got: format!("{}", mag.len()),
                            });
                        }
                        let mut w_dir = w.clone();
                        crate::blas::sgemm_row_major(
                            out_f, in_f, rank,
                            base_scale,
                            &up_f32, rank,
                            &down_f32, in_f,
                            1.0,
                            &mut w_dir, in_f,
                        );
                        for r in 0..out_f {
                            let dir_row = &w_dir[r * in_f..(r + 1) * in_f];
                            let norm = dir_row.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-12);
                            let factor = mag[r] / norm;
                            let dst_row = &mut w[r * in_f..(r + 1) * in_f];
                            for (dst, &d) in dst_row.iter_mut().zip(dir_row) {
                                let w_dora = factor * d;
                                *dst += strength * (w_dora - *dst);
                            }
                        }
                    } else {
                        crate::blas::sgemm_row_major(
                            out_f, in_f, rank,
                            strength * base_scale,
                            &up_f32, rank,
                            &down_f32, in_f,
                            1.0,
                            &mut w, in_f,
                        );
                    }
                }
                PatchOp::Diff { lora_idx, strength, tensor } => {
                    let lc = &loaded_loras[lora_idx];
                    let diff = lc.get_f32(&tensor)?;
                    if diff.len() != w.len() {
                        return Err(DiffusionError::ShapeMismatch {
                            expected: format!("{} elements in {tensor} for {target_name}", w.len()),
                            got: format!("{}", diff.len()),
                        });
                    }
                    for (dst, &d) in w.iter_mut().zip(&diff) {
                        *dst += strength * d;
                    }
                }
            }
        }

        // Keep 1D f32 tensors in f32; store 2D linear weights as bf16 to match
        // GpuLinear's native bf16 storage and keep owned memory compact.
        if orig_dtype == Dtype::F32 && orig_ggml.is_none() && shape.len() == 1 {
            let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
            comp.append_synth_tensor(&target_name, Dtype::F32, shape, &bytes)?;
        } else {
            let bf16 = f32_slice_to_bf16_bytes(&w);
            comp.append_synth_tensor(&target_name, Dtype::BF16, shape, &bf16)?;
        }

        // Remove any stale FP8 scale companions now that the weight is merged.
        if let Some(stem) = target_name.strip_suffix(".weight") {
            for suffix in [".scale_weight", ".weight_scale", ".weight_scale_inv"] {
                comp.tensors.remove(&format!("{stem}{suffix}"));
            }
        }
        comp.tensors.remove(&format!("{target_name}_scale"));
    }

    Ok(modified)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn write_st(tensors: &[(&str, Vec<usize>, Vec<f32>)]) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "klearu-krea2-lora-{}-{}.safetensors",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let owned: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, s, v)| {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                ((*n).to_string(), s.clone(), bytes)
            })
            .collect();
        let views: Vec<(&str, safetensors::tensor::TensorView<'_>)> = owned
            .iter()
            .map(|(n, s, b)| {
                (n.as_str(), safetensors::tensor::TensorView::new(Dtype::F32, s.clone(), b).unwrap())
            })
            .collect();
        safetensors::tensor::serialize_to_file(views, &None, &path).unwrap();
        path
    }

    fn base_comp() -> ComponentTensors {
        let mut comp = ComponentTensors {
            mmaps: Vec::new(),
            owned: Vec::new(),
            tensors: HashMap::new(),
        };
        let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        // 2x3 base weights
        comp.append_synth_tensor(
            "transformer_blocks.0.attn.to_q.weight",
            Dtype::F32,
            vec![2, 3],
            &to_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        )
        .unwrap();
        comp.append_synth_tensor(
            "transformer_blocks.0.attn.to_out.0.weight",
            Dtype::F32,
            vec![2, 3],
            &to_bytes(&[0.5, 0.5, 0.5, 1.0, 1.0, 1.0]),
        )
        .unwrap();
        comp.append_synth_tensor(
            "img_in.bias",
            Dtype::F32,
            vec![2],
            &to_bytes(&[1.0, -1.0]),
        )
        .unwrap();
        comp
    }

    #[test]
    fn parses_lora_spec_with_and_without_strength() {
        let a = parse_lora_spec("/tmp/style.safetensors").unwrap();
        assert_eq!(a.path, PathBuf::from("/tmp/style.safetensors"));
        assert_eq!(a.strength, 1.0);

        let b = parse_lora_spec("/tmp/style.safetensors:0.75").unwrap();
        assert_eq!(b.path, PathBuf::from("/tmp/style.safetensors"));
        assert_eq!(b.strength, 0.75);

        let c = parse_lora_spec("C:\\loras\\krea.safetensors:-0.5").unwrap();
        assert_eq!(c.path, PathBuf::from("C:\\loras\\krea.safetensors"));
        assert_eq!(c.strength, -0.5);

        let d = parse_lora_spec("C:\\loras\\krea.safetensors").unwrap();
        assert_eq!(d.path, PathBuf::from("C:\\loras\\krea.safetensors"));
        assert_eq!(d.strength, 1.0);
    }

    #[test]
    fn merges_diffusers_peft_kohya_mmdit_and_multi_lora_accurately() {
        // LoRA 1: Diffusers PEFT `.default.` format on `to_q` with rank=2, alpha=1.0
        // down [2, 3], up [2, 2]
        // up @ down:
        //   row 0 = 1*[1,0,2] + 0*[0,1,0] = [1, 0, 2]
        //   row 1 = 0*[1,0,2] + 2*[0,1,0] = [0, 2, 0]
        // With alpha=1, rank=2, strength=0.5 => scale = 0.25
        // delta = [0.25, 0.0, 0.5, 0.0, 0.5, 0.0]
        let p1 = write_st(&[
            ("transformer.transformer_blocks.0.attn.to_q.lora_A.default.weight", vec![2, 3], vec![1.0, 0.0, 2.0, 0.0, 1.0, 0.0]),
            ("transformer.transformer_blocks.0.attn.to_q.lora_B.default.weight", vec![2, 2], vec![1.0, 0.0, 0.0, 2.0]),
            ("transformer.transformer_blocks.0.attn.to_q.alpha", vec![], vec![1.0]),
        ]);

        // LoRA 2: Kohya underscored mmdit.py format on `blocks_0_attn_wo` (-> `to_out.0`) + diff_b on `first` (-> `img_in.bias`)
        // rank=1, no alpha (defaults to rank=1), strength=1.0 => scale = 1.0
        // up=[2, 4]^T, down=[1, -1, 0.5] => delta = [[2, -2, 1], [4, -4, 2]]
        let p2 = write_st(&[
            ("lora_unet_blocks_0_attn_wo.lora_down.weight", vec![1, 3], vec![1.0, -1.0, 0.5]),
            ("lora_unet_blocks_0_attn_wo.lora_up.weight", vec![2, 1], vec![2.0, 4.0]),
            ("lora_unet_first.diff_b", vec![2], vec![0.5, 0.25]),
        ]);

        let mut comp = base_comp();
        let n = apply_loras(
            &mut comp,
            &[
                Krea2LoraSpec { path: p1.clone(), strength: 0.5 },
                Krea2LoraSpec { path: p2.clone(), strength: 1.0 },
            ],
        )
        .unwrap();
        assert_eq!(n, 3);

        let to_q = comp.get_f32("transformer_blocks.0.attn.to_q.weight").unwrap();
        let want_q = [1.25, 2.0, 3.5, 4.0, 5.5, 6.0];
        for (g, w) in to_q.iter().zip(want_q) {
            assert!((g - w).abs() < 0.05, "to_q got {g} want {w}");
        }

        let to_out = comp.get_f32("transformer_blocks.0.attn.to_out.0.weight").unwrap();
        let want_out = [2.5, -1.5, 1.5, 5.0, -3.0, 3.0];
        for (g, w) in to_out.iter().zip(want_out) {
            assert!((g - w).abs() < 0.05, "to_out got {g} want {w}");
        }

        let bias = comp.get_f32("img_in.bias").unwrap();
        assert_eq!(bias, vec![1.5, -0.75]);

        let _ = std::fs::remove_file(p1);
        let _ = std::fs::remove_file(p2);
    }

    #[test]
    fn dora_rescales_row_norms_and_rejects_mismatched_loras() {
        // Base to_q row 0 = [1, 2, 3], row 1 = [4, 5, 6]
        // Zero delta (down=0, up=0) with dora_scale = [10, 20], strength = 1.0:
        // row 0 norm = sqrt(14), rescaled row 0 = 10/sqrt(14) * [1, 2, 3] -> norm = 10
        // row 1 norm = sqrt(77), rescaled row 1 = 20/sqrt(77) * [4, 5, 6] -> norm = 20
        let p_dora = write_st(&[
            ("diffusion_model.blocks.0.attn.wq.lora_down.weight", vec![1, 3], vec![0.0, 0.0, 0.0]),
            ("diffusion_model.blocks.0.attn.wq.lora_up.weight", vec![2, 1], vec![0.0, 0.0]),
            ("diffusion_model.blocks.0.attn.wq.dora_scale", vec![2], vec![10.0, 20.0]),
        ]);
        let mut comp = base_comp();
        apply_loras(&mut comp, &[Krea2LoraSpec { path: p_dora.clone(), strength: 1.0 }]).unwrap();
        let to_q = comp.get_f32("transformer_blocks.0.attn.to_q.weight").unwrap();
        let n0 = (to_q[0] * to_q[0] + to_q[1] * to_q[1] + to_q[2] * to_q[2]).sqrt();
        let n1 = (to_q[3] * to_q[3] + to_q[4] * to_q[4] + to_q[5] * to_q[5]).sqrt();
        assert!((n0 - 10.0).abs() < 0.1, "row 0 norm {n0}");
        assert!((n1 - 20.0).abs() < 0.2, "row 1 norm {n1}");

        // A Flux LoRA with no Krea 2 keys must error cleanly.
        let p_flux = write_st(&[
            ("lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight", vec![1, 3], vec![1.0, 0.0, 0.0]),
            ("lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight", vec![2, 1], vec![1.0, 0.0]),
        ]);
        let err = apply_loras(&mut comp, &[Krea2LoraSpec { path: p_flux.clone(), strength: 1.0 }])
            .unwrap_err()
            .to_string();
        assert!(err.contains("did not match any Krea 2 transformer weights"), "{err}");

        let _ = std::fs::remove_file(p_dora);
        let _ = std::fs::remove_file(p_flux);
    }
}
