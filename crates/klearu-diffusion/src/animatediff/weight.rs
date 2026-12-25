//! Weight loader for AnimateDiff motion adapters.
//!
//! Reads a single-file `.safetensors` motion adapter (e.g.
//! `mm_sdxl_v10_beta.safetensors`) and populates the temporal
//! transformers in a [`MotionModules`] struct.
//!
//! Key format in the safetensors:
//! ```text
//! down_blocks.{block}.motion_modules.{layer}.temporal_transformer.norm.weight
//! down_blocks.{block}.motion_modules.{layer}.temporal_transformer.norm.bias
//! down_blocks.{block}.motion_modules.{layer}.temporal_transformer.proj_in.weight
//! down_blocks.{block}.motion_modules.{layer}.temporal_transformer.proj_in.bias
//! down_blocks.{block}.motion_modules.{layer}.temporal_transformer.transformer_blocks.{tb}.attn1.to_q.weight
//! ... (to_k, to_v, to_out.0.weight, to_out.0.bias)
//! ... (norm1, norm2, ff.net.0.proj.weight/bias, ff.net.2.weight/bias)
//! down_blocks.{block}.motion_modules.{layer}.temporal_transformer.proj_out.weight
//! down_blocks.{block}.motion_modules.{layer}.temporal_transformer.proj_out.bias
//! mid_block.motion_modules.{layer}.temporal_transformer.{...}
//! up_blocks.{block}.motion_modules.{layer}.temporal_transformer.{...}
//! ```

use std::path::Path;

use crate::error::{DiffusionError, Result};

use super::motion_module::MotionModules;
use super::temporal::{TemporalTransformer, TemporalTransformerBlock};

/// Summary statistics from loading an AnimateDiff `.safetensors` motion adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MotionAdapterLoadStats {
    pub loaded: usize,
    pub skipped: usize,
    pub total: usize,
}

/// Load a motion adapter from a safetensors file into an existing
/// [`MotionModules`] skeleton (created via `sdxl_default` or
/// `sd15_default`).
pub fn load_motion_adapter(
    modules: &mut MotionModules,
    path: &Path,
) -> Result<()> {
    let _ = load_motion_adapter_with_stats(modules, path)?;
    Ok(())
}

/// Load a motion adapter from a safetensors file into an existing
/// [`MotionModules`] skeleton and return exact tensor load counts.
pub fn load_motion_adapter_with_stats(
    modules: &mut MotionModules,
    path: &Path,
) -> Result<MotionAdapterLoadStats> {
    let data = std::fs::read(path)
        .map_err(|e| DiffusionError::Unsupported(format!("read {}: {e}", path.display())))?;
    let tensors = safetensors::SafeTensors::deserialize(&data)
        .map_err(|e| DiffusionError::Unsupported(format!("safetensors: {e}")))?;

    let mut loaded = 0usize;
    let mut skipped = 0usize;
    let mut total = 0usize;

    for (name, view) in tensors.tensors() {
        total += 1;
        // Parse block location from key name.
        if let Some(rest) = name.strip_prefix("down_blocks.") {
            if let Some((block_idx, module_idx, param_path)) = parse_motion_key(rest) {
                if block_idx < modules.down.len() && module_idx < modules.down[block_idx].len() {
                    if load_temporal_param(
                        &mut modules.down[block_idx][module_idx],
                        &name,
                        &param_path,
                        &view,
                    )? {
                        loaded += 1;
                    } else {
                        skipped += 1;
                    }
                } else {
                    skipped += 1;
                }
            } else {
                skipped += 1;
            }
        } else if let Some(rest) = name.strip_prefix("mid_block.") {
            if let Some((_block_idx, module_idx, param_path)) = parse_motion_key(rest) {
                if module_idx >= modules.mid.len() {
                    let (mid_c, max_f) = modules
                        .down
                        .iter()
                        .rev()
                        .find_map(|blk| blk.first().map(|t| (t.channels, t.max_frames)))
                        .unwrap_or((1280, 32));
                    while modules.mid.len() <= module_idx {
                        modules.mid.push(TemporalTransformer::new(
                            mid_c,
                            mid_c,
                            8,
                            1,
                            mid_c * 4,
                            max_f,
                        ));
                    }
                }
                if load_temporal_param(
                    &mut modules.mid[module_idx],
                    &name,
                    &param_path,
                    &view,
                )? {
                    loaded += 1;
                } else {
                    skipped += 1;
                }
            } else {
                skipped += 1;
            }
        } else if let Some(rest) = name.strip_prefix("up_blocks.") {
            if let Some((block_idx, module_idx, param_path)) = parse_motion_key(rest) {
                if block_idx < modules.up.len() && module_idx < modules.up[block_idx].len() {
                    if load_temporal_param(
                        &mut modules.up[block_idx][module_idx],
                        &name,
                        &param_path,
                        &view,
                    )? {
                        loaded += 1;
                    } else {
                        skipped += 1;
                    }
                } else {
                    skipped += 1;
                }
            } else {
                skipped += 1;
            }
        } else {
            skipped += 1;
        }
    }

    eprintln!(
        "[animatediff] loaded {loaded}/{total} params (skipped {skipped}) from {}",
        path.display()
    );
    Ok(MotionAdapterLoadStats {
        loaded,
        skipped,
        total,
    })
}

/// Strip optional wrapper prefixes used by different AnimateDiff checkpoint formats.
fn strip_temporal_prefix(param_path: &str) -> &str {
    let p = param_path
        .strip_prefix("temporal_transformer.")
        .unwrap_or(param_path);
    p.strip_prefix("motion_module.").unwrap_or(p)
}

/// Parse `"0.motion_modules.1.norm.weight"` into
/// `(block=0, module=1, "norm.weight")`.
///
/// Also handles `"motion_modules.0.norm.weight"` (mid_block format —
/// no block index, returns block=0).
fn parse_motion_key(s: &str) -> Option<(usize, usize, String)> {
    // Try "{block}.motion_modules.{module}.{param}" first.
    if let Some(dot1) = s.find('.') {
        if let Ok(block_idx) = s[..dot1].parse::<usize>() {
            let after_block = &s[dot1 + 1..];
            if let Some(rest) = after_block.strip_prefix("motion_modules.") {
                let dot2 = rest.find('.')?;
                let module_idx: usize = rest[..dot2].parse().ok()?;
                let param_path = strip_temporal_prefix(&rest[dot2 + 1..]);
                return Some((block_idx, module_idx, param_path.to_string()));
            }
        }
    }
    // Mid-block format: "motion_modules.{module}.{param}" (no block index).
    if let Some(rest) = s.strip_prefix("motion_modules.") {
        let dot = rest.find('.')?;
        let module_idx: usize = rest[..dot].parse().ok()?;
        let param_path = strip_temporal_prefix(&rest[dot + 1..]);
        return Some((0, module_idx, param_path.to_string()));
    }
    None
}

fn check_len(key: &str, got: usize, expected: usize) -> Result<()> {
    if got != expected {
        return Err(DiffusionError::Unsupported(format!(
            "motion adapter tensor `{key}` length mismatch: got {got}, expected {expected}"
        )));
    }
    Ok(())
}

fn load_temporal_param(
    tt: &mut TemporalTransformer,
    full_key: &str,
    param_path: &str,
    view: &safetensors::tensor::TensorView,
) -> Result<bool> {
    let floats = view_to_f32(view)?;

    // Dispatch on param path.
    if param_path == "norm.weight" {
        check_len(full_key, floats.len(), tt.norm.gamma.len())?;
        tt.norm.gamma = floats;
        tt.has_norm = true;
        Ok(true)
    } else if param_path == "norm.bias" {
        check_len(full_key, floats.len(), tt.norm.beta.len())?;
        tt.norm.beta = floats;
        tt.has_norm = true;
        Ok(true)
    } else if param_path == "proj_in.weight" {
        check_len(full_key, floats.len(), tt.proj_in.weight.len())?;
        tt.proj_in.weight = floats;
        Ok(true)
    } else if param_path == "proj_in.bias" {
        check_len(full_key, floats.len(), tt.proj_in.out_features)?;
        tt.proj_in.bias = Some(floats);
        Ok(true)
    } else if param_path == "proj_out.weight" {
        check_len(full_key, floats.len(), tt.proj_out.weight.len())?;
        tt.proj_out.weight = floats;
        Ok(true)
    } else if param_path == "proj_out.bias" {
        check_len(full_key, floats.len(), tt.proj_out.out_features)?;
        tt.proj_out.bias = Some(floats);
        Ok(true)
    } else if let Some(rest) = param_path.strip_prefix("transformer_blocks.") {
        // "0.attn1.to_q.weight", "0.norm1.weight", "0.ff.net.0.proj.weight", etc.
        let Some(dot) = rest.find('.') else {
            return Ok(false);
        };
        let Ok(tb_idx) = rest[..dot].parse::<usize>() else {
            return Ok(false);
        };
        let tb_param = &rest[dot + 1..];
        if tb_idx < tt.blocks.len() {
            load_block_param(&mut tt.blocks[tb_idx], full_key, tb_param, floats)
        } else {
            Ok(false)
        }
    } else {
        // Ignore unknown metadata paths cleanly while reporting them as skipped.
        Ok(false)
    }
}

fn load_block_param(
    block: &mut TemporalTransformerBlock,
    full_key: &str,
    path: &str,
    floats: Vec<f32>,
) -> Result<bool> {
    match path {
        "norm1.weight" => {
            check_len(full_key, floats.len(), block.norm1.gamma.len())?;
            block.norm1.gamma = floats;
        }
        "norm1.bias" => {
            check_len(full_key, floats.len(), block.norm1.beta.len())?;
            block.norm1.beta = floats;
        }
        "norm2.weight" => {
            check_len(full_key, floats.len(), block.norm2.gamma.len())?;
            block.norm2.gamma = floats;
        }
        "norm2.bias" => {
            check_len(full_key, floats.len(), block.norm2.beta.len())?;
            block.norm2.beta = floats;
        }
        "norm3.weight" => {
            check_len(full_key, floats.len(), block.norm3.gamma.len())?;
            block.norm3.gamma = floats;
        }
        "norm3.bias" => {
            check_len(full_key, floats.len(), block.norm3.beta.len())?;
            block.norm3.beta = floats;
        }
        "attn1.to_q.weight" => {
            check_len(full_key, floats.len(), block.attn1.to_q.weight.len())?;
            block.attn1.to_q.weight = floats;
        }
        "attn1.to_k.weight" => {
            check_len(full_key, floats.len(), block.attn1.to_k.weight.len())?;
            block.attn1.to_k.weight = floats;
        }
        "attn1.to_v.weight" => {
            check_len(full_key, floats.len(), block.attn1.to_v.weight.len())?;
            block.attn1.to_v.weight = floats;
        }
        "attn1.to_out.0.weight" | "attn1.to_out.weight" => {
            check_len(full_key, floats.len(), block.attn1.to_out.weight.len())?;
            block.attn1.to_out.weight = floats;
        }
        "attn1.to_out.0.bias" | "attn1.to_out.bias" => {
            check_len(full_key, floats.len(), block.attn1.to_out.out_features)?;
            block.attn1.to_out.bias = Some(floats);
        }
        "attn2.to_q.weight" => {
            check_len(full_key, floats.len(), block.attn2.to_q.weight.len())?;
            block.attn2.to_q.weight = floats;
        }
        "attn2.to_k.weight" => {
            check_len(full_key, floats.len(), block.attn2.to_k.weight.len())?;
            block.attn2.to_k.weight = floats;
        }
        "attn2.to_v.weight" => {
            check_len(full_key, floats.len(), block.attn2.to_v.weight.len())?;
            block.attn2.to_v.weight = floats;
        }
        "attn2.to_out.0.weight" | "attn2.to_out.weight" => {
            check_len(full_key, floats.len(), block.attn2.to_out.weight.len())?;
            block.attn2.to_out.weight = floats;
        }
        "attn2.to_out.0.bias" | "attn2.to_out.bias" => {
            check_len(full_key, floats.len(), block.attn2.to_out.out_features)?;
            block.attn2.to_out.bias = Some(floats);
        }
        "ff.net.0.proj.weight" => {
            check_len(full_key, floats.len(), block.ff_net_0.weight.len())?;
            block.ff_net_0.weight = floats;
        }
        "ff.net.0.proj.bias" => {
            check_len(full_key, floats.len(), block.ff_net_0.out_features)?;
            block.ff_net_0.bias = Some(floats);
        }
        "ff.net.2.weight" => {
            check_len(full_key, floats.len(), block.ff_net_2.weight.len())?;
            block.ff_net_2.weight = floats;
        }
        "ff.net.2.bias" => {
            check_len(full_key, floats.len(), block.ff_net_2.out_features)?;
            block.ff_net_2.bias = Some(floats);
        }
        "pos_embed.pe" | "pos_encoder.pe" | "attn1.pos_encoder.pe" | "attn2.pos_encoder.pe" => {
            // Shape is [1, max_frames, inner_dim]; flatten to [max_frames * inner_dim].
            let inner = block.inner_dim;
            if inner == 0 || floats.len() < inner || floats.len() % inner != 0 {
                return Err(DiffusionError::Unsupported(format!(
                    "motion adapter tensor `{full_key}` length {} not divisible by inner_dim {inner}",
                    floats.len()
                )));
            }
            if block.pos_embed.is_none() || path == "pos_embed.pe" || path == "pos_encoder.pe" {
                block.pos_embed_max_frames = floats.len() / inner;
                block.pos_embed = Some(floats);
            }
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn view_to_f32(view: &safetensors::tensor::TensorView) -> Result<Vec<f32>> {
    use safetensors::Dtype;
    let data = view.data();
    match view.dtype() {
        Dtype::F32 => {
            let n = data.len() / 4;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let off = i * 4;
                out.push(f32::from_le_bytes([data[off], data[off+1], data[off+2], data[off+3]]));
            }
            Ok(out)
        }
        Dtype::F16 => {
            let n = data.len() / 2;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let off = i * 2;
                let h = half::f16::from_le_bytes([data[off], data[off+1]]);
                out.push(h.to_f32());
            }
            Ok(out)
        }
        Dtype::BF16 => {
            let n = data.len() / 2;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let off = i * 2;
                let h = half::bf16::from_le_bytes([data[off], data[off+1]]);
                out.push(h.to_f32());
            }
            Ok(out)
        }
        other => Err(DiffusionError::Unsupported(format!(
            "unsupported dtype {other:?} in motion adapter"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sd15_default_layout_and_key_parsing() {
        let motion = MotionModules::sd15_default(32);
        assert_eq!(motion.down.len(), 4);
        assert_eq!(motion.down[0].len(), 2);
        assert_eq!(motion.down[1].len(), 2);
        assert_eq!(motion.down[2].len(), 2);
        assert_eq!(motion.down[3].len(), 2);
        assert_eq!(motion.down[0][0].channels, 320);
        assert_eq!(motion.down[1][0].channels, 640);
        assert_eq!(motion.down[2][0].channels, 1280);
        assert_eq!(motion.down[3][0].channels, 1280);
        assert!(motion.mid.is_empty());
        assert_eq!(motion.up.len(), 4);
        assert_eq!(motion.up[0].len(), 3);
        assert_eq!(motion.up[1].len(), 3);
        assert_eq!(motion.up[2].len(), 3);
        assert_eq!(motion.up[3].len(), 3);
        assert_eq!(motion.up[0][0].channels, 1280);
        assert_eq!(motion.up[1][0].channels, 1280);
        assert_eq!(motion.up[2][0].channels, 640);
        assert_eq!(motion.up[3][0].channels, 320);
        assert_eq!(motion.module_count(), 20);

        assert_eq!(
            parse_motion_key("0.motion_modules.1.norm.weight"),
            Some((0, 1, "norm.weight".to_string()))
        );
        assert_eq!(
            parse_motion_key("2.motion_modules.0.temporal_transformer.transformer_blocks.0.pos_embed.pe"),
            Some((2, 0, "transformer_blocks.0.pos_embed.pe".to_string()))
        );
        assert_eq!(
            parse_motion_key("motion_modules.0.temporal_transformer.proj_out.bias"),
            Some((0, 0, "proj_out.bias".to_string()))
        );
    }

    #[test]
    fn test_load_real_animatediff_v15_v3_safetensors() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/video/animatediff_v15_v3.safetensors");
        assert!(
            path.exists(),
            "expected pretrained AnimateDiff v3 adapter at {}",
            path.display()
        );

        let mut motion = MotionModules::sd15_default(32);
        let stats = load_motion_adapter_with_stats(&mut motion, &path)
            .expect("load_motion_adapter_with_stats failed on animatediff_v15_v3.safetensors");

        assert_eq!(stats.total, 540, "AnimateDiff v1.5 v3 has 540 tensors");
        assert_eq!(stats.loaded, 540, "every AnimateDiff v1.5 v3 tensor must load");
        assert_eq!(stats.skipped, 0, "zero tensors should be skipped");
        assert_eq!(motion.module_count(), 20);
        assert!(motion.mid.is_empty());

        // Verify every injected module received real GroupNorm + positional embeddings + attention weights.
        for blk in motion.down.iter().chain(motion.up.iter()) {
            for tt in blk {
                assert!(tt.has_norm, "v3 adapter supplies outer GroupNorm");
                assert_eq!(tt.blocks.len(), 1);
                let tb = &tt.blocks[0];
                assert!(tb.pos_embed.is_some());
                assert_eq!(tb.pos_embed_max_frames, 32);
                assert!(tb.attn1.to_q.weight.iter().any(|&v| v.abs() > 1e-4));
                assert!(tb.attn2.to_q.weight.iter().any(|&v| v.abs() > 1e-4));
                assert!(tt.proj_out.weight.iter().any(|&v| v.abs() > 1e-4));
            }
        }

        // Verify live cross-frame temporal attention interaction on a compact [1*4, 320, 2, 2] tensor:
        // perturbing frame 0 must propagate through temporal attention to frame 1!
        let (batch, nf, c, h, w) = (1usize, 4usize, 320usize, 2usize, 2usize);
        let frame_len = c * h * w;
        let mut x_base = vec![0.0f32; batch * nf * frame_len];
        for f in 0..nf {
            for i in 0..frame_len {
                x_base[f * frame_len + i] = ((i as f32 * 0.017) + (f as f32 * 0.31)).sin() * 0.5;
            }
        }
        let mut x_pert = x_base.clone();
        for i in 0..frame_len {
            x_pert[i] += 0.75 * ((i as f32) * 0.05).cos();
        }

        motion.down[0][0].forward(&mut x_base, batch, nf, h, w);
        motion.down[0][0].forward(&mut x_pert, batch, nf, h, w);
        assert!(x_base.iter().all(|v| v.is_finite()));
        assert!(x_pert.iter().all(|v| v.is_finite()));

        // Frame 1 output must change when frame 0 input is perturbed (true cross-frame attention!).
        let f1_diff: f32 = x_base[frame_len..2 * frame_len]
            .iter()
            .zip(x_pert[frame_len..2 * frame_len].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            f1_diff > 1e-5,
            "temporal attention did not couple frame 0 -> frame 1: max_diff={f1_diff}"
        );

        // Exact numerical check against independent NumPy Diffusers reference on [1*4, 320, 2, 2]:
        let n_ref = 1 * 4 * 320 * 2 * 2;
        let x_ref: Vec<f32> = (0..n_ref)
            .map(|i| ((i as f32 * 0.0137).sin() + 0.5 * (i as f32 * 0.0311).cos()) * 0.4)
            .collect();
        let mut out0 = x_ref.clone();
        motion.down[0][0].forward(&mut out0, 1, 4, 2, 2);
        let mut out1 = x_ref.clone();
        motion.down[0][1].forward(&mut out1, 1, 4, 2, 2);
        let exp0 = [-0.1714f32, -0.17367, -0.1762, -0.17888, 0.0911, 0.08744, 0.08396, 0.08076];
        let exp1 = [0.31789f32, 0.32144, 0.32465, 0.32754, -0.11343, -0.11959, -0.12598, -0.13258];
        for i in 0..8 {
            assert!((out0[i] - exp0[i]).abs() < 2e-3, "m0[{i}] rust={} vs numpy={}", out0[i], exp0[i]);
            assert!((out1[i] - exp1[i]).abs() < 2e-3, "m1[{i}] rust={} vs numpy={}", out1[i], exp1[i]);
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    fn test_animatediff_v15_v3_temporal_gpu_matches_cpu() {
        use crate::metal_backend::{begin_batch, flush, GpuTensor};

        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/video/animatediff_v15_v3.safetensors");
        if !path.exists() {
            return;
        }
        let mut motion = MotionModules::sd15_default(32);
        load_motion_adapter_with_stats(&mut motion, &path)
            .expect("load_motion_adapter_with_stats failed");

        // Test at REAL SD 1.5 spatial sizes: 64x64 (n_seq=4096, head_dim=40) and 16x16 (1280ch, head_dim=160).
        let cases = [
            (&motion.down[0][0], 320usize, 64usize, 64usize),
            (&motion.down[1][0], 640usize, 32usize, 32usize),
            (&motion.down[2][0], 1280usize, 16usize, 16usize),
        ];
        let (batch, nf) = (1usize, 4usize);

        for (tt, c, h, w) in cases {
            let n_elem = batch * nf * c * h * w;
            let x_init: Vec<f32> = (0..n_elem)
                .map(|i| ((i as f32 * 0.0137).sin() + 0.5 * (i as f32 * 0.0311).cos()) * 0.4)
                .collect();

            let mut x_cpu = x_init.clone();
            tt.forward(&mut x_cpu, batch, nf, h, w);

            let mut x_gpu = GpuTensor::upload_f32_as_f16(vec![batch * nf, c, h, w], &x_init);
            begin_batch();
            tt.forward_gpu(&mut x_gpu, batch, nf, h, w);
            flush();
            let got = x_gpu.download_to_f32();

            assert_eq!(got.len(), x_cpu.len());
            assert!(got.iter().all(|v| v.is_finite()), "GPU output had NaN/Inf for c={c}");

            let mut dot = 0.0f64;
            let mut n1 = 0.0f64;
            let mut n2 = 0.0f64;
            let mut max_diff = 0.0f32;
            let mut mean_diff = 0.0f64;
            for (&a, &b) in x_cpu.iter().zip(got.iter()) {
                let d = (a - b).abs();
                if d > max_diff {
                    max_diff = d;
                }
                mean_diff += d as f64;
                dot += (a as f64) * (b as f64);
                n1 += (a as f64) * (a as f64);
                n2 += (b as f64) * (b as f64);
            }
            let cos = dot / (n1.sqrt() * n2.sqrt()).max(1e-12);
            let mean_abs = mean_diff / x_cpu.len() as f64;
            assert!(
                cos > 0.999 && mean_abs < 0.01 && max_diff < 0.15,
                "AnimateDiff TemporalTransformer GPU vs CPU mismatch (c={c} h={h}): cos={cos:.6}, mean_abs={mean_abs:.5}, max_diff={max_diff:.5}"
            );
        }
    }
}
