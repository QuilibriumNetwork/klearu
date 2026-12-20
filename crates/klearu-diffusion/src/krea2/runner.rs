//! Self-contained Krea 2 runner for the desktop app: load once, then turn
//! prompts into images on the Metal GPU, in memory (inputs as bytes, output as
//! planar f32), so it works incognito like `FluxRunner` and `HiDreamRunner`.
//!
//! Generation follows the reference sampler (`krea-2/sampling.py`) exactly:
//! Euler on the flow ODE from σ = 1 to 0 over the shifted schedule, with
//! Krea's guidance convention `v = cond + g·(cond − uncond)`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use super::config::{Krea2Config, LATENT_CHANNELS, PIXELS_PER_TOKEN};
use super::gpu::{GpuKrea2Transformer, Krea2CfgContext, Krea2Context, Krea2TeaCache};
use super::lora::{self, Krea2LoraSpec};
use super::model::{pack_latents, unpack_latents};
use super::names;
use super::text::{self, Krea2TextEncoder};
use crate::image_io::{downsample_mask, load_image_bytes_as_chw_f32, load_mask_bytes};
use crate::scheduler::{FlowMatchConfig, FlowMatchScheduler, Scheduler};
use crate::vae3d::{self, GpuImageVae, WanVae, WanVaeConfig};
use crate::weight::loader::ComponentTensors;
use crate::{DiffusionError, Result};

/// The two released checkpoints. They share every component but the
/// transformer, and sample differently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Krea2Variant {
    /// Distilled: 8 steps, no CFG, timestep shift fixed at μ = 1.15.
    Turbo,
    /// Base: resolution-dependent shift, CFG.
    Raw,
}

impl Krea2Variant {
    pub fn default_steps(self) -> usize {
        match self {
            Krea2Variant::Turbo => 8,
            Krea2Variant::Raw => 28,
        }
    }

    /// Default guidance in Krea's convention (`cond + g·(cond − uncond)`).
    pub fn default_guidance(self) -> f32 {
        match self {
            Krea2Variant::Turbo => 0.0,
            Krea2Variant::Raw => 4.5,
        }
    }

    fn schedule(self) -> FlowMatchConfig {
        match self {
            Krea2Variant::Turbo => FlowMatchConfig::krea2_turbo(),
            Krea2Variant::Raw => FlowMatchConfig::krea2_raw(),
        }
    }
}

/// Where to find the model. `checkpoint` is a Krea 2 directory in diffusers
/// layout (`model_index.json`, `transformer/`, `text_encoder/`, `tokenizer/`,
/// `vae/`), a single-file transformer (`.safetensors` or `.gguf`), or an
/// all-in-one bundled checkpoint embedding the VAE and/or text encoder.
/// Companion components come from explicit overrides, then embedded tensors in
/// a bundled checkpoint, then subfolders beside the checkpoint, then another
/// Krea 2 snapshot in the Hugging Face cache.
#[derive(Debug, Clone, Default)]
pub struct Krea2LoadSpec {
    pub checkpoint: PathBuf,
    /// A `text_encoder/` directory or single `.safetensors`/`.gguf` file (Qwen3-VL-4B).
    pub text_encoder: Option<PathBuf>,
    /// A `tokenizer.json` or its directory.
    pub tokenizer: Option<PathBuf>,
    /// A `vae/` directory or single `.safetensors`/`.gguf` file (Qwen-Image VAE).
    pub vae: Option<PathBuf>,
    /// Optional Krea 2 LoRA / DoRA `.safetensors` adapters merged before GPU upload.
    pub loras: Vec<Krea2LoraSpec>,
    /// `None` = detect (`model_index.json`'s `is_distilled`, else the file name).
    pub variant: Option<Krea2Variant>,
    /// Load the text encoder for each generation and free it before
    /// denoising: ~7 GB less at peak, a few seconds more per image. Right for
    /// one-shot use; a resident app generating repeatedly should keep it.
    pub offload_text_encoder: bool,
}

/// Knobs for one generation.
#[derive(Debug, Clone)]
pub struct Krea2GenOpts {
    pub prompt: String,
    /// Used only with CFG. Empty is the reference's default.
    pub negative_prompt: String,
    /// Rounded down to multiples of 16. Turbo is trained for 1024–2048, Raw
    /// for up to ~1280.
    pub width: usize,
    pub height: usize,
    /// `0` = the variant's default.
    pub steps: usize,
    /// Krea's convention: `v = cond + g·(cond − uncond)`, so `g` here equals
    /// standard CFG at `g + 1`; `0` disables CFG. `None` = variant default.
    pub guidance: Option<f32>,
    pub seed: u64,
    /// PNG/JPEG bytes for img2img; with `mask_bytes` (white = regenerate),
    /// inpainting.
    pub input_image_bytes: Option<Vec<u8>>,
    pub mask_bytes: Option<Vec<u8>>,
    /// img2img denoise strength `0..=1`.
    pub strength: f32,
}

impl Default for Krea2GenOpts {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative_prompt: String::new(),
            width: 1024,
            height: 1024,
            steps: 0,
            guidance: None,
            seed: 0,
            input_image_bytes: None,
            mask_bytes: None,
            strength: 0.75,
        }
    }
}

/// A rendered image, planar `[3, H, W]` f32 in `[-1, 1]`.
pub struct Krea2Image {
    pub chw: Vec<f32>,
    pub height: usize,
    pub width: usize,
}

/// Where a Krea 2 companion component (`text_encoder`, `tokenizer`, or `vae`)
/// resolves from when probing a [`Krea2LoadSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompanionResolution {
    Explicit(PathBuf),
    Embedded,
    Beside(PathBuf),
    HfCache(PathBuf),
    Invalid(String),
    Missing,
}

/// Header-only readiness summary for Krea 2's three companion components.
#[derive(Debug, Clone)]
pub struct Krea2CompanionStatus {
    pub text_encoder: CompanionResolution,
    pub tokenizer: CompanionResolution,
    pub vae: CompanionResolution,
}

/// Inspect how Krea 2's companion components will resolve for `spec` without
/// loading any weights or touching the GPU.
pub fn probe_krea2_companions(spec: &Krea2LoadSpec) -> Krea2CompanionStatus {
    let ck = &spec.checkpoint;
    let root = checkpoint_root(ck);
    let single_comp = if ck.is_file() {
        ComponentTensors::open_file(ck).ok()
    } else {
        None
    };
    let bundled_te = single_comp.as_ref().is_some_and(text::has_qwen3_text);
    let bundled_vae = single_comp.as_ref().is_some_and(vae3d::weight::has_qwen_vae);

    let probe_slot = |explicit: Option<&PathBuf>, bundled: bool, sub: &str, usable: fn(&Path) -> bool| -> CompanionResolution {
        if let Some(p) = explicit {
            return if usable(p) {
                CompanionResolution::Explicit(p.clone())
            } else {
                CompanionResolution::Invalid(format!("{} is not a valid Krea 2 {sub}", p.display()))
            };
        }
        if bundled {
            return CompanionResolution::Embedded;
        }
        let own = root.join(sub);
        if usable(&own) {
            return CompanionResolution::Beside(own);
        }
        if let Some(found) = hf_cache_dirs()
            .into_iter()
            .flat_map(|hub| krea2_snapshots(&hub))
            .map(|snap| snap.join(sub))
            .find(|p| usable(p))
        {
            return CompanionResolution::HfCache(found);
        }
        CompanionResolution::Missing
    };

    let text_encoder = probe_slot(spec.text_encoder.as_ref(), bundled_te, "text_encoder", usable_text_encoder);
    let vae = probe_slot(spec.vae.as_ref(), bundled_vae, "vae", usable_vae);
    let te_hint = match &text_encoder {
        CompanionResolution::Explicit(p) | CompanionResolution::Beside(p) | CompanionResolution::HfCache(p) => Some(p.as_path()),
        _ => None,
    };
    let tokenizer = probe_tokenizer_slot(spec.tokenizer.as_ref(), &root, te_hint);

    Krea2CompanionStatus { text_encoder, tokenizer, vae }
}

/// True for a Krea 2 directory or a single-file Krea 2 checkpoint
/// (`.safetensors` or `.gguf`, transformer-only or all-in-one bundled).
pub fn is_krea2_checkpoint(path: &Path) -> bool {
    if path.is_dir() {
        let class_is = |file: PathBuf, want: &str| -> bool {
            std::fs::read_to_string(file)
                .ok()
                .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                .and_then(|v| v.get("_class_name").and_then(|c| c.as_str()).map(|c| c == want))
                .unwrap_or(false)
        };
        return class_is(path.join("model_index.json"), "Krea2Pipeline")
            || class_is(path.join("transformer/config.json"), "Krea2Transformer2DModel");
    }
    is_weight_file(path)
        && ComponentTensors::open_file(path)
            .map(|c| names::is_krea2_transformer(&c))
            .unwrap_or(false)
}

/// A loaded Krea 2: transformer and VAE GPU-resident, the text encoder
/// resident or loaded on demand (see [`Krea2LoadSpec::offload_text_encoder`]).
pub struct Krea2Runner {
    pub variant: Krea2Variant,
    transformer: GpuKrea2Transformer,
    text: TextEncoder,
    vae: GpuImageVae,
    latents_mean: Vec<f32>,
    latents_std: Vec<f32>,
}

enum TextEncoder {
    Resident(Box<Krea2TextEncoder>),
    OnDemand { path: PathBuf, tokenizer: PathBuf },
}

impl Krea2Runner {
    /// Load every component. The transformer streams to the GPU one tensor at
    /// a time (~25 GB of bf16); the text encoder adds ~7 GB.
    pub fn load(spec: &Krea2LoadSpec) -> Result<Self> {
        Self::load_with_progress(spec, |_| {})
    }

    /// As [`Self::load`], reporting coarse progress messages.
    pub fn load_with_progress(spec: &Krea2LoadSpec, mut on_progress: impl FnMut(&str)) -> Result<Self> {
        let layout = |m: String| DiffusionError::Layout(m);
        let ck = &spec.checkpoint;
        let dir = ck.is_dir().then(|| ck.clone());

        // Validate LoRA file paths up front before allocating the ~25 GB transformer.
        for l in &spec.loras {
            if !l.path.is_file() {
                return Err(layout(format!("Krea 2 LoRA file not found: {}", l.path.display())));
            }
        }

        // For a single-file checkpoint, mmap the header once up front so we can
        // detect bundled VAE / text encoder tensors before resolving companions.
        let mut single_file_comp = match &dir {
            Some(_) => None,
            None => Some(ComponentTensors::open_file(ck)?),
        };
        let bundled_te = single_file_comp.as_ref().is_some_and(text::has_qwen3_text);
        let bundled_vae = single_file_comp.as_ref().is_some_and(vae3d::weight::has_qwen_vae);

        // Resolve companion components before allocating the ~25 GB transformer.
        // A checkpoint file uses embedded tensors if bundled, else the same
        // sibling layout as a model directory, else the HF cache.
        let root = checkpoint_root(ck);
        let te_path = if spec.text_encoder.is_none() && bundled_te {
            tracing::info!("krea2: using embedded Qwen3-VL text encoder from checkpoint");
            ck.clone()
        } else {
            resolve_component(spec.text_encoder.as_ref(), Some(&root), "text_encoder", usable_text_encoder)?
        };
        let tok = resolve_tokenizer(spec.tokenizer.as_ref(), Some(&root), Some(&te_path))?;
        let vae_path = if spec.vae.is_none() && bundled_vae {
            tracing::info!("krea2: using embedded Qwen-Image VAE from checkpoint");
            ck.clone()
        } else {
            resolve_component(spec.vae.as_ref(), Some(&root), "vae", usable_vae)?
        };

        // ---- variant ----
        let variant = spec.variant.unwrap_or_else(|| detect_variant(ck));

        // ---- transformer ----
        on_progress("loading Krea 2 transformer");
        let (cfg, mut comp) = match &dir {
            Some(d) => {
                let cfg_text = std::fs::read_to_string(d.join("transformer/config.json"))
                    .map_err(|e| layout(format!("{}: transformer/config.json: {e}", d.display())))?;
                (Krea2Config::from_json(&cfg_text)?, ComponentTensors::open_dir(&d.join("transformer"))?)
            }
            None => (Krea2Config::default(), single_file_comp.take().unwrap()),
        };
        names::canonicalize(&mut comp);
        if !spec.loras.is_empty() {
            on_progress("merging Krea 2 LoRAs");
            let patched = lora::apply_loras(&mut comp, &spec.loras)?;
            tracing::info!(loras = spec.loras.len(), tensors = patched, "krea2 LoRAs merged");
        }
        let transformer = GpuKrea2Transformer::load(cfg, &comp, |i, n| {
            tracing::debug!("krea2 transformer block {i}/{n} uploaded");
        })?;
        drop(comp);

        // ---- text encoder + tokenizer ----
        on_progress("loading Qwen3-VL text encoder");
        let text = if spec.offload_text_encoder {
            TextEncoder::OnDemand { path: te_path, tokenizer: tok }
        } else {
            TextEncoder::Resident(Box::new(Krea2TextEncoder::load(&te_path, &tok)?))
        };

        // ---- VAE ----
        on_progress("loading Qwen-Image VAE");
        let vae_cfg = if vae_path.is_dir() && vae_path.join("config.json").is_file() {
            let vae_cfg_text = std::fs::read_to_string(vae_path.join("config.json"))
                .map_err(|e| layout(format!("{}: config.json: {e}", vae_path.display())))?;
            WanVaeConfig::from_json(&vae_cfg_text)?
        } else {
            WanVaeConfig::qwen_image()
        };
        if vae_cfg.latents_mean.len() != LATENT_CHANNELS || vae_cfg.latents_std.len() != LATENT_CHANNELS {
            return Err(layout(format!(
                "{} is not the 16-channel Qwen-Image VAE (latents_mean/std missing)",
                vae_path.display()
            )));
        }
        let (latents_mean, latents_std) = (vae_cfg.latents_mean.clone(), vae_cfg.latents_std.clone());
        let mut vae_comp = ComponentTensors::open_path(&vae_path)?;
        vae3d::weight::canonicalize_qwen_vae(&mut vae_comp);
        let vae_cpu = WanVae::load(vae_cfg, &vae_comp)?;
        let vae = GpuImageVae::from_vae(&vae_cpu);
        drop(vae_cpu);
        drop(vae_comp);

        tracing::info!(?variant, "Krea 2 loaded");
        Ok(Self { variant, transformer, text, vae, latents_mean, latents_std })
    }

    /// Render one image. `on_step(step, total)` reports denoising progress;
    /// setting `abort` stops early and decodes what there is.
    pub fn generate(
        &self,
        opts: &Krea2GenOpts,
        mut on_step: impl FnMut(usize, usize),
        abort: &AtomicBool,
    ) -> Result<Krea2Image> {
        let unsup = |e: String| DiffusionError::Unsupported(e);
        let w = (opts.width / PIXELS_PER_TOKEN).max(1) * PIXELS_PER_TOKEN;
        let h = (opts.height / PIXELS_PER_TOKEN).max(1) * PIXELS_PER_TOKEN;
        let (lat_h, lat_w) = (h / 8, w / 8);
        let p = self.transformer.cfg.patch();
        let grid = (lat_h / p, lat_w / p);
        let c = LATENT_CHANNELS;

        let steps = if opts.steps == 0 { self.variant.default_steps() } else { opts.steps };
        let guidance = opts.guidance.unwrap_or_else(|| self.variant.default_guidance()).max(0.0);
        let use_cfg = guidance > 0.0;

        // ---- prompt -> text tokens (timestep-independent; once per branch) ----
        let t0 = std::time::Instant::now();
        let (cond, n, uncond) = self.text_tokens(opts, use_cfg)?;
        let d = self.transformer.cfg.hidden();
        // Both branches padded to one length so CFG runs as a single batched
        // `groups = 2` forward (padding is masked out exactly; see `gpu`).
        let n_max = (cond.len() / d).max(uncond.as_ref().map_or(0, |u| u.len() / d));
        let (single_ctx, cfg_ctx): (Option<Krea2Context>, Option<Krea2CfgContext>) = match &uncond {
            Some(u) => {
                let ctx_c = self.transformer.prepare(&cond, grid, n_max);
                let ctx_u = self.transformer.prepare(u, grid, n_max);
                (None, Some(self.transformer.prepare_cfg(&ctx_c, &ctx_u)))
            }
            None => (Some(self.transformer.prepare(&cond, grid, n_max)), None),
        };
        tracing::info!(
            tokens = n, cfg = use_cfg, secs = t0.elapsed().as_secs_f32(),
            "krea2 prompt encoded"
        );

        // ---- schedule ----
        let mut sched = FlowMatchScheduler::new(self.variant.schedule());
        sched.set_image_seq_len(grid.0 * grid.1);
        sched.set_timesteps(steps);
        let sigmas = sched.sigmas().to_vec();

        // ---- img2img / inpaint ----
        let strength = opts.strength.clamp(0.0, 1.0);
        let (x0, mask): (Option<Vec<f32>>, Option<Vec<f32>>) = match &opts.input_image_bytes {
            Some(bytes) => {
                let rgb = load_image_bytes_as_chw_f32(bytes, h, w).map_err(|e| unsup(format!("input image: {e}")))?;
                let barrier = crate::metal_backend::set_mps_barrier(true);
                let z = self.vae.encode(&rgb, h, w);
                crate::metal_backend::set_mps_barrier(barrier);
                let z = self.normalize(z, lat_h * lat_w);
                let mask = match &opts.mask_bytes {
                    Some(mb) => {
                        let raw = load_mask_bytes(mb, h, w).map_err(|e| unsup(format!("mask: {e}")))?;
                        let m = downsample_mask(&raw, h, w, 8).map_err(|e| unsup(format!("mask: {e}")))?;
                        // Same mask for every latent channel, packed like the latent.
                        let full: Vec<f32> = (0..c).flat_map(|_| m.iter().copied()).collect();
                        Some(pack_latents(&full, c, lat_h, lat_w, p))
                    }
                    None => None,
                };
                (Some(pack_latents(&z, c, lat_h, lat_w, p)), mask)
            }
            None => (None, None),
        };
        let start = if x0.is_some() { ((1.0 - strength) * steps as f32).floor() as usize } else { 0 };

        // ---- initial latent ----
        let noise = |seed: u64| pack_latents(&crate::flux_runner::sample_gaussian(&[c, lat_h, lat_w], seed), c, lat_h, lat_w, p);
        let mut x = noise(opts.seed);
        if let Some(x0) = &x0 {
            let s = sigmas[start];
            x.iter_mut().zip(x0).for_each(|(v, &a)| *v = (1.0 - s) * a + s * *v);
        }

        // ---- Euler on the flow ODE ----
        // Opt-in TeaCache (`KLEARU_KREA2_TEACACHE=<f32>`, off by default).
        let mut teacache = Krea2TeaCache::from_env();
        let amg_cfg = crate::exotic_attn::AmgDenoiseConfig::from_env();
        let total_denoise = steps.saturating_sub(start);
        let t_loop = std::time::Instant::now();
        for i in start..steps {
            let (s, s_next) = (sigmas[i], sigmas[i + 1]);
            let step_idx = i - start;
            let can_skip = step_idx > 0 && step_idx + 1 < total_denoise;
            let v = if let Some(cfg_ctx) = &cfg_ctx {
                let (mut vc, vu) = self.transformer.forward_cfg_prepared_with_cache(
                    &x, s, cfg_ctx, teacache.as_mut(), can_skip,
                );
                finite_at("velocity", i, &vc)?;
                finite_at("unconditional velocity", i, &vu)?;
                vc.iter_mut().zip(&vu).for_each(|(a, b)| *a += guidance * (*a - b));
                vc
            } else {
                let vc = self.transformer.forward_with_cache(
                    &x, s, single_ctx.as_ref().unwrap(), teacache.as_mut(), can_skip,
                );
                finite_at("velocity", i, &vc)?;
                vc
            };
            x.iter_mut().zip(&v).for_each(|(a, b)| *a += (s_next - s) * b);

            if let Some(ref amg) = amg_cfg {
                if i + 1 < steps || steps <= 1 {
                    let mut z_chw = unpack_latents(&x, c, lat_h, lat_w, p);
                    crate::pipeline::apply_amg_denoise_chw(&mut z_chw, c, lat_h, lat_w, amg, true);
                    x = pack_latents(&z_chw, c, lat_h, lat_w, p);
                }
            }

            if let (Some(x0), Some(m)) = (&x0, &mask) {
                // Keep the unmasked region on the input's own noisy trajectory.
                let nz = noise(opts.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(i as u64 + 1));
                for j in 0..x.len() {
                    let keep = (1.0 - s_next) * x0[j] + s_next * nz[j];
                    x[j] = m[j] * x[j] + (1.0 - m[j]) * keep;
                }
            }
            on_step(i + 1, steps);
            if abort.load(Ordering::Relaxed) {
                break;
            }
        }
        if let Some(tc) = &teacache {
            tracing::info!(
                hits = tc.hits, total = tc.total, threshold = tc.threshold,
                "krea2 teacache summary"
            );
        }
        tracing::info!(
            steps = steps - start, secs = t_loop.elapsed().as_secs_f32(), w, h,
            "krea2 denoise done"
        );

        // ---- decode ----
        // Diagnostic: `KLEARU_KREA2_DUMP_LATENT=<file>` saves the final packed
        // latent (raw little-endian f32, `[tokens, 64]`) to decode elsewhere.
        if let Some(path) = std::env::var_os("KLEARU_KREA2_DUMP_LATENT") {
            let raw: Vec<u8> = x.iter().flat_map(|a| a.to_le_bytes()).collect();
            if let Err(e) = std::fs::write(&path, raw) {
                tracing::warn!("krea2: could not dump the latent: {e}");
            }
        }
        let chw = self.decode_packed(&x, lat_h, lat_w);
        // The decode's clamp passes NaN through and PNG encoding turns it
        // black, so a bad decode would otherwise arrive as a plausible image.
        finite("decoded image", &chw)?;
        Ok(Krea2Image { chw, height: h, width: w })
    }

    /// A packed `[tokens, 64]` latent, as the denoise loop leaves it, to RGB
    /// `[3, lat_h * 8, lat_w * 8]` in `[-1, 1]`.
    pub(crate) fn decode_packed(&self, x: &[f32], lat_h: usize, lat_w: usize) -> Vec<f32> {
        let p = self.transformer.cfg.patch();
        let z = unpack_latents(x, LATENT_CHANNELS, lat_h, lat_w, p);
        let z = self.denormalize(z, lat_h * lat_w);
        // The VAE's matmuls run on the same MPS path, fenced as the
        // transformer's are (see `metal_backend::set_mps_barrier`).
        let barrier = crate::metal_backend::set_mps_barrier(true);
        let chw = self.vae.decode(&z, lat_h, lat_w);
        crate::metal_backend::set_mps_barrier(barrier);
        chw
    }

    /// Prompt (and, with CFG, negative prompt) to fused text tokens, loading
    /// the text encoder first if it is not resident. Returns
    /// `(cond, n_cond, uncond)`.
    pub(crate) fn text_tokens(
        &self,
        opts: &Krea2GenOpts,
        use_cfg: bool,
    ) -> Result<(Vec<f32>, usize, Option<Vec<f32>>)> {
        match &self.text {
            TextEncoder::Resident(te) => self.encode_prompts(te, opts, use_cfg),
            TextEncoder::OnDemand { path, tokenizer } => {
                let te = Krea2TextEncoder::load(path, tokenizer)?;
                self.encode_prompts(&te, opts, use_cfg)
                // `te` drops here, before the transformer needs the room.
            }
        }
    }

    fn encode_prompts(
        &self,
        te: &Krea2TextEncoder,
        opts: &Krea2GenOpts,
        use_cfg: bool,
    ) -> Result<(Vec<f32>, usize, Option<Vec<f32>>)> {
        let (taps, n) = te.encode(&opts.prompt)?;
        finite("prompt encoder taps", &taps)?;
        let cond = self.transformer.encode_text(&taps, n);
        finite("prompt text tokens", &cond)?;
        let uncond = if use_cfg {
            let (taps_u, n_u) = te.encode(&opts.negative_prompt)?;
            finite("negative-prompt encoder taps", &taps_u)?;
            let u = self.transformer.encode_text(&taps_u, n_u);
            finite("negative-prompt text tokens", &u)?;
            Some(u)
        } else {
            None
        };
        Ok((cond, n, uncond))
    }

    /// VAE latent -> transformer space: `(z - mean) / std` per channel.
    fn normalize(&self, mut z: Vec<f32>, plane: usize) -> Vec<f32> {
        for (ch, chunk) in z.chunks_mut(plane).enumerate() {
            let (m, s) = (self.latents_mean[ch], self.latents_std[ch]);
            chunk.iter_mut().for_each(|v| *v = (*v - m) / s);
        }
        z
    }

    /// Transformer space -> VAE latent: `z * std + mean`.
    fn denormalize(&self, mut z: Vec<f32>, plane: usize) -> Vec<f32> {
        for (ch, chunk) in z.chunks_mut(plane).enumerate() {
            let (m, s) = (self.latents_mean[ch], self.latents_std[ch]);
            chunk.iter_mut().for_each(|v| *v = *v * s + m);
        }
        z
    }
}

/// Refuse to carry non-finite values forward. A NaN anywhere in the loop ends
/// as an all-black image with no hint of where it came from; this turns it
/// into an error that names the stage. The cause seen here was MPS matmuls
/// garbling rows when an operand crossed a 4 GiB boundary of GPU address
/// space (now prevented by `metal_backend::acquire_mps_buffer`); another GPU
/// job competing for the device is the other suspect.
fn finite(what: &str, v: &[f32]) -> Result<()> {
    let bad = v.iter().filter(|x| !x.is_finite()).count();
    if bad > 0 {
        return Err(DiffusionError::Unsupported(format!(
            "krea2: {what} has {bad}/{} non-finite values (is another GPU job running?)",
            v.len()
        )));
    }
    Ok(())
}

fn finite_at(what: &str, step: usize, v: &[f32]) -> Result<()> {
    finite(&format!("{what} at step {}", step + 1), v)
}

/// Turbo or Raw: `model_index.json`'s `is_distilled` when there is one,
/// otherwise the file name, otherwise Raw (the reference's default).
pub fn detect_variant(checkpoint: &Path) -> Krea2Variant {
    if let Some(distilled) = std::fs::read_to_string(checkpoint_root(checkpoint).join("model_index.json")).ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| v.get("is_distilled").and_then(|d| d.as_bool()))
    {
        return if distilled { Krea2Variant::Turbo } else { Krea2Variant::Raw };
    }
    let name = if checkpoint.is_dir() {
        checkpoint.to_string_lossy()
    } else {
        checkpoint.file_name().unwrap_or_default().to_string_lossy()
    }.to_lowercase();
    if name.contains("turbo") { Krea2Variant::Turbo } else { Krea2Variant::Raw }
}

/// The pipeline root for a folder, a standalone checkpoint, or a transformer
/// file selected inside an existing diffusers pipeline's `transformer/` folder.
fn checkpoint_root(checkpoint: &Path) -> PathBuf {
    if checkpoint.is_dir() { return checkpoint.to_path_buf(); }
    let parent = checkpoint.parent().unwrap_or_else(|| Path::new("."));
    if parent.file_name().is_some_and(|n| n == "transformer") {
        parent.parent().unwrap_or(parent).to_path_buf()
    } else {
        parent.to_path_buf()
    }
}

fn is_weight_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|x| x.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors") || e.eq_ignore_ascii_case("gguf"))
}

fn has_weights(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .map(|rd| rd.flatten().any(|e| is_weight_file(&e.path())))
        .unwrap_or(false)
}

fn usable_text_encoder(p: &Path) -> bool {
    if p.is_dir() {
        has_weights(p)
    } else {
        is_weight_file(p)
            && ComponentTensors::open_file(p)
                .map(|c| text::has_qwen3_text(&c))
                .unwrap_or(false)
    }
}

fn usable_vae(p: &Path) -> bool {
    if p.is_dir() {
        has_weights(p)
    } else {
        is_weight_file(p)
            && ComponentTensors::open_file(p)
                .map(|c| vae3d::weight::has_qwen_vae(&c))
                .unwrap_or(false)
    }
}

fn tokenizer_file_path(p: &Path) -> PathBuf {
    if p.is_dir() { p.join("tokenizer.json") } else { p.to_path_buf() }
}

fn usable_tokenizer(p: &Path) -> bool {
    text::inspect_qwen3_tokenizer_file(p).is_compatible()
}

fn local_tokenizer_candidates(root: Option<&Path>, te_path: Option<&Path>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(d) = root {
        out.push(d.join("tokenizer.json"));
        out.push(d.join("tokenizer/tokenizer.json"));
    }
    if let Some(te) = te_path {
        if te.is_dir() {
            out.push(te.join("tokenizer.json"));
        } else if let Some(parent) = te.parent() {
            out.push(parent.join("tokenizer.json"));
        }
    }
    out
}

fn hf_cache_tokenizer() -> Option<PathBuf> {
    // Prefer official Krea 2 snapshots first, then Qwen3 / Qwen3-VL snapshots
    // (skipping Qwen 3.5 248k-vocab repos) — all verified for 151k Qwen3 IDs.
    for hub in hf_cache_dirs() {
        for snap in krea2_snapshots(&hub) {
            let p = snap.join("tokenizer/tokenizer.json");
            if usable_tokenizer(&p) {
                return Some(p);
            }
        }
    }
    for hub in hf_cache_dirs() {
        let Ok(rd) = std::fs::read_dir(&hub) else { continue };
        let mut snaps = Vec::new();
        for repo in rd.flatten() {
            let name = repo.file_name().to_string_lossy().to_lowercase();
            let is_qwen3 = (name.contains("qwen3") && !name.contains("qwen3.5") && !name.contains("qwen3_5") && !name.contains("qwen3-5"))
                || name.contains("hidream");
            if !is_qwen3 {
                continue;
            }
            if let Ok(srd) = std::fs::read_dir(repo.path().join("snapshots")) {
                snaps.extend(srd.flatten().map(|s| s.path()));
            }
        }
        snaps.sort();
        for snap in snaps {
            for rel in ["tokenizer/tokenizer.json", "tokenizer.json"] {
                let p = snap.join(rel);
                if usable_tokenizer(&p) {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn probe_tokenizer_slot(
    explicit: Option<&PathBuf>,
    root: &Path,
    te_path: Option<&Path>,
) -> CompanionResolution {
    if let Some(p) = explicit {
        let file = tokenizer_file_path(p);
        let check = text::inspect_qwen3_tokenizer_file(&file);
        return if check.is_compatible() {
            CompanionResolution::Explicit(file)
        } else {
            CompanionResolution::Invalid(format!("{}: {}", file.display(), check.reason()))
        };
    }
    for cand in local_tokenizer_candidates(Some(root), te_path) {
        if usable_tokenizer(&cand) {
            return CompanionResolution::Beside(cand);
        }
    }
    if let Some(found) = hf_cache_tokenizer() {
        return CompanionResolution::HfCache(found);
    }
    CompanionResolution::Missing
}

fn resolve_tokenizer(
    explicit: Option<&PathBuf>,
    dir: Option<&Path>,
    te_path: Option<&Path>,
) -> Result<PathBuf> {
    if let Some(p) = explicit {
        let file = tokenizer_file_path(p);
        let check = text::inspect_qwen3_tokenizer_file(&file);
        return if check.is_compatible() {
            Ok(file)
        } else {
            Err(DiffusionError::Layout(format!(
                "invalid Krea 2 tokenizer {}: {}",
                file.display(),
                check.reason()
            )))
        };
    }
    for cand in local_tokenizer_candidates(dir, te_path) {
        if usable_tokenizer(&cand) {
            return Ok(cand);
        }
    }
    hf_cache_tokenizer().ok_or_else(|| {
        DiffusionError::Layout(
            "no compatible Krea 2 (Qwen3 / Qwen3-VL 151k) tokenizer.json found beside the \
             checkpoint or in the Hugging Face cache; set image.krea2_tokenizer in image \
             settings (CLI: --tokenizer)"
                .into(),
        )
    })
}

/// Pick a component path (directory or single `.safetensors`/`.gguf` file):
/// the explicit override, then the checkpoint's own subfolder, then the same
/// subfolder of any Krea 2 snapshot in the Hugging Face cache (the shared
/// components are byte-identical between Turbo and Raw, so a Raw download can
/// borrow Turbo's).
fn resolve_component(
    explicit: Option<&PathBuf>,
    dir: Option<&Path>,
    sub: &str,
    usable: impl Fn(&Path) -> bool,
) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return if usable(p) {
            Ok(p.clone())
        } else {
            Err(DiffusionError::Layout(format!(
                "invalid Krea 2 {sub} path: {} (expected {})",
                p.display(),
                if sub == "tokenizer" {
                    "tokenizer.json or its directory"
                } else {
                    "a .safetensors/.gguf file or directory containing weights"
                }
            )))
        };
    }
    if let Some(d) = dir {
        let own = d.join(sub);
        if usable(&own) {
            return Ok(own);
        }
    }
    hf_cache_dirs()
        .into_iter()
        .flat_map(|hub| krea2_snapshots(&hub))
        .map(|snap| snap.join(sub))
        .find(|p| usable(p))
        .ok_or_else(|| DiffusionError::Layout(format!(
            "no Krea 2 {sub} found beside the checkpoint or in the Hugging Face cache; \
             set image.krea2_{sub} in image settings (CLI: --{})",
            sub.replace('_', "-")
        )))
}

fn hf_cache_dirs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(p) = std::env::var_os("HF_HUB_CACHE") {
        v.push(PathBuf::from(p));
    }
    if let Some(p) = std::env::var_os("HF_HOME") {
        v.push(PathBuf::from(p).join("hub"));
    }
    if let Some(home) = std::env::var_os("HOME") {
        v.push(PathBuf::from(home).join(".cache/huggingface/hub"));
    }
    v
}

fn krea2_snapshots(hub: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(hub) else { return Vec::new() };
    let mut out = Vec::new();
    for repo in rd.flatten() {
        let name = repo.file_name().to_string_lossy().to_lowercase();
        if !name.starts_with("models--krea--krea-2") {
            continue;
        }
        if let Ok(snaps) = std::fs::read_dir(repo.path().join("snapshots")) {
            out.extend(snaps.flatten().map(|s| s.path()));
        }
    }
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!("klearu-krea2-{}-{}",
                std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn checkpoint(&self, relative: &str, marker: &str) -> PathBuf {
            let path = self.0.join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let bytes = 1.0_f32.to_le_bytes();
            let tensor = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1], &bytes).unwrap();
            safetensors::tensor::serialize_to_file([(marker, tensor)], &None, &path).unwrap();
            path
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) { std::fs::remove_dir_all(&self.0).unwrap(); }
    }

    #[test]
    fn standalone_and_nested_checkpoints_find_local_companions() {
        let fixture = Fixture::new();
        let standalone = fixture.checkpoint("turbo.safetensors", "txtfusion.projector.weight");
        let nested = fixture.checkpoint("transformer/model.safetensors", "model.diffusion_model.text_fusion.projector.weight");
        assert!(is_krea2_checkpoint(&standalone));
        assert!(is_krea2_checkpoint(&nested));
        for sub in ["text_encoder", "vae"] {
            fixture.checkpoint(&format!("{sub}/model.safetensors"), "weight");
            std::fs::write(fixture.0.join(sub).join("config.json"), "{}").unwrap();
        }
        std::fs::create_dir(fixture.0.join("tokenizer")).unwrap();
        let tokenizer = fixture.0.join("tokenizer/tokenizer.json");
        std::fs::write(&tokenizer, "{}").unwrap();
        for checkpoint in [&standalone, &nested, &fixture.0] {
            let root = checkpoint_root(checkpoint);
            assert_eq!(root, fixture.0);
            for sub in ["text_encoder", "vae"] {
                assert_eq!(resolve_component(None, Some(&root), sub, has_weights).unwrap(), root.join(sub));
            }
            assert_eq!(resolve_component(None, Some(&root), "tokenizer", |p| p.join("tokenizer.json").is_file()).unwrap(), root.join("tokenizer"));
        }
        assert_eq!(resolve_component(Some(&tokenizer), Some(&fixture.0), "tokenizer", |p| p.is_file()).unwrap(), tokenizer);
        let other = fixture.0.join("other-tokenizer.json");
        std::fs::write(&other, "{}").unwrap();
        assert_eq!(resolve_component(Some(&other), Some(&fixture.0), "tokenizer", |p| p.is_file()).unwrap(), other);
    }

    #[test]
    fn variant_detection_and_explicit_path_errors() {
        let fixture = Fixture::new();
        let raw = fixture.checkpoint("turbo-downloads/custom-raw.safetensors", "txtfusion.projector.weight");
        assert_eq!(detect_variant(&raw), Krea2Variant::Raw);
        let turbo = fixture.checkpoint("turbo.safetensors", "txtfusion.projector.weight");
        assert_eq!(detect_variant(&turbo), Krea2Variant::Turbo);
        let nested = fixture.checkpoint("transformer/model.safetensors", "text_fusion.projector.weight");
        std::fs::write(fixture.0.join("model_index.json"), r#"{"is_distilled":true}"#).unwrap();
        assert_eq!(detect_variant(&nested), Krea2Variant::Turbo);
        std::fs::write(fixture.0.join("model_index.json"), r#"{"is_distilled":false}"#).unwrap();
        assert_eq!(detect_variant(&turbo), Krea2Variant::Raw);
        let spec = Krea2LoadSpec {
            checkpoint: turbo,
            text_encoder: Some(fixture.0.join("missing")),
            ..Default::default()
        };
        // Must fail before transformer upload; this test needs no GPU.
        let error = match Krea2Runner::load(&spec) {
            Ok(_) => panic!("invalid explicit component should fail"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("invalid Krea 2 text_encoder path"), "{error}");
        assert!(error.contains("missing"));
    }

    #[test]
    fn detects_gguf_checkpoints_single_file_companions_and_bundled_checkpoints() {
        let fixture = Fixture::new();

        // 1. GGUF single-file Krea 2 checkpoint (minimal valid GGUF v3 header + F32 marker tensor).
        let gguf_path = fixture.0.join("krea2-turbo-Q4_K_M.gguf");
        {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"GGUF");
            buf.extend_from_slice(&3u32.to_le_bytes()); // version
            buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
            buf.extend_from_slice(&0u64.to_le_bytes()); // kv_count
            let name = b"model.diffusion_model.txtfusion.projector.weight";
            buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            buf.extend_from_slice(name);
            buf.extend_from_slice(&1u32.to_le_bytes()); // n_dims
            buf.extend_from_slice(&2u64.to_le_bytes()); // ne[0] = 2
            buf.extend_from_slice(&0u32.to_le_bytes()); // GGML F32
            buf.extend_from_slice(&0u64.to_le_bytes()); // offset
            while buf.len() % 32 != 0 {
                buf.push(0);
            }
            buf.extend_from_slice(&1.5_f32.to_le_bytes());
            buf.extend_from_slice(&(-2.25_f32).to_le_bytes());
            std::fs::write(&gguf_path, &buf).unwrap();
        }
        assert!(is_krea2_checkpoint(&gguf_path));
        assert_eq!(detect_variant(&gguf_path), Krea2Variant::Turbo);
        let mut gguf_comp = ComponentTensors::open_file(&gguf_path).unwrap();
        names::canonicalize(&mut gguf_comp);
        assert_eq!(gguf_comp.get_f32("text_fusion.projector.weight").unwrap(), vec![1.5, -2.25]);

        // 2. Single-file ComfyUI VAE and single-file Qwen3-VL text encoder accepted directly.
        let vae_file = fixture.0.join("qwen_image_vae.safetensors");
        {
            let bytes = 1.0_f32.to_le_bytes();
            let t1 = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1], &bytes).unwrap();
            let t2 = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1], &bytes).unwrap();
            safetensors::tensor::serialize_to_file(
                [("encoder.conv1.weight", t1), ("decoder.conv1.weight", t2)],
                &None,
                &vae_file,
            )
            .unwrap();
        }
        let te_file = fixture.0.join("qwen_3_4b.safetensors");
        {
            let bytes = 1.0_f32.to_le_bytes();
            let t1 = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1], &bytes).unwrap();
            let t2 = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1], &bytes).unwrap();
            safetensors::tensor::serialize_to_file(
                [("model.embed_tokens.weight", t1), ("model.layers.0.self_attn.q_proj.weight", t2)],
                &None,
                &te_file,
            )
            .unwrap();
        }
        assert_eq!(
            resolve_component(Some(&vae_file), Some(&fixture.0), "vae", usable_vae).unwrap(),
            vae_file
        );
        assert_eq!(
            resolve_component(Some(&te_file), Some(&fixture.0), "text_encoder", usable_text_encoder).unwrap(),
            te_file
        );
        // Swapped VAE/TE must be rejected clearly before GPU allocation.
        assert!(resolve_component(Some(&vae_file), Some(&fixture.0), "text_encoder", usable_text_encoder).is_err());
        assert!(resolve_component(Some(&te_file), Some(&fixture.0), "vae", usable_vae).is_err());

        // 3. Direct sibling `tokenizer.json` without `tokenizer/` subfolder,
        //    and rejection of incompatible Qwen 3.5 (248k) tokenizers.
        let qwen3_tok_json = r#"{"added_tokens":[{"id":151644,"content":"<|im_start|>"},{"id":151645,"content":"<|im_end|>"}]}"#;
        let qwen35_tok_json = r#"{"added_tokens":[{"id":248045,"content":"<|im_start|>"},{"id":248046,"content":"<|im_end|>"}]}"#;
        let bad_tok = fixture.0.join("qwen35_tokenizer.json");
        std::fs::write(&bad_tok, qwen35_tok_json).unwrap();
        let err = resolve_tokenizer(Some(&bad_tok), Some(&fixture.0), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Qwen 3.5") && err.contains("248045"), "unexpected error: {err}");

        let direct_tok = fixture.0.join("tokenizer.json");
        std::fs::write(&direct_tok, qwen3_tok_json).unwrap();
        assert_eq!(resolve_tokenizer(None, Some(&fixture.0), None).unwrap(), direct_tok);

        // 4. All-in-one bundled checkpoint exposes transformer, VAE, and text encoder.
        let bundled_path = fixture.0.join("krea2-all-in-one.safetensors");
        {
            let bytes = 1.0_f32.to_le_bytes();
            let tv = || safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1], &bytes).unwrap();
            safetensors::tensor::serialize_to_file(
                [
                    ("model.diffusion_model.txtfusion.projector.weight", tv()),
                    ("first_stage_model.encoder.conv1.weight", tv()),
                    ("first_stage_model.decoder.conv1.weight", tv()),
                    ("cond_stage_model.embed_tokens.weight", tv()),
                    ("cond_stage_model.layers.0.self_attn.q_proj.weight", tv()),
                ],
                &None,
                &bundled_path,
            )
            .unwrap();
        }
        assert!(is_krea2_checkpoint(&bundled_path));
        let bundled = ComponentTensors::open_file(&bundled_path).unwrap();
        assert!(vae3d::weight::has_qwen_vae(&bundled));
        assert!(text::has_qwen3_text(&bundled));
    }
}
