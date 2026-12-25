//! Core continuous-latent Rectified-Flow Image Transformer (`FlowImageTransformer`).

use klearu_diffusion::blas::{sgemm_a_btrans, sgemm_row_major};
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::error::{ImageGenError, Result};
use crate::exotic_arch::{NonAbelianCayleyRotor, SymplecticStack};
pub use crate::model::ExoticMlpType;
use crate::port_hamiltonian::{PortHamiltonianConfig, PortHamiltonianStack};
use klearu_accel::etf::ZeroWeightEtfMlp;
use klearu_accel::ldr::LdrOperator;
use klearu_accel::wy::CompactWy;

/// Architecture configuration for [`FlowImageTransformer`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FlowConfig {
    /// Continuous VAE latent channels (4 for SD 1.5 / SDXL VAE, 16 for Flux VAE).
    pub latent_channels: usize,
    /// Spatial latent grid height (16 for 128×128 with f8 VAE, 32 for 256×256).
    pub latent_h: usize,
    /// Spatial latent grid width.
    pub latent_w: usize,
    /// Patch size applied to the latent grid (1 for 16×16 → 256 tokens; 2 for 32×32 → 256 tokens).
    pub patch_size: usize,
    /// Dimension of external continuous text conditioning tokens (768 for CLIP-L).
    pub text_dim: usize,
    /// Maximum text conditioning token count accepted in the joint sequence.
    pub max_text_tokens: usize,
    /// Transformer model width `d`.
    pub hidden_size: usize,
    /// Number of transformer layers.
    pub num_layers: usize,
    /// Number of attention heads (`head_dim = hidden_size / num_heads`, must be divisible by 4).
    pub num_heads: usize,
    /// SwiGLU MLP intermediate width `m` (also hidden width per Symplectic block).
    pub mlp_intermediate: usize,
    /// Sinusoidal timestep embedding width before the 2-layer timestep MLP.
    pub time_embed_dim: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// 2D RoPE base frequency.
    pub rope_theta: f32,
    /// Latent scaling factor (0.18215 for SD 1.5 VAE) stored for encode/decode consistency.
    pub vae_scaling_factor: f32,
    /// Exotic MLP variant (`SwiGlu` by default).
    #[serde(default)]
    pub mlp_type: ExoticMlpType,
    /// Half-rank `k` of optional per-block non-Abelian `SO(d)` Cayley rotor (`0` = disabled).
    #[serde(default)]
    pub cayley_rotor_rank: usize,
    /// Displacement rank `alpha` of optional LDR FFT attention output projection replacing dense
    /// `o_proj` when `> 0` and `hidden_size.is_power_of_two()` (`0` = dense `o_proj`).
    #[serde(default)]
    pub ldr_proj_rank: usize,
    /// Rank `k` of optional Compact WY Householder outlier-alignment preconditioner (`0` = disabled).
    #[serde(default)]
    pub wy_precond_rank: usize,
    /// Tropical `(max, +)` zero-multiply attention candidate top-k cap (`0` = dense attention).
    #[serde(default)]
    pub tropical_attn_topk: usize,
}

impl FlowConfig {
    /// Fast M1 Max pilot (~7.2M params, 128×128 via SD VAE 16×16×4 latents + CLIP-L 768-d).
    pub fn pilot() -> Self {
        Self {
            latent_channels: 4,
            latent_h: 16,
            latent_w: 16,
            patch_size: 1,
            text_dim: 768,
            max_text_tokens: 77,
            hidden_size: 256,
            num_layers: 8,
            num_heads: 4,
            mlp_intermediate: 704,
            time_embed_dim: 256,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            vae_scaling_factor: 0.18215,
            mlp_type: ExoticMlpType::SwiGlu,
            cayley_rotor_rank: 0,
            ldr_proj_rank: 0,
            wy_precond_rank: 0,
            tropical_attn_topk: 0,
        }
    }

    /// Medium M1 Max model (~22M params, 12 layers × 384 width × 6 heads).
    pub fn medium() -> Self {
        Self {
            hidden_size: 384,
            num_layers: 12,
            num_heads: 6,
            mlp_intermediate: 1024,
            ..Self::pilot()
        }
    }

    /// Baseline M1 Max model (~41M params, 12 layers × 512 width × 8 heads).
    pub fn baseline() -> Self {
        Self {
            hidden_size: 512,
            num_layers: 12,
            num_heads: 8,
            mlp_intermediate: 1408,
            ..Self::pilot()
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.latent_channels == 0 || self.patch_size == 0 {
            return Err(ImageGenError::Config("latent_channels and patch_size must be > 0".into()));
        }
        if !self.latent_h.is_multiple_of(self.patch_size)
            || !self.latent_w.is_multiple_of(self.patch_size)
            || self.latent_h == 0
            || self.latent_w == 0
        {
            return Err(ImageGenError::Config(format!(
                "latent grid {}x{} must be non-zero multiples of patch_size {}",
                self.latent_h, self.latent_w, self.patch_size
            )));
        }
        if self.hidden_size == 0
            || self.num_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_heads)
        {
            return Err(ImageGenError::Config(
                "hidden_size must be a non-zero multiple of num_heads".into(),
            ));
        }
        let dh = self.head_dim();
        if dh == 0 || !dh.is_multiple_of(4) {
            return Err(ImageGenError::Config(format!(
                "2D RoPE requires head_dim divisible by 4, got {dh}"
            )));
        }
        if self.time_embed_dim == 0 || !self.time_embed_dim.is_multiple_of(2) {
            return Err(ImageGenError::Config(
                "time_embed_dim must be a positive even integer".into(),
            ));
        }
        if self.text_dim == 0 || self.max_text_tokens == 0 || self.num_layers == 0 || self.mlp_intermediate == 0 {
            return Err(ImageGenError::Config(
                "text_dim, max_text_tokens, num_layers, and mlp_intermediate must be > 0".into(),
            ));
        }
        match self.mlp_type {
            ExoticMlpType::SwiGlu => {}
            ExoticMlpType::ZeroWeightEtf { num_bases, .. } => {
                if self.hidden_size < 4 || !self.hidden_size.is_power_of_two() {
                    return Err(ImageGenError::Config(format!(
                        "ZeroWeightEtf MLP requires power-of-two hidden_size >= 4, got {}",
                        self.hidden_size
                    )));
                }
                if num_bases == 0 {
                    return Err(ImageGenError::Config(
                        "ZeroWeightEtf MLP requires num_bases >= 1".into(),
                    ));
                }
            }
            ExoticMlpType::Symplectic { num_layers, dt } => {
                if !self.hidden_size.is_multiple_of(2) {
                    return Err(ImageGenError::Config(format!(
                        "Symplectic MLP requires even hidden_size, got {}",
                        self.hidden_size
                    )));
                }
                if num_layers == 0 || !dt.is_finite() || dt == 0.0 {
                    return Err(ImageGenError::Config(format!(
                        "Symplectic MLP requires num_layers >= 1 and finite non-zero dt, got num_layers={num_layers}, dt={dt}"
                    )));
                }
            }
            ExoticMlpType::PortHamiltonian {
                num_layers,
                skew_rank,
                diss_rank,
                dt,
            } => {
                if num_layers == 0 {
                    return Err(ImageGenError::Config(
                        "PortHamiltonian MLP requires num_layers >= 1".into(),
                    ));
                }
                if !dt.is_finite() || dt <= 0.0 {
                    return Err(ImageGenError::Config(format!(
                        "PortHamiltonian MLP requires finite dt > 0, got {dt}"
                    )));
                }
                if skew_rank > self.hidden_size || diss_rank > self.hidden_size {
                    return Err(ImageGenError::Config(format!(
                        "PortHamiltonian MLP requires skew_rank ({skew_rank}) and diss_rank ({diss_rank}) <= hidden_size ({})",
                        self.hidden_size
                    )));
                }
            }
        }
        Ok(())
    }

    /// True when attention `o_proj` is replaced by a Low-Displacement-Rank FFT operator.
    #[inline]
    pub fn use_ldr_o_proj(&self) -> bool {
        self.ldr_proj_rank > 0 && self.hidden_size.is_power_of_two()
    }

    #[inline]
    pub fn patch_grid_h(&self) -> usize {
        self.latent_h / self.patch_size
    }

    #[inline]
    pub fn patch_grid_w(&self) -> usize {
        self.latent_w / self.patch_size
    }

    #[inline]
    pub fn num_image_tokens(&self) -> usize {
        self.patch_grid_h() * self.patch_grid_w()
    }

    #[inline]
    pub fn patch_dim(&self) -> usize {
        self.latent_channels * self.patch_size * self.patch_size
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Precompute 2D RoPE `(cos, sin)` of shape `[S, head_dim]` for a sequence
    /// layout `[text(L_t), ref_img(L_ref), target_img(N_img)]`.
    ///
    /// Text tokens receive `(0, 0)` (Flux convention: zero spurious positional
    /// decay between prompt words and image patches). Both reference and target
    /// image tokens receive `(1 + row, 1 + col)` so in-context editing aligns
    /// source and target patches at zero relative displacement.
    pub fn rope_2d_cos_sin(&self, l_text: usize, has_ref: bool) -> (Vec<f32>, Vec<f32>) {
        let ph = self.patch_grid_h();
        let pw = self.patch_grid_w();
        let n_img = ph * pw;
        let l_ref = if has_ref { n_img } else { 0 };
        let s = l_text + l_ref + n_img;
        let dh = self.head_dim();
        let half = dh / 2;
        let quarter = dh / 4;
        let inv_freq: Vec<f32> = (0..quarter)
            .map(|j| self.rope_theta.powf(-(2.0 * j as f32) / (half as f32)))
            .collect();

        let mut cos = vec![0.0_f32; s * dh];
        let mut sin = vec![0.0_f32; s * dh];

        let mut fill_pos = |pos: usize, y: usize, x: usize| {
            let base = pos * dh;
            let yf = y as f32;
            let xf = x as f32;
            for j in 0..quarter {
                let (sy, cy) = (yf * inv_freq[j]).sin_cos();
                cos[base + 2 * j] = cy;
                cos[base + 2 * j + 1] = cy;
                sin[base + 2 * j] = sy;
                sin[base + 2 * j + 1] = sy;

                let (sx, cx) = (xf * inv_freq[j]).sin_cos();
                cos[base + half + 2 * j] = cx;
                cos[base + half + 2 * j + 1] = cx;
                sin[base + half + 2 * j] = sx;
                sin[base + half + 2 * j + 1] = sx;
            }
        };

        for t in 0..l_text {
            fill_pos(t, 0, 0);
        }
        if has_ref {
            for idx in 0..n_img {
                fill_pos(l_text + idx, 1 + idx / pw, 1 + idx % pw);
            }
        }
        for idx in 0..n_img {
            fill_pos(l_text + l_ref + idx, 1 + idx / pw, 1 + idx % pw);
        }
        (cos, sin)
    }
}

/// Convert NCHW latent `[B, C, H, W]` into patchified tokens `[B, N_img, patch_dim]`.
pub fn patchify_latents(cfg: &FlowConfig, nchw: &[f32], batch: usize) -> Result<Vec<f32>> {
    let c = cfg.latent_channels;
    let h = cfg.latent_h;
    let w = cfg.latent_w;
    let p = cfg.patch_size;
    let expected = batch * c * h * w;
    if nchw.len() != expected {
        return Err(ImageGenError::ShapeMismatch {
            expected: format!("{expected} NCHW latent floats"),
            got: format!("{}", nchw.len()),
        });
    }
    let ph = cfg.patch_grid_h();
    let pw = cfg.patch_grid_w();
    let n_img = ph * pw;
    let pd = cfg.patch_dim();
    let mut out = vec![0.0_f32; batch * n_img * pd];
    for b in 0..batch {
        let src_b = &nchw[b * c * h * w..(b + 1) * c * h * w];
        let dst_b = &mut out[b * n_img * pd..(b + 1) * n_img * pd];
        for r in 0..ph {
            for col in 0..pw {
                let tok = &mut dst_b[(r * pw + col) * pd..(r * pw + col + 1) * pd];
                let mut k = 0;
                for ci in 0..c {
                    let plane = &src_b[ci * h * w..(ci + 1) * h * w];
                    for dr in 0..p {
                        let y = r * p + dr;
                        for dc in 0..p {
                            let x = col * p + dc;
                            tok[k] = plane[y * w + x];
                            k += 1;
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Inverse of [`patchify_latents`]: `[B, N_img, patch_dim]` → NCHW `[B, C, H, W]`.
pub fn unpatchify_latents(cfg: &FlowConfig, tokens: &[f32], batch: usize) -> Result<Vec<f32>> {
    let c = cfg.latent_channels;
    let h = cfg.latent_h;
    let w = cfg.latent_w;
    let p = cfg.patch_size;
    let ph = cfg.patch_grid_h();
    let pw = cfg.patch_grid_w();
    let n_img = ph * pw;
    let pd = cfg.patch_dim();
    let expected = batch * n_img * pd;
    if tokens.len() != expected {
        return Err(ImageGenError::ShapeMismatch {
            expected: format!("{expected} patchified floats"),
            got: format!("{}", tokens.len()),
        });
    }
    let mut out = vec![0.0_f32; batch * c * h * w];
    for b in 0..batch {
        let src_b = &tokens[b * n_img * pd..(b + 1) * n_img * pd];
        let dst_b = &mut out[b * c * h * w..(b + 1) * c * h * w];
        for r in 0..ph {
            for col in 0..pw {
                let tok = &src_b[(r * pw + col) * pd..(r * pw + col + 1) * pd];
                let mut k = 0;
                for ci in 0..c {
                    let plane = &mut dst_b[ci * h * w..(ci + 1) * h * w];
                    for dr in 0..p {
                        let y = r * p + dr;
                        for dc in 0..p {
                            let x = col * p + dc;
                            plane[y * w + x] = tok[k];
                            k += 1;
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Linear layer with optional bias (`y = x @ W^T [+ b]`), row-major `W [out, in]`.
#[derive(Clone)]
pub struct FlowLinear {
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub in_features: usize,
    pub out_features: usize,
}

impl FlowLinear {
    pub fn new(in_features: usize, out_features: usize, has_bias: bool) -> Self {
        Self {
            weight: vec![0.0; out_features * in_features],
            bias: if has_bias { Some(vec![0.0; out_features]) } else { None },
            in_features,
            out_features,
        }
    }

    pub fn param_count(&self) -> usize {
        self.weight.len() + self.bias.as_ref().map_or(0, Vec::len)
    }

    pub fn forward(&self, x: &[f32], n_rows: usize, out: &mut [f32]) {
        debug_assert_eq!(x.len(), n_rows * self.in_features);
        debug_assert_eq!(out.len(), n_rows * self.out_features);
        if n_rows == 0 {
            return;
        }
        sgemm_a_btrans(n_rows, self.out_features, self.in_features, x, &self.weight, out);
        if let Some(ref b) = self.bias {
            let of = self.out_features;
            if out.len() >= 16_384 {
                out.par_chunks_mut(of).for_each(|row| {
                    for (o, &bv) in row.iter_mut().zip(b.iter()) {
                        *o += bv;
                    }
                });
            } else {
                for row in out.chunks_mut(of) {
                    for (o, &bv) in row.iter_mut().zip(b.iter()) {
                        *o += bv;
                    }
                }
            }
        }
    }
}

/// RMSNorm with learned scale `gamma`.
#[derive(Clone)]
pub struct FlowRmsNorm {
    pub gamma: Vec<f32>,
    pub eps: f32,
}

impl FlowRmsNorm {
    pub fn new(dim: usize, eps: f32) -> Self {
        Self {
            gamma: vec![1.0; dim],
            eps,
        }
    }

    pub fn param_count(&self) -> usize {
        self.gamma.len()
    }
}

/// One DiT / Flux-style transformer block:
///   - PixArt-α AdaLN-Single modulation offset `adaln_bias [6*d]`
///   - Optional Compact WY preconditioner + Fused QKV (`[3*d, d]`) + per-head QK-Norm +
///     2D RoPE + bidirectional (dense or tropical-pruned) SDPA + `o_proj` (dense or LDR FFT)
///     + optional non-Abelian `SO(d)` Cayley rotor
///   - MLP: Fused SwiGLU (`mlp_gu` + `mlp_down`), `ZeroWeightEtfMlp`, `SymplecticStack`, or `PortHamiltonianStack`
#[derive(Clone)]
pub struct FlowBlock {
    /// Per-block AdaLN-Single offset `[6 * d]`: `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)`.
    pub adaln_bias: Vec<f32>,
    pub qkv_proj: FlowLinear, // [3*d, d], no bias
    pub q_norm: FlowRmsNorm,  // [head_dim]
    pub k_norm: FlowRmsNorm,  // [head_dim]
    pub o_proj: FlowLinear,   // [d, d], no bias (empty when o_proj_ldr is Some)
    pub o_proj_ldr: Option<LdrOperator>,
    pub cayley_rotor: Option<NonAbelianCayleyRotor>,
    pub attn_wy: Option<CompactWy>,
    pub mlp_gu: FlowLinear,   // [2*m, d], no bias (empty when etf_mlp/symplectic/ph_mlp is Some)
    pub mlp_down: FlowLinear, // [d, m], no bias (empty when etf_mlp/symplectic/ph_mlp is Some)
    pub etf_mlp: Option<ZeroWeightEtfMlp>,
    pub symplectic: Option<SymplecticStack>,
    pub ph_mlp: Option<PortHamiltonianStack>,
}

impl FlowBlock {
    pub fn new(cfg: &FlowConfig) -> Self {
        Self::new_with_seed(cfg, 0)
    }

    pub fn new_with_seed(cfg: &FlowConfig, seed: u64) -> Self {
        let d = cfg.hidden_size;
        let dh = cfg.head_dim();
        let m = cfg.mlp_intermediate;
        let (o_proj, o_proj_ldr) = if cfg.use_ldr_o_proj() {
            let alpha = cfg.ldr_proj_rank;
            (
                FlowLinear::new(0, 0, false),
                Some(LdrOperator::new(
                    d,
                    alpha,
                    vec![0.0; alpha * d],
                    vec![0.0; alpha * d],
                )),
            )
        } else {
            (FlowLinear::new(d, d, false), None)
        };
        let cayley_rotor = if cfg.cayley_rotor_rank > 0 {
            Some(NonAbelianCayleyRotor::identity(d, cfg.cayley_rotor_rank))
        } else {
            None
        };
        let (mlp_gu, mlp_down, etf_mlp, symplectic, ph_mlp) = match cfg.mlp_type {
            ExoticMlpType::SwiGlu => (
                FlowLinear::new(d, 2 * m, false),
                FlowLinear::new(m, d, false),
                None,
                None,
                None,
            ),
            ExoticMlpType::ZeroWeightEtf { num_bases, top_k } => (
                FlowLinear::new(0, 0, false),
                FlowLinear::new(0, 0, false),
                Some(ZeroWeightEtfMlp::new(d, num_bases, top_k)),
                None,
                None,
            ),
            ExoticMlpType::Symplectic { num_layers, dt } => (
                FlowLinear::new(0, 0, false),
                FlowLinear::new(0, 0, false),
                None,
                Some(SymplecticStack::new(
                    num_layers,
                    d,
                    m.max(1),
                    dt,
                    seed.wrapping_add(0x57B9_1EC7_A123_4567),
                )),
                None,
            ),
            ExoticMlpType::PortHamiltonian {
                num_layers,
                skew_rank,
                diss_rank,
                dt,
            } => {
                let ph_cfg = PortHamiltonianConfig {
                    d_model: d,
                    skew_rank,
                    diss_rank,
                    port_dim: 0,
                    dt,
                    substeps: 2,
                };
                let stack = PortHamiltonianStack::new(
                    num_layers,
                    ph_cfg,
                    seed.wrapping_add(0x9077_4A11_1041_A123),
                )
                .expect("validated PortHamiltonianConfig in FlowBlock::new_with_seed");
                (
                    FlowLinear::new(0, 0, false),
                    FlowLinear::new(0, 0, false),
                    None,
                    None,
                    Some(stack),
                )
            }
        };
        Self {
            adaln_bias: vec![0.0; 6 * d],
            qkv_proj: FlowLinear::new(d, 3 * d, false),
            q_norm: FlowRmsNorm::new(dh, cfg.rms_norm_eps),
            k_norm: FlowRmsNorm::new(dh, cfg.rms_norm_eps),
            o_proj,
            o_proj_ldr,
            cayley_rotor,
            attn_wy: None,
            mlp_gu,
            mlp_down,
            etf_mlp,
            symplectic,
            ph_mlp,
        }
    }

    pub fn param_count(&self) -> usize {
        let o_params = match &self.o_proj_ldr {
            Some(ldr) => ldr.param_count(),
            None => self.o_proj.param_count(),
        };
        let cayley_params = self
            .cayley_rotor
            .as_ref()
            .map_or(0, |r| r.u.len() + r.v.len());
        let mlp_params = if let Some(ref etf) = self.etf_mlp {
            etf.num_parameters()
        } else if let Some(ref symp) = self.symplectic {
            symp.blocks
                .iter()
                .map(|sb| sb.w_v.len() + sb.b_v.len() + sb.w_t.len() + sb.b_t.len())
                .sum()
        } else if let Some(ref ph) = self.ph_mlp {
            ph.param_count()
        } else {
            self.mlp_gu.param_count() + self.mlp_down.param_count()
        };
        self.adaln_bias.len()
            + self.qkv_proj.param_count()
            + self.q_norm.param_count()
            + self.k_norm.param_count()
            + o_params
            + cayley_params
            + mlp_params
    }
}

/// Full Transfusion / Rectified-Flow Continuous-Latent Image Transformer.
#[derive(Clone)]
pub struct FlowImageTransformer {
    pub config: FlowConfig,
    /// Continuous latent patch projection: `patch_dim -> d`.
    pub patch_in: FlowLinear,
    /// Learned type embedding added to in-context reference image patches `[d]`.
    pub ref_type_embed: Vec<f32>,
    /// External text conditioning projection: `text_dim -> d` + RMSNorm.
    pub text_in: FlowLinear,
    pub text_in_norm: FlowRmsNorm,
    /// Learned unconditional replacement for dropped text sequence tokens `[d]`.
    pub null_text_embed: Vec<f32>,
    /// Global pooled text embedding projection: `text_dim -> d`.
    pub pooled_in: FlowLinear,
    /// Learned unconditional replacement for dropped pooled text embedding `[d]`.
    pub null_pooled_embed: Vec<f32>,
    /// Two-layer sinusoidal timestep MLP: `time_embed_dim -> d -> d`.
    pub t_mlp1: FlowLinear,
    pub t_mlp2: FlowLinear,
    /// PixArt-α shared AdaLN-Single projection: `SiLU(c) -> [6*d]`.
    pub shared_adaln: FlowLinear,
    /// Stack of bidirectional DiT/Flux blocks.
    pub blocks: Vec<FlowBlock>,
    /// Final AdaLN modulation: `SiLU(c) -> [2*d]` (`shift_f, scale_f`, zero-init).
    pub final_adaln: FlowLinear,
    /// Final velocity head: `d -> patch_dim` (zero-init).
    pub patch_out: FlowLinear,
}

impl FlowImageTransformer {
    pub fn from_config(config: FlowConfig) -> Result<Self> {
        config.validate()?;
        let d = config.hidden_size;
        let pd = config.patch_dim();
        let blocks = (0..config.num_layers)
            .map(|i| FlowBlock::new_with_seed(&config, (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
            .collect();
        Ok(Self {
            patch_in: FlowLinear::new(pd, d, true),
            ref_type_embed: vec![0.0; d],
            text_in: FlowLinear::new(config.text_dim, d, true),
            text_in_norm: FlowRmsNorm::new(d, config.rms_norm_eps),
            null_text_embed: vec![0.0; d],
            pooled_in: FlowLinear::new(config.text_dim, d, true),
            null_pooled_embed: vec![0.0; d],
            t_mlp1: FlowLinear::new(config.time_embed_dim, d, true),
            t_mlp2: FlowLinear::new(d, d, true),
            shared_adaln: FlowLinear::new(d, 6 * d, true),
            blocks,
            final_adaln: FlowLinear::new(d, 2 * d, true),
            patch_out: FlowLinear::new(d, pd, true),
            config,
        })
    }

    /// Standard DiT / Flux initialization:
    ///   - Truncated Gaussian `N(0, std)` with Xavier/0.02 scaling
    ///   - Residual branch outputs (`o_proj`, `mlp_down`) scaled by `1 / sqrt(2 * num_layers)`
    ///   - `adaln_bias`, `shared_adaln`, `final_adaln`, and `patch_out` zero-initialized
    ///     (DiT AdaLN-Zero: each block starts as identity and initial velocity is 0).
    pub fn init_weights(&mut self, seed: u64) {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let gauss = |rng: &mut rand::rngs::StdRng, std: f32| -> f32 {
            // Box-Muller normal clamped to [-3σ, 3σ]
            let u1 = rng.gen::<f32>().clamp(1e-7, 1.0 - 1e-7);
            let u2 = rng.gen::<f32>();
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
            z.clamp(-3.0, 3.0) * std
        };
        let fill_linear = |rng: &mut rand::rngs::StdRng, lin: &mut FlowLinear, std: f32| {
            for w in &mut lin.weight {
                *w = gauss(rng, std);
            }
            if let Some(ref mut b) = lin.bias {
                b.fill(0.0);
            }
        };

        let xavier = |in_f: usize, out_f: usize| (2.0 / (in_f + out_f) as f32).sqrt();
        let depth_scale = (2.0 * self.config.num_layers as f32).sqrt().recip();

        let p_std = xavier(self.patch_in.in_features, self.patch_in.out_features);
        fill_linear(&mut rng, &mut self.patch_in, p_std);
        for v in &mut self.ref_type_embed {
            *v = gauss(&mut rng, 0.02);
        }

        let t_std = xavier(self.text_in.in_features, self.text_in.out_features);
        fill_linear(&mut rng, &mut self.text_in, t_std);
        self.text_in_norm.gamma.fill(1.0);
        for v in &mut self.null_text_embed {
            *v = gauss(&mut rng, 0.02);
        }

        fill_linear(&mut rng, &mut self.pooled_in, t_std);
        for v in &mut self.null_pooled_embed {
            *v = gauss(&mut rng, 0.02);
        }

        fill_linear(&mut rng, &mut self.t_mlp1, 0.02);
        fill_linear(&mut rng, &mut self.t_mlp2, 0.02);

        // Zero-init AdaLN-Single & Final layer (DiT AdaLN-Zero).
        self.shared_adaln.weight.fill(0.0);
        if let Some(ref mut b) = self.shared_adaln.bias {
            b.fill(0.0);
        }
        self.final_adaln.weight.fill(0.0);
        if let Some(ref mut b) = self.final_adaln.bias {
            b.fill(0.0);
        }
        self.patch_out.weight.fill(0.0);
        if let Some(ref mut b) = self.patch_out.bias {
            b.fill(0.0);
        }

        let d = self.config.hidden_size;
        let m = self.config.mlp_intermediate;
        let qkv_std = xavier(d, d);
        let o_std = qkv_std * depth_scale;
        let gu_std = xavier(d, m);
        let down_std = xavier(m, d) * depth_scale;
        for (bi, blk) in self.blocks.iter_mut().enumerate() {
            blk.attn_wy = None;
            blk.adaln_bias.fill(0.0);
            fill_linear(&mut rng, &mut blk.qkv_proj, qkv_std);
            blk.q_norm.gamma.fill(1.0);
            blk.k_norm.gamma.fill(1.0);
            fill_linear(&mut rng, &mut blk.o_proj, o_std);
            if let Some(ref mut ldr) = blk.o_proj_ldr {
                let s = (0.3 * depth_scale / (d as f32 * (ldr.alpha.max(1) as f32).sqrt())).sqrt();
                for w in ldr.g_mut() { *w = gauss(&mut rng, s); }
                for w in ldr.h_mut() { *w = gauss(&mut rng, s); }
            }
            if let Some(ref mut rotor) = blk.cayley_rotor {
                let rseed = seed.wrapping_add((bi as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                *rotor = NonAbelianCayleyRotor::new(d, rotor.rank, rseed);
            }
            fill_linear(&mut rng, &mut blk.mlp_gu, gu_std);
            fill_linear(&mut rng, &mut blk.mlp_down, down_std);
            if let Some(ref mut etf) = blk.etf_mlp {
                for w in etf.gate_scale_mut() { *w = 1.0 + gauss(&mut rng, 0.05); }
                for w in etf.gate_bias_mut() { *w = gauss(&mut rng, 0.02); }
                for w in etf.out_scale_mut() { *w = depth_scale * (1.0 + gauss(&mut rng, 0.05)); }
            }
            if let Some(ref mut symp) = blk.symplectic {
                if !symp.blocks.is_empty() {
                    let nl = symp.blocks.len();
                    let hd = symp.blocks[0].hidden_dim;
                    let dt = symp.blocks[0].dt;
                    let sseed = seed.wrapping_add((bi as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95));
                    *symp = SymplecticStack::new(nl, d, hd, dt, sseed);
                }
            }
            if let Some(ref mut ph) = blk.ph_mlp {
                if !ph.blocks.is_empty() {
                    let nl = ph.blocks.len();
                    let ph_cfg = ph.blocks[0].config.clone();
                    let pseed = seed.wrapping_add((bi as u64 + 1).wrapping_mul(0x9077_4A11_1041_A123));
                    *ph = PortHamiltonianStack::new(nl, ph_cfg, pseed)
                        .expect("validated PortHamiltonianConfig in init_weights");
                }
            }
        }
        if self.config.wy_precond_rank > 0 {
            self.apply_wy_preconditioning(self.config.wy_precond_rank);
        }
    }

    /// Fit and fold a rank-`rank` Compact WY Householder outlier-alignment preconditioner
    /// (`W' = W Q`, `X' = X Q`) into every block's fused `qkv_proj` (`[3*d, d]`).
    /// Preserves the exact model output (`(X Q)(W Q)^T = X W^T`) while slashing peak weight
    /// coherence. Passing `rank == 0` removes any previously applied WY preconditioner.
    pub fn apply_wy_preconditioning(&mut self, rank: usize) {
        let d = self.config.hidden_size;
        self.config.wy_precond_rank = rank;
        let mut tmp = vec![0.0_f32; 3 * d * d];
        for blk in &mut self.blocks {
            if let Some(old_wy) = blk.attn_wy.take() {
                if old_wy.k > 0 {
                    old_wy.apply(&blk.qkv_proj.weight, 3 * d, &mut tmp);
                    blk.qkv_proj.weight.copy_from_slice(&tmp);
                }
            }
            if rank == 0 {
                continue;
            }
            let wy = CompactWy::fit_outlier_alignment(&blk.qkv_proj.weight, 3 * d, d, rank);
            if wy.k > 0 {
                wy.apply_right(&blk.qkv_proj.weight, 3 * d, &mut tmp);
                blk.qkv_proj.weight.copy_from_slice(&tmp);
                blk.attn_wy = Some(wy);
            }
        }
    }

    pub fn param_count(&self) -> usize {
        let block_sum: usize = self.blocks.iter().map(FlowBlock::param_count).sum();
        self.patch_in.param_count()
            + self.ref_type_embed.len()
            + self.text_in.param_count()
            + self.text_in_norm.param_count()
            + self.null_text_embed.len()
            + self.pooled_in.param_count()
            + self.null_pooled_embed.len()
            + self.t_mlp1.param_count()
            + self.t_mlp2.param_count()
            + self.shared_adaln.param_count()
            + block_sum
            + self.final_adaln.param_count()
            + self.patch_out.param_count()
    }

    /// Inference forward pass for a batch of `batch` noisy patchified latents.
    ///
    /// - `x_t`: `[batch * N_img, patch_dim]`
    /// - `timesteps`: `[batch]` with values in `[0.0, 1.0]`
    /// - `text_cond`: `[batch * l_text, text_dim]`
    /// - `pooled_cond`: `[batch, text_dim]`
    /// - `drop_mask`: `[batch]` (true replaces both `text_cond` and `pooled_cond` with learned nulls)
    /// - `ref_latents`: optional `[batch * N_img, patch_dim]` clean/marked-up reference patches
    ///
    /// Returns predicted velocities `v_pred [batch * N_img, patch_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        x_t: &[f32],
        timesteps: &[f32],
        text_cond: &[f32],
        pooled_cond: &[f32],
        drop_mask: &[bool],
        ref_latents: Option<&[f32]>,
        batch: usize,
        l_text: usize,
    ) -> Result<Vec<f32>> {
        let cache = crate::flow::backward::flow_forward_train(
            self,
            x_t,
            timesteps,
            text_cond,
            pooled_cond,
            drop_mask,
            ref_latents,
            batch,
            l_text,
        )?;
        Ok(cache.v_pred)
    }
}

// ============================================================================
// Shared math primitives (parallelized with Rayon for batched training/inference)
// ============================================================================

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Sinusoidal timestep embedding `[batch, dim]` (DiT/Flux convention: `t * 1000.0`).
pub(crate) fn sinusoidal_timesteps(timesteps: &[f32], dim: usize) -> Vec<f32> {
    let batch = timesteps.len();
    let half = dim / 2;
    let freqs: Vec<f32> = (0..half)
        .map(|j| (-10_000.0_f32.ln() * (j as f32) / (half as f32)).exp())
        .collect();
    let mut out = vec![0.0_f32; batch * dim];
    for (b, &t) in timesteps.iter().enumerate() {
        let scaled = t * 1000.0;
        let row = &mut out[b * dim..(b + 1) * dim];
        for j in 0..half {
            let (s, c) = (scaled * freqs[j]).sin_cos();
            row[j] = c;
            row[half + j] = s;
        }
    }
    out
}

/// Parameter-free RMSNorm (`u = x * inv_rms`) returning `(u, inv_rms[n_rows])`.
pub(crate) fn rms_norm_unit_forward(x: &[f32], n_rows: usize, dim: usize, eps: f32) -> (Vec<f32>, Vec<f32>) {
    debug_assert_eq!(x.len(), n_rows * dim);
    let mut u = vec![0.0_f32; n_rows * dim];
    let mut invs = vec![0.0_f32; n_rows];
    let inv_d = 1.0 / dim as f64;
    if n_rows * dim >= 16_384 {
        u.par_chunks_mut(dim)
            .zip(invs.par_iter_mut())
            .enumerate()
            .for_each(|(r, (dst, inv_slot))| {
                let src = &x[r * dim..(r + 1) * dim];
                let mut sq = 0.0_f64;
                for &v in src {
                    sq += (v as f64) * (v as f64);
                }
                let inv = (sq * inv_d + eps as f64).sqrt().recip() as f32;
                *inv_slot = inv;
                for (o, &v) in dst.iter_mut().zip(src.iter()) {
                    *o = v * inv;
                }
            });
    } else {
        for r in 0..n_rows {
            let src = &x[r * dim..(r + 1) * dim];
            let dst = &mut u[r * dim..(r + 1) * dim];
            let mut sq = 0.0_f64;
            for &v in src {
                sq += (v as f64) * (v as f64);
            }
            let inv = (sq * inv_d + eps as f64).sqrt().recip() as f32;
            invs[r] = inv;
            for (o, &v) in dst.iter_mut().zip(src.iter()) {
                *o = v * inv;
            }
        }
    }
    (u, invs)
}

/// Weighted RMSNorm (`y = x * inv_rms * gamma`) returning `(y, inv_rms[n_rows])`.
pub(crate) fn rms_norm_gamma_forward(
    x: &[f32],
    norm: &FlowRmsNorm,
    n_rows: usize,
) -> (Vec<f32>, Vec<f32>) {
    let dim = norm.gamma.len();
    debug_assert_eq!(x.len(), n_rows * dim);
    let mut y = vec![0.0_f32; n_rows * dim];
    let mut invs = vec![0.0_f32; n_rows];
    let inv_d = 1.0 / dim as f64;
    let eps = norm.eps as f64;
    let gamma = &norm.gamma;
    if n_rows * dim >= 16_384 {
        y.par_chunks_mut(dim)
            .zip(invs.par_iter_mut())
            .enumerate()
            .for_each(|(r, (dst, inv_slot))| {
                let src = &x[r * dim..(r + 1) * dim];
                let mut sq = 0.0_f64;
                for &v in src {
                    sq += (v as f64) * (v as f64);
                }
                let inv = (sq * inv_d + eps).sqrt().recip() as f32;
                *inv_slot = inv;
                for ((o, &v), &g) in dst.iter_mut().zip(src.iter()).zip(gamma.iter()) {
                    *o = v * inv * g;
                }
            });
    } else {
        for r in 0..n_rows {
            let src = &x[r * dim..(r + 1) * dim];
            let dst = &mut y[r * dim..(r + 1) * dim];
            let mut sq = 0.0_f64;
            for &v in src {
                sq += (v as f64) * (v as f64);
            }
            let inv = (sq * inv_d + eps).sqrt().recip() as f32;
            invs[r] = inv;
            for ((o, &v), &g) in dst.iter_mut().zip(src.iter()).zip(gamma.iter()) {
                *o = v * inv * g;
            }
        }
    }
    (y, invs)
}

/// Apply interleaved-pair 2D RoPE in place to head-major `[B * H, S, dh]`.
pub(crate) fn apply_rope_head_major_inplace(
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    bh_total: usize,
    seq_len: usize,
    dh: usize,
) {
    let pairs = dh / 2;
    debug_assert_eq!(x.len(), bh_total * seq_len * dh);
    debug_assert_eq!(cos.len(), seq_len * dh);
    debug_assert_eq!(sin.len(), seq_len * dh);
    x.par_chunks_mut(seq_len * dh).for_each(|head_buf| {
        for t in 0..seq_len {
            let row = &mut head_buf[t * dh..(t + 1) * dh];
            let c_row = &cos[t * dh..(t + 1) * dh];
            let s_row = &sin[t * dh..(t + 1) * dh];
            for k in 0..pairs {
                let a = row[2 * k];
                let b = row[2 * k + 1];
                let c = c_row[2 * k];
                let s = s_row[2 * k];
                row[2 * k] = a * c - b * s;
                row[2 * k + 1] = a * s + b * c;
            }
        }
    });
}

/// Exact inverse (transpose) of [`apply_rope_head_major_inplace`] for backprop.
pub(crate) fn apply_rope_head_major_backward_inplace(
    grad: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    bh_total: usize,
    seq_len: usize,
    dh: usize,
) {
    let pairs = dh / 2;
    debug_assert_eq!(grad.len(), bh_total * seq_len * dh);
    grad.par_chunks_mut(seq_len * dh).for_each(|head_buf| {
        for t in 0..seq_len {
            let row = &mut head_buf[t * dh..(t + 1) * dh];
            let c_row = &cos[t * dh..(t + 1) * dh];
            let s_row = &sin[t * dh..(t + 1) * dh];
            for k in 0..pairs {
                let ga = row[2 * k];
                let gb = row[2 * k + 1];
                let c = c_row[2 * k];
                let s = s_row[2 * k];
                row[2 * k] = ga * c + gb * s;
                row[2 * k + 1] = -ga * s + gb * c;
            }
        }
    });
}

/// Bidirectional multi-head SDPA over head-major `[B * H, S, dh]` inputs.
/// Returns `(attn_weights [B*H, S, S], attn_out [B*H, S, dh])`.
pub(crate) fn bidirectional_sdpa_forward(
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    bh_total: usize,
    seq_len: usize,
    dh: usize,
) -> (Vec<f32>, Vec<f32>) {
    let inv_sqrt_dh = 1.0_f32 / (dh as f32).sqrt();
    let mut weights = vec![0.0_f32; bh_total * seq_len * seq_len];
    let mut out = vec![0.0_f32; bh_total * seq_len * dh];

    weights
        .par_chunks_mut(seq_len * seq_len)
        .zip(out.par_chunks_mut(seq_len * dh))
        .enumerate()
        .for_each(|(bh, (aw, oh))| {
            let q = &q_h[bh * seq_len * dh..(bh + 1) * seq_len * dh];
            let k = &k_h[bh * seq_len * dh..(bh + 1) * seq_len * dh];
            let v = &v_h[bh * seq_len * dh..(bh + 1) * seq_len * dh];
            sgemm_a_btrans(seq_len, seq_len, dh, q, k, aw);
            for row in aw.chunks_mut(seq_len) {
                let mut max = f32::NEG_INFINITY;
                for s in row.iter_mut() {
                    *s *= inv_sqrt_dh;
                    if *s > max {
                        max = *s;
                    }
                }
                let mut sum = 0.0_f32;
                for s in row.iter_mut() {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                let inv_sum = 1.0 / sum;
                for s in row.iter_mut() {
                    *s *= inv_sum;
                }
            }
            sgemm_row_major(seq_len, dh, seq_len, 1.0, aw, seq_len, v, dh, 0.0, oh, dh);
        });

    (weights, out)
}
