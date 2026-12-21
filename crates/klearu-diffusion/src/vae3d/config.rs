//! `AutoencoderKLWan` configuration, parsed from a Diffusers `vae/config.json`.

use serde::Deserialize;

use crate::Result;

/// Wan video VAE hyperparameters.
///
/// Wan 2.1 (`z_dim` 16) and Wan 2.2 (`z_dim` 48) share this struct; they differ
/// by [`WanVaeConfig::is_residual`], which selects the residual down/up blocks
/// with `AvgDown3D`/`DupUp3D` shortcuts over the classic resample path.
///
/// The Qwen-Image VAE (`AutoencoderKLQwenImage`, also Krea 2's) is a fine-tune
/// of Wan 2.1 with the identical module tree, so its `vae/config.json` parses
/// here too. It differs only in spelling: `input_channels` for `in_channels`,
/// and no `is_residual` / `patch_size` / `decoder_base_dim` keys at all — whose
/// defaults below are exactly the Wan 2.1 values.
#[derive(Debug, Clone, Deserialize)]
pub struct WanVaeConfig {
    /// Encoder width at the first stage.
    pub base_dim: usize,
    /// Decoder width at its first stage. Wan 2.2 makes the decoder wider than
    /// the encoder (256 vs 160); falls back to `base_dim` when absent.
    #[serde(default)]
    pub decoder_base_dim: Option<usize>,
    /// Latent channels.
    pub z_dim: usize,
    /// Width multiplier per stage.
    pub dim_mult: Vec<usize>,
    pub num_res_blocks: usize,
    /// Stages that carry an attention block. Empty for Wan 2.2 — there is no
    /// attention anywhere in this VAE, which removes an entire class of work
    /// from the port.
    #[serde(default)]
    pub attn_scales: Vec<f32>,
    /// Which downsample stages also halve time. `[false, true, true]` gives
    /// the 4x temporal compression.
    pub temperal_downsample: Vec<bool>,
    #[serde(default)]
    pub dropout: f32,
    /// Channels the VAE itself sees: RGB after the pixel patchify, so
    /// `3 * patch_size^2` = 12 for Wan 2.2 and 3 for Wan 2.1.
    /// `AutoencoderKLQwenImage` calls it `input_channels` — same meaning, and
    /// without the alias its config fails to parse rather than defaulting.
    #[serde(alias = "input_channels", default = "three")]
    pub in_channels: usize,
    #[serde(default)]
    pub out_channels: usize,
    /// Pixel-space patch fold applied before the encoder.
    #[serde(default = "one")]
    pub patch_size: usize,
    /// Wan 2.2's residual down/up blocks. Absent (false) for Wan 2.1 and
    /// Qwen-Image, which use plain resnet stages — see
    /// [`super::blocks::StageKind`].
    #[serde(default)]
    pub is_residual: bool,
    #[serde(default)]
    pub clip_output: bool,
    /// Per-latent-channel normalisation applied *outside* the VAE: the
    /// transformer works in `(latent - mean) / std` space.
    #[serde(default)]
    pub latents_mean: Vec<f32>,
    #[serde(default)]
    pub latents_std: Vec<f32>,
}

fn one() -> usize {
    1
}

fn three() -> usize {
    3
}

impl WanVaeConfig {
    pub fn from_json(s: &str) -> Result<Self> {
        Ok(serde_json::from_str(s)?)
    }

    /// Canonical Qwen-Image VAE hyperparameters (used by Krea 2 when loading a
    /// standalone single-file `.safetensors`/`.gguf` VAE or an all-in-one
    /// bundled checkpoint without a companion `config.json`).
    pub fn qwen_image() -> Self {
        Self {
            base_dim: 96,
            decoder_base_dim: None,
            z_dim: 16,
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 2,
            attn_scales: Vec::new(),
            temperal_downsample: vec![false, true, true],
            dropout: 0.0,
            in_channels: 3,
            out_channels: 0,
            patch_size: 1,
            is_residual: false,
            clip_output: false,
            latents_mean: vec![
                -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
                0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
            ],
            latents_std: vec![
                2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
                3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.916,
            ],
        }
    }

    /// Decoder first-stage width, defaulting to the encoder's.
    pub fn decoder_dim(&self) -> usize {
        self.decoder_base_dim.unwrap_or(self.base_dim)
    }

    /// Total spatial compression: one halving per stage after the first, times
    /// the pixel patchify. 16x for Wan 2.2, 8x for Wan 2.1 / Qwen-Image.
    pub fn spatial_compression(&self) -> usize {
        self.patch_size * (1 << (self.dim_mult.len() - 1))
    }

    /// Total temporal compression: 2x per `temperal_downsample` stage. 4x for
    /// Wan 2.2.
    pub fn temporal_compression(&self) -> usize {
        1 << self.temperal_downsample.iter().filter(|d| **d).count()
    }

    /// Encoder channel width entering each stage.
    pub fn stage_dims(&self, base: usize) -> Vec<usize> {
        self.dim_mult.iter().map(|m| base * m).collect()
    }
}
