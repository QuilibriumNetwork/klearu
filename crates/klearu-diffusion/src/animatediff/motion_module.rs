//! Motion module — the collection of all temporal transformers that get
//! injected into the UNet. One TemporalTransformer per spatial-attention
//! site in the down / mid / up blocks.

use super::temporal::TemporalTransformer;

/// All temporal transformers for one UNet, indexed to match the UNet's
/// block layout. `down[i][j]` is the j-th motion module in down_block i;
/// `mid[0]` is the single mid-block temporal module; `up[i][j]` matches
/// up_block i.
pub struct MotionModules {
    pub down: Vec<Vec<TemporalTransformer>>,
    pub mid: Vec<TemporalTransformer>,
    pub up: Vec<Vec<TemporalTransformer>>,
}

impl MotionModules {
    /// Build the skeleton (zero-weight) motion modules for an SDXL UNet.
    ///
    /// SDXL block layout (channels per stage):
    ///   down_blocks: [320, 640, 1280] — 2 resnets each, attentions on
    ///     blocks 1 and 2 (block 0 has no attention → no temporal module)
    ///   mid_block: 1 attention at 1280 channels
    ///   up_blocks: [1280, 640, 320] — 3 resnets each, attentions on
    ///     blocks 0 and 1
    ///
    /// AnimateDiff injects one TemporalTransformer per resnet that has a
    /// spatial attention companion. So down_block 0 (no attention) gets
    /// no temporal modules; down_blocks 1–2 each get 2.
    /// Build the skeleton for the SDXL AnimateDiff beta motion adapter.
    ///
    /// Actual adapter layout (from `diffusion_pytorch_model.fp16.safetensors`):
    ///   down_blocks: [320×2, 640×2, 1280×2] — motion modules at ALL blocks
    ///   mid_block: NONE (no motion modules in this adapter)
    ///   up_blocks: [1280×3, 640×3, 320×3] — motion modules at ALL blocks
    pub fn sdxl_default(max_frames: usize) -> Self {
        let num_heads = 8;
        let num_layers = 1;
        let ff_mult = 4;

        let make = |channels: usize, count: usize| -> Vec<TemporalTransformer> {
            let inner = channels;
            let ff_inner = inner * ff_mult;
            (0..count)
                .map(|_| TemporalTransformer::new(channels, inner, num_heads, num_layers, ff_inner, max_frames))
                .collect()
        };

        let down = vec![
            make(320, 2),   // block 0
            make(640, 2),   // block 1
            make(1280, 2),  // block 2
        ];

        let mid = vec![]; // no mid-block motion modules in SDXL beta adapter

        let up = vec![
            make(1280, 3), // block 0
            make(640, 3),  // block 1
            make(320, 3),  // block 2
        ];

        Self { down, mid, up }
    }

    /// Build for SD 1.5 AnimateDiff motion adapter layout (v1.5 v2 / v3).
    ///
    /// Actual adapter layout (verified against `guoyww/animatediff-motion-adapter-v1-5-3`
    /// `diffusion_pytorch_model.safetensors`, 540 tensors across 20 motion modules):
    ///   down_blocks: [320×2, 640×2, 1280×2, 1280×2] — motion modules at ALL 4 blocks
    ///   mid_block:   NONE in v3 (adapters with `mid_block.motion_modules.*` are
    ///                allocated on demand by `load_motion_adapter` so unloaded mid
    ///                modules never inject spurious identity residuals)
    ///   up_blocks:   [1280×3, 1280×3, 640×3, 320×3] — motion modules at ALL 4 blocks
    pub fn sd15_default(max_frames: usize) -> Self {
        let num_heads = 8;
        let num_layers = 1;
        let ff_mult = 4;

        let make = |channels: usize, count: usize| -> Vec<TemporalTransformer> {
            let inner = channels;
            let ff_inner = inner * ff_mult;
            (0..count)
                .map(|_| TemporalTransformer::new(channels, inner, num_heads, num_layers, ff_inner, max_frames))
                .collect()
        };

        let down = vec![
            make(320, 2),   // block 0: 320
            make(640, 2),   // block 1: 640
            make(1280, 2),  // block 2: 1280
            make(1280, 2),  // block 3: 1280
        ];
        // No mid-block motion module in AnimateDiff v1.5 v3 (leaving an unloaded
        // identity-initialized TemporalTransformer in `mid` would double activations).
        // `load_motion_adapter` allocates `mid` dynamically if the file contains
        // `mid_block.motion_modules.*` weights (e.g. AnimateDiff v2).
        let mid = vec![];
        let up = vec![
            make(1280, 3),  // block 0: 1280
            make(1280, 3),  // block 1: 1280
            make(640, 3),   // block 2: 640
            make(320, 3),   // block 3: 320
        ];

        Self { down, mid, up }
    }

    /// Total number of injected [`TemporalTransformer`] modules across down, mid, and up blocks.
    pub fn module_count(&self) -> usize {
        self.down.iter().map(Vec::len).sum::<usize>()
            + self.mid.len()
            + self.up.iter().map(Vec::len).sum::<usize>()
    }
}
