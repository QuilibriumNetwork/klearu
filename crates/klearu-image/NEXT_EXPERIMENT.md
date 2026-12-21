# Decision: test coarse layout before detailed token generation

## Why this is the next course

Stop extending the unchanged raster-token model. The learned tokenizer's adapted
decoder reconstructs held-out pets at23.57dB, but the native autoregressive model
still produces flat fields or fragments after reaching its stopping-rule plateau.
Label sensitivity remains weak. Earlier distribution diagnostics found useful
coarse signal with true history that disappeared during free-running generation.
This motivates testing explicit global layout conditioning. It does not prove
that ordering is the root cause; data quantity and diversity remain limitations.

Use the existing Rust transformer and frozen learned encoder/decoder. Prototype
a small two-stage autoregressive model: predict an8x8 coarse layout, then predict
the original16x16 fine tokens conditioned on the whole coarse layout. This is
inspired by next-scale autoregression, not a reproduction of VAR or a claim that
its large-scale benchmark results apply on this machine.

Research: Tian et al., Visual Autoregressive Modeling: Scalable Image Generation
via Next-Scale Prediction, https://arxiv.org/abs/2404.02905.

## First action: representation feasibility, without new transformer training

From the existing frozen16x16 learned-code latent vectors, average2x2 spatial
blocks to obtain8x8x4 coarse vectors. Fit a256-vector coarse codebook on the
1800 training grids only, with a fixed seed. This auxiliary codebook is separate
from the unchanged learned fine-token codebook.

Upsample coarse vectors back to16x16 and decode with the frozen adapted decoder.
On the same200 validation images, compare pooled unquantized coarse vectors,
quantized coarse vectors, and the existing fine-token reconstruction. Review
32 predetermined pairs. Before fitting, freeze the row indices and acceptance
criteria: at least24/32 quantized coarse reconstructions must visibly retain
the animal's silhouette and placement; coarse quantization may lose at most1dB
mean PSNR relative to the unquantized coarse representation. Report all failures.
This is a coarse-layout feasibility gate, not a replacement or relaxation of
the final-image22.319119dB reconstruction threshold. The unchanged fine-token
path must continue reproducing its23.571180dB score.

If pooling/upsampling destroys recognizable structure, stop this proposal before
native architecture changes. Decoder behavior on pooled inputs is unverified;
the gate explicitly tests that risk. Do not automatically train another decoder
or change the codebook size to rescue a failed result.

## If the coarse representation passes

1. Add explicit coarse grid metadata and CLI support to the native transformer.
   Initially train only the8x8 layout model:64 image tokens,256 classes, same
   six-layer256-hidden pilot, same cat/dog labels. Preserve old checkpoint defaults.
   Check finite-difference gradients where behavior changes, cache/full-forward
   equivalence, token ordering and checkpoint round trips.
2. Run a32-image training-only memorization check, capped at500 updates. Require
   at least95% free-running token agreement for at least30/32 distinct diagnostic
   prompts. Those per-image prompts are only an optimization check and must not
   be interpreted as held-out class-conditioned generation. Stop on failure.
3. Run the1800/200 class-conditioned coarse trial. Cap1000 updates and20 minutes
   of guarded phases, evaluate every100 updates, stop after three stale checks
   without0.01CE improvement. Review64 generated layouts (32 seeds per class),
   compare against a training-only frequency baseline, test opposite labels,
   and audit training copies. Loss improvement alone is not a pass.
4. Only add the fine stage if at least48/64 coarse samples contain coherent
   animal silhouettes, class identity is recognizable in at least40/64, and
   copy review does not show the apparent success is memorization. These are
   explicit manual pilot gates, not a calibrated semantic benchmark. Save every
   sample and rating so the judgment can be challenged.

## Conditional fine stage, contingent on useful coarse generation

Condition the original256 fine-token predictions on all64 coarse tokens and
the class label. Train on paired training layouts/fine grids; evaluate with both
true layouts and sampled layouts to expose the conditioning gap. The decoder
still receives only the original fine-token grid, so its representation and
reconstruction baseline stay fixed. Coarse and fine vocabulary identities must
be explicit; do not disguise the320-token sequence as a rectangular image grid.

This stage requires a separately frozen implementation and evaluation plan after
the coarse results are reviewed. Generating fine details from a supplied true
layout must never be presented as unconditional or class-only generation.

## M1 Max64GiB constraints

CPU batch one for encoding/decoding, four threads, existing8GiB process RSS
ceiling,256MiB swap-growth limit and80GiB disk reserve. Cache latents once. Keep
the same1800/200 split; leave the reserved100 test images untouched. No additional
hardware, large model download or tokenizer pretraining.

The coarse stage predicts64 tokens rather than256 and has a much smaller output
head; this makes a cheaper feasibility test plausible, not a measured speedup.
A complete two-stage generator may cost more overall. Benchmark throughput and
memory before committing to a training budget; do not transfer VAR's reported
speedups to this prototype.

No training was started when making this decision. Existing checkpoints remain
preserved. The immediate deliverable is the coarse representation gate above.
