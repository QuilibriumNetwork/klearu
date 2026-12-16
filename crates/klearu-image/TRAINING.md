# Training on the existing M1 Max / 64 GiB machine

The hardware budget is fixed: one M1 Max, 10 CPU cores, 64 GiB unified memory.
No second machine, rented GPU, distributed training, or MPC is assumed.
The first deliverable is a measured 128×128 conditional generator for a bounded
image distribution. Broad, high-quality text-to-image generation is a research
outcome to establish; the current model and a small corpus do not guarantee it.

## What is ready

- Dense CPU training through Apple Accelerate, including linear forward/backward
  and attention contractions. Build with `--release --features accelerate`.
- Pilot: 6 layers, width 256, 4 heads, FFN width 704. Baseline: 12 layers,
  width 512, 8 heads, FFN width 1408. Both use 16×16 image tokens, K=8192.
- Vocabulary comes from the actual text tokenizer. With 8192 text tokens the
  pilot is 11,195,136 parameters and the baseline is 51,297,792. The original
  32,000-text-token baseline remains 63,487,488 parameters in the library.
- Correct AdamW, sequential gradient accumulation, norm clipping, deterministic
  epoch shuffling, checkpoint resume, and correct/shuffled/empty-caption
  validation. Text tokenizers are embedded in new model checkpoints.
- Cached generation with batched prefill and last-position logits.
- Corpus preparation, text BPE training, image encoding, and reconstruction
  evaluation scripts. Python model scripts require the environment below.

Local training artifacts and measured progress are recorded in
`runs/image-pilot/RUN.md` and `runs/image-pilot/status.json` (ignored by Git).
The diagnostic run uses this crate's transformer; the Python VAE work prepares
its image tokens and decoder. Rust tests and synthetic-token timing do not
measure image quality. The small CLI smoke test only verifies
training/resume/sampling plumbing.

### Local pilot execution

The local diagnostic has progressed beyond the plumbing check. The 9.18M-parameter
pilot with the procedural corpus's 324-token text vocabulary learned 31/32
training prompts after 1,000 optimizer updates (greedy sampling). This is an
overfit check, not a held-out result. The full 9,000-image run starts from fresh
weights. Its source images and cached tokens remain split from validation/test.

`scripts/run_image_pilot.py` runs the prepared experiment sequentially:

```sh
.venv-image/bin/python -u scripts/run_image_pilot.py --max-steps 22500 \
  > runs/image-pilot/full-run.log 2>&1
```

This requires the prepared `train.jsonl`, `validation.jsonl`, text tokenizer,
codebook, and frozen refined VAE under `runs/image-pilot/`. It uses CPU Accelerate
for transformer training and MPS for decoding evaluations; MPS must be available
to the process. The runner sets both MPS allocator limits and four BLAS threads.
It does not download data or weights.

Each 1,125-update block is one epoch with accumulation 8. After each block it
evaluates 128 validation examples with correct/shuffled/empty captions, and
generates 300 samples from the first 100 validation caption records and three
seeds. Repeated captions are reported; these are not necessarily 100 distinct
prompts. Samples include an approximate nearest training-image match: eight
candidates at 32×32 RGB, reranked at full resolution. Inspect the contact sheets;
attribute scores and nearest matches do not establish natural-image quality.

The runner stops at 90% on every attribute, three evaluations without meaningful
attribute or validation-loss improvement, or the step budget. These are automatic
stopping criteria, not permission to skip visual review or expand the corpus.
It checks an 80 GiB disk reserve, an 8 GiB training-process RSS limit (32 GiB for
evaluation), and stops if machine swap grows by more than 256 MiB from launch.
RSS is sampled every five seconds; transient allocation peaks can be missed.

Read `runs/image-pilot/full/progress.json` for the last evaluated checkpoint,
best checkpoint and metrics. Block directories retain complete model/Adam/run
companions, train/evaluation logs, resource measurements, and generated samples.
Input and binary hashes prevent accidental resume with different artifacts.
Rerunning the command resumes from the last evaluated block; a partially completed
block is retried. To request a stop at the next phase boundary:

```sh
touch runs/image-pilot/full/STOP
```

Remove that file before an intentional resume. The untouched test split is for
the final selected checkpoint, after validation-based model selection.

Use the read-only evaluator for the selected checkpoint; it never writes model or
optimizer state and reports correct/shuffled/empty-caption losses and token
accuracy as JSON:

```sh
cargo build -p klearu-image --release --features accelerate --bin img_eval
target/release/img_eval --checkpoint PATH_TO_SELECTED_CHECKPOINT \
  --manifest runs/image-pilot/test.jsonl --limit 500
```

## Measurements and budgets

Measured on this machine, 2026-09-07, release + Accelerate, FP32, one example at
a time, 64 text tokens, 256 image tokens (322 training positions). Weights are
randomly initialized and updated on deterministic synthetic token data. Five
training steps follow one warmup. Generation excludes VAE decoding, model
loading, image IO, and planning. The uncached comparison recomputes full logits
on the same generated sequence; it omits sampling overhead.

| Configuration, 8K text vocabulary | Train seconds/example | Cached 256-token generation | Uncached generation |
| --- | ---: | ---: | ---: |
| Pilot, 11.2M | 0.058 | 0.236 s | 2.313 s |
| Baseline, 51.3M | 0.249 | 2.147 s | 11.408 s |

Baseline peak resident memory: 1,409,908,736 bytes (1.31 GiB), measured by
`/usr/bin/time -l`; reported peak memory footprint 1.10 GiB, no swaps in that run.
Weights + gradients + two FP32 Adam buffers account for 0.76 GiB (pilot 0.17 GiB).
The measurement excludes dataset storage and checkpoint serialization. A subsequent 250-step baseline run averaged 0.235 seconds/example
(over roughly 59 seconds of measured training), with 1.955-second cached
generation afterward. This checks about one minute of operation, not overnight
thermal stability. A short benchmark is not a guarantee of sustained throughput or overnight system load.

Replacing the remaining scalar training linear forwards reduced the pilot
from 1.376 to 0.058 seconds/example in short local runs. This comparison already
included BLAS attention on both sides; it isolates the additional linear fix.

For planning, initially budget **0.08 s/example pilot, 0.35 s/example baseline**,
then replace these assumptions with actual CLI throughput including accumulation,
evaluation and checkpointing. Corpus size means unique images, not five captions
counted as five independent images.

| Training split | Epochs | Exposures | Pilot compute budget | Baseline compute budget |
| --- | ---: | ---: | ---: | ---: |
| 9,000 | 20 | 180,000 | 4 h | 17.5 h |
| 45,000 | 20 | 900,000 | 20 h | 87.5 h |
| 90,000 | 20 | 1,800,000 | 40 h | 175 h |

These are conditional compute estimates, excluding corpus acquisition,
VAE/k-means work and interruptions; they are not estimates of time to good images.

Operational limits:

- Run only one heavy phase at a time. Unload desktop LLM/diffusion models first.
- Transformer: one model replica, FP32, microbatch 1, accumulation 8 to start.
  Larger accumulation changes effective batch size, not examples/second by 8×.
- Keep transformer process RSS under 8 GiB initially. Investigate unexpected
  growth rather than spending the remaining RAM on model replicas.
- VAE encode: batch 4; VQ-VAE training if needed: batch 4, workers 0, FP32 MPS.
  Increase only after profiling. Target total training-process footprint below
  32 GiB and leave at least 16 GiB for macOS and other activity. Stop/reduce batch
  size if memory pressure rises or swap starts growing.
- Use `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` for Python phases; this is a fraction
  of Metal's recommended working set, not half of installed RAM. Also set
  `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`; the default 1.4 exceeds this ceiling. Do not disable
  the allocator ceiling. The evaluation script also sets that fraction directly.
  [PyTorch memory API](https://docs.pytorch.org/docs/2.14/generated/torch.mps.set_per_process_memory_fraction.html).
- Disk: about 233 GiB was free during inspection. Reserve 80 GiB free; keep the
  entire first experiment under 60 GiB including downloads, extracted images,
  prepared copies, environments and checkpoints. Recheck `df -h .` before download.
- Retain last, best validation, and one prior checkpoint as complete sets
  (`.safetensors`, `.optim.safetensors`, `.run.json`). Copy completed sets between
  jobs. Current companion-file saving is not a transactional multi-file snapshot;
  do not terminate during save or assume a partially written set can resume.

Reproduce and run a longer throughput check:

```sh
cargo build -p klearu-image --release --features accelerate,cli --bins --example image_bench
./target/release/examples/image_bench --uncached
./target/release/examples/image_bench --baseline --uncached
./target/release/examples/image_bench --train-steps 1000
./target/release/examples/image_bench --baseline --train-steps 250
```

## Corpus strategy and decision gates

### 1. Procedural diagnostics before natural images

Generate 10,000 images of colored circles/squares with captioned size and position.
This corpus needs no download or teacher inference; it is deliberately simple.
The generator deduplicates pixels before a deterministic 90/5/5 image split.
It creates separate image directories for each split, so tokenizer fitting can
consume training images only. Start with 1,000 images if iterating on tooling.

```sh
mkdir -p data/image-training runs/image-pilot
python3 scripts/prepare_image_corpus.py shapes \
  --out data/image-training/shapes --count 10000 --seed 42
```

Success gate: first overfit 32 training images and inspect decoded samples; then
train on the full diagnostic training split. On 100 held-out prompts and several
seeds, manually score color, shape, size and position. Require at least 90% for
each attribute before expanding. Record nearest training-image matches to detect
memorization. This gate is a proposed acceptance threshold, not an achieved result.
There is only one object per procedural image; it does not test counting or
compositional generalization to unseen attribute combinations.

### 2. First real-image corpus: bounded COCO captions

Use official COCO 2017 training images and caption annotations from
[COCO downloads](https://cocodataset.org/#download). Obtain `train2017.zip` and
`annotations_trainval2017.zip`, extracting `train2017/` and
`annotations/captions_train2017.json`. Budget 45–60 GiB for archives, extraction
and a prepared subset; verify actual archive sizes against the disk ceiling.
This avoids web-scale crawling and millions of expensive local teacher samples.

For the initial subset, `scripts/fetch_coco_subset.py` can instead fetch only
10,000 unique captioned images from COCO's public image bucket using HTTPS S3
access (the documented GCS mirror returned 404 for the annotation archive).
It retains the original caption annotations, license
tables, selected IDs, SHA-256 hashes and errors; it limits concurrency to four
downloads, raw corpus storage to 8 GiB, and keeps 80 GiB free. Run this only after
the procedural diagnostic passes:

```sh
.venv-image/bin/python scripts/fetch_coco_subset.py --out data/coco --count 10000
python3 scripts/prepare_image_corpus.py coco --out data/image-training/coco10k \
  --annotations data/coco/annotations/captions_subset.json \
  --images-dir data/coco/train2017 --count 10000 --seed 42
```

This downloader has local checks for deterministic captioned-image selection,
path validation and bounded partial downloads. Record the actual fetched subset;
failed or byte-identical duplicate images are skipped and recorded/replaced.
The official format is also described in
[Google's COCO preparation instructions](https://github.com/google-research/meta-dataset/blob/main/doc/dataset_conversion.md#mscoco).

Start with 10,000 unique images, one existing human caption per image. The tool
preserves image ID, source URL, license ID and SHA-256. Retain original annotation
and license tables beside the corpus; see [COCO terms](https://cocodataset.org/#termsofuse).
Exact-byte deduplication is implemented; near-duplicate review remains a separate
check before expansion. Inspect 200 image/caption pairs, particularly after
center cropping: captions for objects cropped away should be removed or corrected.

```sh
python3 scripts/prepare_image_corpus.py coco \
  --annotations data/coco/annotations/captions_train2017.json \
  --images-dir data/coco/train2017 \
  --out data/image-training/coco10k --count 10000 --seed 42
```

The prepared 500-image test split remains untouched until model selection is
finished. Do not train on COCO official validation images. When expanding to
50K/100K, freeze the initial validation/test image IDs and duplicate hashes and exclude them from all
new training material; rerunning the subset tool with a different count does
NOT preserve membership, so that expansion needs an explicit frozen-split step.

Use existing human captions initially. If adding synthetic teacher data later,
cap the first batch at 1,000 targeted examples and time it first:
`generation_seconds × images / 3600` is its compute cost in hours. Run the teacher
and image trainer sequentially. The existing SDXL distillation script is not a
requirement of this plan.

### 3. Establish the image-tokenizer reconstruction ceiling

First try the existing SD VAE with an offline codebook, avoiding another model's
training cost. Fit the codebook on training images only, then freeze it. Codebook
fitting and image encoding now use the same center-crop preprocessing.

The shell's current Python lacks torch, Pillow, tokenizers and diffusers. Set up
an isolated environment before this phase (Python 3.10+); record exact installed
versions after a successful MPS smoke test. No large download or dependency
installation was performed as part of the code review/fix.

```sh
python3 -m venv .venv-image
.venv-image/bin/python -m pip install torch diffusers transformers accelerate \
  safetensors numpy pillow scikit-learn tokenizers
.venv-image/bin/python -m pip freeze > runs/image-pilot/python-requirements.txt
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5
export PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4

.venv-image/bin/python scripts/train_image_bpe.py \
  --captions data/image-training/shapes/train/captions.jsonl \
  --vocab-size 8192 --out runs/image-pilot/tokenizer.json

.venv-image/bin/python scripts/build_codebook.py \
  --vae sd-v1-5-pruned-emaonly.safetensors \
  --images-dir data/image-training/shapes/train/images \
  --n-samples 9000 --k 8192 --image-size 128 --batch-size 4 --device mps \
  --out runs/image-pilot/codebook.safetensors

.venv-image/bin/python scripts/eval_image_tokenizer.py \
  --vae sd-v1-5-pruned-emaonly.safetensors --codebook runs/image-pilot/codebook.safetensors \
  --captions data/image-training/shapes/validation/captions.jsonl \
  --images-dir data/image-training/shapes/validation/images \
  --out runs/image-pilot/reconstruction --limit 128 --device mps
```

The evaluation saves original/continuous/quantized triptychs, PSNR, MAE, active
codes and code perplexity. Starting gate: reject a tokenizer if quantization
loses more than 2 dB mean PSNR versus the continuous VAE, or consistently destroys
captioned attributes in the inspected triptychs. This numerical threshold is
provisional; inspect perceptual detail too. If continuous reconstruction itself
is unacceptable, a larger codebook cannot fix it.

If it fails, test the existing learned VQ-VAE with reduced channels on MPS:

```sh
.venv-image/bin/python scripts/train_vqvae.py \
  --images-dir data/image-training/shapes/train/images \
  --image-size 128 --c0 32 --c1 64 --c2 128 --c3 256 --d 64 --k 8192 \
  --epochs 1 --batch-size 4 --workers 0 --device mps \
  --out runs/image-pilot/vqvae.safetensors
```

Time the first epoch, then budget up to 20 epochs only if reconstruction improves.
Evaluate with `eval_image_tokenizer.py --vqvae ...` and the same held-out paths.
This alternative is unbenchmarked on this machine. Its `--resume` is a weights
warm start, not exact optimizer continuation. VQ-VAE continuous-latent decoding
is only diagnostic: that decoder was trained on quantized latents. Freeze the
chosen tokenizer before training the transformer. Changing its codebook IDs
requires re-encoding the entire corpus and restarting the transformer.

### 4. Encode once, train the pilot, evaluate prompt dependence

```sh
for split in train validation test; do
  .venv-image/bin/python scripts/encode_images.py \
    --vae sd-v1-5-pruned-emaonly.safetensors --codebook runs/image-pilot/codebook.safetensors \
    --captions data/image-training/shapes/$split/captions.jsonl \
    --images-dir data/image-training/shapes/$split/images \
    --image-size 128 --batch-size 4 --device mps \
    --out runs/image-pilot/$split.jsonl
done

./target/release/img_train \
  --manifest runs/image-pilot/train.jsonl --validation runs/image-pilot/validation.jsonl \
  --bpe runs/image-pilot/tokenizer.json --preset pilot \
  --steps 1000 --accumulate 8 --lr 0.0003 --clip-norm 1 \
  --eval-every 100 --eval-limit 128 --save-every 500 \
  --out runs/image-pilot/model.safetensors
```

For a learned VQ-VAE, replace `encode_images.py` with `vqvae_encode.py --vqvae ...`
and use the matching decoder. Neither image tokenizer belongs inside the
transformer training loop.

Stop the pilot if loss is non-finite, held-out loss does not improve, or correct
captions do not beat shuffled captions over several evaluations. Empty-caption
loss is also reported, but changing prefix length changes absolute positions;
it is a diagnostic, not a perfectly controlled caption ablation. Shuffling uses
a cyclic shift and can retain identical captions, so also inspect prompt-swapped
samples. Log token CE relative to uniform `ln(8192) ≈ 9.011` and a training-token
frequency baseline. Low loss on spatially uniform backgrounds alone is not success.

Resume in short, inspectable blocks:

```sh
./target/release/img_train \
  --manifest runs/image-pilot/train.jsonl --validation runs/image-pilot/validation.jsonl \
  --resume runs/image-pilot/model.safetensors --steps 1000 --accumulate 8 \
  --out runs/image-pilot/model.safetensors

./target/release/img_sample --checkpoint runs/image-pilot/model.safetensors \
  --prompt 'a small red circle on the left of a white background' \
  --vae sd-v1-5-pruned-emaonly.safetensors --codebook runs/image-pilot/codebook.safetensors \
  --seed 42 --out runs/image-pilot/sample.png
```

`--steps` is additional optimizer updates; one update consumes `--accumulate`
images. A 9,000-image training split with accumulation 8 takes 1,125 updates/epoch.
Resume preserves optimizer state and validates seed, accumulation, manifest path
and content digest, and clipping. Keep all three checkpoint files together and
the corpus immutable. Omit `--lr` to retain the saved value; specify it explicitly
to reduce LR on a validation plateau. Initial runs use a constant LR, not an
implemented warmup/cosine schedule. Old checkpoints lack conditioning identity
and run metadata and require explicit choices; corrected AdamW changes their
future trajectory relative to the old optimizer implementation.

### 5. Natural-image pilot, then selective scaling

Once diagnostics pass, repeat tokenizer fitting/evaluation and BPE fitting on
the COCO training split, under a new run directory. Do not reuse the narrow
procedural tokenizer as the final natural-image representation without measuring
its reconstruction loss. Run the 10K-image pilot first, then expand only after
validation and sample inspection justify it.

Compare baseline against pilot using the SAME frozen tokenizer, corpus splits,
seeds and exposure budget. Start baseline with `--preset baseline`, never by
resuming a pilot checkpoint. Allow up to 20 epochs, with early stopping after
three evaluations without meaningful held-out improvement. Reduce LR explicitly
on a plateau before increasing parameters. Track image quality versus elapsed
hours, not just loss versus steps.

The first fixed COCO pilot completed after 11 epochs on a validation plateau.
It learned token structure but failed visual caption-following review; see
`runs/image-natural/RESULTS.md` for its final test and sampling diagnosis.
To isolate a learning-rate reduction from its saved checkpoint:

```sh
.venv-image/bin/python scripts/run_image_lr_trial.py \
  --checkpoint runs/image-natural/step-009000/model.safetensors \
  --assets runs/image-natural --lr 1e-4 --steps 1125 \
  --out runs/image-natural/lr-trial-1e4
```

This requires a fresh output directory and retains the original model and Adam
state. It compares training/validation loss before and after, then generates
validation samples with standard and wider sampling. It uses the same resource
guards as the main runner, checks input hashes, and never evaluates the test
split. A completed trial writes `progress.json` with its measured loss change;
inspect samples before treating a lower loss as useful generation. Use another
fresh output directory for a new trial; existing results are never overwritten.

The controlled larger-model comparison reuses the frozen natural-image assets:

```sh
.venv-image/bin/python scripts/run_image_capacity_comparison.py
```

Outputs and live status are in `runs/image-natural/baseline/`. This starts fresh
baseline weights (not a resumed pilot) with the same seed, 3e-4 learning rate,
accumulation 8, 1,125-update epochs, and maximum 20 epochs. It stops after three
validation evaluations without a 0.01-nat improvement. Standard validation
sampling matches the pilot's 16 prompts and three seeds; an additional eight
wide-sampling images help distinguish sampling collapse from model failure.
It records pilot-versus-baseline loss at equal epochs wherever a pilot checkpoint
exists. Compare elapsed training hours as well as equal image exposures.

The runner validates frozen corpus/tokenizer hashes, checkpoints model/Adam/run
companions, and resumes from the last fully evaluated epoch if interrupted.
Re-run the same command to resume; do not edit its frozen inputs or binaries.
Create `runs/image-natural/baseline/STOP` for a phase-boundary stop. Resource
guards remain 8 GiB sampled training RSS, 32 GiB evaluation RSS, at most 256 MiB
swap growth and at least 80 GiB free disk. This comparison evaluates validation
only; the pilot's already inspected test split is not a fresh final test for
subsequent model decisions.

The narrow-domain diagnostic uses `scripts/prepare_image_pet_subset.py` to select
cats/dogs from local COCO instance annotations, preserving original captions,
tokens and split membership. It produced 163 training and 19 validation images;
all crops were reviewed. `scripts/run_image_pet_pilot.py` waits for the larger
baseline to stop, then trains fresh pilot weights with the frozen tokenizer,
250-update evaluation blocks, a 5,000-update ceiling and three-block plateau
stopping. Outputs live in `runs/image-natural/pets/`.

This completed trial overfit after 1,000 updates: training CE 0.0092, validation
CE 10.6392, with 9/19 final standard-sampling validation outputs exactly matching
training token sequences. See `runs/image-natural/pets/RESULTS.md`. These results
do not support further epochs on the same 163 images. Corpus-size expansion and
image-vocabulary changes should be evaluated separately, not combined into an
uninterpretable follow-up.

The next corpus-size experiment is in `runs/image-natural/pets-expanded/`:
1,800 training images, 200 validation images, and 100 reserved test images.
`scripts/prepare_expanded_pet_corpus.py` selects additional matching COCO images
outside the original 10K IDs, with a 2 GiB download cap. Original pet rows remain
prefixes of their original splits. `scripts/encode_expanded_pet_corpus.py`
preserves those cached tokens and encodes only new train/validation images.
The initial MPS attempt hit the swap-growth guard; CPU batch-one encoding then
completed without swap growth. Test images remain unencoded.

`scripts/run_expanded_pet_pilot.py` waits for encoding and reuses the pet runner
with CPU sample decoding and an 8 GiB phase RSS cap. It starts fresh pilot weights
at the same LR/seed/accumulation and 5,000-update ceiling (22.22 expanded-corpus
epochs). Validation now uses all 200 images; compare the original first 19
separately when interpreting improvement over the initial subset. The shared
runner's optional CPU routing changes evaluation placement, not model math.

The expanded pet run completed after 2,750 updates on a validation plateau,
selecting step 2,000. It improved CE on the original 19 pet validation images
from 9.0839 (small-subset selected model) to 8.4083, but still failed visual
generation review. All 4,400 generated validation samples were checked against
training token sequences: no exact or >=95%-token training copies were found,
which does not establish semantic quality. The 100 reserved test images remain
unused. Training/evaluation totaled 82.7 minutes, with peak sampled process RSS
1.14 GiB and no CPU-phase swap growth. See
`runs/image-natural/pets-expanded/RESULTS.md` for the completed assessment.

Reserve super-resolution, sparse attention, MoE and parallel-token architectures
for a measured follow-up. They are not prerequisites for this bounded training
experiment, and none substitutes for a reconstructing tokenizer and a useful
captioned corpus.

### Pet vocabulary reconstruction experiment (1,024 codes)

A codebook fitted only on the 1,800 training pets failed the existing 2 dB reconstruction-loss gate on all 200 validation pets: continuous VAE 24.319 dB, existing 8,192 codes 23.119 dB (1.200 dB loss), candidate 1,024 codes 21.760 dB (2.559 dB loss). Sixteen reviewed images retained recognizable pets but lost fine detail. No transformer training followed; the reserved test set remains unused. CPU preparation/evaluation took 7.3 minutes at 1.16 GiB maximum sampled process-tree RSS with no positive phase swap growth. The existing codebook was fitted on the broader 9,000-image corpus, so fitting corpus also differs. Artifacts: `runs/image-natural/pets-vocab1024/RESULTS.md`; reproducible runner: `scripts/run_pet_vocabulary_gate.py`. Next proposed experiment: a separately gated 2,048-code representation.

### Pet vocabulary reconstruction experiment (2,048 codes)

The 2,048-code candidate narrowly failed the unchanged 2 dB reconstruction gate: 22.257 dB reconstruction PSNR versus continuous VAE 24.319 dB, a 2.062 dB loss on the same 200 validation pets. This improves on the 1,024-code loss of 2.559 dB but does not pass. Training-only fitting used the same 1,800 pets; all 2,048 codes were used. The first 16 reviewed reconstructions retained recognizable pets with texture/edge artifacts. No transformer training followed and the reserved test split remains unused. Guarded CPU phases took 7.2 minutes at 1.15 GiB maximum sampled RSS, with no positive phase swap growth. Next proposed check: 4,096 codes under the same gate. Artifacts: `runs/image-natural/pets-vocab2048/RESULTS.md`; runner: `scripts/run_pet_vocabulary2048_gate.py`.

### Pet vocabulary experiment (4,096 codes)

The 4,096-code representation passed the unchanged reconstruction gate on all 200 validation pets: 22.695 dB reconstruction PSNR versus continuous VAE 24.319 dB, a 1.624 dB loss. Sixteen reviewed reconstructions retain recognizable pets and layouts. A fresh 8,391,424-parameter transformer trial is running on the same 1,800 training images with the same dimensions, text BPE, seed and optimizer settings. The image vocabulary changes embedding/output-head parameter counts. Full 200-image validation loss selects checkpoints; routine train diagnostics use fixed 128 images and sampling uses fixed 32 prompts per mode, followed by a full selected-checkpoint audit. Early measured cycles are about 2.3 minutes versus 7.5 minutes previously; most savings come from reduced evaluation. The test set remains unused. Live artifacts: `runs/image-natural/pets-vocab4096/training/LIVE_RESULTS.md`; runner: `scripts/run_pet4096_training.py`. The CLI accepts `--image-vocab` only on fresh runs; resume retains checkpoint dimensions.

#### Completed 4,096-code training result

The fresh transformer stopped after three insufficient validation checks at 3,000 updates, selecting update 2,250. Selected validation CE was 7.658661 correct versus 7.663120 shuffled (0.004459-nat caption benefit). Raw minimum at 2,750 was 7.654044, below the selected value by less than the required 0.01. All 400 selected outputs were visually reviewed as contact mosaics: standard sampling remained color/texture fields and wide sampling produced incoherent fragments; useful pet generation was not achieved. Across 1,168 saved sample records, none exactly copied training tokens or matched at least 95%. This does not establish novelty.

Training alone took 15.8 minutes; training/evaluation/full selected audit took 31.3 minutes, or 34.2 including re-encoding. Reconstruction plus training experiment measured phases totaled 41.5 minutes, excluding review/build time. Routine cycles averaged 2.30 minutes (versus about 7.5 previously), mostly through reduced routine evaluation; 250-update training blocks averaged 79.1 seconds versus about 90 previously. Training experiment sampled peak RSS was 1.12 GiB with no positive phase swap growth. All jobs are complete; the reserved test split remains unused. No further training started. Final results: `runs/image-natural/pets-vocab4096/training/RESULTS.md`.

### Read-only rollout and prefix-completion diagnostic

On 16 fixed training and 16 validation images from the selected 4,096-code checkpoint, dense and cached logits agreed within 0.00000811. Sequence/prediction alignment agrees, providing no evidence of a cache mismatch. On validation token positions 1–255, teacher-forced argmax latent MSE was 0.727072 versus 0.726620 for copying the true previous raster token. This is an argmax latent-distance diagnostic, not evaluation of the whole distribution or proof of the failure cause. Unfiltered top-64 probability mass at temperature 1 averaged 15.8%, so restrictive sampling discards substantial mass; wider sampling still failed to produce coherent completions. Supplying half or three-quarters of true image tokens left the generated suffixes mostly flat or fragmented in reviewed validation panels. Copied prefixes and teacher-forced reconstructions are not generation success.

Added a validated image-prefix completion API, with independent uncached-reference tests; all six integration tests passed. Existing production binaries and trained weights were unchanged. Guarded CPU diagnostics took 106.6 seconds at 1.02 GiB sampled peak RSS, with no positive phase swap growth. No further training started. Report: `runs/image-natural/pets-vocab4096/rollout-diagnostic/RESULTS.md`.

### Full-distribution diagnostic

On the same fixed 16 validation images, teacher-forced probability-weighted latent means improve MSE from argmax 0.727072 to 0.443471 (previous-token baseline 0.726620, training-global-mean baseline 0.621281). The distribution therefore contains coarse predictive information missed by the argmax-only diagnostic. Correct captions do not improve mean-latent error over shuffled captions on this subset (shuffled 0.442458). Means decode as blurred reconstructions; autoregressive nearest-mean decoding collapses to flat fields (MSE 0.642019). No generation improvement is established, and this is not evidence that a pure regression objective would fix it. The read-only example passed a hand-calculated mean/projection test; all assets stayed unchanged and reserved test data was unused. CPU phases took 70.2 seconds at 1.05 GiB sampled peak RSS with no positive phase swap growth. No training started. Report: `runs/image-natural/pets-vocab4096/distribution-diagnostic/RESULTS.md`.

### Class-conditioned trial with stable image positions

An opt-in checkpointed `stable_image_positions` configuration now anchors SEP and image raster positions independently of caption length. Dense, sparse and MoE forwards, cached inference, and training/backpropagation use a shared position lookup. The same position table is reused; this does not add row/column factorization or parameters. Legacy checkpoints default to old absolute-position behavior, verified against the archived evaluator. The CLI enables this only for fresh runs; resumed runs retain checkpoint configuration. 41 library and 9 integration tests passed, including position gradients, cache equivalence, metadata/defaults, and existing regression checks.

A fresh trial at `runs/image-natural/pets-class-stable` uses the same 1,800/200 train/validation images and 4,096-code token grids, replacing descriptive captions with the audited cat/dog category. Both class labels use two tokens under the unchanged BPE. Because caption conditioning and position behavior change together, this tests the simplified task rather than isolating either change. Full validation includes an opposite-class control. Routine samples are two classes ×16 seeds ×two modes; final selected review uses100 seeds per class per mode. The bounded max5,000-update run retains the previous250-update/patience3/minimum0.01 schedule. Test data stays unused. See PLAN.md and LIVE_RESULTS.md in that run directory for current state.

#### Completed stable-position class trial

Training stopped on the third plateau check at 3,000 updates, selecting update 2,250. Correct-class validation CE was 7.614254 versus opposite-class 7.618548, only a 0.004293-nat advantage. All 400 selected samples were visually reviewed: standard sampling remained color/texture fields and wider sampling remained incoherent fragments. No convincing class-conditioned pets were observed. Across 1,168 sample records, token audits found zero exact training copies and zero matches at or above 95%; that does not establish novelty or semantic quality.

The combined removal of caption-length variation and descriptive-language requirements did not resolve failure under this budget. It does not isolate the position change or prove the remaining cause. Training/evaluation/review phases took 31.5 minutes (15.2 minutes training), with 1.11 GiB maximum sampled process-tree RSS and no positive phase swap growth. All jobs are complete and test data remains unused. Final report: `runs/image-natural/pets-class-stable/RESULTS.md`.


Pretrained learned tokenizer gate (2026-09-08): CompVis OpenImages f8/256
was tested on the same 200 validation pets, CPU batch one. Mean reconstruction
PSNR 21.1727 dB failed the unchanged 22.3191 dB minimum. Reviewed 32 paired
images: recognizable pets with altered fine detail. Strict conversion plus
independent original-equation checks passed. Gate took 56.6 seconds at 1.30 GiB
sampled RSS with no measured swap growth. No transformer training or reserved
test access. See `runs/image-natural/pets-learned-vq/RESULTS.md`.


Larger pretrained tokenizer gate (2026-09-08): CompVis f8/16384 scored
21.860979 dB on the same 200 validation pets, below the unchanged 22.319119 dB
threshold. Quantization bypass scored 22.045080 dB: only 0.184100 dB better,
suggesting the encoder/decoder contributes substantially to this reconstruction
gap. Conversion and raster/nearest-code checks passed. CPU batch-one gate took
61 seconds at 1.35 GiB sampled RSS, with no measured swap growth. No transformer
training or reserved test access. Next proposed experiment: bounded decoder-only
adaptation with the encoder and codebook frozen. See
`runs/image-natural/pets-learned-vq16384/RESULTS.md`.


Learned-tokenizer decoder adaptation (2026-09-08) passed: 23.571180 dB on
the same 200 validation pets versus the unchanged 22.319119 dB minimum, up from
21.860979 dB. Stopped at 100 updates, training only 299,395 final decoder
parameters; encoder, codebook and all other weights checked bit-identical.
Reload reproduced the score; 32 paired images retained recognizable pets with
softer fine detail. All guarded phases took 6.2 minutes, maximum sampled RSS
1.40 GiB, no measured positive swap growth. No transformer training or reserved
test access. Ready for a bounded native autoregressive trial with a VQ sampling
adapter. See `runs/image-natural/pets-learned-vq16384/decoder-adaptation/RESULTS.md`.


Initial learned-token native transformer trial (2026-09-08): trained the actual
14.68M-parameter autoregressive model on frozen learned VQ grids with the adapted
decoder. Selected/final update1500; budget stop, not plateau. Validation CE6.608705
versus unigram baseline6.732651; opposite-class penalty0.001675. Reviewed all128
selected images: flat fields in standard sampling, incoherent fragments in wide
sampling, no coherent pets. All320 routine+selected records had zero exact or
>=95% training-token copies. 19.0min all phases, maximum sampled RSS1.14GiB, no
measured positive swap growth, no reserved test access. All jobs stopped. See
`runs/image-natural/pets-learned-transformer/RESULTS.md`.


Learned-token transformer continuation (2026-09-08): resumed update1500 with
optimizer state unchanged; stopped by the three-stale-evaluation rule at2500.
Selected1750 (CE6.598576); raw minimum2250 did not exceed the required0.01
improvement. Reviewed128 selected images: no coherent pets, standard flat
fields and wide fragments. All256 continuation sample records had zero exact
or >=95%-token training copies. Continuation took12.8min, maximum sampled RSS
1.14GiB, no measured positive swap growth. Reserved test unused; all jobs stopped.
The proposed extension to plateau is complete and did not resolve generation.
See `runs/image-natural/pets-learned-transformer-continuation/RESULTS.md`.


Coarse-layout feasibility gate (2026-09-08) failed before native model changes:
fine reconstruction23.571180dB, pooled16.140064dB, quantized coarse16.037996dB.
The incremental quantization criterion passed, but0/32 reviewed coarse images
retained recognizable animal silhouettes (required24/32). Pooling already
destroys structure with this frozen decoder. Stop the proposed pooled-latent
branch; no transformer training or reserved test access. See
`runs/image-natural/pets-coarse-layout/RESULTS.md`.
