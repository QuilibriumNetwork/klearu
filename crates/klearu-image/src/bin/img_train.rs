//! Single-machine training with explicit conditioning and bounded activation memory.
use clap::Parser;
use klearu_image::{
    backward::{backward, forward_train},
    checkpoint::{load_with_optimizer, save_with_optimizer},
    conditioning::{self, Conditioning},
    grad::Gradients,
    model::{ExoticMlpType, ImageTransformer, ImageTransformerConfig},
    optim::{AdamW, AdamWConfig, LrSchedule, OptimizerKind},
    train::{assemble_batch, cross_entropy_loss, hflip_token_grid, read_manifest, TrainExample},
    ImageGenError, Result,
};
use rand::{seq::SliceRandom, SeedableRng};
use std::{path::PathBuf, time::Instant};
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(about = "Train klearu-image on one machine; --steps counts additional optimizer updates")]
struct Args {
    #[arg(long)]
    manifest: PathBuf,
    #[arg(long, default_value = "klearu_image.safetensors")]
    out: PathBuf,
    #[arg(long, default_value_t = 1000)]
    steps: usize,
    /// New runs default to 3e-4; resume keeps stored LR unless explicitly overridden.
    #[arg(long)]
    lr: Option<f32>,
    #[arg(long, default_value_t = 100)]
    log_every: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long)]
    resume: Option<PathBuf>,
    /// Tokenizer is embedded in new checkpoints. Required for new conditional runs,
    /// including manifests that already contain text_tokens.
    #[arg(long, conflicts_with = "unconditional")]
    bpe: Option<PathBuf>,
    #[arg(long)]
    unconditional: bool,
    #[arg(long, default_value="pilot", value_parser=["pilot","baseline"])]
    preset: String,
    /// Image codebook size for a fresh run; resume uses its checkpoint configuration.
    #[arg(long, conflicts_with = "resume", value_parser = clap::value_parser!(u32).range(2..))]
    image_vocab: Option<u32>,
    /// Give image positions fixed raster slots independent of caption length.
    #[arg(long, conflicts_with = "resume")]
    stable_image_positions: bool,
    /// Use 2D rotary position embeddings instead of 1D additive pos_embed.
    #[arg(long, conflicts_with = "resume")]
    rope_2d: bool,
    /// MLP architecture: swiglu (default), etf (ZeroWeightEtf), or symplectic (Sp(2n) O(1)-mem).
    #[arg(long, default_value = "swiglu", value_parser = ["swiglu", "etf", "symplectic"])]
    mlp_type: String,
    /// Number of orthonormal MUB bases for --mlp-type etf.
    #[arg(long, default_value_t = 8)]
    etf_bases: usize,
    /// Top-k active atoms cap for --mlp-type etf (0 = dense / no hard pruning).
    #[arg(long, default_value_t = 0)]
    etf_topk: usize,
    /// Number of leapfrog layers per block for --mlp-type symplectic.
    #[arg(long, default_value_t = 4)]
    symplectic_layers: usize,
    /// Leapfrog integration step dt for --mlp-type symplectic.
    #[arg(long, default_value_t = 0.25)]
    symplectic_dt: f32,
    /// Half-rank k for per-block non-Abelian SO(d) Cayley rotor (0 = off).
    #[arg(long, default_value_t = 0)]
    cayley_rank: usize,
    /// Displacement rank alpha for LDR FFT attention o_proj (0 = dense o_proj).
    #[arg(long, default_value_t = 0)]
    ldr_rank: usize,
    /// Compact WY Householder preconditioner rank (0 = off).
    #[arg(long, default_value_t = 0)]
    wy_rank: usize,
    /// Tropical (max,+) zero-multiply attention candidate top-k cap (0 = dense attention).
    #[arg(long, default_value_t = 0)]
    tropical_topk: usize,
    /// Learning rate schedule: constant (default) or cosine (linear warmup + cosine decay).
    #[arg(long, default_value = "constant", value_parser = ["constant", "cosine"])]
    lr_schedule: String,
    /// Optimizer family: adamw (default), muon (Newton-Schulz), or zolotarev-muon (exact 2-iter Zolotarev polar factor).
    #[arg(long, default_value = "adamw", value_parser = ["adamw", "muon", "zolotarev-muon"])]
    optimizer: String,
    /// Linear warmup steps (used with --lr-schedule cosine).
    #[arg(long, default_value_t = 0)]
    warmup_steps: u64,
    /// Minimum learning rate at the end of cosine decay.
    #[arg(long, default_value_t = 0.0)]
    min_lr: f32,
    /// Total optimizer steps for cosine decay (defaults to current_step + --steps).
    #[arg(long)]
    total_steps: Option<u64>,
    /// Probability of dropping text conditioning for Classifier-Free Guidance training (0.0–1.0).
    #[arg(long, default_value_t = 0.0)]
    cfg_drop_prob: f32,
    /// Probability of horizontal-flip augmentation (uses exact image_tokens_hflip when present).
    #[arg(long, default_value_t = 0.0)]
    hflip_prob: f32,
    /// Sequential microbatches: one image's activations in memory at a time.
    #[arg(long, default_value_t = 8)]
    accumulate: usize,
    #[arg(long, default_value_t = 1.0)]
    clip_norm: f32,
    #[arg(long)]
    validation: Option<PathBuf>,
    #[arg(long, default_value_t = 100)]
    eval_every: usize,
    #[arg(long, default_value_t = 128)]
    eval_limit: usize,
    #[arg(long, default_value_t = 500)]
    save_every: usize,
}
fn error(e: impl std::fmt::Display) -> ImageGenError {
    ImageGenError::Config(e.to_string())
}
fn main() -> std::process::ExitCode {
    match run(Args::parse()) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}
struct PreparedExample {
    example: TrainExample,
    image_tokens_hflip: Option<Vec<u32>>,
}

/// Deterministic per-sample uniform f32 in [0, 1) keyed by `(seed, sample, salt)`
/// so `--resume` reproduces identical CFG drops and horizontal flips.
fn sample_unit(seed: u64, sample: u64, salt: u64) -> f32 {
    let mut z = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(sample.wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(salt);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64 / (1u64 << 53) as f64) as f32
}

fn examples(
    path: &PathBuf,
    model: &ImageTransformer,
    tok: Option<&Tokenizer>,
) -> Result<Vec<PreparedExample>> {
    read_manifest(path)?
        .into_iter()
        .enumerate()
        .map(|(i, e)| {
            let text_tokens = if let Some(tok) = tok {
                match e.text_tokens {
                    Some(ids) => ids,
                    None => conditioning::encode(tok, &model.config, &e.caption)?,
                }
            } else {
                Vec::new()
            };
            if tok.is_some() && text_tokens.is_empty() {
                return Err(error(format!(
                    "{} row {} has empty conditional text",
                    path.display(),
                    i + 1
                )));
            }
            if let Some(ref hflip) = e.image_tokens_hflip {
                let check = TrainExample {
                    text_tokens: text_tokens.clone(),
                    image_tokens: hflip.clone(),
                };
                assemble_batch(&model.config, &check)?;
            }
            let ex = TrainExample {
                text_tokens,
                image_tokens: e.image_tokens,
            };
            assemble_batch(&model.config, &ex)?; // Validate ALL IDs and lengths before training.
            Ok(PreparedExample {
                example: ex,
                image_tokens_hflip: e.image_tokens_hflip,
            })
        })
        .collect()
}
fn evaluate(model: &ImageTransformer, data: &[PreparedExample], limit: usize) -> Result<()> {
    let n = data.len().min(limit);
    if n == 0 {
        return Err(error("empty validation set"));
    }
    let mut sums = [0.0_f64; 3];
    for (i, item) in data.iter().take(n).enumerate() {
        let ex = &item.example;
        for mode in 0..3 {
            let text = match mode {
                0 => ex.text_tokens.clone(),
                1 => data[(i + 1) % data.len()].example.text_tokens.clone(),
                _ => Vec::new(),
            };
            let b = assemble_batch(
                &model.config,
                &TrainExample {
                    text_tokens: text,
                    image_tokens: ex.image_tokens.clone(),
                },
            )?;
            let logits = model.forward(&b.token_ids)?;
            sums[mode] += cross_entropy_loss(model, &logits, &b)?.0 as f64;
        }
    }
    eprintln!(
        "[validation] examples={n} CE correct={:.4} shuffled={:.4} empty={:.4}",
        sums[0] / n as f64,
        sums[1] / n as f64,
        sums[2] / n as f64
    );
    Ok(())
}
fn run(args: Args) -> Result<()> {
    if args.steps == 0
        || args.accumulate == 0
        || args.log_every == 0
        || args.save_every == 0
        || args.eval_every == 0
        || args.eval_limit == 0
        || args.lr.is_some_and(|lr| !lr.is_finite() || lr <= 0.0)
        || !args.min_lr.is_finite()
        || args.min_lr < 0.0
        || !args.cfg_drop_prob.is_finite()
        || !(0.0..=1.0).contains(&args.cfg_drop_prob)
        || !args.hflip_prob.is_finite()
        || !(0.0..=1.0).contains(&args.hflip_prob)
        || !args.clip_norm.is_finite()
        || args.clip_norm <= 0.0
    {
        return Err(error(
            "invalid hyperparameter: steps/intervals/lr/clip must be positive and probs in [0,1]",
        ));
    }
    let supplied = args
        .bpe
        .as_ref()
        .map(|p| Tokenizer::from_file(p).map_err(error))
        .transpose()?;
    let (mut model, mut opt, tok) = if let Some(path) = &args.resume {
        let (mut m, o) = load_with_optimizer(path)?;
        let tok = conditioning::resolve(&m.conditioning, supplied, args.unconditional)?;
        if let Some(t) = &tok {
            conditioning::validate(t, &m.config)?;
        }
        m.conditioning = tok
            .as_ref()
            .map(conditioning::identity)
            .transpose()?
            .unwrap_or(Conditioning::Unconditional);
        (m, o, tok)
    } else {
        let tok = conditioning::resolve(&Conditioning::Legacy, supplied, args.unconditional)?;
        let mut cfg = if args.preset == "pilot" {
            ImageTransformerConfig::pilot()
        } else {
            ImageTransformerConfig::baseline_50m()
        };
        cfg.vocab_text = tok.as_ref().map(conditioning::vocab_size).unwrap_or(1);
        cfg.stable_image_positions = args.stable_image_positions;
        cfg.use_rope_2d = args.rope_2d;
        cfg.mlp_type = match args.mlp_type.as_str() {
            "swiglu" => ExoticMlpType::SwiGlu,
            "etf" => {
                if args.etf_bases == 0 || cfg.hidden_size < 4 || !cfg.hidden_size.is_power_of_two() {
                    return Err(error(format!(
                        "--mlp-type etf requires --etf-bases >= 1 and power-of-two hidden_size >= 4 (got bases={}, d={})",
                        args.etf_bases, cfg.hidden_size
                    )));
                }
                ExoticMlpType::ZeroWeightEtf {
                    num_bases: args.etf_bases,
                    top_k: args.etf_topk,
                }
            }
            "symplectic" => {
                if args.symplectic_layers == 0
                    || !args.symplectic_dt.is_finite()
                    || args.symplectic_dt == 0.0
                    || !cfg.hidden_size.is_multiple_of(2)
                {
                    return Err(error(format!(
                        "--mlp-type symplectic requires --symplectic-layers >= 1, finite non-zero --symplectic-dt, and even hidden_size (got layers={}, dt={}, d={})",
                        args.symplectic_layers, args.symplectic_dt, cfg.hidden_size
                    )));
                }
                ExoticMlpType::Symplectic {
                    num_layers: args.symplectic_layers,
                    dt: args.symplectic_dt,
                }
            }
            other => return Err(error(format!("unsupported --mlp-type {other:?}"))),
        };
        cfg.cayley_rotor_rank = args.cayley_rank;
        cfg.ldr_proj_rank = args.ldr_rank;
        cfg.wy_precond_rank = args.wy_rank;
        cfg.tropical_attn_topk = args.tropical_topk;
        if let Some(vocab) = args.image_vocab {
            cfg.vocab_image = vocab as usize;
        }
        cfg.bos_token = cfg.vocab_text as u32;
        cfg.sep_image_token = cfg.bos_token + 1;
        cfg.eos_token = cfg.bos_token + 2;
        let mut m = ImageTransformer::from_config(cfg);
        m.init_random(args.seed);
        m.conditioning = tok
            .as_ref()
            .map(conditioning::identity)
            .transpose()?
            .unwrap_or(Conditioning::Unconditional);
        let base_lr = args.lr.unwrap_or(3e-4);
        let schedule = if args.lr_schedule == "cosine" {
            LrSchedule::Cosine {
                base_lr,
                min_lr: args.min_lr,
                warmup_steps: args.warmup_steps,
                total_steps: args.total_steps.unwrap_or(args.steps as u64),
            }
        } else {
            LrSchedule::Constant
        };
        let opt_kind = OptimizerKind::from_cli(&args.optimizer)
            .ok_or_else(|| error(format!("unsupported --optimizer {:?}", args.optimizer)))?;
        let o = AdamW::with_schedule_and_kind(
            &m,
            AdamWConfig {
                lr: base_lr,
                ..Default::default()
            },
            schedule,
            opt_kind,
        );
        (m, o, tok)
    };
    if args.resume.is_some() {
        let opt_kind = OptimizerKind::from_cli(&args.optimizer)
            .ok_or_else(|| error(format!("unsupported --optimizer {:?}", args.optimizer)))?;
        opt.kind = opt_kind;
        if let Some(lr) = args.lr {
            opt.config.lr = lr;
            if let LrSchedule::Cosine { ref mut base_lr, .. } = opt.schedule {
                *base_lr = lr;
            }
        }
        if args.lr_schedule == "cosine" && matches!(opt.schedule, LrSchedule::Constant) {
            opt.schedule = LrSchedule::Cosine {
                base_lr: opt.config.lr,
                min_lr: args.min_lr,
                warmup_steps: args.warmup_steps,
                total_steps: args.total_steps.unwrap_or(opt.step + args.steps as u64),
            };
        }
    }
    // Explicit run settings let a resumed job preserve data order; changing these
    // settings requires starting a new run rather than silently replaying samples.
    use sha2::{Digest, Sha256};
    let manifest_sha256 = format!("{:x}", Sha256::digest(std::fs::read(&args.manifest)?));
    let mut settings = serde_json::json!({"seed":args.seed,"accumulate":args.accumulate,
        "manifest":std::fs::canonicalize(&args.manifest)?,"manifest_sha256":manifest_sha256,"clip_norm":args.clip_norm});
    if let Some(obj) = settings.as_object_mut() {
        if args.cfg_drop_prob > 0.0 {
            obj.insert("cfg_drop_prob".into(), serde_json::json!(args.cfg_drop_prob));
        }
        if args.hflip_prob > 0.0 {
            obj.insert("hflip_prob".into(), serde_json::json!(args.hflip_prob));
        }
    }
    if let Some(path) = &args.resume {
        let run_path = path.with_extension("run.json");
        if run_path.exists() {
            let old: serde_json::Value =
                serde_json::from_slice(&std::fs::read(run_path)?).map_err(error)?;
            if old != settings {
                return Err(error(
                    "resume settings differ (seed, accumulation, manifest or clipping)",
                ));
            }
        } else {
            eprintln!("[img_train] legacy checkpoint has no run settings; data order cannot be recovered exactly");
        }
        eprintln!(
            "[img_train] resumed optimizer at step {}; lr={}",
            opt.step, opt.config.lr
        );
    }
    let data = examples(&args.manifest, &model, tok.as_ref())?;
    if data.is_empty() {
        return Err(error("empty manifest"));
    }
    let val = args
        .validation
        .as_ref()
        .map(|p| examples(p, &model, tok.as_ref()))
        .transpose()?;
    let exact_hflip_count = data.iter().filter(|d| d.image_tokens_hflip.is_some()).count();
    eprintln!(
        "[img_train] params={} examples={} accumulate={} optimizer={:?} rope_2d={} mlp={:?} cayley={} ldr={} wy={} tropical_topk={} cfg_drop={:.2} hflip={:.2} (exact={}/{}) parameter/gradient/Adam={:.2} GiB",
        model.param_count(),
        data.len(),
        args.accumulate,
        opt.kind,
        model.config.use_rope_2d,
        model.config.mlp_type,
        model.config.cayley_rotor_rank,
        model.config.ldr_proj_rank,
        model.config.wy_precond_rank,
        model.config.tropical_attn_topk,
        args.cfg_drop_prob,
        args.hflip_prob,
        exact_hflip_count,
        data.len(),
        model.param_count() as f64 * 16.0 / 1073741824.0
    );
    if let Some(v) = &val {
        evaluate(&model, v, args.eval_limit)?;
    }
    let mut grad = Gradients::zeros_for(&model);
    let mut order: Vec<usize> = (0..data.len()).collect();
    let mut epoch_cached = None;
    let start = Instant::now();
    for local in 0..args.steps {
        grad.zero_inplace();
        let mut loss = 0.0;
        for micro in 0..args.accumulate {
            let sample = opt
                .step
                .checked_mul(args.accumulate as u64)
                .and_then(|x| x.checked_add(micro as u64))
                .ok_or_else(|| error("sample counter overflow"))?;
            let epoch = sample / data.len() as u64;
            if epoch_cached != Some(epoch) {
                order.iter_mut().enumerate().for_each(|(i, x)| *x = i);
                order.shuffle(&mut rand::rngs::StdRng::seed_from_u64(
                    args.seed.wrapping_add(epoch),
                ));
                epoch_cached = Some(epoch);
            }
            let item = &data[order[(sample % data.len() as u64) as usize]];
            let drop_cond = args.cfg_drop_prob > 0.0
                && sample_unit(args.seed, sample, 0xCF60_0001) < args.cfg_drop_prob;
            let do_hflip = args.hflip_prob > 0.0
                && sample_unit(args.seed, sample, 0x4F11_0002) < args.hflip_prob;
            let batch = if drop_cond || do_hflip {
                let text_tokens = if drop_cond {
                    Vec::new()
                } else {
                    item.example.text_tokens.clone()
                };
                let image_tokens = if do_hflip {
                    if let Some(ref pre) = item.image_tokens_hflip {
                        pre.clone()
                    } else {
                        hflip_token_grid(
                            &item.example.image_tokens,
                            model.config.image_grid_h,
                            model.config.image_grid_w,
                        )?
                    }
                } else {
                    item.example.image_tokens.clone()
                };
                assemble_batch(
                    &model.config,
                    &TrainExample {
                        text_tokens,
                        image_tokens,
                    },
                )?
            } else {
                assemble_batch(&model.config, &item.example)?
            };
            let cache = forward_train(&model, &batch.token_ids)?;
            loss += backward(&model, &cache, &batch.predict_at, &batch.targets, &mut grad)?;
        }
        let norm = grad.average_and_clip(args.accumulate, args.clip_norm)?;
        if !loss.is_finite() {
            return Err(error("non-finite loss"));
        }
        opt.step(&mut model, &grad);
        if local == 0 || (local + 1) % args.log_every == 0 {
            eprintln!(
                "[img_train] step={} lr={:.2e} CE={:.4} grad_norm={:.3} elapsed={:.1}s seconds/example={:.4}",
                opt.step,
                opt.config.lr,
                loss / args.accumulate as f32,
                norm,
                start.elapsed().as_secs_f64(),
                start.elapsed().as_secs_f64() / ((local + 1) * args.accumulate) as f64
            );
        }
        if opt.step % args.eval_every as u64 == 0 {
            if let Some(v) = &val {
                evaluate(&model, v, args.eval_limit)?;
            }
        }
        if (local + 1) % args.save_every == 0 || local + 1 == args.steps {
            save_with_optimizer(&model, &opt, &args.out)?;
            std::fs::write(
                args.out.with_extension("run.json"),
                serde_json::to_vec_pretty(&settings).map_err(error)?,
            )?;
        }
    }
    Ok(())
}
