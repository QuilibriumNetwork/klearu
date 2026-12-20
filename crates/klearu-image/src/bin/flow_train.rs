//! flow_train — train a continuous-latent Rectified-Flow Image Transformer on CPU.
//!
//! Usage (packed continuous VAE latents + CLIP-L embeddings):
//!     flow_train \
//!         --dataset train_latents.safetensors \
//!         --validation val_latents.safetensors \
//!         --preset pilot \
//!         --batch-size 4 --accumulate 2 \
//!         --steps 5000 --lr 3e-4 --warmup-steps 200 \
//!         --cfg-drop-prob 0.1 --hflip-prob 0.5 --ema-decay 0.995 \
//!         --out flow_pilot.safetensors
//!
//! Instant CPU smoke / overfit test (no external dataset required):
//!     flow_train --synthetic 32 --hidden-size 64 --num-layers 2 --num-heads 4 \
//!         --mlp-intermediate 128 --text-dim 32 --latent-h 4 --latent-w 4 \
//!         --batch-size 4 --steps 100 --out /tmp/flow_smoke.safetensors

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

use klearu_image::error::{ImageGenError, Result as ImgResult};
use klearu_image::flow::backward::{
    build_rectified_flow_targets, flow_backward, flow_forward_train,
    sample_logit_normal_timesteps, sample_standard_normal,
};
use klearu_image::flow::checkpoint::{
    load_flow_with_optimizer, save_flow_with_optimizer, FlowDataset,
};
use klearu_image::flow::model::{ExoticMlpType, FlowConfig, FlowImageTransformer};
use klearu_image::flow::optim::{FlowAdamW, FlowAdamWConfig, FlowEma, FlowGradients};
use klearu_image::optim::LrSchedule;

struct Args {
    dataset: Option<PathBuf>,
    validation: Option<PathBuf>,
    synthetic: Option<usize>,
    synthetic_l_text: usize,
    synthetic_with_ref: bool,
    dump_synthetic: Option<PathBuf>,
    preset: String,
    hidden_size: Option<usize>,
    num_layers: Option<usize>,
    num_heads: Option<usize>,
    mlp_intermediate: Option<usize>,
    patch_size: Option<usize>,
    latent_h: Option<usize>,
    latent_w: Option<usize>,
    latent_channels: Option<usize>,
    text_dim: Option<usize>,
    mlp_type: String,
    etf_bases: usize,
    etf_topk: usize,
    symplectic_layers: usize,
    symplectic_dt: f32,
    cayley_rank: usize,
    ldr_rank: usize,
    wy_rank: usize,
    tropical_topk: usize,
    batch_size: usize,
    accumulate: usize,
    steps: u64,
    lr: f32,
    min_lr: f32,
    warmup_steps: u64,
    weight_decay: f32,
    clip_norm: f32,
    cfg_drop_prob: f32,
    hflip_prob: f32,
    ema_decay: f32,
    log_every: u64,
    eval_every: u64,
    save_every: u64,
    seed: u64,
    resume: Option<PathBuf>,
    out: PathBuf,
}

fn parse_args() -> Result<Args, String> {
    let raw: Vec<String> = std::env::args().collect();
    let mut a = Args {
        dataset: None,
        validation: None,
        synthetic: None,
        synthetic_l_text: 8,
        synthetic_with_ref: false,
        dump_synthetic: None,
        preset: "pilot".into(),
        hidden_size: None,
        num_layers: None,
        num_heads: None,
        mlp_intermediate: None,
        patch_size: None,
        latent_h: None,
        latent_w: None,
        latent_channels: None,
        text_dim: None,
        mlp_type: "swiglu".into(),
        etf_bases: 8,
        etf_topk: 0,
        symplectic_layers: 4,
        symplectic_dt: 0.25,
        cayley_rank: 0,
        ldr_rank: 0,
        wy_rank: 0,
        tropical_topk: 0,
        batch_size: 4,
        accumulate: 1,
        steps: 1000,
        lr: 3e-4,
        min_lr: 3e-5,
        warmup_steps: 100,
        weight_decay: 0.01,
        clip_norm: 1.0,
        cfg_drop_prob: 0.1,
        hflip_prob: 0.5,
        ema_decay: 0.995,
        log_every: 10,
        eval_every: 100,
        save_every: 500,
        seed: 42,
        resume: None,
        out: PathBuf::from("flow_model.safetensors"),
    };
    let mut i = 1;
    while i < raw.len() {
        let flag = raw[i].as_str();
        let next = |idx: &mut usize| -> Result<String, String> {
            *idx += 1;
            raw.get(*idx)
                .cloned()
                .ok_or_else(|| format!("flag {flag} expects a value"))
        };
        match flag {
            "--dataset" => a.dataset = Some(PathBuf::from(next(&mut i)?)),
            "--validation" => a.validation = Some(PathBuf::from(next(&mut i)?)),
            "--synthetic" => a.synthetic = Some(next(&mut i)?.parse().map_err(|e| format!("{e}"))?),
            "--synthetic-l-text" => a.synthetic_l_text = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--synthetic-with-ref" => a.synthetic_with_ref = true,
            "--dump-synthetic" => a.dump_synthetic = Some(PathBuf::from(next(&mut i)?)),
            "--preset" => a.preset = next(&mut i)?,
            "--hidden-size" => a.hidden_size = Some(next(&mut i)?.parse().map_err(|e| format!("{e}"))?),
            "--num-layers" => a.num_layers = Some(next(&mut i)?.parse().map_err(|e| format!("{e}"))?),
            "--num-heads" => a.num_heads = Some(next(&mut i)?.parse().map_err(|e| format!("{e}"))?),
            "--mlp-intermediate" => a.mlp_intermediate = Some(next(&mut i)?.parse().map_err(|e| format!("{e}"))?),
            "--patch-size" => a.patch_size = Some(next(&mut i)?.parse().map_err(|e| format!("{e}"))?),
            "--latent-h" => a.latent_h = Some(next(&mut i)?.parse().map_err(|e| format!("{e}"))?),
            "--latent-w" => a.latent_w = Some(next(&mut i)?.parse().map_err(|e| format!("{e}"))?),
            "--latent-channels" => a.latent_channels = Some(next(&mut i)?.parse().map_err(|e| format!("{e}"))?),
            "--text-dim" => a.text_dim = Some(next(&mut i)?.parse().map_err(|e| format!("{e}"))?),
            "--mlp-type" => a.mlp_type = next(&mut i)?,
            "--etf-bases" => a.etf_bases = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--etf-topk" => a.etf_topk = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--symplectic-layers" => a.symplectic_layers = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--symplectic-dt" => a.symplectic_dt = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--cayley-rank" => a.cayley_rank = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--ldr-rank" => a.ldr_rank = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--wy-rank" => a.wy_rank = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--tropical-topk" => a.tropical_topk = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--batch-size" => a.batch_size = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--accumulate" => a.accumulate = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--steps" => a.steps = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--lr" => a.lr = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--min-lr" => a.min_lr = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--warmup-steps" => a.warmup_steps = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--weight-decay" => a.weight_decay = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--clip-norm" => a.clip_norm = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--cfg-drop-prob" => a.cfg_drop_prob = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--hflip-prob" => a.hflip_prob = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--ema-decay" => a.ema_decay = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--log-every" => a.log_every = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--eval-every" => a.eval_every = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--save-every" => a.save_every = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--seed" => a.seed = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--resume" => a.resume = Some(PathBuf::from(next(&mut i)?)),
            "--out" => a.out = PathBuf::from(next(&mut i)?),
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag: {other:?}")),
        }
        i += 1;
    }
    if a.dataset.is_none() && a.synthetic.is_none() {
        return Err("either --dataset FILE or --synthetic N is required".into());
    }
    if a.batch_size == 0 || a.accumulate == 0 {
        return Err("--batch-size and --accumulate must be >= 1".into());
    }
    Ok(a)
}

fn print_help() {
    eprintln!("flow_train — train FlowImageTransformer with Rectified Flow Matching on CPU");
    eprintln!();
    eprintln!("  --dataset FILE           packed FlowDataset .safetensors");
    eprintln!("  --validation FILE        optional validation FlowDataset .safetensors");
    eprintln!("  --synthetic N            generate synthetic N-example 4-class dataset");
    eprintln!("  --preset NAME            pilot | medium | baseline (default: pilot)");
    eprintln!("  --mlp-type NAME          swiglu | etf | symplectic (default: swiglu)");
    eprintln!("  --etf-bases N            orthonormal MUB bases for --mlp-type etf (default: 8)");
    eprintln!("  --etf-topk N             top-k active atoms cap for --mlp-type etf (default: 0 = dense)");
    eprintln!("  --symplectic-layers N    leapfrog layers per block for symplectic MLP (default: 4)");
    eprintln!("  --symplectic-dt F        leapfrog step size dt for symplectic MLP (default: 0.25)");
    eprintln!("  --cayley-rank N          non-Abelian SO(d) Cayley rotor half-rank (default: 0 = off)");
    eprintln!("  --ldr-rank N             LDR FFT attention o_proj displacement rank (default: 0 = dense)");
    eprintln!("  --wy-rank N              Compact WY outlier preconditioner rank (default: 0 = off)");
    eprintln!("  --tropical-topk N        tropical (max,+) attention candidate top-k (default: 0 = dense)");
    eprintln!("  --batch-size N           microbatch size (default: 4)");
    eprintln!("  --accumulate N           microbatches per optimizer step (default: 1)");
    eprintln!("  --steps N                total optimizer steps (default: 1000)");
    eprintln!("  --lr F                   peak learning rate (default: 3e-4)");
    eprintln!("  --min-lr F               cosine decay floor (default: 3e-5)");
    eprintln!("  --warmup-steps N         linear warmup steps (default: 100)");
    eprintln!("  --weight-decay F         decoupled AdamW weight decay (default: 0.01)");
    eprintln!("  --clip-norm F            global grad clip norm (default: 1.0)");
    eprintln!("  --cfg-drop-prob F        CFG conditioning dropout prob (default: 0.1)");
    eprintln!("  --hflip-prob F           random horizontal flip prob (default: 0.5)");
    eprintln!("  --ema-decay F            EMA decay (0 disables EMA, default: 0.995)");
    eprintln!("  --resume FILE            resume checkpoint (+ .optim.safetensors)");
    eprintln!("  --out FILE               output checkpoint path (default: flow_model.safetensors)");
}

fn build_config(args: &Args) -> ImgResult<FlowConfig> {
    let mut cfg = match args.preset.as_str() {
        "pilot" => FlowConfig::pilot(),
        "medium" => FlowConfig::medium(),
        "baseline" => FlowConfig::baseline(),
        other => {
            return Err(ImageGenError::Config(format!(
                "unknown preset {other:?} (expected pilot|medium|baseline)"
            )))
        }
    };
    if let Some(v) = args.hidden_size {
        cfg.hidden_size = v;
    }
    if let Some(v) = args.num_layers {
        cfg.num_layers = v;
    }
    if let Some(v) = args.num_heads {
        cfg.num_heads = v;
    }
    if let Some(v) = args.mlp_intermediate {
        cfg.mlp_intermediate = v;
    }
    if let Some(v) = args.patch_size {
        cfg.patch_size = v;
    }
    if let Some(v) = args.latent_h {
        cfg.latent_h = v;
    }
    if let Some(v) = args.latent_w {
        cfg.latent_w = v;
    }
    if let Some(v) = args.latent_channels {
        cfg.latent_channels = v;
    }
    if let Some(v) = args.text_dim {
        cfg.text_dim = v;
    }
    cfg.mlp_type = match args.mlp_type.as_str() {
        "swiglu" => ExoticMlpType::SwiGlu,
        "etf" => ExoticMlpType::ZeroWeightEtf {
            num_bases: args.etf_bases,
            top_k: args.etf_topk,
        },
        "symplectic" => ExoticMlpType::Symplectic {
            num_layers: args.symplectic_layers,
            dt: args.symplectic_dt,
        },
        other => {
            return Err(ImageGenError::Config(format!(
                "unknown --mlp-type {other:?} (expected swiglu|etf|symplectic)"
            )))
        }
    };
    cfg.cayley_rotor_rank = args.cayley_rank;
    cfg.ldr_proj_rank = args.ldr_rank;
    cfg.wy_precond_rank = args.wy_rank;
    cfg.tropical_attn_topk = args.tropical_topk;
    cfg.validate()?;
    Ok(cfg)
}

/// Evaluate Rectified-Flow MSE under 3 fixed-noise conditions:
///   (1) matched caption, (2) shuffled caption, (3) unconditional (null embed).
/// Comparing (2) - (1) directly measures caption sensitivity in flow MSE!
fn eval_validation(
    model: &FlowImageTransformer,
    val: &FlowDataset,
    batch_size: usize,
) -> ImgResult<(f32, f32, f32)> {
    let n = val.num_examples.min(32);
    if n == 0 {
        return Ok((0.0, 0.0, 0.0));
    }
    let mut rng = rand::rngs::StdRng::seed_from_u64(0xE0A1_F100);
    let mut cond_sum = 0.0_f64;
    let mut shuf_sum = 0.0_f64;
    let mut uncond_sum = 0.0_f64;
    let mut count = 0_usize;

    let mut start = 0;
    while start < n {
        let end = (start + batch_size).min(n);
        let b = end - start;
        let idxs: Vec<usize> = (start..end).collect();
        let shuf_idxs: Vec<usize> = idxs.iter().map(|&idx| (idx + 1) % val.num_examples).collect();
        let no_flip = vec![false; b];

        let (x1, text_c, pool_c, ref_p) = val.gather_batch(&model.config, &idxs, &no_flip)?;
        let (_, text_s, pool_s, _) = val.gather_batch(&model.config, &shuf_idxs, &no_flip)?;

        let ts = sample_logit_normal_timesteps(b, &mut rng);
        let noise = sample_standard_normal(x1.len(), &mut rng);
        let (x_t, v_target) = build_rectified_flow_targets(&x1, &noise, &ts, b);

        let drop_false = vec![false; b];
        let drop_true = vec![true; b];

        let vc = model.forward(&x_t, &ts, &text_c, &pool_c, &drop_false, ref_p.as_deref(), b, val.l_text)?;
        let vs = model.forward(&x_t, &ts, &text_s, &pool_s, &drop_false, ref_p.as_deref(), b, val.l_text)?;
        let vu = model.forward(&x_t, &ts, &text_c, &pool_c, &drop_true, ref_p.as_deref(), b, val.l_text)?;

        let mse = |pred: &[f32]| -> f64 {
            pred.iter()
                .zip(v_target.iter())
                .map(|(&p, &t)| ((p - t) as f64).powi(2))
                .sum::<f64>()
                / pred.len() as f64
        };
        cond_sum += mse(&vc) * b as f64;
        shuf_sum += mse(&vs) * b as f64;
        uncond_sum += mse(&vu) * b as f64;
        count += b;
        start = end;
    }

    Ok((
        (cond_sum / count as f64) as f32,
        (shuf_sum / count as f64) as f32,
        (uncond_sum / count as f64) as f32,
    ))
}

fn run(args: Args) -> ImgResult<()> {
    let mut cfg = build_config(&args)?;

    // Load or build dataset.
    let dataset = if let Some(ref path) = args.dataset {
        eprintln!("[flow_train] loading dataset {} …", path.display());
        let ds = FlowDataset::load(path)?;
        // Align spatial / text dimensions with dataset when not explicitly overridden.
        if args.latent_channels.is_none() {
            cfg.latent_channels = ds.latent_channels;
        }
        if args.latent_h.is_none() {
            cfg.latent_h = ds.latent_h;
        }
        if args.latent_w.is_none() {
            cfg.latent_w = ds.latent_w;
        }
        if args.text_dim.is_none() {
            cfg.text_dim = ds.text_dim;
        }
        if ds.l_text > cfg.max_text_tokens {
            cfg.max_text_tokens = ds.l_text;
        }
        cfg.validate()?;
        ds
    } else {
        let n = args.synthetic.expect("checked in parse_args");
        eprintln!(
            "[flow_train] generating synthetic {n}-example 4-class dataset (latent={}x{}x{}, l_text={}, text_dim={})",
            cfg.latent_channels, cfg.latent_h, cfg.latent_w, args.synthetic_l_text, cfg.text_dim
        );
        let ds = FlowDataset::synthetic_classes(
            &cfg,
            n,
            args.synthetic_l_text,
            args.synthetic_with_ref,
            args.seed,
        );
        if let Some(ref dump) = args.dump_synthetic {
            ds.save(dump)?;
            eprintln!("[flow_train] saved synthetic dataset → {}", dump.display());
        }
        ds
    };

    let val_dataset = match &args.validation {
        Some(p) => Some(FlowDataset::load(p)?),
        None => None,
    };

    let opt_cfg = FlowAdamWConfig {
        lr: args.lr,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: args.weight_decay,
        clip_norm: args.clip_norm,
    };
    let schedule = LrSchedule::Cosine {
        base_lr: args.lr,
        min_lr: args.min_lr,
        warmup_steps: args.warmup_steps,
        total_steps: args.steps,
    };

    let (mut model, mut ema, mut opt) = if let Some(ref resume_path) = args.resume {
        eprintln!("[flow_train] resuming from {} …", resume_path.display());
        let (m, e, o) = load_flow_with_optimizer(resume_path, opt_cfg.clone(), schedule.clone())?;
        let e = e.or_else(|| {
            if args.ema_decay > 0.0 {
                Some(FlowEma::new(&m, args.ema_decay))
            } else {
                None
            }
        });
        (m, e, o)
    } else {
        let mut m = FlowImageTransformer::from_config(cfg)?;
        m.init_weights(args.seed);
        let e = if args.ema_decay > 0.0 {
            Some(FlowEma::new(&m, args.ema_decay))
        } else {
            None
        };
        let o = FlowAdamW::with_schedule(&m, opt_cfg, schedule);
        (m, e, o)
    };

    eprintln!(
        "[flow_train] model: {:.2}M params | {}L x {}d x {}H (dh={}) | mlp={:?} cayley={} ldr={} wy={} tropical={} | latent {}x{}x{} (p={}) | examples={} | eff_batch={}",
        model.param_count() as f64 / 1e6,
        model.config.num_layers,
        model.config.hidden_size,
        model.config.num_heads,
        model.config.head_dim(),
        model.config.mlp_type,
        model.config.cayley_rotor_rank,
        model.config.ldr_proj_rank,
        model.config.wy_precond_rank,
        model.config.tropical_attn_topk,
        model.config.latent_channels,
        model.config.latent_h,
        model.config.latent_w,
        model.config.patch_size,
        dataset.num_examples,
        args.batch_size * args.accumulate,
    );

    let mut grad = FlowGradients::zeros_for(&model);
    let mut rng = rand::rngs::StdRng::seed_from_u64(args.seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut order: Vec<usize> = (0..dataset.num_examples).collect();
    order.shuffle(&mut rng);
    let mut cursor = 0_usize;

    let mut next_indices = |k: usize, rng: &mut rand::rngs::StdRng| -> Vec<usize> {
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            if cursor >= order.len() {
                order.shuffle(rng);
                cursor = 0;
            }
            out.push(order[cursor]);
            cursor += 1;
        }
        out
    };

    let start_step = opt.step;
    let t_start = Instant::now();
    let mut running_loss = 0.0_f64;
    let mut running_steps = 0_u64;

    while opt.step < args.steps {
        let step_t0 = Instant::now();
        grad.zero_inplace();
        let mut step_loss = 0.0_f32;

        for _ in 0..args.accumulate {
            let idxs = next_indices(args.batch_size, &mut rng);
            let hflips: Vec<bool> = (0..args.batch_size)
                .map(|_| rng.gen::<f32>() < args.hflip_prob)
                .collect();
            let drop_mask: Vec<bool> = (0..args.batch_size)
                .map(|_| rng.gen::<f32>() < args.cfg_drop_prob)
                .collect();

            let (x1_clean, text_cond, pooled_cond, ref_latents) =
                dataset.gather_batch(&model.config, &idxs, &hflips)?;

            let timesteps = sample_logit_normal_timesteps(args.batch_size, &mut rng);
            let x0_noise = sample_standard_normal(x1_clean.len(), &mut rng);
            let (x_t, v_target) =
                build_rectified_flow_targets(&x1_clean, &x0_noise, &timesteps, args.batch_size);

            let cache = flow_forward_train(
                &model,
                &x_t,
                &timesteps,
                &text_cond,
                &pooled_cond,
                &drop_mask,
                ref_latents.as_deref(),
                args.batch_size,
                dataset.l_text,
            )?;
            let mb_loss = flow_backward(
                &model,
                &cache,
                &x_t,
                &text_cond,
                &pooled_cond,
                &drop_mask,
                ref_latents.as_deref(),
                &v_target,
                &mut grad,
            )?;
            step_loss += mb_loss / args.accumulate as f32;
        }

        let grad_norm = grad.average_and_clip(args.accumulate as f32, opt.config.clip_norm);
        opt.step(&mut model, &grad);
        if let Some(ref mut e) = ema {
            e.update(&model);
        }

        running_loss += step_loss as f64;
        running_steps += 1;

        let step = opt.step;
        if step == start_step + 1 || step % args.log_every == 0 || step == args.steps {
            let avg_loss = running_loss / running_steps as f64;
            let ex_per_step = (args.batch_size * args.accumulate) as f32;
            let sec_per_ex = step_t0.elapsed().as_secs_f32() / ex_per_step;
            eprintln!(
                "[flow_train] step {step:>5}/{} | mse={step_loss:.4} (avg={avg_loss:.4}) | grad_norm={grad_norm:.3} | lr={:.2e} | {:.3}s/ex | elapsed={:.1}s",
                args.steps,
                opt.config.lr,
                sec_per_ex,
                t_start.elapsed().as_secs_f32(),
            );
            running_loss = 0.0;
            running_steps = 0;
        }

        if args.eval_every > 0 && step % args.eval_every == 0 {
            if let Some(ref val) = val_dataset {
                let eval_model = ema.as_ref().map_or(&model, |e| &e.shadow);
                let (vc, vs, vu) = eval_validation(eval_model, val, args.batch_size)?;
                eprintln!(
                    "[flow_train]   val @ step {step}: cond_mse={vc:.4} | shuf_mse={vs:.4} (Δ={:+.4}) | uncond_mse={vu:.4}",
                    vs - vc
                );
            }
        }

        if args.save_every > 0 && step % args.save_every == 0 && step < args.steps {
            save_flow_with_optimizer(&model, ema.as_ref(), &opt, &args.out)?;
            eprintln!("[flow_train]   saved checkpoint → {}", args.out.display());
        }
    }

    save_flow_with_optimizer(&model, ema.as_ref(), &opt, &args.out)?;
    eprintln!(
        "[flow_train] done ({} steps in {:.1}s) → {}",
        opt.step,
        t_start.elapsed().as_secs_f32(),
        args.out.display()
    );
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            print_help();
            return ExitCode::from(2);
        }
    };
    if let Err(e) = run(args) {
        eprintln!("[flow_train] error: {e}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}
