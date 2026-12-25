//! flow_train — train a continuous-latent Rectified-Flow / MeanFlow Image Transformer on CPU or Apple Silicon Metal GPU (`--gpu`).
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

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use safetensors::{Dtype, SafeTensors};

use klearu_image::error::{ImageGenError, Result as ImgResult};
use klearu_image::flow::backward::{
    build_rectified_flow_targets, flow_backward_with_aux, flow_forward_train,
    pair_noise_sinkhorn_ot, sample_logit_normal_timesteps, sample_standard_normal,
    FlowAuxConfig, FlowBatchInput,
};
use klearu_image::flow::checkpoint::{
    load_flow_with_optimizer, save_flow_with_optimizer, FlowDataset,
};
use klearu_image::flow::meanflow::{
    meanflow_backward_step_with_adapter, sample_r_t_batch, span_adapter_path_for, MeanFlowAnchor,
    MeanFlowConfig, SpanModulationAdamW, SpanModulationAdapter, SpanModulationGrads,
};
use klearu_image::flow::model::{ExoticMlpType, FlowConfig, FlowImageTransformer};
use klearu_image::flow::optim::{FlowAdamW, FlowAdamWConfig, FlowEma, FlowGradients};
#[cfg(feature = "metal")]
use klearu_image::gpu_train::{
    MetalFlowTransformerTrainer, MetalOptimizerConfig, MetalOptimizerKind,
};
use klearu_image::optim::{LrSchedule, OptimizerKind};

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
    ph_layers: usize,
    ph_skew_rank: usize,
    ph_diss_rank: usize,
    ph_dt: f32,
    cayley_rank: usize,
    ldr_rank: usize,
    wy_rank: usize,
    tropical_topk: usize,
    optimizer: String,
    gpu: bool,
    meanflow: bool,
    meanflow_flow_ratio: f32,
    meanflow_adaptive_p: f32,
    meanflow_anchor: String,
    meanflow_span_adapter: bool,
    sinkhorn_ot: f32,
    sigreg_weight: f32,
    repa_weight: f32,
    repa_layer: Option<usize>,
    repa_targets: Option<PathBuf>,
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
        ph_layers: 3,
        ph_skew_rank: 8,
        ph_diss_rank: 8,
        ph_dt: 0.25,
        cayley_rank: 0,
        ldr_rank: 0,
        wy_rank: 0,
        tropical_topk: 0,
        optimizer: "adamw".into(),
        gpu: false,
        meanflow: false,
        meanflow_flow_ratio: 0.25,
        meanflow_adaptive_p: 1.0,
        meanflow_anchor: "forward".into(),
        meanflow_span_adapter: false,
        sinkhorn_ot: 0.0,
        sigreg_weight: 0.0,
        repa_weight: 0.0,
        repa_layer: None,
        repa_targets: None,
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
            "--ph-layers" => a.ph_layers = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--ph-skew-rank" => a.ph_skew_rank = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--ph-diss-rank" => a.ph_diss_rank = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--ph-dt" => a.ph_dt = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--cayley-rank" => a.cayley_rank = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--ldr-rank" => a.ldr_rank = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--wy-rank" => a.wy_rank = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--tropical-topk" => a.tropical_topk = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--optimizer" => a.optimizer = next(&mut i)?,
            "--gpu" => a.gpu = true,
            "--meanflow" => a.meanflow = true,
            "--meanflow-flow-ratio" => a.meanflow_flow_ratio = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--meanflow-adaptive-p" => a.meanflow_adaptive_p = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--meanflow-anchor" => a.meanflow_anchor = next(&mut i)?,
            "--meanflow-span-adapter" => a.meanflow_span_adapter = true,
            "--sinkhorn-ot" => a.sinkhorn_ot = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--sigreg-weight" => a.sigreg_weight = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--repa-weight" => a.repa_weight = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--repa-layer" => a.repa_layer = Some(next(&mut i)?.parse().map_err(|e| format!("{e}"))?),
            "--repa-targets" => a.repa_targets = Some(PathBuf::from(next(&mut i)?)),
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
    if OptimizerKind::from_cli(&a.optimizer).is_none() {
        return Err(format!(
            "unknown --optimizer {:?} (expected adamw|muon|zolotarev-muon)",
            a.optimizer
        ));
    }
    if a.sinkhorn_ot < 0.0 || !a.sinkhorn_ot.is_finite() {
        return Err("--sinkhorn-ot must be finite and >= 0.0".into());
    }
    if a.sigreg_weight < 0.0 || !a.sigreg_weight.is_finite() {
        return Err("--sigreg-weight must be finite and >= 0.0".into());
    }
    if a.repa_weight < 0.0 || !a.repa_weight.is_finite() {
        return Err("--repa-weight must be finite and >= 0.0".into());
    }
    match a.meanflow_anchor.to_ascii_lowercase().as_str() {
        "forward" | "backward" => {}
        other => {
            return Err(format!(
                "unknown --meanflow-anchor {other:?} (expected forward|backward)"
            ))
        }
    }
    if !a.meanflow_flow_ratio.is_finite()
        || a.meanflow_flow_ratio < 0.0
        || a.meanflow_flow_ratio > 1.0
    {
        return Err("--meanflow-flow-ratio must be in [0.0, 1.0]".into());
    }
    if !a.meanflow_adaptive_p.is_finite() || a.meanflow_adaptive_p < 0.0 {
        return Err("--meanflow-adaptive-p must be finite and >= 0.0".into());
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
    eprintln!("  --mlp-type NAME          swiglu | etf | symplectic | port-hamiltonian|ph (default: swiglu)");
    eprintln!("  --etf-bases N            orthonormal MUB bases for --mlp-type etf (default: 8)");
    eprintln!("  --etf-topk N             top-k active atoms cap for --mlp-type etf (default: 0 = dense)");
    eprintln!("  --symplectic-layers N    leapfrog layers per block for symplectic MLP (default: 4)");
    eprintln!("  --symplectic-dt F        leapfrog step size dt for symplectic MLP (default: 0.25)");
    eprintln!("  --ph-layers N            layers per block for port-hamiltonian MLP (default: 3)");
    eprintln!("  --ph-skew-rank N         skew-symmetric J half-rank for port-hamiltonian MLP (default: 8)");
    eprintln!("  --ph-diss-rank N         PSD dissipation R rank for port-hamiltonian MLP (default: 8)");
    eprintln!("  --ph-dt F                RK2 midpoint horizon dt for port-hamiltonian MLP (default: 0.25)");
    eprintln!("  --cayley-rank N          non-Abelian SO(d) Cayley rotor half-rank (default: 0 = off)");
    eprintln!("  --ldr-rank N             LDR FFT attention o_proj displacement rank (default: 0 = dense)");
    eprintln!("  --wy-rank N              Compact WY outlier preconditioner rank (default: 0 = off)");
    eprintln!("  --tropical-topk N        tropical (max,+) attention candidate top-k (default: 0 = dense)");
    eprintln!("  --optimizer NAME         adamw | muon | zolotarev-muon (default: adamw)");
    eprintln!("  --gpu                    run live Apple Silicon Metal GPU training (requires --features cli,metal)");
    eprintln!("  --meanflow               train with System M MeanFlow semigroup objective (1-NFE capable)");
    eprintln!("  --meanflow-flow-ratio F  probability of r == t RF boundary samples (default: 0.25)");
    eprintln!("  --meanflow-adaptive-p F  adaptive L2 loss weight exponent p (default: 1.0)");
    eprintln!("  --meanflow-anchor MODE   forward | backward MeanFlow PDE anchor (default: forward)");
    eprintln!("  --meanflow-span-adapter  attach & train SpanModulationAdapter (<out>.span_adapter.json)");
    eprintln!("  --sinkhorn-ot F          Log-Sinkhorn OT mini-batch coupling eps (default: 0.0 = off)");
    eprintln!("  --sigreg-weight F        SIGReg-ETF latent Gaussianity loss weight (default: 0.0 = off)");
    eprintln!("  --repa-weight F          REPA cosine alignment loss weight (default: 0.0 = off)");
    eprintln!("  --repa-layer N           0-indexed block for REPA alignment (default: num_layers / 2)");
    eprintln!("  --repa-targets FILE      optional frozen teacher embeddings .safetensors ([N, N_img, D])");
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
        "port-hamiltonian" | "ph" => ExoticMlpType::PortHamiltonian {
            num_layers: args.ph_layers,
            skew_rank: args.ph_skew_rank,
            diss_rank: args.ph_diss_rank,
            dt: args.ph_dt,
        },
        other => {
            return Err(ImageGenError::Config(format!(
                "unknown --mlp-type {other:?} (expected swiglu|etf|symplectic|port-hamiltonian|ph)"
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

struct RepaTeacherTable {
    num_examples: usize,
    n_img: usize,
    teacher_dim: usize,
    data: Vec<f32>,
}

impl RepaTeacherTable {
    fn load(path: &Path, expected_n: usize, expected_n_img: usize, max_dim: usize) -> ImgResult<Self> {
        let bytes = std::fs::read(path)?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| ImageGenError::Unsupported(format!("repa_targets deserialize: {e}")))?;
        let view = st
            .tensor("repa_targets")
            .or_else(|_| {
                let names = st.names();
                let first = names.first().copied().ok_or(safetensors::SafeTensorError::InvalidHeader)?;
                st.tensor(first)
            })
            .map_err(|e| ImageGenError::Config(format!("repa_targets missing tensor: {e}")))?;
        let sh = view.shape();
        if sh.len() != 3 || sh[0] != expected_n || sh[1] != expected_n_img || sh[2] == 0 || sh[2] > max_dim {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("[{expected_n}, {expected_n_img}, 1..={max_dim}]"),
                got: format!("{sh:?}"),
            });
        }
        let n_elem = sh[0] * sh[1] * sh[2];
        let raw = view.data();
        let data = match view.dtype() {
            Dtype::F32 => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<_>>(),
            Dtype::F16 => raw
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect::<Vec<_>>(),
            Dtype::BF16 => raw
                .chunks_exact(2)
                .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect::<Vec<_>>(),
            other => {
                return Err(ImageGenError::Unsupported(format!(
                    "repa_targets unsupported dtype {other:?}"
                )))
            }
        };
        if data.len() != n_elem {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("{n_elem} floats"),
                got: format!("{}", data.len()),
            });
        }
        Ok(Self {
            num_examples: sh[0],
            n_img: sh[1],
            teacher_dim: sh[2],
            data,
        })
    }

    fn gather(&self, cfg: &FlowConfig, indices: &[usize], hflips: &[bool]) -> Vec<f32> {
        let ph = cfg.patch_grid_h();
        let pw = cfg.patch_grid_w();
        let td = self.teacher_dim;
        let per_ex = self.n_img * td;
        let mut out = vec![0.0_f32; indices.len() * per_ex];
        for (b, (&idx, &flip)) in indices.iter().zip(hflips.iter()).enumerate() {
            debug_assert!(idx < self.num_examples);
            let src = &self.data[idx * per_ex..(idx + 1) * per_ex];
            let dst = &mut out[b * per_ex..(b + 1) * per_ex];
            if flip {
                for r in 0..ph {
                    for c in 0..pw {
                        let s_tok = r * pw + (pw - 1 - c);
                        let d_tok = r * pw + c;
                        dst[d_tok * td..(d_tok + 1) * td]
                            .copy_from_slice(&src[s_tok * td..(s_tok + 1) * td]);
                    }
                }
            } else {
                dst.copy_from_slice(src);
            }
        }
        out
    }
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

    let opt_kind = OptimizerKind::from_cli(&args.optimizer).ok_or_else(|| {
        ImageGenError::Config(format!(
            "unknown --optimizer {:?} (expected adamw|muon|zolotarev-muon)",
            args.optimizer
        ))
    })?;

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
        let (m, e, mut o) =
            load_flow_with_optimizer(resume_path, opt_cfg.clone(), schedule.clone())?;
        o.set_kind(opt_kind);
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
        let o = FlowAdamW::with_schedule_and_kind(&m, opt_cfg, schedule, opt_kind);
        (m, e, o)
    };

    let repa_layer = match args.repa_layer {
        Some(l) => {
            if l >= model.config.num_layers {
                return Err(ImageGenError::Config(format!(
                    "--repa-layer {l} out of range for num_layers={}",
                    model.config.num_layers
                )));
            }
            l
        }
        None => model.config.num_layers / 2,
    };
    let aux_cfg = FlowAuxConfig {
        sigreg_weight: args.sigreg_weight,
        repa_weight: args.repa_weight,
        repa_layer: if args.repa_weight > 0.0 {
            Some(repa_layer)
        } else {
            args.repa_layer
        },
    };
    let repa_table = match &args.repa_targets {
        Some(path) => {
            let tbl = RepaTeacherTable::load(
                path,
                dataset.num_examples,
                model.config.num_image_tokens(),
                model.config.hidden_size,
            )?;
            eprintln!(
                "[flow_train] loaded REPA teacher embeddings {} ([{}, {}, {}])",
                path.display(),
                tbl.num_examples,
                tbl.n_img,
                tbl.teacher_dim
            );
            Some(tbl)
        }
        None => {
            if args.repa_weight > 0.0 {
                let td = model.config.patch_dim().min(model.config.hidden_size);
                eprintln!(
                    "[flow_train] REPA enabled (weight={}, layer={repa_layer}): using clean target patch latents as frozen self-REPA targets (dim={td})",
                    args.repa_weight
                );
            }
            None
        }
    };

    let mf_anchor = match args.meanflow_anchor.to_ascii_lowercase().as_str() {
        "forward" => MeanFlowAnchor::ForwardStart,
        "backward" => MeanFlowAnchor::BackwardEnd,
        other => {
            return Err(ImageGenError::Config(format!(
                "unknown --meanflow-anchor {other:?} (expected forward|backward)"
            )))
        }
    };
    let mf_cfg = MeanFlowConfig {
        flow_ratio: args.meanflow_flow_ratio,
        adaptive_p: args.meanflow_adaptive_p,
        anchor: mf_anchor,
        ..Default::default()
    };
    if args.meanflow {
        mf_cfg.validate()?;
    }

    let mut span_state: Option<(
        SpanModulationAdapter,
        SpanModulationGrads,
        SpanModulationAdamW,
        Option<SpanModulationAdapter>,
    )> = if args.meanflow && args.meanflow_span_adapter {
        let ad = if let Some(ref resume_path) = args.resume {
            let sp = span_adapter_path_for(resume_path);
            if sp.exists() {
                eprintln!("[flow_train] loaded SpanModulationAdapter from {}", sp.display());
                SpanModulationAdapter::load_json(&sp)?
            } else {
                SpanModulationAdapter::new(model.config.patch_dim(), 4, 32, args.seed ^ 0xA11CE)
            }
        } else {
            SpanModulationAdapter::new(model.config.patch_dim(), 4, 32, args.seed ^ 0xA11CE)
        };
        let sg = SpanModulationGrads::zeros_for(&ad);
        let so = SpanModulationAdamW::new(&ad, opt.config.lr, args.weight_decay);
        let se = if ema.is_some() { Some(ad.clone()) } else { None };
        Some((ad, sg, so, se))
    } else {
        None
    };

    let has_aux = aux_cfg.sigreg_weight > 0.0 || aux_cfg.repa_weight > 0.0;

    #[cfg(not(feature = "metal"))]
    if args.gpu {
        return Err(ImageGenError::Unsupported(
            "--gpu requires Apple Silicon Metal support; rebuild with --features metal (e.g., --features cli,metal)".into(),
        ));
    }

    #[cfg(feature = "metal")]
    let mut gpu_trainer: Option<MetalFlowTransformerTrainer> = if args.gpu {
        if has_aux {
            return Err(ImageGenError::Unsupported(
                "--gpu does not yet support --sigreg-weight/--repa-weight auxiliary losses; omit them or run on CPU".into(),
            ));
        }
        if span_state.is_some() {
            return Err(ImageGenError::Unsupported(
                "--gpu does not yet support --meanflow-span-adapter; omit it or run on CPU".into(),
            ));
        }
        if args.synthetic_with_ref {
            return Err(ImageGenError::Unsupported(
                "--gpu does not yet support --synthetic-with-ref reference latents; run on CPU".into(),
            ));
        }
        let metal_kind = match opt_kind {
            OptimizerKind::AdamW => MetalOptimizerKind::AdamW,
            OptimizerKind::Muon | OptimizerKind::ZolotarevMuon => {
                MetalOptimizerKind::ZolotarevMuon
            }
        };
        let metal_opt = MetalOptimizerConfig {
            kind: metal_kind,
            lr: opt.config.lr,
            muon_lr: opt.config.lr,
            beta1: opt.config.beta1,
            beta2: opt.config.beta2,
            eps: opt.config.eps,
            weight_decay: opt.config.weight_decay,
            muon_momentum: opt.muon_momentum,
            muon_nesterov: true,
            zolotarev_r: opt.zolotarev_r,
            zolotarev_iters: opt.zolotarev_iters,
            clip_norm: opt.config.clip_norm,
        };
        let mut trainer = MetalFlowTransformerTrainer::from_model(&model, metal_opt)?;
        trainer.step_count = opt.step;
        Some(trainer)
    } else {
        None
    };

    eprintln!(
        "[flow_train] device={} | model: {:.2}M params | {}L x {}d x {}H (dh={}) | mlp={:?} cayley={} ldr={} wy={} tropical={} | opt={:?} meanflow={}({:?},fr={},p={},span={}) ot_eps={} sigreg={} repa={}@L{} | latent {}x{}x{} (p={}) | examples={} | eff_batch={}",
        if args.gpu { "metal-gpu" } else { "cpu" },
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
        opt.kind,
        args.meanflow,
        mf_cfg.anchor,
        mf_cfg.flow_ratio,
        mf_cfg.adaptive_p,
        span_state.is_some(),
        args.sinkhorn_ot,
        aux_cfg.sigreg_weight,
        aux_cfg.repa_weight,
        repa_layer,
        model.config.latent_channels,
        model.config.latent_h,
        model.config.latent_w,
        model.config.patch_size,
        dataset.num_examples,
        args.batch_size * args.accumulate,
    );

    let mut grad = (!args.gpu).then(|| FlowGradients::zeros_for(&model));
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

    let pd = model.config.patch_dim();
    let d_model = model.config.hidden_size;
    #[cfg(feature = "metal")]
    let mut gpu_dirty = false;

    while opt.step < args.steps {
        let step_t0 = Instant::now();
        let mut step_loss = 0.0_f32;
        let mut step_sigreg = 0.0_f32;
        let mut step_repa = 0.0_f32;
        let mut step_total = 0.0_f32;
        let mut step_mf_loss = 0.0_f32;
        let mut step_mf_span = 0.0_f32;
        let mut step_mf_jvp = 0.0_f32;
        let mut step_mf_rf = 0.0_f32;

        #[cfg(feature = "metal")]
        let gpu_grad_norm: Option<f32> = if let Some(ref mut trainer) = gpu_trainer {
            let next_step = opt.step + 1;
            let lr_now = if matches!(opt.schedule, LrSchedule::Constant) {
                opt.config.lr
            } else {
                opt.schedule.lr_at(next_step, opt.config.lr)
            };
            opt.config.lr = lr_now;
            trainer.set_lr(lr_now);

            let gn = if args.accumulate == 1 {
                let idxs = next_indices(args.batch_size, &mut rng);
                let hflips: Vec<bool> = (0..args.batch_size)
                    .map(|_| rng.gen::<f32>() < args.hflip_prob)
                    .collect();
                let drop_mask: Vec<bool> = (0..args.batch_size)
                    .map(|_| rng.gen::<f32>() < args.cfg_drop_prob)
                    .collect();
                let (x1_clean, text_cond, pooled_cond, ref_latents) =
                    dataset.gather_batch(&model.config, &idxs, &hflips)?;
                if ref_latents.is_some() {
                    return Err(ImageGenError::Unsupported(
                        "--gpu does not yet support datasets with in-context reference latents; run on CPU".into(),
                    ));
                }
                let x0_raw = sample_standard_normal(x1_clean.len(), &mut rng);
                let x0_noise = if args.sinkhorn_ot > 0.0 {
                    pair_noise_sinkhorn_ot(
                        &x1_clean,
                        &x0_raw,
                        args.batch_size,
                        args.sinkhorn_ot as f64,
                    )
                } else {
                    x0_raw
                };
                if args.meanflow {
                    let (r_batch, t_batch) = sample_r_t_batch(args.batch_size, &mut rng, &mf_cfg);
                    let (mf, gn) = trainer.train_step_meanflow_with_grad_norm(
                        &x1_clean,
                        &x0_noise,
                        &r_batch,
                        &t_batch,
                        &text_cond,
                        &pooled_cond,
                        &drop_mask,
                        args.batch_size,
                        dataset.l_text,
                        &mf_cfg,
                    )?;
                    step_loss = mf.raw_mse;
                    step_mf_loss = mf.loss;
                    step_mf_span = mf.mean_span;
                    step_mf_jvp = mf.jvp_rms;
                    step_mf_rf = mf.flow_fraction;
                    gn
                } else {
                    let timesteps = sample_logit_normal_timesteps(args.batch_size, &mut rng);
                    let (x_t, v_target) = build_rectified_flow_targets(
                        &x1_clean,
                        &x0_noise,
                        &timesteps,
                        args.batch_size,
                    );
                    let (mse, gn) = trainer.train_step_rectified_flow(
                        &x_t,
                        &timesteps,
                        &text_cond,
                        &pooled_cond,
                        &drop_mask,
                        &v_target,
                        args.batch_size,
                        dataset.l_text,
                    )?;
                    step_loss = mse;
                    gn
                }
            } else {
                trainer.zero_grads();
                let inv_acc = 1.0 / args.accumulate as f32;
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
                    if ref_latents.is_some() {
                        return Err(ImageGenError::Unsupported(
                            "--gpu does not yet support datasets with in-context reference latents; run on CPU".into(),
                        ));
                    }
                    let x0_raw = sample_standard_normal(x1_clean.len(), &mut rng);
                    let x0_noise = if args.sinkhorn_ot > 0.0 {
                        pair_noise_sinkhorn_ot(
                            &x1_clean,
                            &x0_raw,
                            args.batch_size,
                            args.sinkhorn_ot as f64,
                        )
                    } else {
                        x0_raw
                    };
                    if args.meanflow {
                        let (r_batch, t_batch) =
                            sample_r_t_batch(args.batch_size, &mut rng, &mf_cfg);
                        let mf = trainer.accumulate_meanflow(
                            &x1_clean,
                            &x0_noise,
                            &r_batch,
                            &t_batch,
                            &text_cond,
                            &pooled_cond,
                            &drop_mask,
                            args.batch_size,
                            dataset.l_text,
                            &mf_cfg,
                        )?;
                        step_loss += mf.raw_mse * inv_acc;
                        step_mf_loss += mf.loss * inv_acc;
                        step_mf_span += mf.mean_span * inv_acc;
                        step_mf_jvp += mf.jvp_rms * inv_acc;
                        step_mf_rf += mf.flow_fraction * inv_acc;
                    } else {
                        let timesteps = sample_logit_normal_timesteps(args.batch_size, &mut rng);
                        let (x_t, v_target) = build_rectified_flow_targets(
                            &x1_clean,
                            &x0_noise,
                            &timesteps,
                            args.batch_size,
                        );
                        let mse = trainer.accumulate_rectified_flow(
                            &x_t,
                            &timesteps,
                            &text_cond,
                            &pooled_cond,
                            &drop_mask,
                            &v_target,
                            args.batch_size,
                            dataset.l_text,
                        )?;
                        step_loss += mse * inv_acc;
                    }
                }
                trainer.finish_accumulated_step(args.accumulate as f32)
            };

            opt.step = trainer.step_count;
            gpu_dirty = true;
            if let Some(ref mut e) = ema {
                trainer.sync_to_model(&mut model);
                gpu_dirty = false;
                e.update(&model);
            }
            Some(gn)
        } else {
            None
        };

        #[cfg(not(feature = "metal"))]
        let gpu_grad_norm: Option<f32> = None;

        let grad_norm = if let Some(gn) = gpu_grad_norm {
            gn
        } else {
            let grad = grad.as_mut().expect("CPU FlowGradients allocated when !args.gpu");
            grad.zero_inplace();
            if let Some((_, ref mut sg, _, _)) = span_state {
                sg.zero();
            }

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

                let x0_raw = sample_standard_normal(x1_clean.len(), &mut rng);
                let x0_noise = if args.sinkhorn_ot > 0.0 {
                    pair_noise_sinkhorn_ot(
                        &x1_clean,
                        &x0_raw,
                        args.batch_size,
                        args.sinkhorn_ot as f64,
                    )
                } else {
                    x0_raw
                };
                let inv_acc = 1.0 / args.accumulate as f32;

                if args.meanflow {
                    let (r_batch, t_batch) = sample_r_t_batch(args.batch_size, &mut rng, &mf_cfg);
                    let input = FlowBatchInput {
                        x1_clean: &x1_clean,
                        text_cond: &text_cond,
                        pooled_cond: &pooled_cond,
                        drop_mask: &drop_mask,
                        ref_latents: ref_latents.as_deref(),
                        batch: args.batch_size,
                        l_text: dataset.l_text,
                    };
                    let mf = match span_state.as_mut() {
                        Some((ad, sg, _, _)) => meanflow_backward_step_with_adapter(
                            &model,
                            grad,
                            &input,
                            &x0_noise,
                            &r_batch,
                            &t_batch,
                            &mf_cfg,
                            Some(ad),
                            Some(sg),
                        )?,
                        None => meanflow_backward_step_with_adapter(
                            &model,
                            grad,
                            &input,
                            &x0_noise,
                            &r_batch,
                            &t_batch,
                            &mf_cfg,
                            None,
                            None,
                        )?,
                    };
                    step_loss += mf.raw_mse * inv_acc;
                    step_mf_loss += mf.loss * inv_acc;
                    step_mf_span += mf.mean_span * inv_acc;
                    step_mf_jvp += mf.jvp_rms * inv_acc;
                    step_mf_rf += mf.flow_fraction * inv_acc;
                } else {
                    let timesteps = sample_logit_normal_timesteps(args.batch_size, &mut rng);
                    let (x_t, v_target) =
                        build_rectified_flow_targets(&x1_clean, &x0_noise, &timesteps, args.batch_size);

                    let repa_owned: Option<Vec<f32>> = if aux_cfg.repa_weight > 0.0 {
                        if let Some(ref tbl) = repa_table {
                            Some(tbl.gather(&model.config, &idxs, &hflips))
                        } else if pd > d_model {
                            let n_tok = args.batch_size * model.config.num_image_tokens();
                            let mut proj = Vec::with_capacity(n_tok * d_model);
                            for tok in x1_clean.chunks_exact(pd) {
                                proj.extend_from_slice(&tok[..d_model]);
                            }
                            Some(proj)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let repa_slice: Option<&[f32]> = if aux_cfg.repa_weight > 0.0 {
                        if let Some(ref owned) = repa_owned {
                            Some(owned.as_slice())
                        } else {
                            Some(x1_clean.as_slice())
                        }
                    } else {
                        None
                    };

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
                    let mb = flow_backward_with_aux(
                        &model,
                        &cache,
                        &x_t,
                        &text_cond,
                        &pooled_cond,
                        &drop_mask,
                        ref_latents.as_deref(),
                        &v_target,
                        grad,
                        &aux_cfg,
                        repa_slice,
                    )?;
                    step_loss += mb.mse_loss * inv_acc;
                    step_sigreg += mb.sigreg_loss * inv_acc;
                    step_repa += mb.repa_loss * inv_acc;
                    step_total += mb.total_loss * inv_acc;
                }
            }

            let cpu_gn = grad.average_and_clip(args.accumulate as f32, opt.config.clip_norm);
            opt.step(&mut model, grad);
            if let Some((ref mut ad, ref mut sg, ref mut so, _)) = span_state {
                sg.average_and_clip(args.accumulate as f32, opt.config.clip_norm);
                so.set_lr(opt.config.lr);
                so.step(ad, sg, 1.0_f32);
            }
            if let Some(ref mut e) = ema {
                e.update(&model);
                if let Some((ref ad, _, _, Some(ref mut se))) = span_state {
                    let warmup = (1.0 + e.updates as f32) / (10.0 + e.updates as f32);
                    se.ema_update(ad, e.decay.min(warmup));
                }
            }
            cpu_gn
        };

        running_loss += step_loss as f64;
        running_steps += 1;

        let step = opt.step;
        if step == start_step + 1 || step % args.log_every == 0 || step == args.steps {
            let avg_loss = running_loss / running_steps as f64;
            let ex_per_step = (args.batch_size * args.accumulate) as f32;
            let sec_per_ex = step_t0.elapsed().as_secs_f32() / ex_per_step;
            if args.meanflow {
                eprintln!(
                    "[flow_train] step {step:>5}/{} | mf_loss={step_mf_loss:.4} mse={step_loss:.4} (avg={avg_loss:.4}) span={step_mf_span:.2} jvp={step_mf_jvp:.3} rf={:.0}% | grad_norm={grad_norm:.3} | lr={:.2e} | {:.3}s/ex | elapsed={:.1}s",
                    args.steps,
                    step_mf_rf * 100.0,
                    opt.config.lr,
                    sec_per_ex,
                    t_start.elapsed().as_secs_f32(),
                );
            } else if has_aux {
                eprintln!(
                    "[flow_train] step {step:>5}/{} | mse={step_loss:.4} (avg={avg_loss:.4}) sigreg={step_sigreg:.4} repa={step_repa:.4} total={step_total:.4} | grad_norm={grad_norm:.3} | lr={:.2e} | {:.3}s/ex | elapsed={:.1}s",
                    args.steps,
                    opt.config.lr,
                    sec_per_ex,
                    t_start.elapsed().as_secs_f32(),
                );
            } else {
                eprintln!(
                    "[flow_train] step {step:>5}/{} | mse={step_loss:.4} (avg={avg_loss:.4}) | grad_norm={grad_norm:.3} | lr={:.2e} | {:.3}s/ex | elapsed={:.1}s",
                    args.steps,
                    opt.config.lr,
                    sec_per_ex,
                    t_start.elapsed().as_secs_f32(),
                );
            }
            running_loss = 0.0;
            running_steps = 0;
        }

        if args.eval_every > 0 && step % args.eval_every == 0 {
            if let Some(ref val) = val_dataset {
                #[cfg(feature = "metal")]
                if gpu_dirty {
                    if let Some(ref trainer) = gpu_trainer {
                        trainer.sync_to_model(&mut model);
                        gpu_dirty = false;
                    }
                }
                let eval_model = ema.as_ref().map_or(&model, |e| &e.shadow);
                let (vc, vs, vu) = eval_validation(eval_model, val, args.batch_size)?;
                eprintln!(
                    "[flow_train]   val @ step {step}: cond_mse={vc:.4} | shuf_mse={vs:.4} (Δ={:+.4}) | uncond_mse={vu:.4}",
                    vs - vc
                );
            }
        }

        if args.save_every > 0 && step % args.save_every == 0 && step < args.steps {
            #[cfg(feature = "metal")]
            if gpu_dirty {
                if let Some(ref trainer) = gpu_trainer {
                    trainer.sync_to_model(&mut model);
                    gpu_dirty = false;
                }
            }
            save_flow_with_optimizer(&model, ema.as_ref(), &opt, &args.out)?;
            if let Some((ref ad, _, _, ref se)) = span_state {
                let sp = span_adapter_path_for(&args.out);
                se.as_ref().unwrap_or(ad).save_json(&sp)?;
            }
            eprintln!("[flow_train]   saved checkpoint → {}", args.out.display());
        }
    }

    #[cfg(feature = "metal")]
    if gpu_dirty {
        if let Some(ref trainer) = gpu_trainer {
            trainer.sync_to_model(&mut model);
        }
    }
    save_flow_with_optimizer(&model, ema.as_ref(), &opt, &args.out)?;
    if let Some((ref ad, _, _, ref se)) = span_state {
        let sp = span_adapter_path_for(&args.out);
        se.as_ref().unwrap_or(ad).save_json(&sp)?;
        eprintln!("[flow_train] saved SpanModulationAdapter → {}", sp.display());
    }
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
