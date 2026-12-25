//! flow_sample — sample images or continuous latents from a trained [`FlowImageTransformer`].
//!
//! Usage (end-to-end text-to-image with SD 1.5 CLIP-L + VAE on CPU):
//!     flow_sample \
//!         --checkpoint flow_pilot.safetensors \
//!         --sd-checkpoint sd-v1-5-pruned-emaonly.safetensors \
//!         --clip-tokenizer tokenizer/tokenizer.json \
//!         --prompt "a fluffy orange cat sitting by a sunny window" \
//!         --steps 20 --cfg-scale 4.0 --solver heun --seed 42 \
//!         --out cat.png
//!
//! Optional native in-context image editing (add `--ref-image input_128x128.png`):
//!     flow_sample --checkpoint flow_edit.safetensors --sd-checkpoint sd15.safetensors \
//!         --clip-tokenizer tokenizer/tokenizer.json --ref-image cat.png \
//!         --prompt "make the cat wear a tiny red hat" --out cat_hat.png
//!
//! Dataset-conditioning mode (no CLIP checkpoint needed; works with synthetic datasets):
//!     flow_sample --checkpoint flow_smoke.safetensors --dataset synth.safetensors \
//!         --dataset-idx 0 --latent-out sample_latent.safetensors

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use safetensors::{tensor::TensorView, Dtype};

use klearu_diffusion::config::CheckpointConfig;
use klearu_diffusion::image_io::{load_image_as_chw_f32, save_png};
use klearu_diffusion::text_encoder::CLIPTextModel;
use klearu_diffusion::tokenizer::{CLIPTokenizer, CLIP_EOS_ID};
use klearu_diffusion::vae::AutoencoderKL;
use klearu_diffusion::weight::SingleFileLoader;

use klearu_image::error::{ImageGenError, Result as ImgResult};
use klearu_image::flow::checkpoint::{load_flow_model, FlowDataset};
use klearu_image::flow::meanflow::{
    sample_meanflow_latents_with_adapter, span_adapter_path_for, MeanFlowAnchor,
    SpanModulationAdapter,
};
use klearu_image::flow::sample::{sample_flow_latents, FlowSampleConfig, OdeSolver};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Backend {
    Cpu,
    Metal,
    Cuda,
    Hip,
    Auto,
}

impl Backend {
    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "metal" => Ok(Self::Metal),
            "cuda" => Ok(Self::Cuda),
            "hip" | "rocm" => Ok(Self::Hip),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "unknown backend {other:?} (expected cpu|metal|cuda|hip|auto)"
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::Cuda => "cuda",
            Self::Hip => "hip",
            Self::Auto => "auto",
        }
    }
}

struct Args {
    checkpoint: PathBuf,
    use_ema: bool,
    sd_checkpoint: Option<PathBuf>,
    clip_tokenizer: Option<PathBuf>,
    prompt: Option<String>,
    dataset: Option<PathBuf>,
    dataset_idx: usize,
    ref_image: Option<PathBuf>,
    unconditional: bool,
    steps: usize,
    cfg_scale: f32,
    time_shift: f32,
    solver: OdeSolver,
    meanflow: bool,
    meanflow_anchor: MeanFlowAnchor,
    span_adapter: Option<PathBuf>,
    backend: Backend,
    wy_rank: Option<usize>,
    tropical_topk: Option<usize>,
    seed: u64,
    out: Option<PathBuf>,
    latent_out: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let raw: Vec<String> = std::env::args().collect();
    let mut a = Args {
        checkpoint: PathBuf::new(),
        use_ema: true,
        sd_checkpoint: None,
        clip_tokenizer: None,
        prompt: None,
        dataset: None,
        dataset_idx: 0,
        ref_image: None,
        unconditional: false,
        steps: 20,
        cfg_scale: 4.0,
        time_shift: 1.0,
        solver: OdeSolver::Heun,
        meanflow: false,
        meanflow_anchor: MeanFlowAnchor::ForwardStart,
        span_adapter: None,
        backend: Backend::Cpu,
        wy_rank: None,
        tropical_topk: None,
        seed: 42,
        out: None,
        latent_out: None,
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
            "--checkpoint" => a.checkpoint = PathBuf::from(next(&mut i)?),
            "--use-ema" => a.use_ema = true,
            "--no-ema" => a.use_ema = false,
            "--sd-checkpoint" => a.sd_checkpoint = Some(PathBuf::from(next(&mut i)?)),
            "--clip-tokenizer" => a.clip_tokenizer = Some(PathBuf::from(next(&mut i)?)),
            "--prompt" => a.prompt = Some(next(&mut i)?),
            "--dataset" => a.dataset = Some(PathBuf::from(next(&mut i)?)),
            "--dataset-idx" => a.dataset_idx = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--ref-image" => a.ref_image = Some(PathBuf::from(next(&mut i)?)),
            "--unconditional" => a.unconditional = true,
            "--steps" => a.steps = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--cfg-scale" => a.cfg_scale = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--time-shift" => a.time_shift = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--solver" => {
                a.solver = match next(&mut i)?.as_str() {
                    "euler" => OdeSolver::Euler,
                    "heun" => OdeSolver::Heun,
                    other => return Err(format!("unknown solver {other:?} (expected euler|heun)")),
                };
            }
            "--meanflow" => a.meanflow = true,
            "--meanflow-anchor" => {
                a.meanflow_anchor = match next(&mut i)?.to_ascii_lowercase().as_str() {
                    "forward" => MeanFlowAnchor::ForwardStart,
                    "backward" => MeanFlowAnchor::BackwardEnd,
                    other => {
                        return Err(format!(
                            "unknown --meanflow-anchor {other:?} (expected forward|backward)"
                        ))
                    }
                };
            }
            "--span-adapter" => a.span_adapter = Some(PathBuf::from(next(&mut i)?)),
            "--backend" => a.backend = Backend::parse(&next(&mut i)?)?,
            "--gpu" => a.backend = Backend::Auto,
            "--wy-rank" => a.wy_rank = Some(next(&mut i)?.parse().map_err(|e| format!("{e}"))?),
            "--tropical-topk" => a.tropical_topk = Some(next(&mut i)?.parse().map_err(|e| format!("{e}"))?),
            "--seed" => a.seed = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--out" => a.out = Some(PathBuf::from(next(&mut i)?)),
            "--latent-out" => a.latent_out = Some(PathBuf::from(next(&mut i)?)),
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag: {other:?}")),
        }
        i += 1;
    }
    if a.checkpoint.as_os_str().is_empty() {
        return Err("--checkpoint is required".into());
    }
    if a.out.is_none() && a.latent_out.is_none() {
        a.out = Some(PathBuf::from("flow_sample.png"));
    }
    if !a.unconditional && a.prompt.is_none() && a.dataset.is_none() {
        return Err("provide --prompt, --dataset, or --unconditional".into());
    }
    Ok(a)
}

fn print_help() {
    eprintln!("flow_sample — sample images/latents from FlowImageTransformer (CPU / CUDA / HIP)");
    eprintln!();
    eprintln!("  --checkpoint FILE       trained flow checkpoint .safetensors (required)");
    eprintln!("  --use-ema / --no-ema    prefer EMA shadow weights when present (default: --use-ema)");
    eprintln!("  --sd-checkpoint FILE    SD 1.5 single-file .safetensors for CLIP-L + VAE");
    eprintln!("  --clip-tokenizer PATH   CLIP tokenizer.json or dir with vocab.json+merges.txt");
    eprintln!("  --prompt TEXT           text prompt to encode via CLIP-L");
    eprintln!("  --dataset FILE          pre-encoded FlowDataset .safetensors (alternative to CLIP)");
    eprintln!("  --dataset-idx N         example index inside --dataset (default: 0)");
    eprintln!("  --ref-image FILE        optional reference image for native in-context editing");
    eprintln!("  --unconditional         sample unconditionally using learned null embeddings");
    eprintln!("  --steps N               ODE steps (default: 20)");
    eprintln!("  --cfg-scale F           classifier-free guidance scale (default: 4.0)");
    eprintln!("  --time-shift F          SD3/Flux time shift (default: 1.0)");
    eprintln!("  --solver euler|heun     ODE solver (default: heun)");
    eprintln!("  --meanflow              sample via System M MeanFlow semigroup (1-NFE or N-step)");
    eprintln!("  --meanflow-anchor MODE  forward | backward MeanFlow anchor (default: forward)");
    eprintln!("  --span-adapter FILE     optional SpanModulationAdapter JSON (auto-detected if present)");
    eprintln!("  --backend B             execution backend: cpu|metal|cuda|hip|auto (default: cpu)");
    eprintln!("  --gpu                   alias for --backend auto");
    eprintln!("  --wy-rank N             apply/override Compact WY preconditioner rank on load");
    eprintln!("  --tropical-topk N       override tropical (max,+) attention candidate top-k");
    eprintln!("  --seed N                initial Gaussian noise seed (default: 42)");
    eprintln!("  --out FILE              output PNG path (requires --sd-checkpoint)");
    eprintln!("  --latent-out FILE       optional output .safetensors path for raw latent");
}

fn encode_prompt_clip(
    loader: &SingleFileLoader,
    tok_path: &PathBuf,
    prompt: &str,
    max_text_tokens: usize,
) -> ImgResult<(Vec<f32>, Vec<f32>, usize)> {
    let tok = CLIPTokenizer::from_file(tok_path)
        .map_err(|e| ImageGenError::Unsupported(format!("CLIPTokenizer load: {e}")))?;
    let ids = tok
        .encode_padded(prompt)
        .map_err(|e| ImageGenError::Unsupported(format!("CLIP encode: {e}")))?;
    let sd_cfg = CheckpointConfig::sd15_default(PathBuf::new());
    let mut clip = CLIPTextModel::from_config(sd_cfg.text_encoder);
    let comp = loader
        .component("text_encoder")
        .map_err(|e| ImageGenError::Unsupported(format!("text_encoder component: {e}")))?;
    clip.load_from(&comp)
        .map_err(|e| ImageGenError::Unsupported(format!("CLIP load_from: {e}")))?;

    let hidden = clip
        .forward(&ids)
        .map_err(|e| ImageGenError::Unsupported(format!("CLIP forward: {e}")))?;
    let d_t = clip.config.hidden_size;
    let eos_pos = ids
        .iter()
        .position(|&t| t == CLIP_EOS_ID)
        .unwrap_or(ids.len() - 1);
    let eos_slice = &hidden[eos_pos * d_t..(eos_pos + 1) * d_t];
    let pooled = match &clip.text_projection {
        Some(p) => {
            let mut out = vec![0.0_f32; p.out_features];
            p.forward(eos_slice, &mut out);
            out
        }
        None => eos_slice.to_vec(),
    };
    let l_text = ids.len().min(max_text_tokens);
    Ok((hidden[..l_text * d_t].to_vec(), pooled, l_text))
}

fn load_sd_vae(loader: &SingleFileLoader) -> ImgResult<AutoencoderKL> {
    let sd_cfg = CheckpointConfig::sd15_default(PathBuf::new());
    let mut vae = AutoencoderKL::from_config(sd_cfg.vae);
    let comp = loader
        .component("vae")
        .map_err(|e| ImageGenError::Unsupported(format!("vae component: {e}")))?;
    vae.load_from(&comp)
        .map_err(|e| ImageGenError::Unsupported(format!("vae load_from: {e}")))?;
    Ok(vae)
}

fn run(args: Args) -> ImgResult<()> {
    eprintln!("[flow_sample] loading checkpoint {} …", args.checkpoint.display());
    let (raw_model, ema) = load_flow_model(&args.checkpoint)?;
    let mut model = if args.use_ema {
        if let Some(e) = ema {
            eprintln!("[flow_sample] using EMA shadow weights (updates={})", e.updates);
            e.shadow
        } else {
            raw_model
        }
    } else {
        raw_model
    };
    if let Some(wy_k) = args.wy_rank {
        model.apply_wy_preconditioning(wy_k);
    }
    if let Some(topk) = args.tropical_topk {
        model.config.tropical_attn_topk = topk;
    }
    let cfg = &model.config;
    eprintln!(
        "[flow_sample] model: {:.2}M params | {}L x {}d | mlp={:?} cayley={} ldr={} wy={} tropical={} | latent {}x{}x{}",
        model.param_count() as f64 / 1e6,
        cfg.num_layers,
        cfg.hidden_size,
        cfg.mlp_type,
        cfg.cayley_rotor_rank,
        cfg.ldr_proj_rank,
        cfg.wy_precond_rank,
        cfg.tropical_attn_topk,
        cfg.latent_channels,
        cfg.latent_h,
        cfg.latent_w,
    );

    let sd_loader = match &args.sd_checkpoint {
        Some(p) => Some(
            SingleFileLoader::open(p)
                .map_err(|e| ImageGenError::Unsupported(format!("open sd checkpoint: {e}")))?,
        ),
        None => None,
    };

    // Prepare text + optional reference latent conditioning.
    let (text_cond, pooled_cond, l_text, mut ref_latent) = if args.unconditional {
        let l = 1_usize;
        (vec![0.0_f32; l * cfg.text_dim], vec![0.0_f32; cfg.text_dim], l, None)
    } else if let Some(ref ds_path) = args.dataset {
        let ds = FlowDataset::load(ds_path)?;
        if args.dataset_idx >= ds.num_examples {
            return Err(ImageGenError::Config(format!(
                "dataset_idx {} out of range {}",
                args.dataset_idx, ds.num_examples
            )));
        }
        let i = args.dataset_idx;
        let per_txt = ds.l_text * ds.text_dim;
        let tc = ds.text_embeds[i * per_txt..(i + 1) * per_txt].to_vec();
        let pc = ds.pooled_embeds[i * ds.text_dim..(i + 1) * ds.text_dim].to_vec();
        let per_lat = ds.latent_channels * ds.latent_h * ds.latent_w;
        let rl = ds
            .ref_latents
            .as_ref()
            .map(|r| r[i * per_lat..(i + 1) * per_lat].to_vec());
        (tc, pc, ds.l_text, rl)
    } else {
        let prompt = args.prompt.as_deref().expect("checked in parse_args");
        let loader = sd_loader.as_ref().ok_or_else(|| {
            ImageGenError::Config("--sd-checkpoint is required to encode --prompt".into())
        })?;
        let tok_path = args.clip_tokenizer.as_ref().ok_or_else(|| {
            ImageGenError::Config("--clip-tokenizer is required to encode --prompt".into())
        })?;
        eprintln!("[flow_sample] encoding prompt with CLIP-L …");
        let (tc, pc, lt) = encode_prompt_clip(loader, tok_path, prompt, cfg.max_text_tokens)?;
        (tc, pc, lt, None)
    };

    // Load SD VAE lazily if needed for --ref-image or --out PNG decode.
    let mut vae_opt: Option<AutoencoderKL> = None;
    if let Some(ref ref_path) = args.ref_image {
        let loader = sd_loader.as_ref().ok_or_else(|| {
            ImageGenError::Config("--sd-checkpoint is required to encode --ref-image".into())
        })?;
        let vae = load_sd_vae(loader)?;
        let img_h = cfg.latent_h * 8;
        let img_w = cfg.latent_w * 8;
        let rgb = load_image_as_chw_f32(ref_path, img_h, img_w)
            .map_err(|e| ImageGenError::Unsupported(format!("load ref image: {e}")))?;
        let mut lat = vae
            .encode(&rgb, 1, img_h, img_w)
            .map_err(|e| ImageGenError::Unsupported(format!("vae encode ref: {e}")))?;
        for v in &mut lat {
            *v *= cfg.vae_scaling_factor;
        }
        ref_latent = Some(lat);
        vae_opt = Some(vae);
    }

    let sample_cfg = FlowSampleConfig {
        steps: args.steps,
        cfg_scale: args.cfg_scale,
        time_shift: args.time_shift,
        solver: args.solver,
        seed: args.seed,
        unconditional: args.unconditional,
    };

    let span_adapter = if let Some(ref sp_path) = args.span_adapter {
        let ad = SpanModulationAdapter::load_json(sp_path)?;
        eprintln!(
            "[flow_sample] loaded SpanModulationAdapter from {} (patch_dim={}, freqs={}, hidden={})",
            sp_path.display(),
            ad.patch_dim,
            ad.num_freqs,
            ad.hidden_dim
        );
        Some(ad)
    } else if args.meanflow {
        let auto_path = span_adapter_path_for(&args.checkpoint);
        if auto_path.exists() {
            let ad = SpanModulationAdapter::load_json(&auto_path)?;
            eprintln!(
                "[flow_sample] auto-loaded SpanModulationAdapter from {} (patch_dim={}, freqs={}, hidden={})",
                auto_path.display(),
                ad.patch_dim,
                ad.num_freqs,
                ad.hidden_dim
            );
            Some(ad)
        } else {
            None
        }
    } else {
        None
    };

    let t0 = Instant::now();
    let latent = if args.meanflow {
        eprintln!(
            "[flow_sample] sampling MeanFlow ({:?}, steps={}, span_adapter={}, cfg={:.2}, shift={:.2}, seed={}, ref={}) …",
            args.meanflow_anchor,
            sample_cfg.steps,
            span_adapter.is_some(),
            sample_cfg.cfg_scale,
            sample_cfg.time_shift,
            sample_cfg.seed,
            ref_latent.is_some(),
        );
        sample_meanflow_latents_with_adapter(
            &model,
            &text_cond,
            &pooled_cond,
            l_text,
            ref_latent.as_deref(),
            &sample_cfg,
            span_adapter.as_ref(),
            args.meanflow_anchor,
        )?
    } else {
        eprintln!(
            "[flow_sample] sampling ({:?}, backend={}, steps={}, cfg={:.2}, shift={:.2}, seed={}, ref={}) …",
            sample_cfg.solver,
            args.backend.as_str(),
            sample_cfg.steps,
            sample_cfg.cfg_scale,
            sample_cfg.time_shift,
            sample_cfg.seed,
            ref_latent.is_some(),
        );
        sample_flow_with_backend(
            &model,
            &text_cond,
            &pooled_cond,
            l_text,
            ref_latent.as_deref(),
            &sample_cfg,
            args.backend,
        )?
    };
    eprintln!("[flow_sample]   ✓ sampled latent in {:.2}s", t0.elapsed().as_secs_f32());

    if let Some(ref lat_out) = args.latent_out {
        let mut bytes = Vec::with_capacity(latent.len() * 4);
        for &v in &latent {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let shape = vec![1, cfg.latent_channels, cfg.latent_h, cfg.latent_w];
        let tv = TensorView::new(Dtype::F32, shape, &bytes)
            .map_err(|e| ImageGenError::Unsupported(format!("TensorView: {e}")))?;
        let ser = safetensors::serialize([("latent", tv)], &None)
            .map_err(|e| ImageGenError::Unsupported(format!("serialize latent: {e}")))?;
        std::fs::write(lat_out, ser)?;
        eprintln!("[flow_sample] wrote continuous latent → {}", lat_out.display());
    }

    if let Some(ref out_png) = args.out {
        let vae = match vae_opt {
            Some(v) => v,
            None => {
                let loader = sd_loader.as_ref().ok_or_else(|| {
                    ImageGenError::Config(
                        "--sd-checkpoint is required to decode PNG (or use --latent-out)".into(),
                    )
                })?;
                load_sd_vae(loader)?
            }
        };
        let mut unscaled = latent;
        let inv_scale = if cfg.vae_scaling_factor != 0.0 {
            1.0 / cfg.vae_scaling_factor
        } else {
            1.0
        };
        for v in &mut unscaled {
            *v *= inv_scale;
        }
        let t_dec = Instant::now();
        let rgb = vae.decode_with_dims(&unscaled, 1, cfg.latent_h, cfg.latent_w);
        save_png(&rgb, cfg.latent_h * 8, cfg.latent_w * 8, out_png)
            .map_err(|e| ImageGenError::Unsupported(format!("save_png: {e}")))?;
        eprintln!(
            "[flow_sample] decoded & wrote {} ({}x{}) in {:.2}s",
            out_png.display(),
            cfg.latent_w * 8,
            cfg.latent_h * 8,
            t_dec.elapsed().as_secs_f32(),
        );
    }

    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn run_flow_cuda_hip(
    dev: klearu_accel::gpu::ComputeDevice,
    model: &klearu_image::flow::model::FlowImageTransformer,
    text_cond: &[f32],
    pooled_cond: &[f32],
    ref_latent: Option<&[f32]>,
    sample_cfg: &FlowSampleConfig,
) -> ImgResult<Vec<f32>> {
    let dev = std::sync::Arc::new(dev);
    eprintln!(
        "[flow_sample] backend: {:?} ({})",
        dev.backend_kind(),
        dev.device_name()
    );
    let gpu_model =
        klearu_image::gpu_cuda_hip::CudaHipFlowTransformer::from_model(dev, model).map_err(
            |e| ImageGenError::Unsupported(format!("CUDA/HIP flow model upload failed: {e}")),
        )?;
    gpu_model
        .sample_flow_latents_gpu(text_cond, pooled_cond, ref_latent, sample_cfg)
        .map_err(|e| ImageGenError::Unsupported(format!("CUDA/HIP flow sampling failed: {e}")))
}

fn sample_flow_with_backend(
    model: &klearu_image::flow::model::FlowImageTransformer,
    text_cond: &[f32],
    pooled_cond: &[f32],
    l_text: usize,
    ref_latent: Option<&[f32]>,
    sample_cfg: &FlowSampleConfig,
    backend: Backend,
) -> ImgResult<Vec<f32>> {
    match backend {
        Backend::Cpu => sample_flow_latents(model, text_cond, pooled_cond, l_text, ref_latent, sample_cfg),
        Backend::Metal => {
            eprintln!("[flow_sample] Metal FlowImageTransformer runner unavailable; falling back to CPU");
            sample_flow_latents(model, text_cond, pooled_cond, l_text, ref_latent, sample_cfg)
        }
        Backend::Cuda => {
            #[cfg(feature = "cuda")]
            {
                match klearu_accel::gpu::ComputeDevice::new_cuda(0) {
                    Ok(dev) => {
                        return run_flow_cuda_hip(dev, model, text_cond, pooled_cond, ref_latent, sample_cfg);
                    }
                    Err(e) => {
                        eprintln!("[flow_sample] CUDA unavailable ({e}); falling back to CPU");
                    }
                }
            }
            #[cfg(not(feature = "cuda"))]
            eprintln!("[flow_sample] CUDA feature not enabled; falling back to CPU");
            sample_flow_latents(model, text_cond, pooled_cond, l_text, ref_latent, sample_cfg)
        }
        Backend::Hip => {
            #[cfg(feature = "hip")]
            {
                match klearu_accel::gpu::ComputeDevice::new_hip(0) {
                    Ok(dev) => {
                        return run_flow_cuda_hip(dev, model, text_cond, pooled_cond, ref_latent, sample_cfg);
                    }
                    Err(e) => {
                        eprintln!("[flow_sample] HIP unavailable ({e}); falling back to CPU");
                    }
                }
            }
            #[cfg(not(feature = "hip"))]
            eprintln!("[flow_sample] HIP feature not enabled; falling back to CPU");
            sample_flow_latents(model, text_cond, pooled_cond, l_text, ref_latent, sample_cfg)
        }
        Backend::Auto => {
            #[cfg(any(feature = "cuda", feature = "hip"))]
            {
                match klearu_accel::gpu::ComputeDevice::auto_detect(0) {
                    Ok(dev) => {
                        return run_flow_cuda_hip(dev, model, text_cond, pooled_cond, ref_latent, sample_cfg);
                    }
                    Err(e) => {
                        eprintln!("[flow_sample] GPU auto-detect unavailable ({e}); falling back to CPU");
                    }
                }
            }
            eprintln!("[flow_sample] backend: CPU (auto)");
            sample_flow_latents(model, text_cond, pooled_cond, l_text, ref_latent, sample_cfg)
        }
    }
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
        eprintln!("[flow_sample] error: {e}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}
