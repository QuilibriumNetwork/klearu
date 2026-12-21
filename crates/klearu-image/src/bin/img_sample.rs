//! img_sample — generate an image from a trained klearu-image checkpoint.
//!
//! Usage:
//!     img_sample \
//!         --checkpoint klearu_image.safetensors \
//!         --vae sd-v1-5-pruned-emaonly.safetensors \
//!         --codebook codebook.safetensors \
//!         --bpe tokenizer.json \
//!         --prompt "a black cat curled up" \
//!         --temperature 0.9 --top-k 64 --top-p 0.95 \
//!         --seed 42 \
//!         --out out.png
//!
//! Pipeline:
//!   prompt → BPE tokens → ImageTransformer.forward (autoregressive) →
//!   256 codewords → SdVaeQuantizedTokenizer.decode → 128×128 RGB → PNG

use std::path::PathBuf;
use std::process::ExitCode;

use klearu_diffusion::config::VAEConfig;
use klearu_diffusion::image_io::save_png;
use klearu_diffusion::vae::AutoencoderKL;
use klearu_diffusion::weight::SingleFileLoader;

use klearu_image::checkpoint::load_model;
use klearu_image::error::Result as ImgResult;
use klearu_image::sample::{sample_image_tokens, SampleConfig};
use klearu_image::tokenizer::{SdVaeQuantizedTokenizer, ImageTokenizer, VqTokenizerConfig};
use tokenizers::Tokenizer;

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
    vae: Option<PathBuf>,
    codebook: Option<PathBuf>,
    bpe: Option<PathBuf>,
    unconditional: bool,
    prompt: String,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    cfg_scale: f32,
    backend: Backend,
    wy_rank: Option<usize>,
    tropical_topk: Option<usize>,
    seed: u64,
    out: PathBuf,
    tokens_out: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let raw: Vec<String> = std::env::args().collect();
    let mut args = Args {
        checkpoint: PathBuf::new(),
        vae: None,
        codebook: None,
        bpe: None,
        unconditional: false,
        prompt: String::new(),
        temperature: 0.9,
        top_k: 64,
        top_p: 0.95,
        cfg_scale: 1.0,
        backend: Backend::Cpu,
        wy_rank: None,
        tropical_topk: None,
        seed: 42,
        out: PathBuf::from("klearu_image.png"),
        tokens_out: None,
    };
    let mut i = 1;
    while i < raw.len() {
        let arg = &raw[i];
        let next = |i: &mut usize| -> Result<String, String> {
            *i += 1;
            raw.get(*i).cloned().ok_or_else(|| format!("flag {arg} expects a value"))
        };
        match arg.as_str() {
            "--checkpoint" => args.checkpoint = PathBuf::from(next(&mut i)?),
            "--vae" => args.vae = Some(PathBuf::from(next(&mut i)?)),
            "--codebook" => args.codebook = Some(PathBuf::from(next(&mut i)?)),
            "--unconditional" => args.unconditional = true,
            "--bpe" => args.bpe = Some(PathBuf::from(next(&mut i)?)),
            "--tokens-out" => args.tokens_out = Some(PathBuf::from(next(&mut i)?)),
            "--prompt" => args.prompt = next(&mut i)?,
            "--temperature" => args.temperature = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--top-k" => args.top_k = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--top-p" => args.top_p = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--cfg-scale" => args.cfg_scale = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--backend" => args.backend = Backend::parse(&next(&mut i)?)?,
            "--gpu" => args.backend = Backend::Auto,
            "--wy-rank" => args.wy_rank = Some(next(&mut i)?.parse().map_err(|e| format!("{e}"))?),
            "--tropical-topk" => args.tropical_topk = Some(next(&mut i)?.parse().map_err(|e| format!("{e}"))?),
            "--seed" => args.seed = next(&mut i)?.parse().map_err(|e| format!("{e}"))?,
            "--out" => args.out = PathBuf::from(next(&mut i)?),
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag: {other:?}")),
        }
        i += 1;
    }
    if args.checkpoint.as_os_str().is_empty() {
        return Err("--checkpoint is required".into());
    }
    if args.prompt.is_empty() && !args.unconditional {
        return Err("--prompt is required".into());
    }
    // Two modes: --tokens-out (skip Rust decode, dump JSON) or
    // --vae + --codebook (Rust-side decode via SD VAE + k-means codebook).
    if args.tokens_out.is_none() {
        if args.vae.is_none() || args.codebook.is_none() {
            return Err(
                "--tokens-out FILE  OR  (--vae FILE --codebook FILE) is required".into()
            );
        }
    }
    Ok(args)
}

fn print_help() {
    eprintln!("img_sample — generate an image from a trained checkpoint");
    eprintln!();
    eprintln!("  --checkpoint FILE    klearu-image checkpoint (required)");
    eprintln!("  --vae FILE           SD VAE single-file safetensors");
    eprintln!("  --codebook FILE      k-means codebook safetensors");
    eprintln!("                       (--vae + --codebook required UNLESS --tokens-out)");
    eprintln!("  --tokens-out FILE    Write generated tokens as JSON and skip Rust");
    eprintln!("                       decode. Pair with scripts/vqvae_decode.py for");
    eprintln!("                       the trained-VQ-VAE pipeline.");
    eprintln!("  --bpe FILE           tokenizer.json for BPE encoding the prompt");
    eprintln!("                       (defaults to the checkpoint’s embedded tokenizer)");
    eprintln!("  --unconditional      Explicit image-only sampling (no prompt/BPE)");
    eprintln!("  --prompt \"...\"       Text prompt (required)");
    eprintln!("  --temperature F      Softmax temperature (default 0.9)");
    eprintln!("  --top-k N            Restrict to top-K codewords per step (default 64)");
    eprintln!("  --top-p F            Nucleus threshold (default 0.95)");
    eprintln!("  --cfg-scale F        Classifier-free guidance scale (default 1.0 = off)");
    eprintln!("  --backend B          Execution backend: cpu|metal|cuda|hip|auto (default cpu)");
    eprintln!("  --gpu                Alias for --backend auto (Metal on macOS, else CUDA/HIP, else CPU)");
    eprintln!("  --wy-rank N          Apply/override Compact WY outlier preconditioner rank on load");
    eprintln!("  --tropical-topk N    Override tropical (max,+) attention candidate top-k at sampling");
    eprintln!("  --seed N             RNG seed (default 42)");
    eprintln!("  --out FILE           Output PNG (Rust-decode mode only)");
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => { eprintln!("error: {e}"); return ExitCode::from(2); }
    };
    eprintln!("[img_sample] checkpoint: {}", args.checkpoint.display());
    if let Some(p) = &args.vae { eprintln!("[img_sample] vae:        {}", p.display()); }
    if let Some(p) = &args.codebook { eprintln!("[img_sample] codebook:   {}", p.display()); }
    if let Some(p) = &args.tokens_out { eprintln!("[img_sample] tokens-out:{}", p.display()); }
    eprintln!("[img_sample] prompt:     {:?}", args.prompt);
    eprintln!("[img_sample] sampling:   T={}, top-k={}, top-p={}, cfg={}, backend={}, seed={}",
        args.temperature, args.top_k, args.top_p, args.cfg_scale, args.backend.as_str(), args.seed);
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { eprintln!("error: {e}"); ExitCode::FAILURE }
    }
}

fn run(args: Args) -> ImgResult<()> {
    // 1. Load the trained image transformer.
    eprintln!("[img_sample] loading checkpoint …");
    let mut model = load_model(&args.checkpoint)?;
    if let Some(wy_k) = args.wy_rank {
        model.apply_wy_preconditioning(wy_k);
    }
    if let Some(topk) = args.tropical_topk {
        model.config.tropical_attn_topk = topk;
    }
    eprintln!(
        "[img_sample]   ✓ {} params, {} layers, hidden={}, mlp={:?}, cayley={}, ldr={}, wy={}, tropical_topk={}",
        model.param_count(),
        model.config.num_layers,
        model.config.hidden_size,
        model.config.mlp_type,
        model.config.cayley_rotor_rank,
        model.config.ldr_proj_rank,
        model.config.wy_precond_rank,
        model.config.tropical_attn_topk,
    );

    if args.unconditional && !args.prompt.is_empty() {
        return Err(klearu_image::ImageGenError::Config("--unconditional cannot consume --prompt".into()));
    }
    let supplied = args.bpe.as_ref().map(|p| Tokenizer::from_file(p)
        .map_err(|e| klearu_image::ImageGenError::Config(e.to_string()))).transpose()?;
    let tok = klearu_image::conditioning::resolve(&model.conditioning, supplied, args.unconditional)?;
    let text_tokens = if let Some(tok) = tok {
        klearu_image::conditioning::encode(&tok, &model.config, &args.prompt)?
    } else { Vec::new() };

    // 3. Sample tokens (mode-independent).
    eprintln!("[img_sample] sampling {} image tokens …",
        model.config.image_grid_h * model.config.image_grid_w);
    let sc = SampleConfig {
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        cfg_scale: args.cfg_scale,
        seed: args.seed,
    };
    let t0 = std::time::Instant::now();
    let tokens = match args.backend {
        Backend::Cpu => sample_image_tokens(&model, &text_tokens, &sc)?,
        Backend::Metal => {
            #[cfg(feature = "metal")]
            {
                eprintln!("[img_sample] backend:    Metal");
                let gpu_model = klearu_image::gpu::GpuImageTransformer::from_model(&model);
                gpu_model.sample_image_tokens(&text_tokens, &sc)?
            }
            #[cfg(not(feature = "metal"))]
            {
                return Err(klearu_image::ImageGenError::Unsupported(
                    "--backend metal requires compiling klearu-image with --features metal".into(),
                ));
            }
        }
        Backend::Cuda => {
            #[cfg(feature = "cuda")]
            {
                let dev = std::sync::Arc::new(
                    klearu_accel::gpu::ComputeDevice::new_cuda(0).map_err(|e| {
                        klearu_image::ImageGenError::Unsupported(format!("CUDA init failed: {e}"))
                    })?,
                );
                eprintln!("[img_sample] backend:    CUDA ({})", dev.device_name());
                let gpu_model =
                    klearu_image::gpu_cuda_hip::CudaHipImageTransformer::from_model(dev, &model)
                        .map_err(|e| {
                            klearu_image::ImageGenError::Unsupported(format!(
                                "CUDA model upload failed: {e}"
                            ))
                        })?;
                gpu_model.sample_image_tokens(&text_tokens, &sc).map_err(|e| {
                    klearu_image::ImageGenError::Unsupported(format!("CUDA sampling failed: {e}"))
                })?
            }
            #[cfg(not(feature = "cuda"))]
            {
                return Err(klearu_image::ImageGenError::Unsupported(
                    "--backend cuda requires compiling klearu-image with --features cuda".into(),
                ));
            }
        }
        Backend::Hip => {
            #[cfg(feature = "hip")]
            {
                let dev = std::sync::Arc::new(
                    klearu_accel::gpu::ComputeDevice::new_hip(0).map_err(|e| {
                        klearu_image::ImageGenError::Unsupported(format!("HIP init failed: {e}"))
                    })?,
                );
                eprintln!("[img_sample] backend:    HIP ({})", dev.device_name());
                let gpu_model =
                    klearu_image::gpu_cuda_hip::CudaHipImageTransformer::from_model(dev, &model)
                        .map_err(|e| {
                            klearu_image::ImageGenError::Unsupported(format!(
                                "HIP model upload failed: {e}"
                            ))
                        })?;
                gpu_model.sample_image_tokens(&text_tokens, &sc).map_err(|e| {
                    klearu_image::ImageGenError::Unsupported(format!("HIP sampling failed: {e}"))
                })?
            }
            #[cfg(not(feature = "hip"))]
            {
                return Err(klearu_image::ImageGenError::Unsupported(
                    "--backend hip requires compiling klearu-image with --features hip".into(),
                ));
            }
        }
        Backend::Auto => sample_auto(&model, &text_tokens, &sc)?,
    };
    eprintln!("[img_sample]   ✓ {} tokens in {:.2}s",
        tokens.len(), t0.elapsed().as_secs_f32());

    // 4a. tokens-out mode: dump JSON for an external decoder (e.g. the
    //     trained VQ-VAE — `scripts/vqvae_decode.py`).
    if let Some(tokens_path) = &args.tokens_out {
        let record = serde_json::json!({
            "image_tokens": tokens,
            "prompt": args.prompt,
            "grid_h": model.config.image_grid_h,
            "grid_w": model.config.image_grid_w,
            "vocab_image": model.config.vocab_image,
        });
        let json = serde_json::to_string_pretty(&record)
            .map_err(|e| klearu_image::error::ImageGenError::Unsupported(
                format!("serialize: {e}")))?;
        std::fs::write(tokens_path, json)?;
        eprintln!("[img_sample] wrote tokens → {} (decode with scripts/vqvae_decode.py)",
            tokens_path.display());
        return Ok(());
    }

    // 4b. Rust-decode mode: SD VAE + k-means codebook tokenizer.
    let vae_path = args.vae.as_ref().expect("checked in parse_args");
    let codebook_path = args.codebook.as_ref().expect("checked in parse_args");
    eprintln!("[img_sample] loading SD VAE …");
    let vae_cfg = sd15_vae_config();
    let mut vae = AutoencoderKL::from_config(vae_cfg);
    let loader = SingleFileLoader::open(vae_path)
        .map_err(|e| klearu_image::error::ImageGenError::Unsupported(
            format!("vae open: {e}")))?;
    let comp = loader.component("vae")
        .map_err(|e| klearu_image::error::ImageGenError::Unsupported(
            format!("vae component: {e}")))?;
    vae.load_from(&comp)
        .map_err(|e| klearu_image::error::ImageGenError::Unsupported(
            format!("vae load: {e}")))?;
    eprintln!("[img_sample]   ✓ vae loaded");

    let tk_cfg = VqTokenizerConfig {
        image_size: model.config.image_grid_w * 8,
        token_grid: model.config.image_grid_w,
        vocab_size: model.config.vocab_image,
        latent_channels: 4,
        vae_scaling_factor: 0.18215,
    };
    let tokenizer = SdVaeQuantizedTokenizer::new(tk_cfg.clone(), vae, codebook_path)?;
    eprintln!("[img_sample]   ✓ tokenizer ready ({}×{} grid, K={})",
        tk_cfg.token_grid, tk_cfg.token_grid, tk_cfg.vocab_size);

    eprintln!("[img_sample] decoding image …");
    let rgb = tokenizer.decode(&tokens)?;
    let h = tk_cfg.image_size;
    let w = tk_cfg.image_size;
    save_png(&rgb, h, w, &args.out)
        .map_err(|e| klearu_image::error::ImageGenError::Unsupported(
            format!("save_png: {e}")))?;
    eprintln!("[img_sample] wrote {}", args.out.display());
    Ok(())
}

/// Auto-select the best compiled & available backend: Metal on macOS (when compiled),
/// else CUDA/HIP (when compiled and driver is present), else CPU.
fn sample_auto(
    model: &klearu_image::model::ImageTransformer,
    text_tokens: &[u32],
    sc: &SampleConfig,
) -> ImgResult<Vec<u32>> {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    {
        eprintln!("[img_sample] backend:    Metal (auto)");
        let gpu_model = klearu_image::gpu::GpuImageTransformer::from_model(model);
        gpu_model.sample_image_tokens(text_tokens, sc)
    }
    #[cfg(not(all(target_os = "macos", feature = "metal")))]
    {
        #[cfg(any(feature = "cuda", feature = "hip"))]
        {
            match klearu_accel::gpu::ComputeDevice::auto_detect(0) {
                Ok(dev) => {
                    let dev = std::sync::Arc::new(dev);
                    eprintln!(
                        "[img_sample] backend:    {:?} ({})",
                        dev.backend_kind(),
                        dev.device_name()
                    );
                    let gpu_model =
                        klearu_image::gpu_cuda_hip::CudaHipImageTransformer::from_model(dev, model)
                            .map_err(|e| {
                                klearu_image::ImageGenError::Unsupported(format!(
                                    "GPU model upload failed: {e}"
                                ))
                            })?;
                    return gpu_model.sample_image_tokens(text_tokens, sc).map_err(|e| {
                        klearu_image::ImageGenError::Unsupported(format!(
                            "GPU sampling failed: {e}"
                        ))
                    });
                }
                Err(e) => {
                    eprintln!("[img_sample] GPU auto-detect unavailable ({e}); falling back to CPU");
                }
            }
        }
        eprintln!("[img_sample] backend:    CPU (auto)");
        sample_image_tokens(model, text_tokens, sc)
    }
}

/// SD 1.5 VAE shape — matches `klearu_diffusion::config::VAEConfig`'s SD 1.5
/// defaults. Inlined so we don't pull the whole SD config struct.
fn sd15_vae_config() -> VAEConfig {
    VAEConfig {
        in_channels: 3,
        out_channels: 3,
        latent_channels: 4,
        block_out_channels: vec![128, 256, 512, 512],
        layers_per_block: 2,
        act_fn: "silu".into(),
        norm_num_groups: 32,
        sample_size: 512,
        scaling_factor: 0.18215,
        shift_factor: 0.0,
    }
}
