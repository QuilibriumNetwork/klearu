//! krea2_generate — Krea 2 text-to-image (and img2img / inpaint).
//!
//!   1. Encode the prompt (Qwen-Image chat template through Qwen3-VL-4B,
//!      12 tapped hidden states, then the transformer's text fusion)
//!   2. Euler on the flow ODE with the 12.9B single-stream transformer
//!   3. Decode with the Qwen-Image VAE -> PNG
//!
//! Turbo (default 8 steps, no CFG) and Raw (28 steps, CFG 4.5 in Krea's
//! `cond + g·(cond − uncond)` convention) are detected from the checkpoint.
//!
//! Supports `--features metal` (Apple Silicon) as well as CUDA/HIP backend
//! detection when built with `--features cli,cuda` or `--features cli,hip`.

use std::path::PathBuf;
use std::process::ExitCode;

fn compiled_gpu_backends() -> Vec<&'static str> {
    let mut v = Vec::new();
    #[cfg(feature = "metal")]
    v.push("metal");
    #[cfg(feature = "cuda")]
    v.push("cuda");
    #[cfg(feature = "hip")]
    v.push("hip");
    v
}

fn print_gpu_backend_status(requested: Option<&str>) {
    let req = requested.unwrap_or("auto");
    let compiled = compiled_gpu_backends();
    let compiled_str = if compiled.is_empty() {
        "cpu-only".to_string()
    } else {
        compiled.join(", ")
    };
    println!("[krea2] gpu backend requested={req} (compiled: {compiled_str})");
    #[cfg(any(feature = "cuda", feature = "hip"))]
    if !matches!(req.trim().to_ascii_lowercase().as_str(), "cpu" | "metal") {
        match klearu_diffusion::cuda_hip_backend::CudaHipDiffusionBackend::auto_detect(0) {
            Ok(be) => println!(
                "[krea2] detected {:?} GPU: {}",
                be.backend_kind(),
                be.device_name()
            ),
            Err(e) => println!("[krea2] CUDA/HIP probe: {e}"),
        }
    }
}

#[cfg(feature = "metal")]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use klearu_diffusion::image_io::save_png;
    use klearu_diffusion::krea2::lora::parse_lora_spec;
    use klearu_diffusion::krea2::runner::{Krea2GenOpts, Krea2LoadSpec, Krea2Runner, Krea2Variant};
    use std::sync::atomic::AtomicBool;

    let args = Args::parse();
    args.apply_env();
    print_gpu_backend_status(args.gpu_backend.as_deref());
    let variant = match args.variant.as_deref() {
        Some("turbo") => Some(Krea2Variant::Turbo),
        Some("raw") => Some(Krea2Variant::Raw),
        Some(other) => return Err(format!("--variant must be turbo or raw, not {other}").into()),
        None => None,
    };
    let loras = args
        .loras
        .iter()
        .map(|raw| parse_lora_spec(raw))
        .collect::<klearu_diffusion::Result<Vec<_>>>()?;
    let spec = Krea2LoadSpec {
        checkpoint: args.model_path.clone(),
        text_encoder: args.text_encoder.clone(),
        tokenizer: args.tokenizer.clone(),
        vae: args.vae.clone(),
        loras,
        variant,
        // One image per process: nothing to gain from keeping it resident.
        offload_text_encoder: true,
    };
    println!("[krea2] model: {}", spec.checkpoint.display());
    let t_load = std::time::Instant::now();
    let runner = Krea2Runner::load_with_progress(&spec, |m| println!("[krea2] {m}…"))?;
    println!("[krea2] {:?} loaded in {:.1}s", runner.variant, t_load.elapsed().as_secs_f32());
    // Allocated vs the device's working-set limit: MPS returns NaN instead of
    // failing when overcommitted, so this is the first thing to check after one.
    klearu_diffusion::metal_backend::gpu_memory_report("after load");

    let read = |p: &Option<PathBuf>| p.as_ref().map(std::fs::read).transpose();
    let opts = Krea2GenOpts {
        prompt: args.prompt,
        negative_prompt: args.negative,
        width: args.width,
        height: args.height,
        steps: args.steps.unwrap_or(0),
        guidance: args.guidance,
        seed: args.seed,
        input_image_bytes: read(&args.init)?,
        mask_bytes: read(&args.mask)?,
        strength: args.strength,
    };
    let abort = AtomicBool::new(false);
    let t_gen = std::time::Instant::now();
    let img = runner.generate(
        &opts,
        |step, total| println!("[krea2] step {step}/{total}  ({:.1}s)", t_gen.elapsed().as_secs_f32()),
        &abort,
    )?;
    println!("[krea2] generated in {:.1}s", t_gen.elapsed().as_secs_f32());
    klearu_diffusion::metal_backend::gpu_memory_report("after generate");
    save_png(&img.chw, img.height, img.width, &args.out)?;
    println!("[krea2] saved {}x{} → {}", img.width, img.height, args.out.display());
    Ok(())
}

#[allow(dead_code)]
struct Args {
    model_path: PathBuf,
    text_encoder: Option<PathBuf>,
    tokenizer: Option<PathBuf>,
    vae: Option<PathBuf>,
    loras: Vec<String>,
    variant: Option<String>,
    prompt: String,
    negative: String,
    width: usize,
    height: usize,
    steps: Option<usize>,
    guidance: Option<f32>,
    seed: u64,
    out: PathBuf,
    init: Option<PathBuf>,
    mask: Option<PathBuf>,
    strength: f32,
    weight_quant: Option<String>,
    wy_rank: Option<String>,
    text_leech: Option<String>,
    text_e8: Option<String>,
    exotic_attn: Option<String>,
    amg_denoise: Option<String>,
    toca_keep: Option<String>,
    gpu_backend: Option<String>,
}

impl Args {
    fn print_help() {
        eprintln!("krea2_generate — Krea 2 text-to-image / img2img / inpaint");
        eprintln!();
        eprintln!("Model & Generation:");
        eprintln!("  --model-path PATH       Krea 2 directory or single-file checkpoint (default models/Krea-2-Turbo)");
        eprintln!("  --text-encoder PATH     Override Qwen3-VL-4B text encoder path");
        eprintln!("  --tokenizer PATH        Override Qwen3 tokenizer.json path");
        eprintln!("  --vae PATH              Override Qwen-Image VAE path");
        eprintln!("  --lora SPEC             Merge LoRA/DoRA adapter (<path>[:<scale>], repeatable)");
        eprintln!("  --variant turbo|raw     Force checkpoint variant (auto-detected by default)");
        eprintln!("  --prompt \"...\"          Text prompt");
        eprintln!("  --negative \"...\"        Negative prompt (CFG / Raw)");
        eprintln!("  --width N               Output width (default 1024)");
        eprintln!("  --height N              Output height (default 1024)");
        eprintln!("  --steps N               Inference steps (default: 8 turbo / 28 raw)");
        eprintln!("  --guidance F            Guidance scale (default: 0 turbo / 4.5 raw)");
        eprintln!("  --seed N                RNG seed (default 0)");
        eprintln!("  --out FILE              Output PNG (default krea2_out.png)");
        eprintln!("  --init PNG              Input image for img2img / inpainting");
        eprintln!("  --mask PNG              Inpainting mask (white=regenerate, black=preserve)");
        eprintln!("  --strength F            Denoise strength 0..=1 (default 0.75)");
        eprintln!();
        eprintln!("Quantization / Exotic Attention / Acceleration:");
        eprintln!("  --weight-quant SPEC     Weight quantization (bf16|q8|q4|svdq4[:r]|e8|svde8[:r]|");
        eprintln!("                          leech1.5|leech2.5|svdleech1.5[:r]|svdleech2.5[:r])");
        eprintln!("  --wy-rank K             Compact WY Householder outlier-alignment rank K");
        eprintln!("  --text-leech 1.5|2.5    Quantize text encoders with Leech lattice (1.5 or 2.5 bpw)");
        eprintln!("  --text-e8 2|3           Quantize text encoders with E8 lattice (2 or 3 bpw)");
        eprintln!("  --exotic-attn SPEC      Sub-quadratic GQA attention (none|maxvol[:r]|fmm[:leaf]|hss)");
        eprintln!("  --amg-denoise SPEC      AMG multigrid latent V-cycle denoise (<levels>[:<blend>])");
        eprintln!("  --toca-keep RATIO       ToCa selective token keep ratio in [0.05, 0.95]");
        eprintln!("  --gpu-backend BACKEND   GPU compute backend (auto|metal|cuda|hip|cpu)");
    }

    fn apply_env(&self) {
        if let Some(ref v) = self.weight_quant { std::env::set_var("KLEARU_WEIGHT_QUANT", v); }
        if let Some(ref v) = self.wy_rank {
            std::env::set_var("KLEARU_WEIGHT_QUANT_WY", v);
            std::env::set_var("KLEARU_TEXT_ENCODER_WY", v);
        }
        if let Some(ref v) = self.text_leech { std::env::set_var("KLEARU_TEXT_ENCODER_LEECH", v); }
        if let Some(ref v) = self.text_e8 { std::env::set_var("KLEARU_TEXT_ENCODER_E8", v); }
        if let Some(ref v) = self.exotic_attn {
            let lower = v.trim().to_ascii_lowercase();
            if lower == "hss" {
                std::env::set_var("KLEARU_HSS_ATTN", "1");
                std::env::set_var("KLEARU_EXOTIC_ATTN", "none");
            } else if let Some(rest) = lower.strip_prefix("hss:") {
                std::env::set_var("KLEARU_HSS_ATTN", rest);
                std::env::set_var("KLEARU_EXOTIC_ATTN", "none");
            } else {
                std::env::set_var("KLEARU_EXOTIC_ATTN", v.trim());
            }
        }
        if let Some(ref v) = self.amg_denoise { std::env::set_var("KLEARU_AMG_DENOISE", v); }
        if let Some(ref v) = self.toca_keep { std::env::set_var("KLEARU_TOCA_KEEP", v); }
        if let Some(ref v) = self.gpu_backend {
            match v.trim().to_ascii_lowercase().as_str() {
                "" | "auto" => std::env::remove_var("KLEARU_GPU_BACKEND"),
                "rocm" => std::env::set_var("KLEARU_GPU_BACKEND", "hip"),
                other => std::env::set_var("KLEARU_GPU_BACKEND", other),
            }
        }
    }

    fn parse() -> Self {
        let mut a = Args {
            model_path: PathBuf::from("models/Krea-2-Turbo"),
            text_encoder: None,
            tokenizer: None,
            vae: None,
            loras: Vec::new(),
            variant: None,
            prompt: "a fox walking in the snow".to_string(),
            negative: String::new(),
            width: 1024,
            height: 1024,
            steps: None,
            guidance: None,
            seed: 0,
            out: PathBuf::from("krea2_out.png"),
            init: None,
            mask: None,
            strength: 0.75,
            weight_quant: None,
            wy_rank: None,
            text_leech: None,
            text_e8: None,
            exotic_attn: None,
            amg_denoise: None,
            toca_keep: None,
            gpu_backend: None,
        };
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            let mut val = || it.next().expect("missing value");
            match flag.as_str() {
                "--model-path" => a.model_path = PathBuf::from(val()),
                "--text-encoder" => a.text_encoder = Some(PathBuf::from(val())),
                "--tokenizer" => a.tokenizer = Some(PathBuf::from(val())),
                "--vae" => a.vae = Some(PathBuf::from(val())),
                "--lora" => a.loras.push(val()),
                "--variant" => a.variant = Some(val()),
                "--prompt" => a.prompt = val(),
                "--negative" => a.negative = val(),
                "--width" => a.width = val().parse().unwrap(),
                "--height" => a.height = val().parse().unwrap(),
                "--steps" => a.steps = Some(val().parse().unwrap()),
                "--guidance" => a.guidance = Some(val().parse().unwrap()),
                "--seed" => a.seed = val().parse().unwrap(),
                "--out" => a.out = PathBuf::from(val()),
                "--init" => a.init = Some(PathBuf::from(val())),
                "--mask" => a.mask = Some(PathBuf::from(val())),
                "--strength" => a.strength = val().parse().unwrap(),
                "--weight-quant" => a.weight_quant = Some(val()),
                "--wy-rank" => a.wy_rank = Some(val()),
                "--text-leech" => a.text_leech = Some(val()),
                "--text-e8" => a.text_e8 = Some(val()),
                "--exotic-attn" => a.exotic_attn = Some(val()),
                "--amg-denoise" => a.amg_denoise = Some(val()),
                "--toca-keep" => a.toca_keep = Some(val()),
                "--gpu-backend" => a.gpu_backend = Some(val()),
                "--help" | "-h" => {
                    Self::print_help();
                    std::process::exit(0);
                }
                other => eprintln!("[krea2] ignoring unknown flag {other}"),
            }
        }
        a
    }
}

#[cfg(not(feature = "metal"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    args.apply_env();
    print_gpu_backend_status(args.gpu_backend.as_deref());
    let compiled = compiled_gpu_backends();
    if compiled.is_empty() {
        return Err(
            "krea2_generate built without GPU features (enable --features cli,metal, --features cli,cuda, or --features cli,hip)"
                .into(),
        );
    }
    Err(format!(
        "krea2_generate full 12.9B pipeline currently executes on Metal; compiled GPU backends: [{}]. \
         CUDA/HIP compute layers are available via klearu_diffusion::cuda_hip_backend",
        compiled.join(", ")
    )
    .into())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[krea2] error: {e}");
            ExitCode::FAILURE
        }
    }
}
