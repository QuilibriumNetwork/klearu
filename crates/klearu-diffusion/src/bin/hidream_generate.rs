//! hidream_generate — HiDream-O1-Image text-to-image generation.
//!
//! Pixel-native flow-matching diffusion on a Qwen3-VL-8B backbone (no VAE).
//!   1. Tokenize prompt (Qwen3-VL chat template + `<|boi|>` + `<|tms|>`)
//!   2. Load the 8B transformer into GPU bf16 buffers
//!   3. Sample noise, run the CFG denoise loop (Dev: 28-step flash, guidance 0)
//!   4. Unpatchify → save PNG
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
    println!("[hidream] gpu backend requested={req} (compiled: {compiled_str})");
    #[cfg(any(feature = "cuda", feature = "hip"))]
    if !matches!(req.trim().to_ascii_lowercase().as_str(), "cpu" | "metal") {
        match klearu_diffusion::cuda_hip_backend::CudaHipDiffusionBackend::auto_detect(0) {
            Ok(be) => println!(
                "[hidream] detected {:?} GPU: {}",
                be.backend_kind(),
                be.device_name()
            ),
            Err(e) => println!("[hidream] CUDA/HIP probe: {e}"),
        }
    }
}

#[cfg(feature = "metal")]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use klearu_diffusion::hidream::runner::{HiDreamGenOpts, HiDreamRunner};
    use klearu_diffusion::image_io::save_png;
    use std::sync::atomic::AtomicBool;

    let args = Args::parse();
    args.apply_env();
    print_gpu_backend_status(args.gpu_backend.as_deref());
    println!("[hidream] model: {}", args.model_path.display());

    // Load the model + tokenizer via the same runner the desktop app uses.
    let t_load = std::time::Instant::now();
    println!("[hidream] loading weights (this converts ~8B params to bf16)…");
    let runner = HiDreamRunner::load(&args.model_path)?;
    println!("[hidream] weights loaded in {:.1}s", t_load.elapsed().as_secs_f32());

    // Dev is guidance-distilled → no CFG (guidance 0 → flash); full uses CFG.
    let guidance = if args.model_type == "dev" { 0.0 } else { args.guidance };
    let input_image_bytes = match &args.init {
        Some(p) => Some(std::fs::read(p)?),
        None => None,
    };
    let mask_bytes = match &args.mask {
        Some(p) => Some(std::fs::read(p)?),
        None => None,
    };
    let ref_image_bytes: Vec<Vec<u8>> =
        args.refs.iter().map(std::fs::read).collect::<std::io::Result<_>>()?;
    let opts = HiDreamGenOpts {
        prompt: args.prompt,
        negative_prompt: String::new(),
        height: args.height,
        width: args.width,
        steps: args.steps.unwrap_or(if args.model_type == "full" { 50 } else { 28 }),
        guidance,
        seed: args.seed,
        input_image_bytes,
        mask_bytes,
        strength: args.strength,
        ref_image_bytes,
        // Binary respects explicit --width/--height unless --snap is given.
        snap_resolution: args.snap,
    };
    println!(
        "[hidream] {}x{}, guidance {} ({})",
        args.width, args.height, guidance,
        if guidance > 1.0 { "full / UniPC + CFG" } else { "dev / flash" },
    );

    let abort = AtomicBool::new(false);
    let t_gen = std::time::Instant::now();
    let img = runner.generate(
        &opts,
        |step, total| {
            if step == total || step % 5 == 0 {
                println!("[hidream] step {step}/{total}");
            }
        },
        &abort,
    )?;
    println!("[hidream] generated in {:.1}s", t_gen.elapsed().as_secs_f32());

    save_png(&img.chw, img.height, img.width, &args.out)?;
    println!("[hidream] saved {}x{} → {}", img.width, img.height, args.out.display());
    Ok(())
}

#[allow(dead_code)]
struct Args {
    model_path: PathBuf,
    prompt: String,
    width: usize,
    height: usize,
    steps: Option<usize>,
    guidance: f32,
    shift: f32,
    seed: u64,
    model_type: String,
    out: PathBuf,
    init: Option<PathBuf>,
    mask: Option<PathBuf>,
    strength: f32,
    refs: Vec<PathBuf>,
    snap: bool,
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
        eprintln!("hidream_generate — HiDream-O1-Image pixel-native generation");
        eprintln!();
        eprintln!("Model & Generation:");
        eprintln!("  --model-path DIR        HiDream-O1 model directory (default models/HiDream-O1-Image-Dev)");
        eprintln!("  --prompt \"...\"          Text prompt");
        eprintln!("  --width N               Output width (default 2048)");
        eprintln!("  --height N              Output height (default 2048)");
        eprintln!("  --steps N               Inference steps (default: 28 dev / 50 full)");
        eprintln!("  --guidance F            CFG guidance scale for full model (default 5.0; dev uses 0)");
        eprintln!("  --shift F               Timestep shift (default 3.0)");
        eprintln!("  --seed N                RNG seed (default 32)");
        eprintln!("  --model-type dev|full   Model variant (default dev)");
        eprintln!("  --out FILE              Output PNG (default hidream_out.png)");
        eprintln!("  --init PNG              Input image for img2img / inpainting");
        eprintln!("  --mask PNG              Inpainting mask (white=regenerate, black=preserve)");
        eprintln!("  --strength F            Denoise strength 0..=1 (default 0.6)");
        eprintln!("  --ref PNG               Reference image for reference editing (repeatable)");
        eprintln!("  --snap                  Snap output resolution to model preset");
        eprintln!();
        eprintln!("Quantization / Exotic Attention / Acceleration:");
        eprintln!("  --weight-quant SPEC     Weight quantization (bf16|q8|q4|svdq4[:r]|e8|svde8[:r]|");
        eprintln!("                          leech1.5|leech2.5|svdleech1.5[:r]|svdleech2.5[:r])");
        eprintln!("  --wy-rank K             Compact WY Householder outlier-alignment rank K");
        eprintln!("  --text-leech 1.5|2.5    Quantize text encoders with Leech lattice (1.5 or 2.5 bpw)");
        eprintln!("  --text-e8 2|3           Quantize text encoders with E8 lattice (2 or 3 bpw)");
        eprintln!("  --exotic-attn SPEC      Sub-quadratic attention (none|maxvol[:r]|fmm[:leaf]|hss)");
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
            model_path: PathBuf::from("models/HiDream-O1-Image-Dev"),
            prompt: "a photorealistic red apple on a wooden table".to_string(),
            width: 2048,
            height: 2048,
            steps: None,
            guidance: 5.0, // full-model default; dev forces 0.0
            shift: 3.0,
            seed: 32,
            model_type: "dev".to_string(),
            out: PathBuf::from("hidream_out.png"),
            init: None,
            mask: None,
            strength: 0.6,
            refs: Vec::new(),
            snap: false,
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
                "--prompt" => a.prompt = val(),
                "--width" => a.width = val().parse().unwrap(),
                "--height" => a.height = val().parse().unwrap(),
                "--steps" => a.steps = Some(val().parse().unwrap()),
                "--guidance" => a.guidance = val().parse().unwrap(),
                "--shift" => a.shift = val().parse().unwrap(),
                "--seed" => a.seed = val().parse().unwrap(),
                "--model-type" => a.model_type = val(),
                "--out" => a.out = PathBuf::from(val()),
                "--init" => a.init = Some(PathBuf::from(val())),
                "--mask" => a.mask = Some(PathBuf::from(val())),
                "--strength" => a.strength = val().parse().unwrap(),
                "--ref" => a.refs.push(PathBuf::from(val())),
                "--snap" => a.snap = true,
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
                other => eprintln!("[hidream] ignoring unknown flag {other}"),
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
            "hidream_generate built without GPU features (enable --features cli,metal, --features cli,cuda, or --features cli,hip)"
                .into(),
        );
    }
    Err(format!(
        "hidream_generate full 8B pipeline currently executes on Metal; compiled GPU backends: [{}]. \
         CUDA/HIP compute layers are available via klearu_diffusion::cuda_hip_backend",
        compiled.join(", ")
    )
    .into())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[hidream] error: {e}");
            ExitCode::FAILURE
        }
    }
}
