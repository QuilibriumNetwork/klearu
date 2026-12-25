//! Native CPU JEPA & Vision Transformer Evaluation Suite (`jepa_eval`).
//!
//! Evaluates real public Hugging Face JEPA checkpoints (`LeJEPA ViT-B/16`, `I-JEPA ViT-H/14`,
//! `V-JEPA 2 ViT-L`, `V-JEPA 2 ViT-G`) AND local ViT baselines (`DINOv2`, `SigLIP`, `ViT`)
//! natively on CPU (Apple Accelerate AMX BLAS + NEON + multi-threading):
//!
//! 1. Real forward pass latency, embedding norms, & cross-image cosine similarity matrix.
//! 2. SIGReg-ETF Isotropic Gaussianity Score (`AnalyticEtf` Kerdock/Gold MUB directions +
//!    Epps-Pulley characteristic-function quadrature + Hutchinson++ spectral effective rank).
//! 3. Real-Weight Quantization Shootout (`FP32` vs `E8 3b` vs `Leech 2.5b` vs `Leech 2.5b + WY`
//!    vs `Leech 1.5b` vs `Hutchinson++ Auto-Mixed Leech`).
//! 4. For V-JEPA 2: Real 12-layer Predictor future tubelet forecasting + $O(1)$ Koopman Linear
//!    Generator extrapolation on a 16-frame real-image photographic pan+zoom video clip.
//!
//! Usage:
//!   jepa_eval --model-dir <dir> [--images cat.png,img.png,t2i_control.png]
//!             [--target-bpw 2.2] [--wy-rank 16] [--frames 16] [--skip-quant]
//!             [--rope-mode hf|half|interleaved]

use std::path::{Path, PathBuf};
use std::time::Instant;

use klearu_accel::blas::{sgemm_nn, sgemm_nt, sgemm_tn};
use klearu_accel::e8::E8Bits;
use klearu_accel::etf::AnalyticEtf;
use klearu_accel::hutchinson::hutchinson_pp_trace;
use klearu_accel::leech::LeechBits;

use klearu_vision::model::jepa::{mean_pool_tokens, JepaModel, Rope3dConvention, VJepa2Model};
use klearu_vision::model::vit::{PoolType, ViTModel};
use klearu_vision::preprocess::{normalize, PreprocessConfig};
use klearu_vision::weight::{
    load_dinov2_model, load_jepa_from_dir, load_siglip_model, load_vit_model,
};

// ===========================================================================
// CLI Parsing & Auto-Detection
// ===========================================================================

struct CliArgs {
    model_dir: PathBuf,
    images: Vec<PathBuf>,
    target_bpw: f32,
    wy_rank: usize,
    frames: usize,
    skip_quant: bool,
    rope_mode: Rope3dConvention,
}

fn parse_args() -> CliArgs {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir: Option<PathBuf> = None;
    let mut images_arg: Option<String> = None;
    let mut target_bpw = 2.2f32;
    let mut wy_rank = 16usize;
    let mut frames = 16usize;
    let mut skip_quant = false;
    let mut rope_mode = Rope3dConvention::default();

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                model_dir = args.get(i).map(PathBuf::from);
            }
            "--images" => {
                i += 1;
                images_arg = args.get(i).cloned();
            }
            "--target-bpw" => {
                i += 1;
                if let Some(s) = args.get(i) {
                    target_bpw = s.parse().expect("invalid --target-bpw");
                }
            }
            "--wy-rank" => {
                i += 1;
                if let Some(s) = args.get(i) {
                    wy_rank = s.parse().expect("invalid --wy-rank");
                }
            }
            "--frames" => {
                i += 1;
                if let Some(s) = args.get(i) {
                    frames = s.parse().expect("invalid --frames");
                }
            }
            "--skip-quant" => {
                skip_quant = true;
            }
            "--rope-mode" => {
                i += 1;
                if let Some(s) = args.get(i) {
                    rope_mode = match s.as_str() {
                        "hf" | "vjepa2" => Rope3dConvention::Vjepa2Hf,
                        "half" | "neox" => Rope3dConvention::HalfSplit,
                        "interleaved" | "gptj" => Rope3dConvention::Interleaved,
                        other => panic!("unknown --rope-mode '{other}' (use hf|half|interleaved)"),
                    };
                }
            }
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            other => {
                if !other.starts_with('-') && model_dir.is_none() {
                    model_dir = Some(PathBuf::from(other));
                } else {
                    eprintln!("Unknown argument: {other}");
                    print_usage();
                    std::process::exit(1);
                }
            }
        }
        i += 1;
    }

    let model_dir = model_dir.unwrap_or_else(|| {
        eprintln!("Error: --model-dir <dir> is required.");
        print_usage();
        std::process::exit(1);
    });

    let images: Vec<PathBuf> = if let Some(list) = images_arg {
        list.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect()
    } else {
        ["cat.png", "img.png", "t2i_control.png"]
            .into_iter()
            .map(PathBuf::from)
            .filter(|p| p.exists())
            .collect()
    };

    if images.is_empty() {
        eprintln!("Error: no input images provided or found (pass --images cat.png,img.png,t2i_control.png).");
        std::process::exit(1);
    }

    if frames < 4 || frames % 2 != 0 {
        eprintln!("Error: --frames must be an even integer >= 4 (got {frames}).");
        std::process::exit(1);
    }

    CliArgs {
        model_dir,
        images,
        target_bpw,
        wy_rank,
        frames,
        skip_quant,
        rope_mode,
    }
}

fn print_usage() {
    eprintln!(
        "Usage: jepa_eval --model-dir <dir> [--images a.png,b.png,c.png] \
         [--target-bpw 2.2] [--wy-rank 16] [--frames 16] [--skip-quant] [--rope-mode hf|half|interleaved]"
    );
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DetectedModelKind {
    LeJepa,
    IJepa,
    VJepa2,
    DinoV2,
    SigLip,
    ViT,
}

impl DetectedModelKind {
    fn label(self) -> &'static str {
        match self {
            Self::LeJepa => "LeJEPA (ViTv2 + SIGReg)",
            Self::IJepa => "I-JEPA (ViT-H/14)",
            Self::VJepa2 => "V-JEPA 2 (3D-RoPE + Predictor)",
            Self::DinoV2 => "DINOv2 (ViT)",
            Self::SigLip => "SigLIP (ViT)",
            Self::ViT => "ViT (timm)",
        }
    }
}

fn detect_model_kind(model_dir: &Path) -> (DetectedModelKind, String) {
    let config_str = std::fs::read_to_string(model_dir.join("config.json"))
        .unwrap_or_else(|e| panic!("Failed to read {}/config.json: {e}", model_dir.display()));
    let v: serde_json::Value =
        serde_json::from_str(&config_str).expect("Failed to parse config.json");

    let kind = match v["model_type"].as_str().unwrap_or("") {
        "vitv2" | "lejepa" => DetectedModelKind::LeJepa,
        "ijepa" => DetectedModelKind::IJepa,
        "vjepa2" => DetectedModelKind::VJepa2,
        _ => {
            let arch = v["architecture"].as_str().unwrap_or("").to_lowercase();
            if arch.contains("dinov2") {
                DetectedModelKind::DinoV2
            } else if arch.contains("siglip") {
                DetectedModelKind::SigLip
            } else {
                DetectedModelKind::ViT
            }
        }
    };
    (kind, config_str)
}

// ===========================================================================
// Main Entrypoint
// ===========================================================================

fn main() {
    let cli = parse_args();
    let (kind, config_str) = detect_model_kind(&cli.model_dir);

    println!("================================================================================");
    println!("  Klearu Native JEPA & Vision Evaluation Suite (`jepa_eval`)");
    println!("  Model Dir : {}", cli.model_dir.display());
    println!("  Detected  : {}", kind.label());
    println!(
        "  Images    : {}",
        cli.images
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("================================================================================\n");

    // Load raw RGB images once.
    let raw_images: Vec<(String, RgbImage)> = cli
        .images
        .iter()
        .map(|p| {
            let img = load_rgb_image(p).unwrap_or_else(|e| {
                panic!("Failed to decode image {}: {e}", p.display());
            });
            let label = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("image")
                .to_string();
            (label, img)
        })
        .collect();

    for (name, img) in &raw_images {
        println!("  Loaded image {:<20} ({}x{}, RGB)", name, img.w, img.h);
    }
    println!();

    match kind {
        DetectedModelKind::LeJepa | DetectedModelKind::IJepa | DetectedModelKind::VJepa2 => {
            run_jepa_suite(&cli, kind, &raw_images);
        }
        DetectedModelKind::DinoV2 | DetectedModelKind::SigLip | DetectedModelKind::ViT => {
            run_vit_baseline_suite(&cli, kind, &config_str, &raw_images);
        }
    }
}

// ===========================================================================
// JEPA Evaluation Suite (LeJEPA, I-JEPA, V-JEPA 2-L, V-JEPA 2-G)
// ===========================================================================

struct ForwardOutputs {
    pooled: Vec<Vec<f32>>,
    patch_tokens: Vec<Vec<f32>>,
    sigreg_pooled: Option<Vec<Vec<f32>>>,
    sigreg_tokens: Option<Vec<Vec<f32>>>,
    latencies_ms: Vec<f64>,
}

fn preprocess_for_jepa(img: &RgbImage, target_size: usize) -> Vec<f32> {
    let cfg = PreprocessConfig {
        input_size: target_size,
        resize_size: target_size,
        crop_pct: 1.0,
        ..PreprocessConfig::imagenet()
    };
    let mut chw = resize_center_crop_chw(img, target_size);
    normalize(&mut chw, 3, target_size, target_size, &cfg.mean, &cfg.std);
    chw
}

fn eval_jepa_images(model: &JepaModel, inputs: &[Vec<f32>]) -> ForwardOutputs {
    let mut pooled = Vec::with_capacity(inputs.len());
    let mut patch_tokens = Vec::with_capacity(inputs.len());
    let mut sigreg_pooled = Vec::new();
    let mut sigreg_tokens = Vec::new();
    let mut latencies_ms = Vec::with_capacity(inputs.len());
    let mut has_sigreg = false;

    for chw in inputs {
        let t0 = Instant::now();
        match model {
            JepaModel::LeJepa(m) => {
                let dim = m.config.embed_dim;
                let toks = m.forward_tokens(chw);
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                latencies_ms.push(dt);

                let cls = toks[..dim].to_vec();
                let patches = toks[dim..].to_vec();
                let n_patches = patches.len() / dim;
                let pmean = mean_pool_tokens(&patches, n_patches, dim);
                if let Some(proj_cls) = m.project_sigreg(&cls) {
                    has_sigreg = true;
                    sigreg_pooled.push(proj_cls);
                }
                if let Some(proj_patches) = m.project_sigreg_batch(&patches, n_patches) {
                    sigreg_tokens.push(proj_patches);
                }
                // Use patch_mean (also report CLS separately if desired; patch_mean is consistent across JEPA)
                pooled.push(pmean);
                patch_tokens.push(patches);
            }
            JepaModel::IJepa(m) => {
                let dim = m.config.hidden_size;
                let toks = m.forward_tokens(chw);
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                latencies_ms.push(dt);
                let n_patches = toks.len() / dim;
                pooled.push(mean_pool_tokens(&toks, n_patches, dim));
                patch_tokens.push(toks);
            }
            JepaModel::VJepa2(m) => {
                let dim = m.config.hidden_size;
                let toks = m.forward_image_tokens(chw);
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                latencies_ms.push(dt);
                let n_patches = toks.len() / dim;
                pooled.push(mean_pool_tokens(&toks, n_patches, dim));
                patch_tokens.push(toks);
            }
        }
    }

    ForwardOutputs {
        pooled,
        patch_tokens,
        sigreg_pooled: if has_sigreg { Some(sigreg_pooled) } else { None },
        sigreg_tokens: if has_sigreg { Some(sigreg_tokens) } else { None },
        latencies_ms,
    }
}

fn load_jepa_configured(cli: &CliArgs) -> JepaModel {
    let mut model = load_jepa_from_dir(&cli.model_dir)
        .unwrap_or_else(|e| panic!("Failed to load JEPA model: {e}"));
    if let JepaModel::VJepa2(ref mut m) = model {
        m.set_rope_convention(cli.rope_mode);
    }
    model
}

fn run_jepa_suite(cli: &CliArgs, kind: DetectedModelKind, raw_images: &[(String, RgbImage)]) {
    let t_load = Instant::now();
    let model = load_jepa_configured(cli);
    let load_s = t_load.elapsed().as_secs_f64();

    let img_size = model.image_size();
    let embed_dim = model.embed_dim();
    let fp32_mb = model.memory_bytes() as f64 / (1024.0 * 1024.0);
    let bf16_mb = model.bf16_memory_bytes() as f64 / (1024.0 * 1024.0);

    println!(
        "Loaded {} in {:.2}s | img={}x{}, dim={}, FP32={:.2} MB, BF16-ref={:.2} MB\n",
        kind.label(),
        load_s,
        img_size,
        img_size,
        embed_dim,
        fp32_mb,
        bf16_mb
    );

    let inputs: Vec<Vec<f32>> = raw_images
        .iter()
        .map(|(_, img)| preprocess_for_jepa(img, img_size))
        .collect();
    let names: Vec<&str> = raw_images.iter().map(|(n, _)| n.as_str()).collect();

    // -----------------------------------------------------------------------
    // 1. Forward Pass Latency, Embedding Norms & Cross-Image Cosine Matrix
    // -----------------------------------------------------------------------
    println!("--- [1] Real Forward Pass & Cross-Image Cosine Similarity (FP32) ---");
    let fp32_out = eval_jepa_images(&model, &inputs);
    print_forward_summary(&names, &fp32_out.pooled, &fp32_out.latencies_ms, embed_dim);
    print_cosine_matrix("Patch-Mean Pooled Embeddings", &names, &fp32_out.pooled);

    if let JepaModel::LeJepa(ref m) = model {
        let cls_vecs: Vec<Vec<f32>> = inputs.iter().map(|x| m.forward_cls(x)).collect();
        print_cosine_matrix("LeJEPA CLS Embeddings (768d)", &names, &cls_vecs);
        if let Some(ref s_pool) = fp32_out.sigreg_pooled {
            print_cosine_matrix("LeJEPA SIGReg Projector CLS Embeddings (64d)", &names, s_pool);
        }
    }

    // -----------------------------------------------------------------------
    // 2. SIGReg-ETF Isotropic Gaussianity Score
    // -----------------------------------------------------------------------
    println!("--- [2] SIGReg-ETF Isotropic Gaussianity Score (AnalyticEtf + Epps-Pulley) ---");
    let all_patch_tokens: Vec<f32> = fp32_out
        .patch_tokens
        .iter()
        .flat_map(|v| v.iter().copied())
        .collect();
    let total_tokens = all_patch_tokens.len() / embed_dim;
    let patch_sigreg = compute_sigreg_etf_metrics(&all_patch_tokens, total_tokens, embed_dim);
    print_sigreg_metrics("Backbone Patch Tokens", total_tokens, embed_dim, &patch_sigreg);

    if let Some(ref s_toks) = fp32_out.sigreg_tokens {
        let flat: Vec<f32> = s_toks.iter().flat_map(|v| v.iter().copied()).collect();
        let pdim = fp32_out
            .sigreg_pooled
            .as_ref()
            .map_or(64, |v| v[0].len());
        let n_toks = flat.len() / pdim;
        let proj_sigreg = compute_sigreg_etf_metrics(&flat, n_toks, pdim);
        print_sigreg_metrics("LeJEPA SIGReg Projector (64d)", n_toks, pdim, &proj_sigreg);
    }
    println!();

    // -----------------------------------------------------------------------
    // 4 (run BEFORE dropping FP32 model!). V-JEPA 2 Video Predictor + Koopman
    // -----------------------------------------------------------------------
    if let JepaModel::VJepa2(ref vjepa) = model {
        run_vjepa2_video_eval(vjepa, raw_images, cli.frames);
    }

    // Drop initial FP32 model before reloading per quantization scheme so peak RAM stays 1x.
    drop(model);

    // -----------------------------------------------------------------------
    // 3. Real-Weight Quantization Shootout
    // -----------------------------------------------------------------------
    if !cli.skip_quant {
        println!("--- [3] Real-Weight Quantization Shootout (Real Images) ---");
        println!(
            "{:<34} | {:>8} | {:>7} | {:>7} | {:>9} | {:>10} | {:>10} | {:>9}",
            "Scheme", "Size MB", "vs BF16", "Eff bpw", "SQNR (dB)", "Pool Cos", "Tok Cos", "Fwd (ms)"
        );
        println!("{}", "-".repeat(114));

        let fp32_avg_ms =
            fp32_out.latencies_ms.iter().sum::<f64>() / fp32_out.latencies_ms.len() as f64;
        println!(
            "{:<34} | {:>8.2} | {:>6.2}x | {:>7.2} | {:>9} | {:>10.6} | {:>10.6} | {:>9.1}",
            "FP32 (Reference)",
            fp32_mb,
            bf16_mb / fp32_mb,
            32.0,
            "inf",
            1.0f64,
            1.0f64,
            fp32_avg_ms
        );

        enum QuantSpec {
            E8(E8Bits),
            Leech(LeechBits, usize),
            AutoMixed(f32, usize),
        }

        let specs = [
            ("E8 3-bit (Hadamard)", QuantSpec::E8(E8Bits::Bit3)),
            ("Leech 2.5-bit (Hadamard)", QuantSpec::Leech(LeechBits::Bit2_5, 0)),
            (
                "Leech 2.5-bit + Compact WY",
                QuantSpec::Leech(LeechBits::Bit2_5, cli.wy_rank),
            ),
            ("Leech 1.5-bit (Hadamard)", QuantSpec::Leech(LeechBits::Bit1_5, 0)),
            (
                "Hutchinson++ Auto-Mixed Leech",
                QuantSpec::AutoMixed(cli.target_bpw, cli.wy_rank),
            ),
        ];

        for (label, spec) in specs {
            let mut m = load_jepa_configured(cli);
            let (mb, comp, eff_bpw, sqnr, extra_note) = match spec {
                QuantSpec::E8(bits) => {
                    let r = m.quantize_e8(bits);
                    (
                        r.total_memory_bytes as f64 / (1024.0 * 1024.0),
                        r.compression_vs_bf16,
                        r.effective_bpw,
                        r.weight_sqnr_db,
                        None,
                    )
                }
                QuantSpec::Leech(bits, wy) => {
                    let r = m.quantize_leech(bits, wy);
                    (
                        r.total_memory_bytes as f64 / (1024.0 * 1024.0),
                        r.compression_vs_bf16,
                        r.effective_bpw,
                        r.weight_sqnr_db,
                        None,
                    )
                }
                QuantSpec::AutoMixed(target, wy) => {
                    let s = m.quantize_auto_mixed_leech(target, wy);
                    let note = format!(
                        "    -> Auto-Mixed split (target={:.2}, realized={:.2} bpw, WY-{}): \
                         {} Leech-1.5b | {} Leech-2.5b | {} BF16 (total {} layers)",
                        s.target_bpw,
                        s.realized_bpw,
                        wy,
                        s.num_leech_1_5,
                        s.num_leech_2_5,
                        s.num_bf16,
                        s.num_layers
                    );
                    (
                        s.total_memory_bytes as f64 / (1024.0 * 1024.0),
                        s.compression_vs_bf16,
                        s.effective_bpw,
                        s.weight_sqnr_db,
                        Some(note),
                    )
                }
            };

            let q_out = eval_jepa_images(&m, &inputs);
            let pool_cos = mean_cosine_pairs(&fp32_out.pooled, &q_out.pooled);
            let tok_cos = mean_token_cosine(&fp32_out.patch_tokens, &q_out.patch_tokens, embed_dim);
            let avg_ms = q_out.latencies_ms.iter().sum::<f64>() / q_out.latencies_ms.len() as f64;

            let full_label = match spec {
                QuantSpec::Leech(_, wy) if wy > 0 => format!("Leech 2.5-bit + WY-{wy}"),
                QuantSpec::AutoMixed(t, wy) => format!("Auto-Mixed Leech ({t:.2}b, WY-{wy})"),
                _ => label.to_string(),
            };

            println!(
                "{:<34} | {:>8.2} | {:>6.2}x | {:>7.2} | {:>9.2} | {:>10.6} | {:>10.6} | {:>9.1}",
                full_label, mb, comp, eff_bpw, sqnr, pool_cos, tok_cos, avg_ms
            );
            if let Some(note) = extra_note {
                println!("{note}");
            }
        }
        println!();
    }
}

// ===========================================================================
// Local ViT Baselines (DINOv2, SigLIP, ViT-Tiny)
// ===========================================================================

fn vit_forward_all_tokens(model: &ViTModel, image: &[f32]) -> Vec<f32> {
    let dim = model.config.embed_dim;
    let img_size = model.config.image_size;
    let patch_tokens = model.patch_embed.forward(image, img_size, img_size);
    let num_patches = patch_tokens.len() / dim;

    let (mut tokens, seq_len) = if model.pool_type == PoolType::Cls {
        let seq_len = 1 + num_patches;
        let mut tokens = vec![0.0f32; seq_len * dim];
        tokens[..dim].copy_from_slice(&model.cls_token);
        tokens[dim..].copy_from_slice(&patch_tokens);
        (tokens, seq_len)
    } else {
        (patch_tokens, num_patches)
    };

    for (t, &p) in tokens.iter_mut().zip(model.pos_embed.iter()) {
        *t += p;
    }
    for block in &model.blocks {
        block.forward(&mut tokens, seq_len, dim);
    }
    for t in 0..seq_len {
        model.norm.forward(&mut tokens[t * dim..(t + 1) * dim]);
    }
    tokens
}

fn run_vit_baseline_suite(
    cli: &CliArgs,
    kind: DetectedModelKind,
    config_str: &str,
    raw_images: &[(String, RgbImage)],
) {
    let t0 = Instant::now();
    let model = match kind {
        DetectedModelKind::DinoV2 => load_dinov2_model(&cli.model_dir),
        DetectedModelKind::SigLip => load_siglip_model(&cli.model_dir),
        _ => load_vit_model(&cli.model_dir),
    }
    .unwrap_or_else(|e| panic!("Failed to load {} baseline: {e}", kind.label()));

    let mut prep = PreprocessConfig::from_model_config(config_str);
    prep.input_size = model.config.image_size;
    prep.resize_size = model.config.image_size;
    let dim = model.config.embed_dim;

    println!(
        "Loaded {} in {:.2}s | img={}x{}, dim={}, depth={}, patch={}\n",
        kind.label(),
        t0.elapsed().as_secs_f64(),
        model.config.image_size,
        model.config.image_size,
        dim,
        model.config.num_layers,
        model.config.patch_size
    );

    let inputs: Vec<Vec<f32>> = raw_images
        .iter()
        .map(|(_, img)| {
            let mut chw = resize_center_crop_chw(img, prep.input_size);
            normalize(&mut chw, 3, prep.input_size, prep.input_size, &prep.mean, &prep.std);
            chw
        })
        .collect();
    let names: Vec<&str> = raw_images.iter().map(|(n, _)| n.as_str()).collect();

    println!("--- [1] Real Forward Pass & Cross-Image Cosine Similarity (FP32) ---");
    let mut pooled = Vec::with_capacity(inputs.len());
    let mut all_patch_tokens = Vec::new();
    let mut latencies_ms = Vec::with_capacity(inputs.len());

    for chw in &inputs {
        let ts = Instant::now();
        let toks = vit_forward_all_tokens(&model, chw);
        latencies_ms.push(ts.elapsed().as_secs_f64() * 1000.0);

        let patches = if model.pool_type == PoolType::Cls {
            &toks[dim..]
        } else {
            &toks[..]
        };
        let n_patches = patches.len() / dim;
        let feat = if model.pool_type == PoolType::Cls {
            toks[..dim].to_vec()
        } else {
            mean_pool_tokens(patches, n_patches, dim)
        };
        pooled.push(feat);
        all_patch_tokens.extend_from_slice(patches);
    }

    print_forward_summary(&names, &pooled, &latencies_ms, dim);
    print_cosine_matrix("Baseline Pooled Embeddings", &names, &pooled);

    println!("--- [2] SIGReg-ETF Isotropic Gaussianity Score (AnalyticEtf + Epps-Pulley) ---");
    let total_tokens = all_patch_tokens.len() / dim;
    let metrics = compute_sigreg_etf_metrics(&all_patch_tokens, total_tokens, dim);
    print_sigreg_metrics("Backbone Patch Tokens", total_tokens, dim, &metrics);
    println!();
}

// ===========================================================================
// V-JEPA 2 Video Evaluation: Real 12-Layer Predictor + O(1) Koopman Generator
// ===========================================================================

fn run_vjepa2_video_eval(
    model: &VJepa2Model,
    raw_images: &[(String, RgbImage)],
    num_frames: usize,
) {
    println!("--- [4] V-JEPA 2 Video World-Model Evaluation ({num_frames} Frames, RoPE={:?}) ---", model.rope.convention);

    // Pick the highest-resolution real input image for crisp subpixel photographic pan+zoom.
    let (src_name, src_img) = raw_images
        .iter()
        .max_by_key(|(_, im)| im.w * im.h)
        .expect("at least one image");

    let img_size = model.config.image_size;
    let dim = model.config.hidden_size;
    let cfg = PreprocessConfig::imagenet();

    // Generate smooth photographic pan + zoom clip [T, 3, H, W].
    let mut video_tchw = Vec::with_capacity(num_frames * 3 * img_size * img_size);
    for f in 0..num_frames {
        let alpha = if num_frames > 1 {
            f as f32 / (num_frames - 1) as f32
        } else {
            0.0
        };
        // Smooth crop pan across 25% width + gentle zoom from 0.85 -> 0.72 of source image
        let zoom = 0.85 - 0.13 * alpha;
        let cx = 0.42 + 0.16 * alpha;
        let cy = 0.45 + 0.10 * alpha;
        let mut frame_chw = crop_pan_zoom_chw(src_img, cx, cy, zoom, img_size);
        normalize(&mut frame_chw, 3, img_size, img_size, &cfg.mean, &cfg.std);
        video_tchw.extend_from_slice(&frame_chw);
    }

    let t_enc = Instant::now();
    let (full_tokens, grid_t, grid_h, grid_w) =
        model.forward_video_tokens(&video_tchw, num_frames, img_size, img_size);
    let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
    let spatial = grid_h * grid_w;
    println!(
        "  Clip source : {} ({}x{}) -> {} frames -> grid ({}t x {}h x {}w = {} tokens) encoded in {:.1} ms",
        src_name,
        src_img.w,
        src_img.h,
        num_frames,
        grid_t,
        grid_h,
        grid_w,
        grid_t * spatial,
        enc_ms
    );

    if grid_t < 4 {
        println!("  (Need >= 4 temporal tubelets / >= 8 frames for multi-step forecasting.)\n");
        return;
    }

    // Split clip into past context tubelets [0..ctx_t) and future target tubelets [ctx_t..grid_t).
    let ctx_t = grid_t / 2; // e.g. 4 context tubelets (8 frames) -> forecast dt = 1..=4 (frames 8..16)
    let fut_t = grid_t - ctx_t;
    let ctx_frames = ctx_t * model.config.tubelet_size;
    let ctx_frame_elems = ctx_frames * 3 * img_size * img_size;

    // Encode causal context prefix independently so encoder has ZERO future lookahead!
    let (ctx_tokens, _, _, _) =
        model.forward_video_tokens(&video_tchw[..ctx_frame_elems], ctx_frames, img_size, img_size);

    let mut ctx_pos = Vec::with_capacity(ctx_t * spatial);
    for t in 0..ctx_t {
        for y in 0..grid_h {
            for x in 0..grid_w {
                ctx_pos.push((t, y, x));
            }
        }
    }
    let mut tgt_pos = Vec::with_capacity(fut_t * spatial);
    for t in ctx_t..grid_t {
        for y in 0..grid_h {
            for x in 0..grid_w {
                tgt_pos.push((t, y, x));
            }
        }
    }

    // 4A. Run Meta's real 12-layer V-JEPA 2 Predictor on all future tubelets!
    let t_pred = Instant::now();
    let pred_tokens = model.predict_masked(&ctx_tokens, &ctx_pos, &tgt_pos);
    let pred_ms = t_pred.elapsed().as_secs_f64() * 1000.0;

    // 4B. Fit O(1) Koopman Linear Generator on the causal context trajectory z_0..z_{ctx_t-1}
    //     across all spatial patches (256 * (ctx_t - 1) real transitions in top-r POD subspace)!
    let t_kfit = Instant::now();
    let koopman = PatchKoopmanGenerator::fit(&ctx_tokens, ctx_t, spatial, dim, 32, 1e-2);
    let kfit_ms = t_kfit.elapsed().as_secs_f64() * 1000.0;

    let t_kpred = Instant::now();
    let last_ctx_tubelet = &ctx_tokens[(ctx_t - 1) * spatial * dim..ctx_t * spatial * dim];
    let koopman_preds: Vec<Vec<f32>> = (1..=fut_t)
        .map(|dt| koopman.extrapolate(last_ctx_tubelet, spatial, dt))
        .collect();
    let kpred_ms = t_kpred.elapsed().as_secs_f64() * 1000.0;

    // Also compute per-token zero-mean unit-var normalized targets (exact V-JEPA 2 training loss space).
    let pred_normed = layer_norm_tokens_unit(&pred_tokens, fut_t * spatial, dim);
    let true_fut_raw = &full_tokens[ctx_t * spatial * dim..grid_t * spatial * dim];
    let true_fut_normed = layer_norm_tokens_unit(true_fut_raw, fut_t * spatial, dim);

    println!(
        "  Context     : t = 0..{} ({} frames) -> Forecasting dt = 1..={} ({} future tubelets)",
        ctx_t, ctx_frames, fut_t, fut_t
    );
    println!(
        "  Latencies   : 12L V-JEPA 2 Predictor = {:.1} ms | O(1) Koopman fit = {:.2} ms, rollout = {:.3} ms ({:.0}x faster rollout!)",
        pred_ms,
        kfit_ms,
        kpred_ms,
        pred_ms / kpred_ms.max(1e-6)
    );
    println!();
    println!(
        "  {:>4} | {:>14} | {:>14} | {:>14} | {:>14} | {:>14} | {:>14}",
        "dt",
        "Static TokCos",
        "Pred TokCos",
        "Pred LN-Cos",
        "Koop TokCos",
        "Pred PoolCos",
        "Koop PoolCos"
    );
    println!("  {}", "-".repeat(104));

    let last_ctx_pool = mean_pool_tokens(last_ctx_tubelet, spatial, dim);
    for step in 0..fut_t {
        let dt = step + 1;
        let t_off = step * spatial * dim;
        let true_slice = &true_fut_raw[t_off..t_off + spatial * dim];
        let true_ln_slice = &true_fut_normed[t_off..t_off + spatial * dim];
        let pred_slice = &pred_tokens[t_off..t_off + spatial * dim];
        let pred_ln_slice = &pred_normed[t_off..t_off + spatial * dim];
        let koop_slice = &koopman_preds[step];

        let static_tok = mean_patch_cosine(last_ctx_tubelet, true_slice, spatial, dim);
        let pred_tok = mean_patch_cosine(pred_slice, true_slice, spatial, dim);
        let pred_ln = mean_patch_cosine(pred_ln_slice, true_ln_slice, spatial, dim);
        let koop_tok = mean_patch_cosine(koop_slice, true_slice, spatial, dim);

        let true_pool = mean_pool_tokens(true_slice, spatial, dim);
        let pred_pool = mean_pool_tokens(pred_slice, spatial, dim);
        let koop_pool = mean_pool_tokens(koop_slice, spatial, dim);
        let _static_pool = cosine_f32(&last_ctx_pool, &true_pool);

        println!(
            "  +{:<3} | {:>14.5} | {:>14.5} | {:>14.5} | {:>14.5} | {:>14.5} | {:>14.5}",
            dt,
            static_tok,
            pred_tok,
            pred_ln,
            koop_tok,
            cosine_f32(&pred_pool, &true_pool),
            cosine_f32(&koop_pool, &true_pool),
        );
    }

    // Also test masked spatial-temporal inpainting inside the clip (mask center 4x4 spatial block
    // at t = ctx_t - 1..ctx_t, matching V-JEPA 2's pretraining tube-mask objective!).
    let mut inpaint_ctx_toks = Vec::new();
    let mut inpaint_ctx_pos = Vec::new();
    let mut inpaint_tgt_pos = Vec::new();
    let mut inpaint_true_toks = Vec::new();
    let mask_t_start = grid_t / 2;
    let mask_y0 = grid_h / 4;
    let mask_y1 = mask_y0 + (grid_h / 2).max(2);
    let mask_x0 = grid_w / 4;
    let mask_x1 = mask_x0 + (grid_w / 2).max(2);

    for t in 0..grid_t {
        for y in 0..grid_h {
            for x in 0..grid_w {
                let idx = (t * grid_h + y) * grid_w + x;
                let tok = &full_tokens[idx * dim..(idx + 1) * dim];
                let is_masked =
                    t >= mask_t_start && y >= mask_y0 && y < mask_y1 && x >= mask_x0 && x < mask_x1;
                if is_masked {
                    inpaint_tgt_pos.push((t, y, x));
                    inpaint_true_toks.extend_from_slice(tok);
                } else {
                    inpaint_ctx_pos.push((t, y, x));
                    inpaint_ctx_toks.extend_from_slice(tok);
                }
            }
        }
    }
    let t_inp = Instant::now();
    let inp_pred = model.predict_masked(&inpaint_ctx_toks, &inpaint_ctx_pos, &inpaint_tgt_pos);
    let inp_ms = t_inp.elapsed().as_secs_f64() * 1000.0;
    let n_masked = inpaint_tgt_pos.len();
    let inp_raw_cos = mean_patch_cosine(&inp_pred, &inpaint_true_toks, n_masked, dim);
    let inp_pred_ln = layer_norm_tokens_unit(&inp_pred, n_masked, dim);
    let inp_true_ln = layer_norm_tokens_unit(&inpaint_true_toks, n_masked, dim);
    let inp_ln_cos = mean_patch_cosine(&inp_pred_ln, &inp_true_ln, n_masked, dim);
    println!(
        "\n  V-JEPA 2 Tube-Mask Prediction ({n_masked} masked tokens, {:.1} ms): raw cos = {:.5} | LN cos = {:.5}\n",
        inp_ms, inp_raw_cos, inp_ln_cos
    );
}

/// Low-rank POD/SVD Koopman linear generator $K_r \in \mathbb{R}^{r \times r}$ trained on
/// real V-JEPA 2 spatiotemporal patch transitions $(z_{t,p} \mapsto z_{t+1,p})$.
struct PatchKoopmanGenerator {
    dim: usize,
    rank: usize,
    mean: Vec<f32>,
    /// Orthonormal POD basis `U` of shape `[dim, rank]` (row-major).
    basis: Vec<f32>,
    /// Ridge-regularized linear transition operator `K_r` of shape `[rank, rank]` (row-major):
    /// `c_{t+1} ≈ K_r c_t`.
    k_mat: Vec<f32>,
}

impl PatchKoopmanGenerator {
    fn fit(
        ctx_tokens: &[f32],
        ctx_t: usize,
        spatial: usize,
        dim: usize,
        max_rank: usize,
        ridge: f64,
    ) -> Self {
        let total = ctx_t * spatial;
        let mean = mean_pool_tokens(ctx_tokens, total, dim);

        // Centered snapshot matrix Z [total, dim]
        let mut z_centered = vec![0.0f32; total * dim];
        for i in 0..total {
            for d in 0..dim {
                z_centered[i * dim + d] = ctx_tokens[i * dim + d] - mean[d];
            }
        }

        // Extract top-r orthonormal POD basis U [dim, r] via BLAS-3 randomized subspace iteration.
        let r_target = max_rank.min(dim).min(total.saturating_sub(1)).max(1);
        let basis = extract_pod_basis(&z_centered, total, dim, r_target, 6);
        let rank = basis.len() / dim;

        // Project all context snapshots to reduced coordinates C [ctx_t * spatial, rank] = Z @ U.
        let mut coeffs = vec![0.0f32; total * rank];
        sgemm_nn(total, rank, dim, 1.0, &z_centered, dim, &basis, rank, 0.0, &mut coeffs, rank);

        // Build transition pairs X = C[0..(ctx_t-1)*spatial], Y = C[spatial..ctx_t*spatial].
        let n_trans = (ctx_t - 1) * spatial;
        let x_slice = &coeffs[0..n_trans * rank];
        let y_slice = &coeffs[spatial * rank..ctx_t * spatial * rank];

        // Form normal equations: G = X^T X + ridge * I [rank, rank], M = Y^T X [rank, rank].
        let mut g = vec![0.0f64; rank * rank];
        let mut m = vec![0.0f64; rank * rank];
        for n in 0..n_trans {
            let xr = &x_slice[n * rank..(n + 1) * rank];
            let yr = &y_slice[n * rank..(n + 1) * rank];
            for i in 0..rank {
                let xi = xr[i] as f64;
                let yi = yr[i] as f64;
                for j in 0..rank {
                    let xj = xr[j] as f64;
                    g[i * rank + j] += xi * xj;
                    m[i * rank + j] += yi * xj;
                }
            }
        }
        let scale_ridge = ridge * (n_trans as f64).max(1.0);
        for i in 0..rank {
            g[i * rank + i] += scale_ridge;
        }

        // Solve K_r G = M  <=>  G^T K_r^T = M^T via Gauss-Jordan inverse G^{-1}.
        let g_inv = invert_spd_or_general(&g, rank);
        let mut k_mat = vec![0.0f32; rank * rank];
        for i in 0..rank {
            for j in 0..rank {
                let mut acc = 0.0f64;
                for l in 0..rank {
                    acc += m[i * rank + l] * g_inv[l * rank + j];
                }
                k_mat[i * rank + j] = acc as f32;
            }
        }

        Self {
            dim,
            rank,
            mean,
            basis,
            k_mat,
        }
    }

    /// Extrapolate `z_start [spatial, dim]` forward by `dt` steps in $O(1)$ via $K_r^{\Delta t}$.
    fn extrapolate(&self, z_start: &[f32], spatial: usize, dt: usize) -> Vec<f32> {
        let dim = self.dim;
        let r = self.rank;
        let mut z0 = vec![0.0f32; spatial * dim];
        for p in 0..spatial {
            for d in 0..dim {
                z0[p * dim + d] = z_start[p * dim + d] - self.mean[d];
            }
        }
        // c0 [spatial, r] = z0 @ U
        let mut c0 = vec![0.0f32; spatial * r];
        sgemm_nn(spatial, r, dim, 1.0, &z0, dim, &self.basis, r, 0.0, &mut c0, r);

        // Compute K_pow = K_r^dt via repeated squaring (O(r^3 log dt) -> microseconds!)
        let k_pow = mat_pow_square(&self.k_mat, r, dt);

        // c_dt [spatial, r] = c0 @ K_pow^T  (since c_{t+dt} = K^dt c_t for column vectors)
        let mut c_dt = vec![0.0f32; spatial * r];
        sgemm_nt(spatial, r, r, 1.0, &c0, r, &k_pow, r, 0.0, &mut c_dt, r);

        // Reconstruct z_dt = mean + (z0 - c0 U^T) + c_dt U^T = z_start + (c_dt - c0) U^T
        // Retaining the orthogonal residual (z0 - c0 U^T) preserves fine static spatial texture
        // while evolving the dynamic POD subspace linearly!
        let mut delta_c = vec![0.0f32; spatial * r];
        for i in 0..spatial * r {
            delta_c[i] = c_dt[i] - c0[i];
        }
        let mut out = z_start.to_vec();
        sgemm_nt(spatial, dim, r, 1.0, &delta_c, r, &self.basis, r, 1.0, &mut out, dim);
        out
    }
}

fn extract_pod_basis(z: &[f32], rows: usize, dim: usize, k: usize, iters: usize) -> Vec<f32> {
    // Deterministic pseudo-random starting matrix U [dim, k]
    let mut u = vec![0.0f32; dim * k];
    for r in 0..dim {
        for c in 0..k {
            let s = ((r as u64).wrapping_mul(6364136223846793005)
                ^ (c as u64).wrapping_mul(1442695040888963407)
                ^ 0x9E37_79B9_7F4A_7C15)
                .wrapping_mul(0xBF58_476D_1CE4_E5B9);
            u[r * k + c] = ((s >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        }
    }
    orthonormalize_cols_mgs2(&mut u, dim, k);

    let mut y = vec![0.0f32; rows * k];
    let mut g = vec![0.0f32; dim * k];
    for _ in 0..iters {
        // Y[rows, k] = Z[rows, dim] @ U[dim, k]
        sgemm_nn(rows, k, dim, 1.0, z, dim, &u, k, 0.0, &mut y, k);
        // G[dim, k] = Z^T[dim, rows] @ Y[rows, k]
        sgemm_tn(dim, k, rows, 1.0, z, dim, &y, k, 0.0, &mut g, k);
        u.copy_from_slice(&g);
        orthonormalize_cols_mgs2(&mut u, dim, k);
    }
    u
}

fn orthonormalize_cols_mgs2(mat: &mut [f32], rows: usize, cols: usize) {
    for j in 0..cols {
        for _ in 0..2 {
            for prev in 0..j {
                let mut dot = 0.0f64;
                for r in 0..rows {
                    dot += (mat[r * cols + prev] as f64) * (mat[r * cols + j] as f64);
                }
                let d = dot as f32;
                for r in 0..rows {
                    mat[r * cols + j] -= d * mat[r * cols + prev];
                }
            }
        }
        let mut norm_sq = 0.0f64;
        for r in 0..rows {
            let v = mat[r * cols + j] as f64;
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-10 {
            let inv = (1.0 / norm) as f32;
            for r in 0..rows {
                mat[r * cols + j] *= inv;
            }
        } else {
            for r in 0..rows {
                mat[r * cols + j] = 0.0;
            }
        }
    }
}

fn invert_spd_or_general(a: &[f64], n: usize) -> Vec<f64> {
    let mut m = a.to_vec();
    let mut inv = vec![0.0f64; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }
    for col in 0..n {
        // Partial pivoting
        let mut piv = col;
        let mut max_val = m[col * n + col].abs();
        for r in (col + 1)..n {
            let v = m[r * n + col].abs();
            if v > max_val {
                max_val = v;
                piv = r;
            }
        }
        if piv != col {
            for c in 0..n {
                m.swap(col * n + c, piv * n + c);
                inv.swap(col * n + c, piv * n + c);
            }
        }
        let diag = m[col * n + col];
        if diag.abs() < 1e-15 {
            continue;
        }
        let inv_diag = 1.0 / diag;
        for c in 0..n {
            m[col * n + c] *= inv_diag;
            inv[col * n + c] *= inv_diag;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = m[r * n + col];
            if f != 0.0 {
                for c in 0..n {
                    m[r * n + c] -= f * m[col * n + c];
                    inv[r * n + c] -= f * inv[col * n + c];
                }
            }
        }
    }
    inv
}

fn mat_pow_square(a: &[f32], n: usize, mut exp: usize) -> Vec<f32> {
    let mut res = vec![0.0f32; n * n];
    for i in 0..n {
        res[i * n + i] = 1.0;
    }
    let mut base = a.to_vec();
    let mut tmp = vec![0.0f32; n * n];
    while exp > 0 {
        if (exp & 1) == 1 {
            sgemm_nn(n, n, n, 1.0, &res, n, &base, n, 0.0, &mut tmp, n);
            res.copy_from_slice(&tmp);
        }
        exp >>= 1;
        if exp > 0 {
            sgemm_nn(n, n, n, 1.0, &base, n, &base, n, 0.0, &mut tmp, n);
            base.copy_from_slice(&tmp);
        }
    }
    res
}

// ===========================================================================
// SIGReg-ETF Isotropic Gaussianity Metrics (AnalyticEtf + Epps-Pulley)
// ===========================================================================

struct SigRegEtfMetrics {
    /// Mean Epps-Pulley statistic across standardized 1D ETF projections (marginal Gaussianity; 0 = exact Gaussian).
    ep_marginal: f64,
    /// Mean Epps-Pulley statistic across globally-RMS-scaled ETF projections (joint isotropy + Gaussianity; 0 = exact N(0, I)).
    ep_isotropic: f64,
    /// Coefficient of variation `std(var) / mean(var)` of projected variances across ETF directions (0 = exact isotropy).
    isotropy_var_cv: f64,
    /// Stable effective rank `Tr(Cov) / lambda_max(Cov)` estimated via Hutchinson++.
    effective_rank: f64,
    /// Number of AnalyticEtf projection directions evaluated.
    num_directions: usize,
    /// Whether the underlying ETF attains exact Kerdock MUB coherence `1 / sqrt(d_pow2)`.
    exact_mub: bool,
}

fn compute_sigreg_etf_metrics(tokens: &[f32], n_tokens: usize, dim: usize) -> SigRegEtfMetrics {
    if n_tokens < 2 || dim == 0 {
        return SigRegEtfMetrics {
            ep_marginal: 0.0,
            ep_isotropic: 0.0,
            isotropy_var_cv: 0.0,
            effective_rank: 0.0,
            num_directions: 0,
            exact_mub: false,
        };
    }

    // Center token cloud and compute global per-coordinate RMS so isotropic N(0, I_d) has unit variance along every unit axis.
    let mean = mean_pool_tokens(tokens, n_tokens, dim);
    let mut centered = vec![0.0f32; n_tokens * dim];
    let mut total_var = 0.0f64;
    for t in 0..n_tokens {
        for d in 0..dim {
            let v = tokens[t * dim + d] - mean[d];
            centered[t * dim + d] = v;
            total_var += (v as f64) * (v as f64);
        }
    }
    let global_std = ((total_var / (n_tokens * dim) as f64).sqrt()).max(1e-8) as f32;
    for v in &mut centered {
        *v /= global_std;
    }

    // Build AnalyticEtf (Kerdock bent MUBs for even powers of 2 like 64/256/1024, Gold semi-bent for odd powers like 512/2048).
    let d_pow2 = dim.next_power_of_two().max(4);
    let num_bases = if d_pow2 <= 64 { 8 } else if d_pow2 <= 256 { 4 } else { 2 };
    let etf = AnalyticEtf::new(d_pow2, num_bases);
    let num_dirs = etf.num_atoms();
    // Scale so each unit-norm ETF atom restricted to `0..dim` has expected unit squared norm:
    // AnalyticEtf::analysis outputs (1 / sqrt(num_bases)) * <u_m, x_padded> where ||u_m||_2 = 1 in R^{d_pow2}.
    // Restricting to `dim` coordinates scales expected squared norm by (dim / d_pow2), so multiply by
    // sqrt(num_bases * d_pow2 / dim) to restore exact unit-variance isotropic projection scale!
    let dir_scale = ((num_bases * d_pow2) as f64 / dim as f64).sqrt() as f32;

    // Project all tokens onto all AnalyticEtf directions in O(N * num_dirs * log(d_pow2))!
    let mut proj = vec![0.0f32; n_tokens * num_dirs];
    let mut padded = vec![0.0f32; d_pow2];
    for t in 0..n_tokens {
        padded[..dim].copy_from_slice(&centered[t * dim..(t + 1) * dim]);
        padded[dim..].fill(0.0);
        etf.analysis(&padded, &mut proj[t * num_dirs..(t + 1) * num_dirs]);
    }

    // 17-point trapezoidal/Simpson quadrature for Epps-Pulley on t in [0, 3.0] matching Balestriero & LeCun (LeJEPA SIGReg):
    //   T_EP = integral_0^3 |phi_hat(t) - exp(-t^2/2)|^2 * exp(-t^2/2) dt
    const N_QUAD: usize = 17;
    let t_max = 3.0f64;
    let dt = t_max / ((N_QUAD - 1) as f64);
    let mut quad_t = [0.0f64; N_QUAD];
    let mut quad_w = [0.0f64; N_QUAD];
    let mut quad_phi0 = [0.0f64; N_QUAD];
    for q in 0..N_QUAD {
        let t = q as f64 * dt;
        let simpson = if q == 0 || q == N_QUAD - 1 {
            dt / 3.0
        } else if q % 2 == 1 {
            4.0 * dt / 3.0
        } else {
            2.0 * dt / 3.0
        };
        let gauss = (-0.5 * t * t).exp();
        quad_t[q] = t;
        quad_phi0[q] = gauss;
        quad_w[q] = simpson * gauss;
    }

    let mut ep_marg_sum = 0.0f64;
    let mut ep_iso_sum = 0.0f64;
    let mut vars = Vec::with_capacity(num_dirs);
    let mut slice = vec![0.0f64; n_tokens];

    for m in 0..num_dirs {
        let mut s_mean = 0.0f64;
        for n in 0..n_tokens {
            let v = (proj[n * num_dirs + m] * dir_scale) as f64;
            slice[n] = v;
            s_mean += v;
        }
        s_mean /= n_tokens as f64;
        let mut s_var = 0.0f64;
        for v in &mut slice {
            *v -= s_mean;
            s_var += *v * *v;
        }
        s_var /= n_tokens as f64;
        vars.push(s_var);

        // Isotropic Epps-Pulley (uses raw globally-scaled slice without per-direction variance rescaling)
        ep_iso_sum += epps_pulley_1d(&slice, &quad_t, &quad_phi0, &quad_w);

        // Marginal Gaussianity Epps-Pulley (normalizes slice to unit variance)
        if s_var > 1e-12 {
            let inv_sd = 1.0 / s_var.sqrt();
            for v in &mut slice {
                *v *= inv_sd;
            }
            ep_marg_sum += epps_pulley_1d(&slice, &quad_t, &quad_phi0, &quad_w);
        }
    }

    let mean_var = vars.iter().sum::<f64>() / vars.len() as f64;
    let var_of_var = vars
        .iter()
        .map(|&v| (v - mean_var).powi(2))
        .sum::<f64>()
        / vars.len() as f64;
    let isotropy_var_cv = if mean_var > 1e-12 {
        var_of_var.sqrt() / mean_var
    } else {
        0.0
    };

    // Stable effective rank Tr(Cov) / lambda_max(Cov) using Hutchinson++ on empirical covariance
    // Cov = (1/N) Z^T Z without materializing a [dim, dim] matrix!
    let mut tmp_n = vec![0.0f32; n_tokens];
    let inv_n = 1.0f32 / (n_tokens as f32);
    let hpp = hutchinson_pp_trace(
        |v: &[f32], y: &mut [f32]| {
            // tmp_n[n] = Z[n] . v
            sgemm_nt(n_tokens, 1, dim, 1.0, &centered, dim, v, dim, 0.0, &mut tmp_n, 1);
            // y[d] = (1/N) sum_n Z[n, d] * tmp_n[n]
            sgemm_tn(dim, 1, n_tokens, inv_n, &centered, dim, &tmp_n, 1, 0.0, y, 1);
        },
        dim,
        24,
        0x5168_E6E7,
    );
    let lambda_max = hpp.top_eigenvalues.first().copied().unwrap_or(0.0) as f64;
    // Exact trace of globally standardized centered cloud is `dim`!
    let effective_rank = if lambda_max > 1e-12 {
        (dim as f64 / lambda_max).clamp(1.0, (dim.min(n_tokens)) as f64)
    } else {
        0.0
    };

    SigRegEtfMetrics {
        ep_marginal: ep_marg_sum / num_dirs as f64,
        ep_isotropic: ep_iso_sum / num_dirs as f64,
        isotropy_var_cv,
        effective_rank,
        num_directions: num_dirs,
        exact_mub: etf.is_exact_mub(),
    }
}

fn epps_pulley_1d(slice: &[f64], quad_t: &[f64], quad_phi0: &[f64], quad_w: &[f64]) -> f64 {
    let inv_n = 1.0 / (slice.len() as f64);
    let mut integral = 0.0f64;
    for q in 0..quad_t.len() {
        let t = quad_t[q];
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for &s in slice {
            let (si, co) = (t * s).sin_cos();
            re += co;
            im += si;
        }
        re *= inv_n;
        im *= inv_n;
        let dre = re - quad_phi0[q];
        integral += (dre * dre + im * im) * quad_w[q];
    }
    integral
}

fn print_sigreg_metrics(label: &str, n_toks: usize, dim: usize, m: &SigRegEtfMetrics) {
    println!(
        "  {:<30} (N={:>4}, D={:>4}, ETF dirs={:>4}{}):",
        label,
        n_toks,
        dim,
        m.num_directions,
        if m.exact_mub { ", exact Kerdock MUB" } else { "" }
    );
    println!(
        "    EP_isotropic (N(0,I) score, lower=better) = {:.6} | EP_marginal = {:.6} | Var-CV = {:.4} | EffRank = {:.1}/{:.0} ({:.1}%)",
        m.ep_isotropic,
        m.ep_marginal,
        m.isotropy_var_cv,
        m.effective_rank,
        dim.min(n_toks) as f64,
        100.0 * m.effective_rank / (dim.min(n_toks).max(1) as f64)
    );
}

// ===========================================================================
// Printing & Math Helpers
// ===========================================================================

fn print_forward_summary(names: &[&str], embeds: &[Vec<f32>], latencies_ms: &[f64], dim: usize) {
    println!(
        "  {:<22} | {:>9} | {:>6} | {:>10} | {:>9} | {:>9} | {:>6}",
        "Image", "Fwd (ms)", "Dim", "L2 Norm", "Mean", "Std", "Finite"
    );
    println!("  {}", "-".repeat(86));
    for ((name, emb), &ms) in names.iter().zip(embeds.iter()).zip(latencies_ms.iter()) {
        let finite = emb.iter().all(|v| v.is_finite());
        let l2 = emb.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let mean = emb.iter().map(|&v| v as f64).sum::<f64>() / emb.len().max(1) as f64;
        let std = (emb
            .iter()
            .map(|&v| ((v as f64) - mean).powi(2))
            .sum::<f64>()
            / emb.len().max(1) as f64)
            .sqrt();
        println!(
            "  {:<22} | {:>9.1} | {:>6} | {:>10.4} | {:>9.5} | {:>9.5} | {:>6}",
            name, ms, dim, l2, mean, std, finite
        );
    }
    println!();
}

fn print_cosine_matrix(title: &str, names: &[&str], embeds: &[Vec<f32>]) {
    println!("  Cross-Image Cosine Matrix — {title}:");
    print!("  {:>20}", "");
    for n in names {
        print!(" | {:>14}", truncate_str(n, 14));
    }
    println!();
    for (i, ni) in names.iter().enumerate() {
        print!("  {:>20}", truncate_str(ni, 20));
        for j in 0..names.len() {
            let c = cosine_f32(&embeds[i], &embeds[j]);
            print!(" | {:>14.5}", c);
        }
        println!();
    }
    println!();
}

fn truncate_str(s: &str, max_len: usize) -> &str {
    if s.len() <= max_len {
        s
    } else {
        &s[..max_len]
    }
}

fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-12 {
        dot / denom
    } else {
        0.0
    }
}

fn mean_cosine_pairs(a: &[Vec<f32>], b: &[Vec<f32>]) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    let sum: f64 = a.iter().zip(b.iter()).map(|(x, y)| cosine_f32(x, y)).sum();
    sum / a.len() as f64
}

fn mean_patch_cosine(a: &[f32], b: &[f32], n_patches: usize, dim: usize) -> f64 {
    if n_patches == 0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for p in 0..n_patches {
        sum += cosine_f32(&a[p * dim..(p + 1) * dim], &b[p * dim..(p + 1) * dim]);
    }
    sum / n_patches as f64
}

fn mean_token_cosine(a: &[Vec<f32>], b: &[Vec<f32>], dim: usize) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for (ta, tb) in a.iter().zip(b.iter()) {
        let n = ta.len() / dim;
        for p in 0..n {
            sum += cosine_f32(&ta[p * dim..(p + 1) * dim], &tb[p * dim..(p + 1) * dim]);
            count += 1;
        }
    }
    if count > 0 {
        sum / count as f64
    } else {
        0.0
    }
}

fn layer_norm_tokens_unit(tokens: &[f32], n: usize, dim: usize) -> Vec<f32> {
    let mut out = tokens.to_vec();
    for t in 0..n {
        let row = &mut out[t * dim..(t + 1) * dim];
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / dim as f64;
        let var = row
            .iter()
            .map(|&v| ((v as f64) - mean).powi(2))
            .sum::<f64>()
            / dim as f64;
        let inv = (1.0 / (var + 1e-6).sqrt()) as f32;
        let mf = mean as f32;
        for v in row.iter_mut() {
            *v = (*v - mf) * inv;
        }
    }
    out
}

// ===========================================================================
// Image Loading & Preprocessing (Dual-mode: `image` crate with `cli`, pure-Rust PNG fallback without!)
// ===========================================================================

struct RgbImage {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}

fn resize_center_crop_chw(img: &RgbImage, target: usize) -> Vec<f32> {
    // Center-square crop + bilinear resample to target x target, scaled to [0, 1] CHW.
    let side = img.w.min(img.h) as f32;
    let x0 = (img.w as f32 - side) * 0.5;
    let y0 = (img.h as f32 - side) * 0.5;
    sample_box_chw(img, x0, y0, side, side, target)
}

fn crop_pan_zoom_chw(img: &RgbImage, cx_frac: f32, cy_frac: f32, zoom: f32, target: usize) -> Vec<f32> {
    let base_side = (img.w.min(img.h) as f32) * zoom.clamp(0.1, 1.0);
    let x0 = (cx_frac * img.w as f32 - base_side * 0.5).clamp(0.0, (img.w as f32 - base_side).max(0.0));
    let y0 = (cy_frac * img.h as f32 - base_side * 0.5).clamp(0.0, (img.h as f32 - base_side).max(0.0));
    sample_box_chw(img, x0, y0, base_side, base_side, target)
}

fn sample_box_chw(img: &RgbImage, x0: f32, y0: f32, bw: f32, bh: f32, target: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 3 * target * target];
    let spatial = target * target;
    let max_x = (img.w.saturating_sub(1)) as f32;
    let max_y = (img.h.saturating_sub(1)) as f32;

    for ty in 0..target {
        let sy = (y0 + (ty as f32 + 0.5) * bh / target as f32 - 0.5).clamp(0.0, max_y);
        let iy0 = sy.floor() as usize;
        let iy1 = (iy0 + 1).min(img.h - 1);
        let fy = sy - iy0 as f32;

        for tx in 0..target {
            let sx = (x0 + (tx as f32 + 0.5) * bw / target as f32 - 0.5).clamp(0.0, max_x);
            let ix0 = sx.floor() as usize;
            let ix1 = (ix0 + 1).min(img.w - 1);
            let fx = sx - ix0 as f32;

            let p00 = (iy0 * img.w + ix0) * 3;
            let p01 = (iy0 * img.w + ix1) * 3;
            let p10 = (iy1 * img.w + ix0) * 3;
            let p11 = (iy1 * img.w + ix1) * 3;

            let w00 = (1.0 - fx) * (1.0 - fy);
            let w01 = fx * (1.0 - fy);
            let w10 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let dst_off = ty * target + tx;
            for c in 0..3 {
                let v = img.rgb[p00 + c] as f32 * w00
                    + img.rgb[p01 + c] as f32 * w01
                    + img.rgb[p10 + c] as f32 * w10
                    + img.rgb[p11 + c] as f32 * w11;
                out[c * spatial + dst_off] = v / 255.0;
            }
        }
    }
    out
}

#[cfg(feature = "cli")]
fn load_rgb_image(path: &Path) -> Result<RgbImage, String> {
    let img = image::open(path).map_err(|e| e.to_string())?.to_rgb8();
    Ok(RgbImage {
        w: img.width() as usize,
        h: img.height() as usize,
        rgb: img.into_raw(),
    })
}

/// Zero-dependency pure-Rust PNG decoder (8-bit Grayscale/RGB/Palette/GrayAlpha/RGBA,
/// non-interlaced, full RFC-1951 DEFLATE stored + fixed/dynamic Huffman) so `jepa_eval`
/// decodes real PNG images cleanly even when compiled without `--features cli`.
#[cfg(not(feature = "cli"))]
fn load_rgb_image(path: &Path) -> Result<RgbImage, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    pure_png::decode_png_rgb(&bytes)
}

#[cfg(not(feature = "cli"))]
mod pure_png {
    use super::RgbImage;

    pub fn decode_png_rgb(data: &[u8]) -> Result<RgbImage, String> {
        const SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
        if data.len() < 8 || data[0..8] != SIG {
            return Err("Not a valid PNG file (compile with `--features cli` for JPEG/WebP)".into());
        }

        let mut pos = 8usize;
        let mut width = 0usize;
        let mut height = 0usize;
        let mut color_type = 0u8;
        let mut palette: Vec<[u8; 3]> = Vec::new();
        let mut idat = Vec::new();

        while pos + 12 <= data.len() {
            let len = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            let ctype = &data[pos + 4..pos + 8];
            let cstart = pos + 8;
            let cend = cstart + len;
            if cend + 4 > data.len() {
                return Err("Truncated PNG chunk".into());
            }
            let chunk = &data[cstart..cend];
            match ctype {
                b"IHDR" => {
                    if chunk.len() < 13 {
                        return Err("Invalid IHDR".into());
                    }
                    width = u32::from_be_bytes(chunk[0..4].try_into().unwrap()) as usize;
                    height = u32::from_be_bytes(chunk[4..8].try_into().unwrap()) as usize;
                    let bit_depth = chunk[8];
                    color_type = chunk[9];
                    let interlace = chunk[12];
                    if bit_depth != 8 || interlace != 0 {
                        return Err(format!(
                            "Unsupported PNG format (bit_depth={bit_depth}, interlace={interlace}); compile with `--features cli`"
                        ));
                    }
                }
                b"PLTE" => {
                    for p in chunk.chunks_exact(3) {
                        palette.push([p[0], p[1], p[2]]);
                    }
                }
                b"IDAT" => idat.extend_from_slice(chunk),
                b"IEND" => break,
                _ => {}
            }
            pos = cend + 4;
        }

        if width == 0 || height == 0 || idat.len() < 2 {
            return Err("Missing IHDR or IDAT in PNG".into());
        }
        let bpp = match color_type {
            0 | 3 => 1usize,
            2 => 3usize,
            4 => 2usize,
            6 => 4usize,
            other => return Err(format!("Unsupported PNG color_type {other}")),
        };

        // Strip 2-byte zlib header (and optional 4-byte FDICT if bit 5 of FLG is set).
        let flg = idat[1];
        let deflate_start = if (flg & 0x20) != 0 { 6 } else { 2 };
        let raw = inflate(&idat[deflate_start..])?;

        let stride = width * bpp;
        if raw.len() < height * (1 + stride) {
            return Err(format!(
                "Decompressed PNG too short: got {}, expected {}",
                raw.len(),
                height * (1 + stride)
            ));
        }

        // Unfilter PNG scanlines.
        let mut recon = vec![0u8; height * stride];
        for y in 0..height {
            let filter = raw[y * (1 + stride)];
            let src = &raw[y * (1 + stride) + 1..y * (1 + stride) + 1 + stride];
            let row_start = y * stride;
            for x in 0..stride {
                let a = if x >= bpp { recon[row_start + x - bpp] } else { 0 };
                let b = if y > 0 { recon[row_start - stride + x] } else { 0 };
                let c = if y > 0 && x >= bpp {
                    recon[row_start - stride + x - bpp]
                } else {
                    0
                };
                let val = match filter {
                    0 => src[x],
                    1 => src[x].wrapping_add(a),
                    2 => src[x].wrapping_add(b),
                    3 => src[x].wrapping_add(((a as u16 + b as u16) >> 1) as u8),
                    4 => src[x].wrapping_add(paeth(a, b, c)),
                    other => return Err(format!("Unknown PNG filter {other}")),
                };
                recon[row_start + x] = val;
            }
        }

        // Convert to RGB8.
        let mut rgb = Vec::with_capacity(width * height * 3);
        match color_type {
            2 => rgb.extend_from_slice(&recon),
            6 => {
                for px in recon.chunks_exact(4) {
                    rgb.extend_from_slice(&px[0..3]);
                }
            }
            0 => {
                for &g in &recon {
                    rgb.extend_from_slice(&[g, g, g]);
                }
            }
            4 => {
                for px in recon.chunks_exact(2) {
                    rgb.extend_from_slice(&[px[0], px[0], px[0]]);
                }
            }
            3 => {
                for &idx in &recon {
                    let c = palette.get(idx as usize).copied().unwrap_or([0, 0, 0]);
                    rgb.extend_from_slice(&c);
                }
            }
            _ => unreachable!(),
        }

        Ok(RgbImage { w: width, h: height, rgb })
    }

    #[inline]
    fn paeth(a: u8, b: u8, c: u8) -> u8 {
        let (a, b, c) = (a as i32, b as i32, c as i32);
        let p = a + b - c;
        let pa = (p - a).abs();
        let pb = (p - b).abs();
        let pc = (p - c).abs();
        if pa <= pb && pa <= pc {
            a as u8
        } else if pb <= pc {
            b as u8
        } else {
            c as u8
        }
    }

    struct BitReader<'a> {
        data: &'a [u8],
        byte_pos: usize,
        bit_buf: u64,
        bit_count: u32,
    }

    impl<'a> BitReader<'a> {
        fn new(data: &'a [u8]) -> Self {
            Self {
                data,
                byte_pos: 0,
                bit_buf: 0,
                bit_count: 0,
            }
        }

        #[inline]
        fn refill(&mut self) {
            while self.bit_count <= 56 && self.byte_pos < self.data.len() {
                self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_count;
                self.byte_pos += 1;
                self.bit_count += 8;
            }
        }

        #[inline]
        fn read_bits(&mut self, n: u32) -> Result<u32, String> {
            if n == 0 {
                return Ok(0);
            }
            self.refill();
            if self.bit_count < n {
                return Err("Unexpected EOF in DEFLATE stream".into());
            }
            let mask = (1u64 << n) - 1;
            let val = (self.bit_buf & mask) as u32;
            self.bit_buf >>= n;
            self.bit_count -= n;
            Ok(val)
        }

        fn align_byte(&mut self) {
            let rem = self.bit_count % 8;
            self.bit_buf >>= rem;
            self.bit_count -= rem;
        }

        fn read_u16_le(&mut self) -> Result<u16, String> {
            let lo = self.read_bits(8)?;
            let hi = self.read_bits(8)?;
            Ok((lo | (hi << 8)) as u16)
        }
    }

    struct Huffman {
        max_bits: u32,
        /// Table indexed by bit-reversed `max_bits` code: `(symbol, bit_len)`.
        table: Vec<(u16, u8)>,
    }

    impl Huffman {
        fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
            let max_bits = lengths.iter().copied().max().unwrap_or(0) as u32;
            if max_bits == 0 {
                return Ok(Self {
                    max_bits: 1,
                    table: vec![(0, 0); 2],
                });
            }
            if max_bits > 15 {
                return Err(format!("Huffman code length {max_bits} > 15"));
            }
            let mut bl_count = [0u32; 16];
            for &l in lengths {
                if l > 0 {
                    bl_count[l as usize] += 1;
                }
            }
            let mut next_code = [0u32; 16];
            let mut code = 0u32;
            for bits in 1..=max_bits as usize {
                code = (code + bl_count[bits - 1]) << 1;
                next_code[bits] = code;
            }
            let table_size = 1usize << max_bits;
            let mut table = vec![(0u16, 0u8); table_size];
            for (sym, &len) in lengths.iter().enumerate() {
                if len == 0 {
                    continue;
                }
                let l = len as u32;
                let c = next_code[len as usize];
                next_code[len as usize] += 1;
                // Bit-reverse c of length l
                let rev = c.reverse_bits() >> (32 - l);
                let step = 1usize << l;
                let mut idx = rev as usize;
                while idx < table_size {
                    table[idx] = (sym as u16, len);
                    idx += step;
                }
            }
            Ok(Self { max_bits, table })
        }

        #[inline]
        fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
            br.refill();
            let mask = (1u64 << self.max_bits) - 1;
            let peek = (br.bit_buf & mask) as usize;
            let (sym, len) = self.table[peek];
            if len == 0 || (len as u32) > br.bit_count {
                return Err("Invalid Huffman code in DEFLATE stream".into());
            }
            br.bit_buf >>= len as u32;
            br.bit_count -= len as u32;
            Ok(sym)
        }
    }

    fn inflate(data: &[u8]) -> Result<Vec<u8>, String> {
        const LEN_BASE: [usize; 29] = [
            3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
            115, 131, 163, 195, 227, 258,
        ];
        const LEN_EXTRA: [u32; 29] = [
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
        ];
        const DIST_BASE: [usize; 30] = [
            1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
            1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
        ];
        const DIST_EXTRA: [u32; 30] = [
            0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
            12, 13, 13,
        ];
        const CL_ORDER: [usize; 19] = [
            16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
        ];

        let mut br = BitReader::new(data);
        let mut out = Vec::new();

        loop {
            let bfinal = br.read_bits(1)?;
            let btype = br.read_bits(2)?;
            match btype {
                0 => {
                    br.align_byte();
                    let len = br.read_u16_le()? as usize;
                    let nlen = br.read_u16_le()?;
                    if (len as u16) != !nlen {
                        return Err("Stored DEFLATE block length check failed".into());
                    }
                    for _ in 0..len {
                        out.push(br.read_bits(8)? as u8);
                    }
                }
                1 | 2 => {
                    let (litlen_huff, dist_huff) = if btype == 1 {
                        let mut ll = [0u8; 288];
                        ll[0..144].fill(8);
                        ll[144..256].fill(9);
                        ll[256..280].fill(7);
                        ll[280..288].fill(8);
                        let dl = [5u8; 32];
                        (Huffman::from_lengths(&ll)?, Huffman::from_lengths(&dl)?)
                    } else {
                        let hlit = br.read_bits(5)? as usize + 257;
                        let hdist = br.read_bits(5)? as usize + 1;
                        let hclen = br.read_bits(4)? as usize + 4;
                        let mut cl_lens = [0u8; 19];
                        for i in 0..hclen {
                            cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                        }
                        let cl_huff = Huffman::from_lengths(&cl_lens)?;
                        let mut lens = Vec::with_capacity(hlit + hdist);
                        while lens.len() < hlit + hdist {
                            let sym = cl_huff.decode(&mut br)?;
                            match sym {
                                0..=15 => lens.push(sym as u8),
                                16 => {
                                    let prev = *lens.last().ok_or("Invalid repeat code 16")?;
                                    let rep = br.read_bits(2)? as usize + 3;
                                    lens.extend(std::iter::repeat_n(prev, rep));
                                }
                                17 => {
                                    let rep = br.read_bits(3)? as usize + 3;
                                    lens.extend(std::iter::repeat_n(0u8, rep));
                                }
                                18 => {
                                    let rep = br.read_bits(7)? as usize + 11;
                                    lens.extend(std::iter::repeat_n(0u8, rep));
                                }
                                _ => return Err(format!("Bad code-length symbol {sym}")),
                            }
                        }
                        (
                            Huffman::from_lengths(&lens[..hlit])?,
                            Huffman::from_lengths(&lens[hlit..hlit + hdist])?,
                        )
                    };

                    loop {
                        let sym = litlen_huff.decode(&mut br)?;
                        if sym < 256 {
                            out.push(sym as u8);
                        } else if sym == 256 {
                            break;
                        } else {
                            let lidx = (sym - 257) as usize;
                            if lidx >= LEN_BASE.len() {
                                return Err(format!("Invalid length symbol {sym}"));
                            }
                            let length = LEN_BASE[lidx] + br.read_bits(LEN_EXTRA[lidx])? as usize;
                            let dsym = dist_huff.decode(&mut br)? as usize;
                            if dsym >= DIST_BASE.len() {
                                return Err(format!("Invalid distance symbol {dsym}"));
                            }
                            let dist = DIST_BASE[dsym] + br.read_bits(DIST_EXTRA[dsym])? as usize;
                            if dist > out.len() {
                                return Err("DEFLATE back-reference before start of buffer".into());
                            }
                            for _ in 0..length {
                                let b = out[out.len() - dist];
                                out.push(b);
                            }
                        }
                    }
                }
                _ => return Err(format!("Invalid DEFLATE block type {btype}")),
            }
            if bfinal != 0 {
                break;
            }
        }
        Ok(out)
    }
}
