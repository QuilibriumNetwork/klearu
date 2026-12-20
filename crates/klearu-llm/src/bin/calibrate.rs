//! Sparsity calibration CLI supporting both:
//! - `--mode cats` (default): fast predictor-free CATS (SwiGLU) + TEAL quantile
//!   calibration producing a tiny ~2 KB `cats_teal.json` file.
//! - `--mode dejavu`: learned DejaVu binary predictor training (weighted AdamW on
//!   binary top-k masks with `||W_down[:, i]||_2` neuron scoring) saving compact `.bin` files.
//! - `--mode both`: runs both CATS/TEAL threshold calibration and DejaVu predictor training.

use std::path::PathBuf;
use std::time::Instant;

use klearu_llm::cats_teal::CatsTealCalibrator;
use klearu_llm::sparse::calibrate::CalibrationData;
use klearu_llm::tokenizer::Tokenizer;
use klearu_llm::weight::load_model;

/// Built-in natural-language + code + math calibration prompts used when `--corpus` is omitted.
const DEFAULT_CALIBRATION_PROMPTS: &[&str] = &[
    "Explain how modern CPU caches, prefetchers, and SIMD vector pipelines cooperate to hide DRAM latency during matrix-vector multiplication.",
    "Write a concise Rust function that performs binary search on a sorted slice and returns the insertion index without overflowing usize.",
    "A train leaves Station A at 08:15 traveling at 90 km/h and a second train leaves Station B 270 km away at 08:45 traveling toward Station A at 110 km/h. When and where do they meet?",
    "In transformer architectures using Grouped Query Attention, multiple query heads share a smaller set of key and value heads, reducing KV-cache memory bandwidth during autoregressive decoding.",
    "Summarize the key differences between TCP congestion control algorithms such as Cubic and BBR, including how each responds to packet loss and round-trip time variations.",
    "The rapid expansion of renewable grid storage relies on lithium iron phosphate batteries, pumped hydro reservoirs, and high-voltage direct current interconnects across regions.",
    "def merge_sorted(a, b):\n    out, i, j = [], 0, 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]",
    "During photosynthesis, chloroplasts capture light energy in photosystems II and I to drive ATP synthesis and NADPH production, which subsequently power carbon fixation in the Calvin cycle.",
];

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> &'a str {
    *i += 1;
    if *i >= args.len() {
        eprintln!("Error: missing value for {flag}");
        std::process::exit(1);
    }
    &args[*i]
}

fn load_calibration_sequences(
    tokenizer: &Tokenizer,
    corpus_path: Option<&PathBuf>,
    max_tokens: usize,
    seq_len: usize,
) -> Vec<Vec<u32>> {
    let raw_texts: Vec<String> = match corpus_path {
        Some(path) => {
            let content = std::fs::read_to_string(path).unwrap_or_else(|e| {
                eprintln!("Failed to read corpus {}: {e}", path.display());
                std::process::exit(1);
            });
            let paragraphs: Vec<String> = content
                .split("\n\n")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if paragraphs.is_empty() {
                vec![content]
            } else {
                paragraphs
            }
        }
        None => DEFAULT_CALIBRATION_PROMPTS
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
    };

    let mut sequences = Vec::new();
    let mut total_tokens = 0usize;
    let seq_len = seq_len.max(1);

    for text in raw_texts {
        if total_tokens >= max_tokens {
            break;
        }
        let ids = tokenizer.encode(&text).unwrap_or_else(|e| {
            eprintln!("Failed to tokenize calibration text: {e}");
            std::process::exit(1);
        });
        for chunk in ids.chunks(seq_len) {
            if total_tokens >= max_tokens {
                break;
            }
            let remaining = max_tokens - total_tokens;
            let take = chunk.len().min(remaining);
            if take > 0 {
                sequences.push(chunk[..take].to_vec());
                total_tokens += take;
            }
        }
    }

    if sequences.is_empty() {
        eprintln!("Error: calibration corpus produced 0 tokens");
        std::process::exit(1);
    }
    sequences
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage: {} <model_dir> [--mode cats|dejavu|both] [--corpus FILE] [--max-tokens N] [--seq-len N] [--keep-ratio F] [--teal-keep F] [--protect-first N] [--protect-last N] [--hidden-dim N] [--lr F] [--epochs N] [--batch-size N] [--output PATH]",
            args[0]
        );
        std::process::exit(1);
    }

    let model_dir = PathBuf::from(&args[1]);

    let mut mode = "cats".to_string();
    let mut corpus_path: Option<PathBuf> = None;
    let mut max_tokens = 1024usize;
    let mut seq_len = 256usize;
    let mut keep_ratio = 0.5f32;
    let mut teal_keep = 1.0f32;
    let mut protect_first = 2usize;
    let mut protect_last = 2usize;
    let mut hidden_dim = 128usize;
    let mut lr = 0.005f32;
    let mut epochs = 60usize;
    let mut batch_size = 16usize;
    let mut output_path: Option<PathBuf> = None;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                mode = next_arg(&args, &mut i, "--mode").to_string();
            }
            "--corpus" => {
                corpus_path = Some(PathBuf::from(next_arg(&args, &mut i, "--corpus")));
            }
            "--samples" | "--max-tokens" => {
                max_tokens = next_arg(&args, &mut i, "--max-tokens")
                    .parse()
                    .expect("Invalid --max-tokens");
            }
            "--seq-len" => {
                seq_len = next_arg(&args, &mut i, "--seq-len")
                    .parse()
                    .expect("Invalid --seq-len");
            }
            "--keep-ratio" | "--cats-keep" => {
                keep_ratio = next_arg(&args, &mut i, "--keep-ratio")
                    .parse()
                    .expect("Invalid --keep-ratio");
            }
            "--teal-keep" => {
                teal_keep = next_arg(&args, &mut i, "--teal-keep")
                    .parse()
                    .expect("Invalid --teal-keep");
            }
            "--protect-first" => {
                protect_first = next_arg(&args, &mut i, "--protect-first")
                    .parse()
                    .expect("Invalid --protect-first");
            }
            "--protect-last" => {
                protect_last = next_arg(&args, &mut i, "--protect-last")
                    .parse()
                    .expect("Invalid --protect-last");
            }
            "--hidden-dim" => {
                hidden_dim = next_arg(&args, &mut i, "--hidden-dim")
                    .parse()
                    .expect("Invalid --hidden-dim");
            }
            "--lr" => {
                lr = next_arg(&args, &mut i, "--lr")
                    .parse()
                    .expect("Invalid --lr");
            }
            "--epochs" => {
                epochs = next_arg(&args, &mut i, "--epochs")
                    .parse()
                    .expect("Invalid --epochs");
            }
            "--batch-size" => {
                batch_size = next_arg(&args, &mut i, "--batch-size")
                    .parse()
                    .expect("Invalid --batch-size");
            }
            "--output" => {
                output_path = Some(PathBuf::from(next_arg(&args, &mut i, "--output")));
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(1);
            }
        }
        i += 1;
    }

    if !matches!(mode.as_str(), "cats" | "dejavu" | "both") {
        eprintln!("Invalid --mode '{mode}' (expected: cats, dejavu, or both)");
        std::process::exit(1);
    }

    eprintln!("Loading tokenizer from {}...", model_dir.display());
    let tokenizer = Tokenizer::from_file(&model_dir.join("tokenizer.json")).unwrap_or_else(|e| {
        eprintln!("Failed to load tokenizer.json: {e}");
        std::process::exit(1);
    });

    let sequences = load_calibration_sequences(&tokenizer, corpus_path.as_ref(), max_tokens, seq_len);
    let total_toks: usize = sequences.iter().map(Vec::len).sum();
    eprintln!(
        "Prepared {} calibration sequences ({} real tokens, source={}).",
        sequences.len(),
        total_toks,
        corpus_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "built-in natural-language prompts".into())
    );

    eprintln!("Loading model from {}...", model_dir.display());
    let mut model = load_model(&model_dir).unwrap_or_else(|e| {
        eprintln!("Failed to load model: {e}");
        std::process::exit(1);
    });
    let config = model.config.clone();

    eprintln!(
        "Model loaded: {} layers, hidden_size={}, intermediate_size={}, vocab_size={}",
        config.num_layers, config.hidden_size, config.intermediate_size, config.vocab_size
    );

    if mode == "cats" || mode == "both" {
        let t0 = Instant::now();
        eprintln!(
            "Running CATS/TEAL quantile calibration (cats_keep={keep_ratio:.2}, teal_keep={teal_keep:.2}, protect={protect_first}/{protect_last})..."
        );
        let mut calibrator = CatsTealCalibrator::new(&config);
        for seq in &sequences {
            calibrator.observe_sequence(&mut model, seq);
        }
        let cal = calibrator.finalize(keep_ratio, teal_keep, protect_first, protect_last);
        let cats_out = if mode == "cats" {
            output_path
                .clone()
                .unwrap_or_else(|| model_dir.join("cats_teal.json"))
        } else {
            model_dir.join("cats_teal.json")
        };
        cal.save(&cats_out).unwrap_or_else(|e| {
            eprintln!("Failed to save CATS/TEAL calibration: {e}");
            std::process::exit(1);
        });
        let bytes = std::fs::metadata(&cats_out).map(|m| m.len()).unwrap_or(0);
        eprintln!(
            "CATS/TEAL calibration saved to {} ({bytes} bytes) in {:.2}s.",
            cats_out.display(),
            t0.elapsed().as_secs_f64()
        );
    }

    if mode == "dejavu" || mode == "both" {
        let t0 = Instant::now();
        eprintln!("Collecting DejaVu calibration activations over {total_toks} tokens...");
        let mut cal_data = CalibrationData::new(&config);
        for seq in &sequences {
            cal_data.calibrate_sequence(&mut model, seq);
        }
        cal_data.finalize();

        eprintln!(
            "Training DejaVu predictors (keep_ratio={keep_ratio:.2}, hidden_dim={hidden_dim}, lr={lr}, epochs={epochs}, batch_size={batch_size})..."
        );
        let store = cal_data.train_predictors_with_options(
            &config,
            hidden_dim,
            lr,
            epochs,
            keep_ratio,
            batch_size,
        );

        let pred_out = output_path.unwrap_or_else(|| model_dir.join("predictors"));
        eprintln!("Saving compact binary predictors to {}...", pred_out.display());
        store.save(&pred_out).unwrap_or_else(|e| {
            eprintln!("Failed to save predictors: {e}");
            std::process::exit(1);
        });
        eprintln!(
            "DejaVu predictors saved in {:.2}s.",
            t0.elapsed().as_secs_f64()
        );
    }
}
