use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use klearu_llm::bilinear::{
    analyze_bilinear_interaction_spectrum, BilinearDistillConfig,
};
use klearu_llm::generate::pipeline::Pipeline;

const DEFAULT_CORPUS: &[&str] = &[
    "The singular value decomposition factorizes any real matrix into orthogonal bases and nonnegative singular values. When activations live on an anisotropic cone, whitening aligns truncation error with output mean squared error.",
    "In Rust, contiguous memory aligned to 128-byte cache lines prevents false sharing across worker threads and allows SIMD instructions to saturate unified memory bandwidth without heap allocations in the inner loop.",
    "During the nineteenth century, railways and telegraph networks standardized regional time zones, accelerated industrial logistics, and linked financial markets across continents.",
    "A damped harmonic oscillator obeys m x'' + c x' + k x = 0. When the damping ratio zeta is less than one, the roots are complex conjugates producing exponentially decaying oscillations.",
    "Distributed consensus protocols such as Raft elect a single leader per monotonically increasing term and require a majority quorum before committing replicated state machine entries.",
    "Synaptic plasticity adjusts connection strengths between biological neurons in response to correlated activity, balancing long-term potentiation with homeostatic firing rate stabilization.",
];

#[derive(Parser, Debug)]
#[command(
    name = "distill-bilinear",
    about = "Distill SwiGLU MLPs into compact pure-Bilinear MLPs (KBL1) for ~2x faster dense GEMM and 3rd-order tensor analysis"
)]
struct Args {
    /// Path to model directory containing config.json, tokenizer.json, and safetensors
    #[arg(long)]
    model: PathBuf,

    /// Output path for the compact KBL1 bilinear checkpoint
    #[arg(long)]
    output: PathBuf,

    /// Target intermediate width ratio relative to original SwiGLU width (e.g. 0.50)
    #[arg(long, default_value_t = 0.50)]
    width_ratio: f32,

    /// AdamW refinement steps per layer (0 = closed-form dual-ridge refit only)
    #[arg(long, default_value_t = 100)]
    steps: usize,

    /// Mini-batch size for AdamW refinement
    #[arg(long, default_value_t = 256)]
    batch_size: usize,

    /// Peak AdamW learning rate
    #[arg(long, default_value_t = 1.5e-4)]
    lr: f32,

    /// Optional comma-separated layer indices to distill (omit to distill all layers)
    #[arg(long)]
    layers: Option<String>,

    /// Optional text file (one passage per line) for calibration activations
    #[arg(long)]
    corpus: Option<PathBuf>,

    /// Maximum tokens per calibration passage
    #[arg(long, default_value_t = 128)]
    max_seq_len: usize,

    /// Also compute and print top-16 3rd-order interaction tensor energy fraction per layer
    #[arg(long)]
    analyze_tensor: bool,
}

fn main() {
    let args = Args::parse();
    let t_total = Instant::now();

    eprintln!("Loading model from {}...", args.model.display());
    let mut pipeline = Pipeline::from_dir(&args.model).unwrap_or_else(|e| {
        eprintln!("Failed to load model: {e}");
        std::process::exit(1);
    });
    let num_layers = pipeline.model.config.num_layers;
    let hidden = pipeline.model.config.hidden_size;
    let orig_inter = pipeline.model.config.intermediate_size;
    eprintln!("Loaded: {num_layers} layers, hidden={hidden}, intermediate={orig_inter}");

    let passages: Vec<String> = if let Some(ref path) = args.corpus {
        let raw = std::fs::read_to_string(path).unwrap_or_else(|e| {
            eprintln!("Failed to read corpus {}: {e}", path.display());
            std::process::exit(1);
        });
        raw.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(ToOwned::to_owned)
            .collect()
    } else {
        DEFAULT_CORPUS.iter().map(|s| (*s).to_string()).collect()
    };

    let mut tokenized: Vec<Vec<u32>> = Vec::with_capacity(passages.len());
    let mut total_toks = 0usize;
    for p in &passages {
        if let Ok(mut ids) = pipeline.tokenizer.encode(p) {
            ids.truncate(args.max_seq_len);
            if !ids.is_empty() {
                total_toks += ids.len();
                tokenized.push(ids);
            }
        }
    }
    let seq_refs: Vec<&[u32]> = tokenized.iter().map(Vec::as_slice).collect();
    eprintln!(
        "Tokenized {} calibration passages ({total_toks} tokens total)",
        seq_refs.len()
    );

    let target_layers: Option<Vec<usize>> = args.layers.as_ref().map(|spec| {
        spec.split(',')
            .filter_map(|s| s.trim().parse::<usize>().ok())
            .filter(|&l| l < num_layers)
            .collect()
    });

    let cfg = BilinearDistillConfig {
        width_ratio: args.width_ratio,
        steps: args.steps,
        batch_size: args.batch_size,
        lr: args.lr,
        ..BilinearDistillConfig::default()
    };

    let (ckpt, reports) = pipeline
        .model
        .distill_mlps_to_bilinear(&seq_refs, target_layers.as_deref(), &cfg);

    let mut probe_dir = vec![0.0f32; hidden];
    probe_dir[0] = 1.0;

    for rep in &reports {
        let tensor_note = if args.analyze_tensor {
            let spec = analyze_bilinear_interaction_spectrum(
                &pipeline.model.layers[rep.layer_idx].mlp,
                &probe_dir,
                16,
                20,
            );
            format!(" | Q_u top16_E={:.1}%", spec.top_k_energy_fraction * 100.0)
        } else {
            String::new()
        };
        eprintln!(
            "  L{:02}: {} -> {} | closed-form err={:.4} -> AdamW err={:.4} ({:.2}s){tensor_note}",
            rep.layer_idx,
            rep.orig_intermediate,
            rep.new_intermediate,
            rep.closedform_train_rel_err,
            rep.final_train_rel_err,
            rep.elapsed_secs,
        );
    }

    ckpt.save(&args.output).unwrap_or_else(|e| {
        eprintln!("Failed to save KBL1 checkpoint {}: {e}", args.output.display());
        std::process::exit(1);
    });
    let file_mb = std::fs::metadata(&args.output)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);
    eprintln!(
        "Saved {} distilled bilinear layers to {} ({file_mb:.2} MB) in {:.1}s",
        ckpt.layers.len(),
        args.output.display(),
        t_total.elapsed().as_secs_f32()
    );
}
