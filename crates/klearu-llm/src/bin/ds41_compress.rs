//! Streaming offline DeepSeek-V4.1 MoE compressor, sidecar packer, and prune-mask CLI (`ds41-compress`).
//!
//! Supported workflows:
//! 1. `.kds41` RAM-resident MoE compression: `--mode grassmann-tucker | delta-moe | hybrid-hot-delta`
//! 2. Pre-packed contiguous `.kdsx` expert sidecar: `--sidecar-q2 <path>` or `--sidecar-t158 <path>`
//! 3. Domain-specialized zero-disk prune mask: `--build-prune-mask <path> --keep-ratio <0.5>`

use std::path::PathBuf;

use clap::Parser;
use klearu_accel::leech::LeechBits;
use klearu_llm::ds41_compress::{
    convert_deepseek_v41_dir, Ds41CompressAlgorithm, Ds41CompressOptions,
};
use klearu_llm::ds41_sidecar::{
    build_ds41_expert_sidecar, build_prune_mask_from_checkpoint, ExpertPruneMask, SidecarFormat,
};

#[derive(Parser, Debug)]
#[command(
    name = "ds41-compress",
    about = "Streaming DeepSeek-V4.1 MoE compressor (.kds41), pre-packed expert sidecar builder (.kdsx), and domain prune-mask tool"
)]
struct Args {
    /// Source HuggingFace DeepSeek-V4.1 checkpoint directory (config.json + *.safetensors)
    #[arg(long)]
    model_dir: PathBuf,

    /// Output directory for experts.kds41, kds41_manifest.json, and copied metadata files
    #[arg(long)]
    output_dir: Option<PathBuf>,

    /// Compression algorithm: `grassmann-tucker`, `delta-moe`, or `hybrid-hot-delta`
    #[arg(long, default_value = "grassmann-tucker")]
    mode: String,

    /// Target compressed expert archive size in GB for automatic rank selection (ignored if --rank is set)
    #[arg(long, default_value_t = 36.0)]
    target_gb: f32,

    /// Explicit subspace / delta rank overriding --target-gb
    #[arg(long)]
    rank: Option<usize>,

    /// Number of full-rank Q2_UE8M0 hot experts per layer for `--mode hybrid-hot-delta` (default 48)
    #[arg(long, default_value_t = 48)]
    hot_experts_per_layer: usize,

    /// Optional HotExpertManifest JSON path ranking hottest experts per layer (used by hybrid-hot-delta & --build-prune-mask)
    #[arg(long)]
    hot_manifest: Option<PathBuf>,

    /// Optional Grassmann-Tucker shared input rank override (v_in: [r_in, hidden])
    #[arg(long)]
    r_in: Option<usize>,

    /// Optional Grassmann-Tucker gate/up output rank override (u_gate/u_up: [inter, r_mid])
    #[arg(long)]
    r_mid: Option<usize>,

    /// Optional Grassmann-Tucker down input rank override (v_mid: [r_mid_down, inter])
    #[arg(long)]
    r_mid_down: Option<usize>,

    /// Optional Grassmann-Tucker down output rank override (u_down: [hidden, r_out_down])
    #[arg(long)]
    r_out_down: Option<usize>,

    /// Core / delta factor bit-width: `8` (symmetric per-row INT8) or `16` (BF16)
    #[arg(long, default_value_t = 8)]
    core_bits: u8,

    /// Optional Leech lattice quantization hint recorded for backbone weights (`1.5` or `2.5`)
    #[arg(long)]
    backbone_leech_bits: Option<String>,

    /// Optional cap on the number of MoE layers to process (useful for smoke tests)
    #[arg(long)]
    max_layers: Option<usize>,

    /// Deterministic PRNG seed
    #[arg(long, default_value_t = 0xD541_C0DE_0001)]
    seed: u64,

    /// Do not symlink original safetensors backbone shards into --output-dir
    #[arg(long)]
    no_link_backbone: bool,

    /// Build a 4096B-aligned pre-packed 2.25-bpw Q2_UE8M0 `.kdsq2` expert sidecar at this path
    #[arg(long)]
    sidecar_q2: Option<PathBuf>,

    /// Build a 4096B-aligned pre-packed 1.85-bpw T158_UE8M0 `.kdst158` expert sidecar at this path
    #[arg(long)]
    sidecar_t158: Option<PathBuf>,

    /// Build a zero-disk domain-specialized ExpertPruneMask JSON file at this path
    #[arg(long)]
    build_prune_mask: Option<PathBuf>,

    /// Fraction of routed experts per layer to keep when building a prune mask (e.g. 0.5)
    #[arg(long, default_value_t = 0.5)]
    keep_ratio: f32,

    /// Optional ExpertPruneMask JSON path to filter experts written into a `.kdsx` sidecar
    #[arg(long)]
    prune_mask: Option<PathBuf>,
}

fn parse_mode(raw: &str) -> Result<Ds41CompressAlgorithm, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "grassmann-tucker" | "grassmann_tucker" | "tucker" | "gt" => {
            Ok(Ds41CompressAlgorithm::GrassmannTucker)
        }
        "delta-moe" | "delta_moe" | "delta" => Ok(Ds41CompressAlgorithm::DeltaMoe),
        "hybrid-hot-delta" | "hybrid_hot_delta" | "hybrid" | "hot-delta" => {
            Ok(Ds41CompressAlgorithm::HybridHotDelta)
        }
        other => Err(format!(
            "unsupported --mode '{other}' (expected 'grassmann-tucker', 'delta-moe', or 'hybrid-hot-delta')"
        )),
    }
}

fn parse_leech_bits(raw: &str) -> Result<LeechBits, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1.5" | "1_5" | "bit1_5" => Ok(LeechBits::Bit1_5),
        "2.5" | "2_5" | "bit2_5" => Ok(LeechBits::Bit2_5),
        other => Err(format!(
            "unsupported --backbone-leech-bits '{other}' (expected '1.5' or '2.5')"
        )),
    }
}

fn main() {
    let args = Args::parse();

    // Workflow 1: Build zero-disk domain ExpertPruneMask JSON.
    if let Some(ref mask_out) = args.build_prune_mask {
        let mask = build_prune_mask_from_checkpoint(
            &args.model_dir,
            args.hot_manifest.as_deref(),
            args.keep_ratio,
            None,
        )
        .unwrap_or_else(|e| {
            eprintln!("Failed to build expert prune mask: {e}");
            std::process::exit(1);
        });
        mask.save(mask_out).unwrap_or_else(|e| {
            eprintln!("Failed to save expert prune mask to {}: {e}", mask_out.display());
            std::process::exit(1);
        });
        let compiled = mask.compile();
        eprintln!(
            "Saved ExpertPruneMask ({} layers, {}/layer = {:.1}% live) -> {}",
            mask.num_layers,
            mask.layers.first().map_or(0, Vec::len),
            compiled.live_fraction() * 100.0,
            mask_out.display()
        );
        if args.sidecar_q2.is_none() && args.sidecar_t158.is_none() && args.output_dir.is_none() {
            return;
        }
    }

    // Workflow 2: Build pre-packed contiguous `.kdsx` expert sidecar (Q2 or T158).
    if let Some((sc_path, sc_fmt)) = args
        .sidecar_q2
        .as_ref()
        .map(|p| (p, SidecarFormat::Q2))
        .or_else(|| args.sidecar_t158.as_ref().map(|p| (p, SidecarFormat::T158)))
    {
        let mask = args.prune_mask.as_deref().map(|p| {
            ExpertPruneMask::load(p).unwrap_or_else(|e| {
                eprintln!("Failed to load --prune-mask {}: {e}", p.display());
                std::process::exit(1);
            })
        });
        let rep = build_ds41_expert_sidecar(
            &args.model_dir,
            sc_path,
            sc_fmt,
            args.max_layers,
            mask.as_ref(),
            true,
        )
        .unwrap_or_else(|e| {
            eprintln!("Sidecar build failed: {e}");
            std::process::exit(1);
        });
        eprintln!(
            "\nDone! Built {} sidecar: {} experts ({} layers) -> {:.2} GB in {:.1}s ({})",
            rep.format.as_str(),
            rep.written_experts,
            rep.num_layers,
            rep.total_bytes as f64 / 1e9,
            rep.elapsed_secs,
            sc_path.display()
        );
        if args.output_dir.is_none() {
            return;
        }
    }

    // Workflow 3: Stream `.kds41` compressed MoE archive.
    let Some(output_dir) = args.output_dir else {
        eprintln!("Error: specify --output-dir (for .kds41 compression), --sidecar-q2/--sidecar-t158, or --build-prune-mask");
        std::process::exit(2);
    };

    let algorithm = parse_mode(&args.mode).unwrap_or_else(|e| {
        eprintln!("Error: {e}");
        std::process::exit(2);
    });
    if args.core_bits != 8 && args.core_bits != 16 {
        eprintln!(
            "Error: unsupported --core-bits {} (expected 8 or 16)",
            args.core_bits
        );
        std::process::exit(2);
    }
    let backbone_leech_bits = args.backbone_leech_bits.as_deref().map(|s| {
        parse_leech_bits(s).unwrap_or_else(|e| {
            eprintln!("Error: {e}");
            std::process::exit(2);
        })
    });

    let opts = Ds41CompressOptions {
        algorithm,
        target_gb: args.target_gb,
        explicit_rank: args.rank,
        r_in: args.r_in,
        r_mid: args.r_mid,
        r_mid_down: args.r_mid_down,
        r_out_down: args.r_out_down,
        hot_experts_per_layer: args.hot_experts_per_layer,
        hot_manifest_path: args.hot_manifest,
        core_bits: args.core_bits,
        backbone_leech_bits,
        max_layers: args.max_layers,
        seed: args.seed,
        link_backbone_shards: !args.no_link_backbone,
        verbose: true,
    };

    let manifest = convert_deepseek_v41_dir(&args.model_dir, &output_dir, &opts)
        .unwrap_or_else(|e| {
            eprintln!("Compression failed: {e}");
            std::process::exit(1);
        });

    eprintln!(
        "\nDone! Compressed {} MoE layers ({} experts/layer): {:.2} GB -> {:.2} GB ({:.2}x) | mean_cos={:.5} min_cos={:.5} | {:.1}s",
        manifest.num_layers,
        manifest.num_experts,
        manifest.total_original_expert_bytes as f64 / 1e9,
        manifest.total_compressed_bytes as f64 / 1e9,
        manifest.compression_ratio,
        manifest.mean_probe_cosine,
        manifest.min_probe_cosine,
        manifest.total_elapsed_secs
    );
    eprintln!(
        "Output: {} (manifest: {})",
        output_dir.join(&manifest.experts_file).display(),
        output_dir.join("kds41_manifest.json").display()
    );
}
