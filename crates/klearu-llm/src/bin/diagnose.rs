//! Model diagnostic tool: validates model loading, plaintext forward pass,
//! and optional dense-vs-sparse (CATS/TEAL or DejaVu) quality & throughput comparison.
//!
//! Usage: diagnose <model_dir> [--prompt <text>] [--gen-tokens <n>]
//!                 [--cats-keep <f32>] [--cats-cal <path>] [--teal-keep <f32>]
//!                 [--kv-sparse] [--sparse] [--head-keep <f32>] [--neuron-keep <f32>]

use std::cmp::Ordering;
use std::path::PathBuf;
use std::time::Instant;

use klearu_llm::cats_teal::{CatsTealCalibration, RuntimeSparsityConfig};
use klearu_llm::generate::pipeline::detect_eos_tokens;
use klearu_llm::generate::sampler::{sample, SamplerConfig};
use klearu_llm::model::attention::KvSparsityConfig;
use klearu_llm::model::block::AttentionLayer;
use klearu_llm::similarity::cosine_similarity;
use klearu_llm::tokenizer::Tokenizer;

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> &'a str {
    *i += 1;
    if *i >= args.len() {
        eprintln!("ERROR: Missing value for {flag}");
        std::process::exit(1);
    }
    &args[*i]
}

/// Sort `(token_id, logit)` pairs descending, placing NaNs last safely (never panics).
fn sort_logits_desc(logits: &[f32]) -> Vec<(usize, f32)> {
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| match (a.1.is_nan(), b.1.is_nan()) {
        (true, true) => a.0.cmp(&b.0),
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)),
    });
    indexed
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage: {} <model_dir> [--prompt <text>] [--gen-tokens <n>] [--cats-keep <f32>] [--cats-cal <path>] [--teal-keep <f32>] [--kv-sparse] [--sparse] [--head-keep <f32>] [--neuron-keep <f32>]",
            args[0]
        );
        eprintln!();
        eprintln!("Diagnoses model loading, plaintext inference, and optional dense-vs-sparse accuracy & tok/s.");
        std::process::exit(1);
    }

    let model_dir = PathBuf::from(&args[1]);
    let mut prompt = "Hello, how are you?".to_string();
    let mut gen_steps = 20usize;
    let mut cats_keep: Option<f32> = None;
    let mut teal_keep: Option<f32> = None;
    let mut cats_cal_path: Option<PathBuf> = None;
    let mut kv_sparse = false;
    let mut use_dejavu = false;
    #[allow(unused_variables, unused_assignments)]
    let mut head_keep = 0.5f32;
    #[allow(unused_variables, unused_assignments)]
    let mut neuron_keep = 0.5f32;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" => {
                prompt = next_arg(&args, &mut i, "--prompt").to_string();
            }
            "--gen-tokens" => {
                gen_steps = next_arg(&args, &mut i, "--gen-tokens")
                    .parse()
                    .expect("Invalid --gen-tokens");
            }
            "--cats-keep" => {
                cats_keep = Some(
                    next_arg(&args, &mut i, "--cats-keep")
                        .parse()
                        .expect("Invalid --cats-keep"),
                );
            }
            "--cats-cal" => {
                cats_cal_path = Some(PathBuf::from(next_arg(&args, &mut i, "--cats-cal")));
            }
            "--teal-keep" => {
                teal_keep = Some(
                    next_arg(&args, &mut i, "--teal-keep")
                        .parse()
                        .expect("Invalid --teal-keep"),
                );
            }
            "--kv-sparse" => {
                kv_sparse = true;
            }
            "--sparse" => {
                use_dejavu = true;
            }
            "--head-keep" | "--head-sparsity" => {
                head_keep = next_arg(&args, &mut i, "--head-keep")
                    .parse()
                    .expect("Invalid --head-keep");
            }
            "--neuron-keep" | "--neuron-sparsity" => {
                neuron_keep = next_arg(&args, &mut i, "--neuron-keep")
                    .parse()
                    .expect("Invalid --neuron-keep");
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(1);
            }
        }
        i += 1;
    }

    // 1. Load config
    eprintln!("=== Model Diagnostics ===\n");
    eprintln!("Model directory: {}", model_dir.display());

    let config_path = model_dir.join("config.json");
    let config = klearu_llm::config::LlmConfig::from_file(&config_path).unwrap_or_else(|e| {
        eprintln!("ERROR: Failed to load config.json: {e}");
        std::process::exit(1);
    });

    eprintln!("\n--- Config ---");
    eprintln!("  vocab_size:       {}", config.vocab_size);
    eprintln!("  hidden_size:      {}", config.hidden_size);
    eprintln!("  num_heads:        {}", config.num_heads);
    eprintln!("  num_kv_heads:     {}", config.num_kv_heads);
    eprintln!("  head_dim:         {}", config.head_dim);
    eprintln!("  intermediate_size:{}", config.intermediate_size);
    eprintln!("  num_layers:       {}", config.num_layers);
    eprintln!("  max_seq_len:      {}", config.max_seq_len);
    eprintln!("  rope_theta:       {}", config.rope_theta);
    eprintln!("  rms_norm_eps:     {}", config.rms_norm_eps);
    eprintln!("  tie_word_embeddings: {}", config.tie_word_embeddings);
    eprintln!("  GQA group_size:   {}", config.gqa_group_size());
    if config.is_qwen35() {
        eprintln!("  model_type:       Qwen3.5");
        eprintln!("  attn_output_gate: {}", config.attn_output_gate);
        eprintln!("  linear_heads:     {}", config.linear_num_key_heads);
        eprintln!("  linear_key_dim:   {}", config.linear_key_head_dim);
        eprintln!("  linear_value_dim: {}", config.linear_value_head_dim);
        eprintln!("  partial_rotary:   {}", config.partial_rotary_factor());
        let linear_count = (0..config.num_layers)
            .filter(|&i| config.layer_type(i) == klearu_llm::config::LayerType::LinearAttention)
            .count();
        eprintln!("  linear_attn layers: {}/{}", linear_count, config.num_layers);
    }

    // 2. Detect EOS tokens
    let eos = detect_eos_tokens(&model_dir);
    eprintln!("\n--- EOS Tokens ---");
    eprintln!("  Detected: {:?}", eos);

    // 3. Load model
    eprintln!("\n--- Loading Model ---");
    let t_load = Instant::now();
    let mut model = klearu_llm::weight::load_model(&model_dir).unwrap_or_else(|e| {
        eprintln!("ERROR: Failed to load model: {e}");
        std::process::exit(1);
    });
    eprintln!("  Model loaded in {:.2}s.", t_load.elapsed().as_secs_f64());

    // 4. Check weight statistics (supports both native BF16 and FP32 Linear layers)
    eprintln!("\n--- Weight Statistics ---");

    let emb_weights = model.embedding.weights.as_raw_slice();
    let emb_nonzero = emb_weights.iter().filter(|&&v| v != 0.0).count();
    let emb_total = emb_weights.len();
    eprintln!(
        "  embedding: {}/{} non-zero ({:.1}%)",
        emb_nonzero,
        emb_total,
        if emb_total > 0 {
            100.0 * emb_nonzero as f64 / emb_total as f64
        } else {
            0.0
        }
    );

    let norm_nonzero = model.final_norm.weight.iter().filter(|&&v| v != 0.0).count();
    eprintln!(
        "  final_norm: {}/{} non-zero",
        norm_nonzero,
        model.final_norm.weight.len()
    );

    let mut total_layer_nonzero = 0usize;
    let mut total_layer_weights = 0usize;
    let mut bf16_projs = 0usize;
    let mut f32_projs = 0usize;

    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let mut layer_nonzero = 0usize;
        let mut layer_total = 0usize;

        layer_nonzero += layer.attn_norm.weight.iter().filter(|&&v| v != 0.0).count();
        layer_total += layer.attn_norm.weight.len();
        layer_nonzero += layer.mlp_norm.weight.iter().filter(|&&v| v != 0.0).count();
        layer_total += layer.mlp_norm.weight.len();

        let mut account_linear = |proj: &klearu_llm::model::linear::Linear,
                                  nz_acc: &mut usize,
                                  tot_acc: &mut usize| {
            let (nz, tot) = proj.nonzero_counts();
            *nz_acc += nz;
            *tot_acc += tot;
            if proj.is_bf16() {
                bf16_projs += 1;
            } else {
                f32_projs += 1;
            }
        };

        match &layer.attention {
            AttentionLayer::Standard(attn) => {
                for proj in [&attn.q_proj, &attn.k_proj, &attn.v_proj, &attn.o_proj] {
                    account_linear(proj, &mut layer_nonzero, &mut layer_total);
                }
            }
            AttentionLayer::GatedDeltaNet(dn) => {
                for proj in [
                    &dn.in_proj_qkv,
                    &dn.in_proj_z,
                    &dn.in_proj_a,
                    &dn.in_proj_b,
                    &dn.out_proj,
                ] {
                    account_linear(proj, &mut layer_nonzero, &mut layer_total);
                }
                layer_nonzero += dn.conv_weight.iter().filter(|&&v| v != 0.0).count();
                layer_total += dn.conv_weight.len();
                layer_nonzero += dn.dt_bias.iter().filter(|&&v| v != 0.0).count();
                layer_total += dn.dt_bias.len();
                layer_nonzero += dn.a_log.iter().filter(|&&v| v != 0.0).count();
                layer_total += dn.a_log.len();
                layer_nonzero += dn.norm_weight.iter().filter(|&&v| v != 0.0).count();
                layer_total += dn.norm_weight.len();
            }
        }

        for proj in [&layer.mlp.gate_proj, &layer.mlp.up_proj, &layer.mlp.down_proj] {
            account_linear(proj, &mut layer_nonzero, &mut layer_total);
        }

        let layer_kind = match &layer.attention {
            AttentionLayer::Standard(_) => "full",
            AttentionLayer::GatedDeltaNet(_) => "linear",
        };

        if layer_idx < 3 || layer_idx == config.num_layers - 1 {
            eprintln!(
                "  layer {} ({}): {}/{} non-zero ({:.1}%)",
                layer_idx,
                layer_kind,
                layer_nonzero,
                layer_total,
                if layer_total > 0 {
                    100.0 * layer_nonzero as f64 / layer_total as f64
                } else {
                    0.0
                }
            );
        } else if layer_idx == 3 {
            eprintln!("  ... (skipping middle layers) ...");
        }

        total_layer_nonzero += layer_nonzero;
        total_layer_weights += layer_total;
    }
    eprintln!(
        "  TOTAL layers: {}/{} non-zero ({:.1}%), projections: {} BF16, {} FP32",
        total_layer_nonzero,
        total_layer_weights,
        if total_layer_weights > 0 {
            100.0 * total_layer_nonzero as f64 / total_layer_weights as f64
        } else {
            0.0
        },
        bf16_projs,
        f32_projs
    );

    if total_layer_nonzero == 0 {
        eprintln!("\nERROR: All layer weights are zero! Model weights were not loaded correctly.");
        std::process::exit(1);
    }

    // 5. Load tokenizer
    eprintln!("\n--- Tokenizer ---");
    let tokenizer = Tokenizer::from_file(&model_dir.join("tokenizer.json")).unwrap_or_else(|e| {
        eprintln!("ERROR: Failed to load tokenizer: {e}");
        std::process::exit(1);
    });
    eprintln!("  Tokenizer loaded.");

    // 6. Tokenize prompt
    let tokens = tokenizer.encode(&prompt).unwrap_or_else(|e| {
        eprintln!("ERROR: Failed to tokenize prompt: {e}");
        std::process::exit(1);
    });
    eprintln!("\n--- Prompt ---");
    eprintln!("  Text: \"{}\"", prompt);
    eprintln!("  Tokens: {:?}", tokens);
    eprintln!("  Token count: {}", tokens.len());

    // 7. Run dense forward pass (skipping wasted prefill lm_head!)
    eprintln!("\n--- Dense Forward Pass ---");
    model.reset_kv_caches();

    let t_pf = Instant::now();
    if tokens.len() > 1 {
        let _ = model.forward_prefill_hidden(&tokens[..tokens.len() - 1]);
        eprintln!(
            "  Prefilled {} tokens in {:.1} ms (no wasted lm_head).",
            tokens.len() - 1,
            t_pf.elapsed().as_secs_f64() * 1000.0
        );
    }

    let base_pos = tokens.len().max(1);
    let last_token = *tokens.last().unwrap_or(&0);
    eprintln!("\n--- Per-Layer Norms (last token) ---");
    let dense_first_logits = model.forward_decode_debug(last_token, base_pos - 1);

    eprintln!("  Logits: {} values", dense_first_logits.len());
    let nan_count = dense_first_logits.iter().filter(|v| v.is_nan()).count();
    let inf_count = dense_first_logits.iter().filter(|v| v.is_infinite()).count();
    if nan_count > 0 || inf_count > 0 {
        eprintln!(
            "  WARNING: {} NaN, {} Inf values in logits!",
            nan_count, inf_count
        );
    }

    let logit_min = dense_first_logits
        .iter()
        .copied()
        .filter(|v| !v.is_nan())
        .fold(f32::INFINITY, f32::min);
    let logit_max = dense_first_logits
        .iter()
        .copied()
        .filter(|v| !v.is_nan())
        .fold(f32::NEG_INFINITY, f32::max);
    let logit_mean: f32 = dense_first_logits.iter().sum::<f32>() / dense_first_logits.len() as f32;
    eprintln!(
        "  Logit range: [{:.4}, {:.4}], mean: {:.4}",
        logit_min, logit_max, logit_mean
    );

    let dense_ranked = sort_logits_desc(&dense_first_logits);
    eprintln!("\n--- Top 10 Predicted Tokens (Dense) ---");
    for (rank, &(idx, logit)) in dense_ranked.iter().take(10).enumerate() {
        let text = tokenizer
            .decode(&[idx as u32])
            .unwrap_or_else(|_| format!("<id:{idx}>"));
        eprintln!("  #{}: token {} ({:?}) logit={:.4}", rank + 1, idx, text, logit);
    }

    // 8. Dense greedy generation (timed, guarding final decode step)
    eprintln!("\n--- Dense Generation (greedy, {gen_steps} tokens) ---");
    let sampler = SamplerConfig {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
    };

    let mut all_ids: Vec<u32> = tokens.clone();
    let mut logits = dense_first_logits.clone();
    let mut output = String::new();
    let mut dense_decode_steps = 0usize;
    let t_dense_gen = Instant::now();

    for step in 0..gen_steps {
        let next_token = sample(&mut logits, &sampler, &all_ids, &mut rand::thread_rng());
        if eos.contains(&next_token) {
            eprintln!("  [EOS at step {}]", step);
            break;
        }
        all_ids.push(next_token);
        if let Ok(text) = tokenizer.decode(&[next_token]) {
            output.push_str(&text);
        }
        if step + 1 < gen_steps {
            logits = model.forward_decode(next_token, base_pos + step);
            dense_decode_steps += 1;
        }
    }
    let dense_gen_secs = t_dense_gen.elapsed().as_secs_f64();
    let dense_tok_s = if dense_gen_secs > 0.0 && dense_decode_steps > 0 {
        dense_decode_steps as f64 / dense_gen_secs
    } else {
        0.0
    };
    eprintln!("  Output: \"{}\"", output);
    if dense_decode_steps > 0 {
        eprintln!(
            "  Dense decode: {} tokens in {:.2}s ({:.2} tok/s)",
            dense_decode_steps, dense_gen_secs, dense_tok_s
        );
    }

    // 9. Optional Sparse / CATS / TEAL comparison mode
    let run_cats_diag = cats_keep.is_some() || teal_keep.is_some() || cats_cal_path.is_some() || kv_sparse;
    if run_cats_diag {
        eprintln!("\n--- Sparse Comparison (CATS / TEAL / KV Sparsity) ---");
        let mut rt_cfg = if let Some(ref p) = cats_cal_path {
            let cal = CatsTealCalibration::load(p).unwrap_or_else(|e| {
                eprintln!("ERROR: Failed to load CATS/TEAL calibration {}: {e}", p.display());
                std::process::exit(1);
            });
            cal.validate(&model.config).unwrap_or_else(|e| {
                eprintln!("ERROR: Calibration dimension mismatch: {e}");
                std::process::exit(1);
            });
            RuntimeSparsityConfig::from_calibration(cal)
        } else {
            RuntimeSparsityConfig::default()
        };
        if let Some(ck) = cats_keep {
            rt_cfg.cats_keep_ratio = ck.clamp(0.0, 1.0);
        }
        if let Some(tk) = teal_keep {
            rt_cfg.teal_keep_ratio = tk.clamp(0.0, 1.0);
        }
        model.set_runtime_sparsity(rt_cfg);
        if kv_sparse {
            model.set_kv_sparsity(KvSparsityConfig::enabled_default());
        }
        model.prepare_for_sparsity();

        model.reset_kv_caches();
        if tokens.len() > 1 {
            let _ = model.forward_prefill_hidden(&tokens[..tokens.len() - 1]);
        }
        let sparse_first_logits = model.forward_decode(last_token, base_pos - 1);
        report_sparse_comparison(
            "CATS/TEAL",
            &dense_first_logits,
            &dense_ranked,
            &sparse_first_logits,
            &tokenizer,
        );

        let mut s_all_ids = tokens.clone();
        let mut s_logits = sparse_first_logits;
        let mut s_output = String::new();
        let mut sparse_steps = 0usize;
        let t_sparse = Instant::now();
        for step in 0..gen_steps {
            let next_token = sample(&mut s_logits, &sampler, &s_all_ids, &mut rand::thread_rng());
            if eos.contains(&next_token) {
                break;
            }
            s_all_ids.push(next_token);
            if let Ok(text) = tokenizer.decode(&[next_token]) {
                s_output.push_str(&text);
            }
            if step + 1 < gen_steps {
                s_logits = model.forward_decode(next_token, base_pos + step);
                sparse_steps += 1;
            }
        }
        let sparse_secs = t_sparse.elapsed().as_secs_f64();
        let sparse_tok_s = if sparse_secs > 0.0 && sparse_steps > 0 {
            sparse_steps as f64 / sparse_secs
        } else {
            0.0
        };
        eprintln!("  Sparse output: \"{}\"", s_output);
        if sparse_steps > 0 {
            let speedup = if dense_tok_s > 0.0 {
                sparse_tok_s / dense_tok_s
            } else {
                0.0
            };
            eprintln!(
                "  Sparse decode: {} tokens in {:.2}s ({:.2} tok/s, {:.2}x vs dense)",
                sparse_steps, sparse_secs, sparse_tok_s, speedup
            );
        }
    }

    if use_dejavu {
        #[cfg(not(feature = "sparse"))]
        {
            let _ = (head_keep, neuron_keep);
            eprintln!("\nWARNING: --sparse (DejaVu) requires building with `--features sparse`.");
        }
        #[cfg(feature = "sparse")]
        {
            use klearu_llm::sparse::predictor_store::PredictorStore;
            use klearu_llm::sparse::SparseModel;

            eprintln!(
                "\n--- Sparse Comparison (DejaVu, head_keep={head_keep}, neuron_keep={neuron_keep}) ---"
            );
            let predictors_dir = model_dir.join("predictors");
            let store = if predictors_dir.is_dir() {
                PredictorStore::load_validated(&predictors_dir, &model.config).unwrap_or_else(|e| {
                    eprintln!("ERROR: Failed to load predictors: {e}");
                    std::process::exit(1);
                })
            } else {
                eprintln!(
                    "  WARNING: {} not found; DejaVu will fall back to dense.",
                    predictors_dir.display()
                );
                PredictorStore::new(model.config.num_layers)
            };
            for layer in &model.layers {
                layer.mlp.prepare_transposed();
            }
            let mut sparse_model = SparseModel::new(model, store, head_keep, neuron_keep);
            sparse_model.reset_kv_caches();
            if tokens.len() > 1 {
                let _ = sparse_model
                    .model
                    .forward_prefill_hidden(&tokens[..tokens.len() - 1]);
            }
            let sparse_first_logits = sparse_model.forward_decode_sparse(last_token, base_pos - 1);
            report_sparse_comparison(
                "DejaVu",
                &dense_first_logits,
                &dense_ranked,
                &sparse_first_logits,
                &tokenizer,
            );

            let mut s_all_ids = tokens.clone();
            let mut s_logits = sparse_first_logits;
            let mut s_output = String::new();
            let mut sparse_steps = 0usize;
            let t_sparse = Instant::now();
            for step in 0..gen_steps {
                let next_token =
                    sample(&mut s_logits, &sampler, &s_all_ids, &mut rand::thread_rng());
                if eos.contains(&next_token) {
                    break;
                }
                s_all_ids.push(next_token);
                if let Ok(text) = tokenizer.decode(&[next_token]) {
                    s_output.push_str(&text);
                }
                if step + 1 < gen_steps {
                    s_logits = sparse_model.forward_decode_sparse(next_token, base_pos + step);
                    sparse_steps += 1;
                }
            }
            let sparse_secs = t_sparse.elapsed().as_secs_f64();
            let sparse_tok_s = if sparse_secs > 0.0 && sparse_steps > 0 {
                sparse_steps as f64 / sparse_secs
            } else {
                0.0
            };
            eprintln!("  Sparse output: \"{}\"", s_output);
            if sparse_steps > 0 {
                let speedup = if dense_tok_s > 0.0 {
                    sparse_tok_s / dense_tok_s
                } else {
                    0.0
                };
                eprintln!(
                    "  Sparse decode: {} tokens in {:.2}s ({:.2} tok/s, {:.2}x vs dense)",
                    sparse_steps, sparse_secs, sparse_tok_s, speedup
                );
            }
        }
    }

    // 10. Summary
    eprintln!("\n=== Diagnosis Complete ===");
    if total_layer_nonzero == 0 {
        eprintln!("FAIL: No weights loaded. Check .safetensors files and tensor names.");
    } else if nan_count > 0 || inf_count > 0 {
        eprintln!("FAIL: NaN/Inf in logits. Possible numerical instability.");
    } else if logit_max == logit_min {
        eprintln!("WARN: All logits identical. Model may not be working correctly.");
    } else {
        eprintln!("OK: Plaintext model appears to work.");
    }
}

fn report_sparse_comparison(
    label: &str,
    dense_logits: &[f32],
    dense_ranked: &[(usize, f32)],
    sparse_logits: &[f32],
    tokenizer: &Tokenizer,
) {
    let cos = cosine_similarity(dense_logits, sparse_logits).unwrap_or(f64::NAN);
    let sparse_ranked = sort_logits_desc(sparse_logits);
    let dense_top1 = dense_ranked.first().map(|&(i, _)| i);
    let sparse_top1 = sparse_ranked.first().map(|&(i, _)| i);
    let top1_match = dense_top1 == sparse_top1;

    let dense_top5: Vec<usize> = dense_ranked.iter().take(5).map(|&(i, _)| i).collect();
    let sparse_top5: Vec<usize> = sparse_ranked.iter().take(5).map(|&(i, _)| i).collect();
    let top5_overlap = sparse_top5
        .iter()
        .filter(|id| dense_top5.contains(id))
        .count();

    eprintln!("  [{label}] Logit cosine similarity: {cos:.6}");
    eprintln!(
        "  [{label}] Top-1 agreement: {} (dense={:?}, sparse={:?})",
        if top1_match { "MATCH" } else { "DIFF" },
        dense_top1.map(|id| tokenizer.decode(&[id as u32]).unwrap_or_default()),
        sparse_top1.map(|id| tokenizer.decode(&[id as u32]).unwrap_or_default()),
    );
    eprintln!("  [{label}] Top-5 overlap: {top5_overlap}/5");
}
