use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};

#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
use std::sync::Arc;

use rand::SeedableRng;

use klearu_accel::e8::E8Bits;
#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
use klearu_accel::gpu::GpuBackendKind;
use klearu_accel::leech::LeechBits;
use klearu_llm::bilinear::BilinearCheckpoint;
use klearu_llm::cats_teal::{CatsTealCalibration, RuntimeSparsityConfig};
#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
use klearu_llm::config::LlmConfig;
use klearu_llm::config::ExpertCacheMode;
#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
use klearu_llm::ds41_sidecar::HotExpertManifest;
use klearu_llm::generate::chat_template::{ChatMessage, ChatTemplate};
use klearu_llm::generate::pipeline::{detect_eos_tokens, GenerateConfig, Pipeline};
#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
use klearu_llm::generate::sampler::sample;
use klearu_llm::generate::sampler::SamplerConfig;
#[cfg(feature = "sparse")]
use klearu_llm::generate::sparse_pipeline::SparsePipeline;
#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
use klearu_llm::gpu::{GpuLlmBackend, GpuLlmKvCache, GpuLlmModel};
use klearu_llm::model::attention::KvSparsityConfig;
#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
use klearu_llm::tokenizer::Tokenizer;

// --- Per-user steering-vector support (frozen-body continual learning) ---
//
// Maintains a single hidden_size-float "user vector" + Welford-style
// running per-class means alongside it. /+ /- commands during chat update
// the running stats and recompute v = μ⁺ − μ⁻; v is added scaled by α
// to every generated token's post-final-norm hidden via Pipeline's
// `generate_streaming_steered`.

const VEC_MAGIC: &[u8] = b"USERVEC1";
const STATE_MAGIC: &[u8] = b"USRSTAT1";

struct UserVector {
    hidden_size: usize,
    v: Vec<f32>,
}
impl UserVector {
    fn empty(hidden: usize) -> Self { Self { hidden_size: hidden, v: vec![0.0; hidden] } }
    fn load(path: &Path, expected: usize) -> std::io::Result<Self> {
        let mut r = std::fs::File::open(path)?;
        let mut magic = [0u8; 8]; r.read_exact(&mut magic)?;
        if magic != VEC_MAGIC {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad vec magic"));
        }
        let mut buf4 = [0u8; 4]; r.read_exact(&mut buf4)?;
        let n = u32::from_le_bytes(buf4) as usize;
        if n != expected {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "hidden size mismatch"));
        }
        let mut v = vec![0.0f32; n];
        for x in v.iter_mut() { r.read_exact(&mut buf4)?; *x = f32::from_le_bytes(buf4); }
        Ok(Self { hidden_size: n, v })
    }
    fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        w.write_all(VEC_MAGIC)?;
        w.write_all(&(self.hidden_size as u32).to_le_bytes())?;
        for x in &self.v { w.write_all(&x.to_le_bytes())?; }
        Ok(())
    }
    fn norm(&self) -> f32 { self.v.iter().map(|x| x * x).sum::<f32>().sqrt() }
}
struct WelfordState {
    n_pos: u32, n_neg: u32, mean_pos: Vec<f32>, mean_neg: Vec<f32>,
}
impl WelfordState {
    fn empty(h: usize) -> Self { Self { n_pos: 0, n_neg: 0, mean_pos: vec![0.0; h], mean_neg: vec![0.0; h] } }
    fn load(path: &Path, expected: usize) -> std::io::Result<Self> {
        let mut r = std::fs::File::open(path)?;
        let mut magic = [0u8; 8]; r.read_exact(&mut magic)?;
        if magic != STATE_MAGIC {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad state magic"));
        }
        let mut buf4 = [0u8; 4];
        r.read_exact(&mut buf4)?; let n_pos = u32::from_le_bytes(buf4);
        r.read_exact(&mut buf4)?; let n_neg = u32::from_le_bytes(buf4);
        let mut mean_pos = vec![0.0f32; expected];
        for v in mean_pos.iter_mut() { r.read_exact(&mut buf4)?; *v = f32::from_le_bytes(buf4); }
        let mut mean_neg = vec![0.0f32; expected];
        for v in mean_neg.iter_mut() { r.read_exact(&mut buf4)?; *v = f32::from_le_bytes(buf4); }
        Ok(Self { n_pos, n_neg, mean_pos, mean_neg })
    }
    fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        w.write_all(STATE_MAGIC)?;
        w.write_all(&self.n_pos.to_le_bytes())?;
        w.write_all(&self.n_neg.to_le_bytes())?;
        for v in &self.mean_pos { w.write_all(&v.to_le_bytes())?; }
        for v in &self.mean_neg { w.write_all(&v.to_le_bytes())?; }
        Ok(())
    }
    fn observe(&mut self, label: i8, h: &[f32]) {
        let (n, mean) = if label > 0 { (&mut self.n_pos, &mut self.mean_pos) }
                         else { (&mut self.n_neg, &mut self.mean_neg) };
        *n += 1;
        let inv = 1.0f32 / *n as f32;
        for (i, &v) in h.iter().enumerate() {
            mean[i] += (v - mean[i]) * inv;
        }
    }
    fn vector(&self) -> Vec<f32> {
        if self.n_pos == 0 || self.n_neg == 0 { return vec![0.0; self.mean_pos.len()]; }
        self.mean_pos.iter().zip(self.mean_neg.iter()).map(|(p, n)| p - n).collect()
    }
}

// Power-iteration PCA: compute top-K right singular vectors of the
// data matrix X (rows = samples, cols = hidden_size). Uses the
// X X^T trick: when n_samples ≪ hidden_size, eigendecompose the
// small n×n Gram matrix instead of the d×d covariance. Returns
// (sigma_k, v_k) pairs where v_k is normalised in hidden space.
fn pca_top_k(rows: &[Vec<f32>], k: usize) -> Vec<(f32, Vec<f32>)> {
    let n = rows.len();
    if n == 0 || k == 0 { return Vec::new(); }
    let d = rows[0].len();
    if d == 0 { return Vec::new(); }

    // Build n × n Gram matrix M = X X^T (symmetric, PSD).
    let mut m = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in i..n {
            let dot: f32 = rows[i].iter().zip(rows[j].iter()).map(|(a, b)| a * b).sum();
            m[i][j] = dot;
            m[j][i] = dot;
        }
    }

    let k = k.min(n);
    let mut result: Vec<(f32, Vec<f32>)> = Vec::with_capacity(k);
    for component_idx in 0..k {
        // Power iteration on m to find its top eigenvector.
        let mut u = vec![1.0f32 / (n as f32).sqrt(); n];
        if component_idx < n {
            // Diversify init by using a row vector for variation.
            u[component_idx] = 1.0;
            let n2: f32 = u.iter().map(|x| x*x).sum::<f32>().sqrt();
            if n2 > 0.0 { for v in u.iter_mut() { *v /= n2; } }
        }
        let mut lambda = 0.0f32;
        for _ in 0..80 {
            let mut next = vec![0.0f32; n];
            for i in 0..n {
                for j in 0..n {
                    next[i] += m[i][j] * u[j];
                }
            }
            let nrm: f32 = next.iter().map(|x| x*x).sum::<f32>().sqrt();
            if nrm < 1e-9 { lambda = 0.0; break; }
            for v in next.iter_mut() { *v /= nrm; }
            // λ ≈ u^T M u (Rayleigh quotient)
            let mut mu = vec![0.0f32; n];
            for i in 0..n {
                for j in 0..n { mu[i] += m[i][j] * next[j]; }
            }
            lambda = next.iter().zip(mu.iter()).map(|(a, b)| a * b).sum::<f32>();
            u = next;
        }
        if lambda <= 0.0 { break; }
        // Right singular vector: v_k = (X^T u_k) / σ_k
        let mut v = vec![0.0f32; d];
        for j in 0..d {
            for i in 0..n { v[j] += u[i] * rows[i][j]; }
        }
        let sigma = v.iter().map(|x| x*x).sum::<f32>().sqrt();
        if sigma > 1e-9 {
            for x in v.iter_mut() { *x /= sigma; }
        }
        result.push((sigma, v));
        // Deflate: M ← M − λ u u^T
        for i in 0..n {
            for j in 0..n {
                m[i][j] -= lambda * u[i] * u[j];
            }
        }
    }
    result
}

// Read just (text, hidden) pairs from a klearu Capture file (.bin).
// Format: 4-byte magic "KLTI", u32 version (=2), length-prefixed model_id,
// u32 hidden_size, u32 gate_size, u32 target_layer (MAX=None), u32 num_samples,
// then per sample: length-prefixed text, u32 token_count, hidden_size×f32 hidden,
// gate_size×f32 gate_preact.
fn load_probe_dict(path: &Path, expected_hidden: usize) -> std::io::Result<Vec<(String, Vec<f32>)>> {
    let mut r = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut magic = [0u8; 4]; r.read_exact(&mut magic)?;
    if &magic != b"KLTI" {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a klearu capture"));
    }
    let mut buf4 = [0u8; 4];
    r.read_exact(&mut buf4)?; let _version = u32::from_le_bytes(buf4);
    // model_id
    r.read_exact(&mut buf4)?; let mid_len = u32::from_le_bytes(buf4) as usize;
    let mut mid = vec![0u8; mid_len]; r.read_exact(&mut mid)?;
    r.read_exact(&mut buf4)?; let hidden_size = u32::from_le_bytes(buf4) as usize;
    if hidden_size != expected_hidden {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
            format!("dict hidden_size {hidden_size} ≠ model {expected_hidden}")));
    }
    r.read_exact(&mut buf4)?; let gate_size = u32::from_le_bytes(buf4) as usize;
    r.read_exact(&mut buf4)?; let _target_layer = u32::from_le_bytes(buf4);
    r.read_exact(&mut buf4)?; let num_samples = u32::from_le_bytes(buf4) as usize;

    let mut out = Vec::with_capacity(num_samples);
    for _ in 0..num_samples {
        r.read_exact(&mut buf4)?;
        let text_len = u32::from_le_bytes(buf4) as usize;
        let mut tbuf = vec![0u8; text_len]; r.read_exact(&mut tbuf)?;
        let text = String::from_utf8(tbuf).unwrap_or_default();
        r.read_exact(&mut buf4)?; // token_count
        let mut h = vec![0.0f32; hidden_size];
        for v in h.iter_mut() { r.read_exact(&mut buf4)?; *v = f32::from_le_bytes(buf4); }
        for _ in 0..gate_size { r.read_exact(&mut buf4)?; }
        out.push((text, h));
    }
    Ok(out)
}

// Load a steering vector from the vector_library on-disk format.
// Format mirrors UserVector: 8-byte magic + 4-byte hidden_size + f32×hidden_size.
// vector_library writes a Translator-format .vec which is more elaborate,
// so both are accepted: Translator-format is tried first, then UserVector-format.
fn load_persona_vec(path: &Path, expected_hidden: usize) -> std::io::Result<Vec<f32>> {
    let mut r = std::fs::File::open(path)?;
    // First peek: 8 bytes (UserVector magic is 8 bytes; Translator uses 4-byte "KLTT" + version u32).
    let mut head = [0u8; 8];
    r.read_exact(&mut head)?;
    if &head == VEC_MAGIC {
        // UserVector format: [magic 8][hidden_size u32][f32 × hidden_size]
        let mut buf4 = [0u8; 4]; r.read_exact(&mut buf4)?;
        let n = u32::from_le_bytes(buf4) as usize;
        if n != expected_hidden {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("persona hidden_size {n} ≠ model {expected_hidden}")));
        }
        let mut v = vec![0.0f32; n];
        for x in v.iter_mut() { r.read_exact(&mut buf4)?; *x = f32::from_le_bytes(buf4); }
        return Ok(v);
    }
    // Translator format (vector_library writes this): "KLTT"[4] + version u32 + ...
    if &head[..4] == b"KLTT" {
        // magic[4] + version[4] = 8 bytes have already been consumed.
        let mut buf4 = [0u8; 4];
        // skip source_id and target_id
        for _ in 0..2 {
            r.read_exact(&mut buf4)?;
            let n = u32::from_le_bytes(buf4) as usize;
            let mut s = vec![0u8; n]; r.read_exact(&mut s)?;
        }
        r.read_exact(&mut buf4)?;
        let source_hidden = u32::from_le_bytes(buf4) as usize;
        r.read_exact(&mut buf4)?;
        let target_hidden = u32::from_le_bytes(buf4) as usize;
        if target_hidden != expected_hidden {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("persona target_hidden {target_hidden} ≠ model {expected_hidden}")));
        }
        // skip source_layer (u32), target_layer (u32), lambda (f32), n_train (u32)
        for _ in 0..4 { r.read_exact(&mut buf4)?; }
        // skip a_means
        for _ in 0..source_hidden { r.read_exact(&mut buf4)?; }
        // read b_means — this IS the steering vector for vector_library output
        let mut v = vec![0.0f32; target_hidden];
        for x in v.iter_mut() { r.read_exact(&mut buf4)?; *x = f32::from_le_bytes(buf4); }
        return Ok(v);
    }
    Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
        format!("unknown vector format magic: {head:?}")))
}

macro_rules! run_chat_loop {
    ($pipeline:expr, $template:expr, $config:expr, $system_msg:expr, $user_state:expr, $library:expr, $calibration_name:expr, $profiles_path:expr, $cache_path:expr, $cache_threshold:expr) => {{
        let mut rng = rand::rngs::StdRng::from_entropy();
        let mut history: Vec<ChatMessage> = Vec::new();

        if let Some(sys) = &$system_msg {
            history.push(ChatMessage::system(sys.clone()));
            eprintln!("System: {sys}");
        }

        eprintln!("Ready. Type a message, or /+ /- /alpha N /info /quit. Ctrl-D to quit.\n");

        let stdin = io::stdin();
        let hidden_size = $pipeline.model.config().hidden_size;
        let (vec_path, state_path, mut user_vec, mut state, mut alpha) = match &$user_state {
            Some((vp, sp, v, s, a)) => (vp.clone(), sp.clone(), UserVector { hidden_size: v.hidden_size, v: v.v.clone() }, WelfordState { n_pos: s.n_pos, n_neg: s.n_neg, mean_pos: s.mean_pos.clone(), mean_neg: s.mean_neg.clone() }, *a),
            None => (PathBuf::new(), PathBuf::new(), UserVector::empty(hidden_size), WelfordState::empty(hidden_size), 0.0),
        };
        let steering_enabled = $user_state.is_some();
        let mut last_response_hidden: Option<Vec<f32>> = None;

        // Persona library: directory of <name>.vec files. /persona <name>
        // sets `active_persona` to the loaded vector; total steering becomes
        // α * (user_vec + persona_vec).
        let persona_library: Option<PathBuf> = $library.clone();
        let mut active_persona: Option<(String, Vec<f32>)> = None;

        // Profiles: <name> => spec like "register:1.5,brevity:1.0".
        // /context <name> activates the named profile by composing the
        // referenced vectors from the persona library at the given weights.
        // Probe-cache layer: pre-generation cosine-NN over a captured
        // (prompt, response) dictionary. On a high-confidence hit, return
        // the cached response immediately, skipping generation.
        let probe_dict: Vec<(String, Vec<f32>, f32)> = match &$cache_path {
            Some(p) => match load_probe_dict(p, hidden_size) {
                Ok(entries) => {
                    eprintln!("(probe-cache: {} entries from {} at threshold {})",
                        entries.len(), p.display(), $cache_threshold);
                    entries.into_iter()
                        .map(|(t, h)| { let n = h.iter().map(|x| x*x).sum::<f32>().sqrt(); (t, h, n) })
                        .collect()
                }
                Err(e) => { eprintln!("(failed to load --cache: {e})"); Vec::new() }
            },
            None => Vec::new(),
        };
        let cache_threshold_f: f32 = $cache_threshold;

        // /topic: maintain a list of user-message hiddens for PCA-based
        // conversation table-of-contents.
        let mut user_msg_hiddens: Vec<Vec<f32>> = Vec::new();
        let mut user_msg_texts: Vec<String> = Vec::new();

        let profiles: std::collections::HashMap<String, Vec<(String, f32)>> = match &$profiles_path {
            Some(p) => {
                let txt = std::fs::read_to_string(p).unwrap_or_default();
                let mut m = std::collections::HashMap::new();
                for line in txt.lines() {
                    let line = line.trim();
                    if line.is_empty() || line.starts_with('#') { continue; }
                    let (name, spec) = match line.split_once("=>") {
                        Some(x) => x,
                        None => continue,
                    };
                    let parts: Vec<(String, f32)> = spec.split(',')
                        .filter_map(|p| {
                            let (k, v) = p.split_once(':')?;
                            Some((k.trim().to_string(), v.trim().parse::<f32>().ok()?))
                        })
                        .collect();
                    m.insert(name.trim().to_string(), parts);
                }
                eprintln!("(loaded {} profiles from {})", m.len(), p.display());
                m
            }
            None => std::collections::HashMap::new(),
        };

        // --calibration NAME: at startup, load <library>/<NAME>.vec as the
        // initial active_persona. Equivalent to running /persona NAME.
        if let (Some(name), Some(lib)) = (&$calibration_name, &persona_library) {
            let p = lib.join(format!("{name}.vec"));
            match load_persona_vec(&p, hidden_size) {
                Ok(v) => {
                    let n2: f32 = v.iter().map(|x| x*x).sum::<f32>().sqrt();
                    eprintln!("Calibration {name} loaded: ‖v‖₂={n2:.4}");
                    active_persona = Some((name.clone(), v));
                }
                Err(e) => eprintln!("(failed to load calibration {name} at {}: {e})", p.display()),
            }
        } else if $calibration_name.is_some() && persona_library.is_none() {
            eprintln!("(--calibration requires --library)");
        }

        loop {
            eprint!("> ");
            io::stderr().flush().unwrap();

            let mut input = String::new();
            if stdin.lock().read_line(&mut input).unwrap() == 0 {
                eprintln!();
                break;
            }
            let input = input.trim();
            if input.is_empty() {
                continue;
            }

            // /command handling (only meaningful when --user is set).
            if input.starts_with('/') {
                let mut parts = input.splitn(2, char::is_whitespace);
                let cmd = parts.next().unwrap();
                let arg = parts.next().unwrap_or("");
                match cmd {
                    "/quit" | "/q" | "/exit" => break,
                    "/help" => {
                        eprintln!("commands: /+ /- /alpha <f32> /info /clear /quit");
                        continue;
                    }
                    "/clear" => { history.clear(); if let Some(sys) = &$system_msg { history.push(ChatMessage::system(sys.clone())); } eprintln!("(cleared)"); continue; }
                    "/alpha" => {
                        if let Ok(a) = arg.parse::<f32>() { alpha = a; eprintln!("(α = {alpha})"); }
                        else { eprintln!("(usage: /alpha <f32>)"); }
                        continue;
                    }
                    "/info" => {
                        let persona_str = match &active_persona {
                            Some((n, v)) => format!(", persona={n} ‖={:.4}",
                                v.iter().map(|x| x*x).sum::<f32>().sqrt()),
                            None => String::new(),
                        };
                        eprintln!("(α={alpha}, ‖user‖₂={:.4}, n_pos={}, n_neg={}{persona_str})",
                            user_vec.norm(), state.n_pos, state.n_neg);
                        continue;
                    }
                    "/topic" => {
                        if user_msg_hiddens.len() < 3 {
                            eprintln!("(need ≥3 user messages; have {})", user_msg_hiddens.len());
                            continue;
                        }
                        // Mean-centre.
                        let mut means = vec![0.0f32; hidden_size];
                        for r in &user_msg_hiddens {
                            for (i, &v) in r.iter().enumerate() { means[i] += v; }
                        }
                        let inv = 1.0f32 / user_msg_hiddens.len() as f32;
                        for v in means.iter_mut() { *v *= inv; }
                        let centred: Vec<Vec<f32>> = user_msg_hiddens.iter()
                            .map(|r| r.iter().zip(means.iter()).map(|(a, b)| a - b).collect())
                            .collect();
                        let triplets = pca_top_k(&centred, 3);
                        eprintln!("(topics over {} messages)", user_msg_hiddens.len());
                        for (k, (sigma, v)) in triplets.iter().enumerate() {
                            // Decode top tokens for ±v.
                            let plus = $pipeline.model.apply_lm_head(v);
                            let neg: Vec<f32> = v.iter().map(|x| -x).collect();
                            let neg_logits = $pipeline.model.apply_lm_head(&neg);
                            let mut p_pairs: Vec<(usize, f32)> = plus.iter().copied().enumerate().collect();
                            p_pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                            let mut n_pairs: Vec<(usize, f32)> = neg_logits.iter().copied().enumerate().collect();
                            n_pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                            let p_top: Vec<String> = p_pairs.iter().take(5)
                                .map(|(i, _)| $pipeline.tokenizer.decode(&[*i as u32]).unwrap_or_default())
                                .collect();
                            let n_top: Vec<String> = n_pairs.iter().take(5)
                                .map(|(i, _)| $pipeline.tokenizer.decode(&[*i as u32]).unwrap_or_default())
                                .collect();
                            eprintln!("  topic {k} σ={sigma:.2}: +{p_top:?} −{n_top:?}");
                            // Per-message loadings: project each centred row onto v_k.
                            let mut loadings: Vec<(usize, f32)> = centred.iter().enumerate()
                                .map(|(i, row)| {
                                    let proj: f32 = row.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
                                    (i, proj)
                                }).collect();
                            loadings.sort_by(|a, b| b.1.abs().partial_cmp(&a.1.abs()).unwrap_or(std::cmp::Ordering::Equal));
                            for (idx, proj) in loadings.iter().take(2) {
                                let t: String = user_msg_texts[*idx].chars().take(48).collect();
                                eprintln!("    {proj:>+8.3}  {:?}", t);
                            }
                        }
                        continue;
                    }
                    "/context" => {
                        if profiles.is_empty() {
                            eprintln!("(no --profiles configured)");
                            continue;
                        }
                        if arg.is_empty() || arg == "list" {
                            eprintln!("(profiles)");
                            for (name, spec) in &profiles {
                                let s: Vec<String> = spec.iter()
                                    .map(|(l, w)| format!("{l}×{w:+.2}"))
                                    .collect();
                                eprintln!("  {name}: {}", s.join(" + "));
                            }
                            continue;
                        }
                        if arg == "none" {
                            active_persona = None;
                            eprintln!("(context cleared)");
                            continue;
                        }
                        let spec = match profiles.get(arg) {
                            Some(s) => s.clone(),
                            None => { eprintln!("(no profile named {arg})"); continue; }
                        };
                        let lib = match &persona_library {
                            Some(l) => l.clone(),
                            None => { eprintln!("(no --library configured)"); continue; }
                        };
                        // Compose: load each referenced vector and weight-sum.
                        let mut combined = vec![0.0f32; hidden_size];
                        let mut applied: Vec<String> = Vec::new();
                        for (label, weight) in &spec {
                            let p = lib.join(format!("{label}.vec"));
                            match load_persona_vec(&p, hidden_size) {
                                Ok(v) => {
                                    for j in 0..hidden_size {
                                        combined[j] += weight * v[j];
                                    }
                                    applied.push(format!("{label}×{weight:+.2}"));
                                }
                                Err(e) => eprintln!("(skip {label}: {e})"),
                            }
                        }
                        let n2: f32 = combined.iter().map(|x| x*x).sum::<f32>().sqrt();
                        eprintln!("(context {arg} active: [{}], ‖={:.4})", applied.join(" + "), n2);
                        active_persona = Some((arg.to_string(), combined));
                        continue;
                    }
                    "/persona" => {
                        let lib = match &persona_library {
                            Some(l) => l.clone(),
                            None => { eprintln!("(no --library configured)"); continue; }
                        };
                        if arg.is_empty() || arg == "list" {
                            eprintln!("(personas in {})", lib.display());
                            if let Ok(entries) = std::fs::read_dir(&lib) {
                                for ent in entries.flatten() {
                                    let p = ent.path();
                                    if p.extension().and_then(|s| s.to_str()) == Some("vec") {
                                        if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                                            eprintln!("  {stem}");
                                        }
                                    }
                                }
                            }
                            continue;
                        }
                        if arg == "none" {
                            active_persona = None;
                            eprintln!("(persona cleared)");
                            continue;
                        }
                        // Load <name>.vec from the library.
                        let p = lib.join(format!("{arg}.vec"));
                        match load_persona_vec(&p, hidden_size) {
                            Ok(v) => {
                                let n2: f32 = v.iter().map(|x| x*x).sum::<f32>().sqrt();
                                eprintln!("(persona {arg} loaded, ‖={:.4})", n2);
                                active_persona = Some((arg.to_string(), v));
                            }
                            Err(e) => eprintln!("(failed to load {}: {e})", p.display()),
                        }
                        continue;
                    }
                    "/introspect" => {
                        let h = match &last_response_hidden {
                            Some(h) => h,
                            None => { eprintln!("(no last response)"); continue; }
                        };
                        let h_norm: f32 = h.iter().map(|x| x*x).sum::<f32>().sqrt();

                        let mut entries: Vec<(String, f32, f32)> = Vec::new();
                        // Always include user_vec.
                        let user_n: f32 = user_vec.v.iter().map(|x| x*x).sum::<f32>().sqrt();
                        if user_n > 0.0 {
                            let dot: f32 = h.iter().zip(user_vec.v.iter()).map(|(a,b)| a*b).sum();
                            entries.push(("(user)".into(), dot, dot / (h_norm * user_n).max(1e-9)));
                        }
                        // All vectors in the library.
                        if let Some(lib) = &persona_library {
                            if let Ok(dir) = std::fs::read_dir(lib) {
                                for ent in dir.flatten() {
                                    let p = ent.path();
                                    if p.extension().and_then(|s| s.to_str()) != Some("vec") { continue; }
                                    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("?").to_string();
                                    if let Ok(v) = load_persona_vec(&p, hidden_size) {
                                        let vn: f32 = v.iter().map(|x| x*x).sum::<f32>().sqrt();
                                        if vn == 0.0 { continue; }
                                        let dot: f32 = h.iter().zip(v.iter()).map(|(a,b)| a*b).sum();
                                        entries.push((stem, dot, dot / (h_norm * vn).max(1e-9)));
                                    }
                                }
                            }
                        }
                        entries.sort_by(|a, b| b.1.abs().partial_cmp(&a.1.abs()).unwrap_or(std::cmp::Ordering::Equal));
                        eprintln!("(activations on last response, ranked by |dot|):");
                        for (label, dot, cos) in entries.iter().take(10) {
                            eprintln!("  {label:<24} dot={dot:>+10.3}  cos={cos:>+6.3}");
                        }
                        continue;
                    }
                    "/+" | "/-" => {
                        if !steering_enabled { eprintln!("(no --user set; nothing to update)"); continue; }
                        let label: i8 = if cmd == "/+" { 1 } else { -1 };
                        match &last_response_hidden {
                            Some(h) => {
                                state.observe(label, h);
                                user_vec.v = state.vector();
                                user_vec.save(&vec_path).ok();
                                state.save(&state_path).ok();
                                eprintln!("({} → ‖v‖₂={:.4}, n_pos={}, n_neg={})",
                                    if label > 0 { "👍" } else { "👎" },
                                    user_vec.norm(), state.n_pos, state.n_neg);
                            }
                            None => eprintln!("(no last response to mark)"),
                        }
                        continue;
                    }
                    _ => { eprintln!("(unknown command: {cmd})"); continue; }
                }
            }

            // Capture the user-message hidden (alone, no template) for /topic.
            if let Ok(uids) = $pipeline.tokenizer.encode(input) {
                if !uids.is_empty() {
                    $pipeline.model.reset_kv_caches();
                    let h = $pipeline.model.forward_prefill_hidden(&uids);
                    user_msg_hiddens.push(h);
                    user_msg_texts.push(input.to_string());
                }
            }

            history.push(ChatMessage::user(input));
            let prompt = $template.apply(&history);

            // Probe-cache check: if the prompt's hidden has high cosine to a
            // dictionary entry, return the cached response instead of generating.
            if !probe_dict.is_empty() {
                let prompt_ids = $pipeline.tokenizer.encode(&prompt).unwrap_or_default();
                if !prompt_ids.is_empty() {
                    $pipeline.model.reset_kv_caches();
                    let h = $pipeline.model.forward_prefill_hidden(&prompt_ids);
                    let h_norm: f32 = h.iter().map(|x| x*x).sum::<f32>().sqrt();
                    let mut best_idx = 0usize; let mut best_cos = f32::NEG_INFINITY;
                    for (i, (_, dh, dn)) in probe_dict.iter().enumerate() {
                        let dot: f32 = h.iter().zip(dh.iter()).map(|(a, b)| a*b).sum();
                        let denom = h_norm * dn;
                        let c = if denom == 0.0 { 0.0 } else { dot / denom };
                        if c > best_cos { best_cos = c; best_idx = i; }
                    }
                    if best_cos >= cache_threshold_f {
                        let cached = &probe_dict[best_idx].0;
                        eprintln!("(cache hit: cos={best_cos:.3} → {:?})",
                            cached.chars().take(60).collect::<String>());
                        println!("{cached}");
                        history.push(ChatMessage::assistant(cached.clone()));
                        last_response_hidden = Some(probe_dict[best_idx].1.clone());
                        continue;
                    }
                }
            }

            // Compose user_vec + active_persona into the steering vector for this turn.
            let mut combined_vec = user_vec.v.clone();
            if let Some((_, p)) = &active_persona {
                for (a, b) in combined_vec.iter_mut().zip(p.iter()) { *a += *b; }
            }

            let mut response = String::new();
            let result = if steering_enabled && alpha != 0.0 {
                $pipeline.generate_streaming_steered(
                    &prompt, &$config, &mut rng,
                    &combined_vec, alpha,
                    |token_text| {
                        print!("{token_text}");
                        io::stdout().flush().unwrap();
                        response.push_str(token_text);
                        true
                    },
                    |h| { last_response_hidden = Some(h.to_vec()); }
                )
            } else {
                $pipeline.generate_streaming(&prompt, &$config, &mut rng, |token_text| {
                    print!("{token_text}");
                    io::stdout().flush().unwrap();
                    response.push_str(token_text);
                    true
                })
            };

            match result {
                Ok(_) => {
                    println!();
                    history.push(ChatMessage::assistant(response));
                }
                Err(e) => eprintln!("\nGeneration error: {e}"),
            }
        }

        if steering_enabled {
            user_vec.save(&vec_path).ok();
            state.save(&state_path).ok();
            eprintln!("(saved {} and {})", vec_path.display(), state_path.display());
        }
    }};
}

#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
struct GpuChatModel {
    gpu: GpuLlmModel,
    kv: GpuLlmKvCache,
}

#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
impl GpuChatModel {
    fn config(&self) -> &LlmConfig {
        self.gpu.config()
    }

    fn reset_kv_caches(&mut self) {
        self.kv.reset();
    }

    fn forward_prefill_hidden(&mut self, token_ids: &[u32]) -> Vec<f32> {
        if token_ids.is_empty() {
            return vec![0.0f32; self.gpu.config().hidden_size];
        }
        match self.gpu.forward_tokens_hidden(token_ids, &mut self.kv) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("(GPU prefill hidden error: {e})");
                vec![0.0f32; self.gpu.config().hidden_size]
            }
        }
    }

    fn apply_lm_head(&self, hidden: &[f32]) -> Vec<f32> {
        match self.gpu.apply_lm_head(hidden) {
            Ok(logits) => logits,
            Err(e) => {
                eprintln!("(GPU lm_head error: {e})");
                vec![0.0f32; self.gpu.config().vocab_size]
            }
        }
    }
}

#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
struct GpuChatPipeline {
    model: GpuChatModel,
    tokenizer: Tokenizer,
}

#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
impl GpuChatPipeline {
    fn generate_streaming(
        &mut self,
        prompt: &str,
        config: &GenerateConfig,
        rng: &mut impl rand::Rng,
        mut on_token: impl FnMut(&str) -> bool,
    ) -> std::result::Result<String, String> {
        let input_ids = self
            .tokenizer
            .encode(prompt)
            .map_err(|e| e.to_string())?;
        self.model.reset_kv_caches();

        let mut all_ids: Vec<u32> = input_ids.to_vec();
        let mut generated = Vec::new();

        let mut logits = if input_ids.is_empty() {
            self.model
                .gpu
                .decode_token(0, &mut self.model.kv)
                .map_err(|e| e.to_string())?
        } else {
            self.model
                .gpu
                .forward_tokens(&input_ids, &mut self.model.kv)
                .map_err(|e| e.to_string())?
        };

        let spec_draft_k: usize = if self.model.gpu.supports_self_speculation() {
            std::env::var("KLEARU_DS41_SPEC_DRAFT_K")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .map(|k| k.min(8))
                .unwrap_or_else(|| self.model.gpu.recommended_speculative_draft_k())
        } else {
            0
        };

        let max_new = config
            .max_new_tokens
            .min(self.model.kv.max_seq().saturating_sub(all_ids.len()));

        if max_new > 0 {
            let decode_t0 = std::time::Instant::now();
            let mut total_draft_proposed = 0usize;
            let mut total_draft_accepted = 0usize;
            let mut spec_steps = 0usize;

            let first_tok = sample(&mut logits, &config.sampler, &all_ids, rng);
            if !config.eos_token_ids.contains(&first_tok) {
                all_ids.push(first_tok);
                generated.push(first_tok);

                let first_text = self
                    .tokenizer
                    .decode(&[first_tok])
                    .map_err(|e| e.to_string())?;
                if on_token(&first_text) {
                    let mut pending_token = first_tok;
                    while generated.len() < max_new {
                        let remain = max_new - generated.len();
                        let kv_room = self
                            .model
                            .kv
                            .max_seq()
                            .saturating_sub(self.model.kv.len() + 2);
                        let eff_spec_k = self.model.gpu.adaptive_speculative_draft_k(spec_draft_k);
                        let k = eff_spec_k.min(remain.saturating_sub(1)).min(kv_room);
                        if k >= 1 {
                            let outcome = self
                                .model
                                .gpu
                                .speculative_decode_step(
                                    pending_token,
                                    &mut self.model.kv,
                                    k,
                                    &config.sampler,
                                    &all_ids,
                                    &config.eos_token_ids,
                                    rng,
                                )
                                .map_err(|e| e.to_string())?;
                            total_draft_proposed += outcome.draft_proposed;
                            total_draft_accepted += outcome.draft_accepted;
                            spec_steps += 1;

                            let mut stop = false;
                            for &tok in &outcome.accepted_tokens {
                                if config.eos_token_ids.contains(&tok) {
                                    stop = true;
                                    break;
                                }
                                all_ids.push(tok);
                                generated.push(tok);
                                let token_text = self
                                    .tokenizer
                                    .decode(&[tok])
                                    .map_err(|e| e.to_string())?;
                                if !on_token(&token_text) || generated.len() >= max_new {
                                    stop = true;
                                    break;
                                }
                            }
                            if stop || outcome.accepted_tokens.is_empty() {
                                break;
                            }
                            pending_token = *outcome.accepted_tokens.last().unwrap();
                        } else {
                            let mut next_logits = self
                                .model
                                .gpu
                                .decode_token(pending_token, &mut self.model.kv)
                                .map_err(|e| e.to_string())?;
                            let next_token =
                                sample(&mut next_logits, &config.sampler, &all_ids, rng);
                            if config.eos_token_ids.contains(&next_token) {
                                break;
                            }
                            all_ids.push(next_token);
                            generated.push(next_token);
                            let token_text = self
                                .tokenizer
                                .decode(&[next_token])
                                .map_err(|e| e.to_string())?;
                            if !on_token(&token_text) {
                                break;
                            }
                            pending_token = next_token;
                        }
                    }
                }
            }

            if spec_steps > 0 {
                let dec_s = decode_t0.elapsed().as_secs_f64();
                let tps = generated.len() as f64 / dec_s.max(1e-6);
                let acc = if total_draft_proposed > 0 {
                    100.0 * total_draft_accepted as f64 / total_draft_proposed as f64
                } else {
                    0.0
                };
                eprintln!(
                    "\n[spec {}] {} tok in {:.2}s ({:.2} tok/s, accept={total_draft_accepted}/{total_draft_proposed} = {acc:.1}%)",
                    if self.model.gpu.has_dspark_mtp() { "dspark-mtp" } else { "self-spec" },
                    generated.len(),
                    dec_s,
                    tps,
                );
            }
        }

        self.tokenizer
            .decode(&generated)
            .map_err(|e| e.to_string())
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_streaming_steered(
        &mut self,
        prompt: &str,
        config: &GenerateConfig,
        rng: &mut impl rand::Rng,
        steering_vec: &[f32],
        alpha: f32,
        mut on_token: impl FnMut(&str) -> bool,
        mut on_response_hidden: impl FnMut(&[f32]),
    ) -> std::result::Result<String, String> {
        let input_ids = self
            .tokenizer
            .encode(prompt)
            .map_err(|e| e.to_string())?;
        self.model.reset_kv_caches();

        let mut all_ids: Vec<u32> = input_ids.to_vec();
        let mut generated = Vec::new();

        let mut hidden = if input_ids.is_empty() {
            self.model
                .gpu
                .decode_token_hidden(0, &mut self.model.kv)
                .map_err(|e| e.to_string())?
        } else {
            self.model
                .gpu
                .forward_tokens_hidden(&input_ids, &mut self.model.kv)
                .map_err(|e| e.to_string())?
        };
        let mut last_hidden = hidden.clone();
        if alpha != 0.0 {
            for (h, &v) in hidden.iter_mut().zip(steering_vec.iter()) {
                *h += alpha * v;
            }
        }
        let mut logits = self
            .model
            .gpu
            .apply_lm_head(&hidden)
            .map_err(|e| e.to_string())?;

        for step in 0..config.max_new_tokens {
            let next_token = sample(&mut logits, &config.sampler, &all_ids, rng);
            if config.eos_token_ids.contains(&next_token) {
                break;
            }
            all_ids.push(next_token);
            generated.push(next_token);

            let token_text = self
                .tokenizer
                .decode(&[next_token])
                .map_err(|e| e.to_string())?;
            if !on_token(&token_text) {
                break;
            }

            if step + 1 < config.max_new_tokens {
                hidden = self
                    .model
                    .gpu
                    .decode_token_hidden(next_token, &mut self.model.kv)
                    .map_err(|e| e.to_string())?;
                last_hidden = hidden.clone();
                if alpha != 0.0 {
                    for (h, &v) in hidden.iter_mut().zip(steering_vec.iter()) {
                        *h += alpha * v;
                    }
                }
                logits = self
                    .model
                    .gpu
                    .apply_lm_head(&hidden)
                    .map_err(|e| e.to_string())?;
            }
        }

        on_response_hidden(&last_hidden);
        self.tokenizer
            .decode(&generated)
            .map_err(|e| e.to_string())
    }
}

fn is_valid_device_spec(spec: &str) -> bool {
    let s = spec.trim().to_ascii_lowercase();
    if matches!(s.as_str(), "cpu" | "auto" | "metal" | "mps" | "cuda" | "hip" | "rocm") {
        return true;
    }
    if let Some(ord) = s
        .strip_prefix("metal:")
        .or_else(|| s.strip_prefix("cuda:"))
        .or_else(|| s.strip_prefix("hip:"))
        .or_else(|| s.strip_prefix("rocm:"))
    {
        return ord.parse::<i32>().is_ok();
    }
    false
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> &'a str {
    *i += 1;
    if *i >= args.len() {
        eprintln!("Missing value for {flag}");
        std::process::exit(1);
    }
    &args[*i]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage: {} <model_dir> [--device <cpu|auto|metal|cuda|hip>] [--temp <f32>] [--top-k <n>] [--top-p <f32>] [--max-tokens <n>] [--rep-penalty <f32>] [--template <name>] [--system <msg>] [--expert-cache-mode <auto|mxfp4|q2|t158|mixed>] [--cold-skip-thresh <f32>] [--cold-min-keep <n>] [--adaptive-k <true|false>] [--s3fifo <true|false>] [--router-prefetch <true|false>] [--hot-experts <path.json>] [--prewarm] [--expert-sidecar <path.kdsq2|.kdst158>] [--expert-mask <path.json>] [--e8-bits <2|3>] [--e8-all] [--leech-bits <1.5|2.5>] [--leech-auto <target_bpw>] [--leech-all] [--wy-rank <k>] [--bilinear <path.kbl1>] [--cats-keep <f32>] [--cats-cal <path>] [--teal-keep <f32>] [--kv-sparse] [--tropical-kv] [--tropical-topk <k>] [--sparse] [--head-keep <f32>] [--neuron-keep <f32>] [--user <dir>] [--alpha <f32>] [--library <dir>] [--calibration <name>] [--profiles <path>] [--cache <path>] [--cache-threshold <f32>]",
            args[0]
        );
        eprintln!();
        eprintln!("Templates: zephyr, chatml, llama2, llama3, mistral, raw, auto (default)");
        std::process::exit(1);
    }

    let model_dir = PathBuf::from(&args[1]);

    // Parse CLI args
    let mut device_spec = std::env::var("KLEARU_LLM_DEVICE")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "cpu".to_string());
    let mut temperature = 0.7f32;
    let mut top_k = 40usize;
    let mut top_p = 0.9f32;
    let mut max_tokens = 512usize;
    let mut rep_penalty = 1.1f32;
    let mut template_name = "auto".to_string();
    let mut system_msg: Option<String> = None;
    let mut use_sparse = false;
    #[allow(unused_variables, unused_assignments)]
    let mut head_keep_ratio = 0.5f32;
    #[allow(unused_variables, unused_assignments)]
    let mut neuron_keep_ratio = 0.5f32;
    let mut runtime_sparsity = RuntimeSparsityConfig::from_env();
    let mut kv_sparsity = KvSparsityConfig::from_env();
    let mut wy_rank = runtime_sparsity.wy_rank;
    let mut cats_cal_path: Option<PathBuf> = None;
    let mut bilinear_path: Option<PathBuf> = std::env::var("KLEARU_LLM_BILINEAR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let mut e8_bits: Option<E8Bits> = std::env::var("KLEARU_LLM_E8_BITS")
        .ok()
        .and_then(|s| s.trim().parse::<u8>().ok())
        .and_then(E8Bits::from_u8);
    let mut e8_all = std::env::var("KLEARU_LLM_E8_ALL")
        .ok()
        .map(|s| s.trim() == "1" || s.trim().eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let mut leech_bits: Option<LeechBits> = std::env::var("KLEARU_LLM_LEECH_BITS")
        .ok()
        .and_then(|s| match s.trim().to_ascii_lowercase().as_str() {
            "1.5" | "1.67" | "15" => Some(LeechBits::Bit1_5),
            "2.5" | "2.67" | "25" => Some(LeechBits::Bit2_5),
            _ => None,
        });
    let mut leech_auto: Option<f32> = std::env::var("KLEARU_LLM_LEECH_AUTO")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|&v| v.is_finite() && v > 0.0);
    let mut leech_all = std::env::var("KLEARU_LLM_LEECH_ALL")
        .ok()
        .map(|s| s.trim() == "1" || s.trim().eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let mut user_dir: Option<PathBuf> = None;
    let mut alpha: f32 = 1.0;
    let mut library: Option<PathBuf> = None;
    let mut calibration_name: Option<String> = None;
    let mut profiles_path: Option<PathBuf> = None;
    let mut cache_path: Option<PathBuf> = None;
    let mut cache_threshold: f32 = 0.95;
    let mut expert_cache_mode: Option<ExpertCacheMode> = None;
    let mut cold_skip_thresh: Option<f32> = None;
    let mut cold_min_keep: Option<usize> = None;
    let mut adaptive_k: Option<bool> = None;
    let mut s3fifo: Option<bool> = None;
    let mut router_prefetch: Option<bool> = None;
    #[allow(unused_variables, unused_assignments)]
    let mut hot_experts_path: Option<PathBuf> = None;
    #[allow(unused_variables, unused_assignments)]
    let mut prewarm_flag = false;
    let mut expert_sidecar_path: Option<PathBuf> = None;
    let mut expert_mask_path: Option<PathBuf> = None;

    let parse_bool_flag = |raw: &str, flag: &str| -> bool {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            other => {
                eprintln!("Invalid boolean '{other}' for {flag} (expected true/false)");
                std::process::exit(1);
            }
        }
    };

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--device" => {
                device_spec = next_arg(&args, &mut i, "--device")
                    .trim()
                    .to_ascii_lowercase();
            }
            "--temp" | "--temperature" => {
                temperature = next_arg(&args, &mut i, "--temp").parse().expect("Invalid temperature");
            }
            "--top-k" => {
                top_k = next_arg(&args, &mut i, "--top-k").parse().expect("Invalid top-k");
            }
            "--top-p" => {
                top_p = next_arg(&args, &mut i, "--top-p").parse().expect("Invalid top-p");
            }
            "--max-tokens" => {
                max_tokens = next_arg(&args, &mut i, "--max-tokens").parse().expect("Invalid max-tokens");
            }
            "--rep-penalty" => {
                rep_penalty = next_arg(&args, &mut i, "--rep-penalty").parse().expect("Invalid rep-penalty");
            }
            "--template" => {
                template_name = next_arg(&args, &mut i, "--template").to_string();
            }
            "--system" => {
                system_msg = Some(next_arg(&args, &mut i, "--system").to_string());
            }
            "--cats-keep" => {
                let v: f32 = next_arg(&args, &mut i, "--cats-keep").parse().expect("Invalid --cats-keep");
                runtime_sparsity.cats_keep_ratio = v.clamp(0.0, 1.0);
            }
            "--cats-cal" => {
                cats_cal_path = Some(PathBuf::from(next_arg(&args, &mut i, "--cats-cal")));
            }
            "--teal-keep" => {
                let v: f32 = next_arg(&args, &mut i, "--teal-keep").parse().expect("Invalid --teal-keep");
                runtime_sparsity.teal_keep_ratio = v.clamp(0.0, 1.0);
            }
            "--kv-sparse" => {
                kv_sparsity.enabled = true;
            }
            "--tropical-kv" => {
                kv_sparsity.enabled = true;
                kv_sparsity.tropical_candidates = true;
            }
            "--tropical-topk" => {
                let k: usize = next_arg(&args, &mut i, "--tropical-topk")
                    .parse()
                    .expect("Invalid --tropical-topk");
                kv_sparsity.tropical_top_k = k;
                if k > 0 {
                    kv_sparsity.enabled = true;
                    kv_sparsity.tropical_candidates = true;
                }
            }
            "--wy-rank" => {
                wy_rank = next_arg(&args, &mut i, "--wy-rank")
                    .parse()
                    .expect("Invalid --wy-rank");
                runtime_sparsity.wy_rank = wy_rank;
            }
            "--e8-bits" => {
                let b: u8 = next_arg(&args, &mut i, "--e8-bits").parse().expect("Invalid --e8-bits (expected 2 or 3)");
                e8_bits = Some(E8Bits::from_u8(b).expect("--e8-bits must be 2 or 3"));
            }
            "--e8-all" => {
                e8_all = true;
            }
            "--leech-bits" => {
                let raw = next_arg(&args, &mut i, "--leech-bits");
                leech_bits = Some(match raw.trim() {
                    "1.5" | "1.67" | "15" => LeechBits::Bit1_5,
                    "2.5" | "2.67" | "25" => LeechBits::Bit2_5,
                    _ => panic!("--leech-bits must be 1.5 or 2.5"),
                });
            }
            "--leech-auto" => {
                let v: f32 = next_arg(&args, &mut i, "--leech-auto")
                    .parse()
                    .expect("Invalid --leech-auto (expected positive target bpw, e.g. 2.1)");
                if !v.is_finite() || v <= 0.0 {
                    eprintln!("Invalid --leech-auto '{v}' (must be finite and > 0)");
                    std::process::exit(1);
                }
                leech_auto = Some(v);
            }
            "--leech-all" => {
                leech_all = true;
            }
            "--bilinear" => {
                bilinear_path = Some(PathBuf::from(next_arg(&args, &mut i, "--bilinear")));
            }
            "--sparse" => {
                use_sparse = true;
            }
            "--head-sparsity" | "--head-keep" => {
                head_keep_ratio = next_arg(&args, &mut i, "--head-keep").parse().expect("Invalid head-keep");
            }
            "--neuron-sparsity" | "--neuron-keep" => {
                neuron_keep_ratio = next_arg(&args, &mut i, "--neuron-keep").parse().expect("Invalid neuron-keep");
            }
            "--user" => {
                user_dir = Some(PathBuf::from(next_arg(&args, &mut i, "--user")));
            }
            "--alpha" => {
                alpha = next_arg(&args, &mut i, "--alpha").parse().expect("Invalid alpha");
            }
            "--library" => {
                library = Some(PathBuf::from(next_arg(&args, &mut i, "--library")));
            }
            "--calibration" => {
                calibration_name = Some(next_arg(&args, &mut i, "--calibration").to_string());
            }
            "--profiles" => {
                profiles_path = Some(PathBuf::from(next_arg(&args, &mut i, "--profiles")));
            }
            "--cache" => {
                cache_path = Some(PathBuf::from(next_arg(&args, &mut i, "--cache")));
            }
            "--cache-threshold" => {
                cache_threshold = next_arg(&args, &mut i, "--cache-threshold").parse().expect("Invalid cache-threshold");
            }
            "--expert-cache-mode" => {
                let raw = next_arg(&args, &mut i, "--expert-cache-mode");
                expert_cache_mode = Some(ExpertCacheMode::parse(raw).unwrap_or_else(|| {
                    eprintln!("Invalid --expert-cache-mode '{raw}' (expected auto, mxfp4, q2, t158, or mixed)");
                    std::process::exit(1);
                }));
            }
            "--cold-skip-thresh" => {
                let v: f32 = next_arg(&args, &mut i, "--cold-skip-thresh")
                    .parse()
                    .expect("Invalid --cold-skip-thresh");
                cold_skip_thresh = Some(v.clamp(0.0, 0.45));
            }
            "--cold-min-keep" => {
                let v: usize = next_arg(&args, &mut i, "--cold-min-keep")
                    .parse()
                    .expect("Invalid --cold-min-keep");
                cold_min_keep = Some(v.max(1));
            }
            "--adaptive-k" => {
                let raw = next_arg(&args, &mut i, "--adaptive-k");
                adaptive_k = Some(parse_bool_flag(raw, "--adaptive-k"));
            }
            "--s3fifo" => {
                let raw = next_arg(&args, &mut i, "--s3fifo");
                s3fifo = Some(parse_bool_flag(raw, "--s3fifo"));
            }
            "--router-prefetch" => {
                let raw = next_arg(&args, &mut i, "--router-prefetch");
                router_prefetch = Some(parse_bool_flag(raw, "--router-prefetch"));
            }
            "--hot-experts" => {
                hot_experts_path = Some(PathBuf::from(next_arg(&args, &mut i, "--hot-experts")));
            }
            "--prewarm" => {
                prewarm_flag = true;
            }
            "--expert-sidecar" => {
                expert_sidecar_path = Some(PathBuf::from(next_arg(&args, &mut i, "--expert-sidecar")));
            }
            "--expert-mask" => {
                expert_mask_path = Some(PathBuf::from(next_arg(&args, &mut i, "--expert-mask")));
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(1);
            }
        }
        i += 1;
    }

    if !is_valid_device_spec(&device_spec) {
        eprintln!(
            "Invalid --device '{device_spec}' (expected cpu, auto, metal, cuda, cuda:<id>, hip, hip:<id>)"
        );
        std::process::exit(1);
    }

    // Apply DeepSeek-V4.1 wired MoE runtime overrides if specified on CLI.
    klearu_llm::set_ds41_expert_cache_mode_override(expert_cache_mode);
    klearu_llm::set_ds41_cold_skip_thresh_override(cold_skip_thresh);
    klearu_llm::set_ds41_cold_min_keep_override(cold_min_keep);
    klearu_llm::set_ds41_adaptive_k_override(adaptive_k);
    klearu_llm::set_ds41_s3fifo_override(s3fifo);
    klearu_llm::set_ds41_router_prefetch_override(router_prefetch);
    klearu_llm::set_ds41_expert_sidecar_override(expert_sidecar_path);
    klearu_llm::set_ds41_expert_mask_override(expert_mask_path);

    if let Some(ref cal_path) = cats_cal_path {
        let cal = CatsTealCalibration::load(cal_path).unwrap_or_else(|e| {
            eprintln!("Failed to load CATS/TEAL calibration {}: {e}", cal_path.display());
            std::process::exit(1);
        });
        let override_cats = runtime_sparsity.cats_keep_ratio;
        let override_teal = runtime_sparsity.teal_keep_ratio;
        runtime_sparsity = RuntimeSparsityConfig::from_calibration(cal);
        if override_cats < 1.0 {
            runtime_sparsity.cats_keep_ratio = override_cats;
        }
        if override_teal < 1.0 {
            runtime_sparsity.teal_keep_ratio = override_teal;
        }
        runtime_sparsity.wy_rank = wy_rank;
    }

    // Detect or use specified template
    let template = match template_name.as_str() {
        "auto" => {
            let detected = ChatTemplate::detect(&model_dir).unwrap_or(ChatTemplate::Raw);
            eprintln!("Auto-detected template: {detected:?}");
            detected
        }
        "zephyr" => ChatTemplate::Zephyr,
        "chatml" => ChatTemplate::ChatML,
        "llama2" => ChatTemplate::Llama2,
        "llama3" => ChatTemplate::Llama3,
        "mistral" => ChatTemplate::MistralInstruct,
        "deepseek_v41" | "deepseek" => ChatTemplate::DeepSeekV41,
        "raw" => ChatTemplate::Raw,
        other => {
            eprintln!("Unknown template: {other}");
            std::process::exit(1);
        }
    };

    // Detect EOS token from model config
    let eos_token_ids = detect_eos_tokens(&model_dir);
    eprintln!("EOS token IDs: {eos_token_ids:?}");

    let config = GenerateConfig {
        max_new_tokens: max_tokens,
        sampler: SamplerConfig {
            temperature,
            top_k,
            top_p,
            repetition_penalty: rep_penalty,
        },
        eos_token_ids,
    };

    if use_sparse {
        #[cfg(not(feature = "sparse"))]
        {
            let _ = (head_keep_ratio, neuron_keep_ratio);
            eprintln!("Error: --sparse requires the 'sparse' feature. Rebuild with --features sparse");
            std::process::exit(1);
        }

        #[cfg(feature = "sparse")]
        {
            if device_spec != "cpu" {
                eprintln!(
                    "Note: --sparse DejaVu pipeline runs on CPU; ignoring --device {device_spec}."
                );
            }
            eprintln!(
                "Loading sparse model from {} (head_keep={head_keep_ratio}, neuron_keep={neuron_keep_ratio})...",
                model_dir.display()
            );
            let mut pipeline =
                SparsePipeline::from_dir(&model_dir, head_keep_ratio, neuron_keep_ratio)
                    .unwrap_or_else(|e| {
                        eprintln!("Failed to load model: {e}");
                        std::process::exit(1);
                    });
            if kv_sparsity.enabled {
                pipeline.model.model.set_kv_sparsity(kv_sparsity);
                eprintln!("KV-cache sparsity enabled: {:?}", kv_sparsity);
            }
            eprintln!(
                "Model loaded: {} layers, hidden_size={}, vocab_size={}",
                pipeline.model.config().num_layers,
                pipeline.model.config().hidden_size,
                pipeline.model.config().vocab_size
            );
            let user_state: Option<(PathBuf, PathBuf, UserVector, WelfordState, f32)> = None;
            run_chat_loop!(pipeline, template, config, system_msg, user_state, library, calibration_name, profiles_path, cache_path, cache_threshold);
        }
    } else {
        eprintln!("Loading model from {}...", model_dir.display());
        let mut pipeline = Pipeline::from_dir(&model_dir).unwrap_or_else(|e| {
            eprintln!("Failed to load model: {e}");
            std::process::exit(1);
        });
        if let Some(ref bpath) = bilinear_path {
            let ckpt = BilinearCheckpoint::load(bpath).unwrap_or_else(|e| {
                eprintln!("Failed to load bilinear checkpoint {}: {e}", bpath.display());
                std::process::exit(1);
            });
            let n_patched = ckpt.layers.len();
            pipeline
                .model
                .apply_bilinear_checkpoint(&ckpt, true)
                .unwrap_or_else(|e| {
                    eprintln!("Bilinear checkpoint mismatch: {e}");
                    std::process::exit(1);
                });
            eprintln!(
                "Patched {n_patched} distilled Bilinear MLP layers from {}",
                bpath.display()
            );
        }
        if let Some(target_bpw) = leech_auto {
            let (before, after, summary) =
                pipeline
                    .model
                    .quantize_auto_mixed_leech(target_bpw, wy_rank, leech_all);
            eprintln!(
                "Hutchinson++ Auto-Mixed Leech (target={:.2} bpw, realized={:.2} bpw, scope={}, wy_rank={}): BF16={} layers, Leech 2.5b={} layers, Leech 1.5b={} layers | {:.1} MB -> {:.1} MB ({:.2}x smaller)",
                summary.target_bpw,
                summary.realized_bpw,
                if leech_all { "all" } else { "mlp" },
                wy_rank,
                summary.bf16_layers,
                summary.leech_2_5_layers,
                summary.leech_1_5_layers,
                before as f64 / (1024.0 * 1024.0),
                after as f64 / (1024.0 * 1024.0),
                before as f64 / after.max(1) as f64,
            );
        } else if let Some(bits) = leech_bits {
            let (before, after) = if leech_all {
                pipeline.model.quantize_all_to_leech_with_wy(bits, wy_rank)
            } else {
                pipeline.model.quantize_mlp_to_leech_with_wy(bits, wy_rank)
            };
            eprintln!(
                "Hadamard + Leech Lambda_24 ({:.2} bpw, scope={}, wy_rank={}) quantized weights: {:.1} MB -> {:.1} MB ({:.2}x smaller)",
                bits.effective_bpw(),
                if leech_all { "all" } else { "mlp" },
                wy_rank,
                before as f64 / (1024.0 * 1024.0),
                after as f64 / (1024.0 * 1024.0),
                before as f64 / after.max(1) as f64,
            );
        } else if let Some(bits) = e8_bits {
            let (before, after) = if e8_all {
                pipeline.model.quantize_all_to_e8_with_wy(bits, wy_rank)
            } else {
                pipeline.model.quantize_mlp_to_e8_with_wy(bits, wy_rank)
            };
            eprintln!(
                "Hadamard + E8 ({:.2} bpw, scope={}, wy_rank={}) quantized weights: {:.1} MB -> {:.1} MB ({:.2}x smaller)",
                bits.effective_bpw(),
                if e8_all { "all" } else { "mlp" },
                wy_rank,
                before as f64 / (1024.0 * 1024.0),
                after as f64 / (1024.0 * 1024.0),
                before as f64 / after.max(1) as f64,
            );
        } else if wy_rank > 0 {
            let (before, after) = pipeline.model.apply_wy_preconditioning(wy_rank, true);
            eprintln!(
                "Compact WY outlier pre-conditioning (rank={}, scope=all): {:.1} MB -> {:.1} MB (+{:.2} MB)",
                wy_rank,
                before as f64 / (1024.0 * 1024.0),
                after as f64 / (1024.0 * 1024.0),
                after.saturating_sub(before) as f64 / (1024.0 * 1024.0),
            );
        }
        if runtime_sparsity.is_active() {
            if let Some(ref cal) = runtime_sparsity.calibration {
                if let Err(e) = cal.validate(&pipeline.model.config) {
                    eprintln!("CATS/TEAL calibration mismatch: {e}");
                    std::process::exit(1);
                }
            }
            eprintln!(
                "CATS/TEAL runtime sparsity enabled (cats_keep={:.2}, teal_keep={:.2}, protect={}/{}, calibrated={})",
                runtime_sparsity.cats_keep_ratio,
                runtime_sparsity.teal_keep_ratio,
                runtime_sparsity.protect_first_layers,
                runtime_sparsity.protect_last_layers,
                runtime_sparsity.calibration.is_some(),
            );
            pipeline.model.set_runtime_sparsity(runtime_sparsity);
            pipeline.model.prepare_for_sparsity();
        }
        if kv_sparsity.enabled {
            pipeline.model.set_kv_sparsity(kv_sparsity);
            eprintln!("KV-cache sparsity enabled: {:?}", kv_sparsity);
        }
        eprintln!(
            "Model loaded: {} layers, hidden_size={}, vocab_size={}",
            pipeline.model.config.num_layers,
            pipeline.model.config.hidden_size,
            pipeline.model.config.vocab_size
        );
        let hidden_size = pipeline.model.config.hidden_size;
        let user_state = user_dir.as_ref().map(|d| {
            std::fs::create_dir_all(d).ok();
            let vp = d.join("user.vec");
            let sp = d.join("user.state");
            // Detect model mismatch: if user.vec exists but its hidden_size
            // differs from the current model's, the vector was fit on a
            // different model. Warn and suggest vector_migrate.
            let v = if vp.exists() {
                match UserVector::load(&vp, hidden_size) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("⚠ user.vec at {} exists but doesn't match this model:", vp.display());
                        eprintln!("    {e}");
                        eprintln!("    To migrate across models, fit a kernel adapter from the");
                        eprintln!("    old model to this one (kernel_translate fit), then run:");
                        eprintln!("      vector_migrate --in {} --kernel A-to-B.kkernel \\", vp.display());
                        eprintln!("        --a-model OLD_MODEL --reference-corpus FILE \\");
                        eprintln!("        --out {}", vp.display());
                        eprintln!("    For now, starting fresh.");
                        UserVector::empty(hidden_size)
                    }
                }
            } else {
                UserVector::empty(hidden_size)
            };
            let s = WelfordState::load(&sp, hidden_size).unwrap_or_else(|_| WelfordState::empty(hidden_size));
            eprintln!("User vector loaded from {}: ‖v‖₂={:.4}, n_pos={}, n_neg={}, α={alpha}",
                d.display(), v.norm(), s.n_pos, s.n_neg);
            (vp, sp, v, s, alpha)
        });

        if device_spec != "cpu" {
            #[cfg(not(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos"))))]
            {
                eprintln!(
                    "Note: --device {device_spec} requested, but klearu-llm was compiled without `metal`/`cuda`/`hip` features; falling back to CPU."
                );
            }
            #[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
            {
                if let Some(backend) = GpuLlmBackend::parse(&device_spec) {
                    match backend.open() {
                        Ok(dev) => match GpuLlmModel::from_model(Arc::clone(&dev), &pipeline.model)
                        {
                            Ok(gpu_model) => {
                                let kv_max_seq = std::env::var("KLEARU_LLM_GPU_MAX_SEQ")
                                    .ok()
                                    .and_then(|s| s.trim().parse::<usize>().ok())
                                    .filter(|&n| n > 0)
                                    .unwrap_or_else(|| gpu_model.rope_max_seq().min(4096));
                                match gpu_model.new_kv_cache(kv_max_seq) {
                                    Ok(kv) => {
                                        let kind = match dev.backend_kind() {
                                            GpuBackendKind::Cuda => "CUDA",
                                            GpuBackendKind::Hip => "HIP",
                                            GpuBackendKind::Metal => "Metal",
                                        };
                                        eprintln!(
                                            "Running LLM on {kind} device: {} (ordinal {}, {:.1} MB weights, KV cache max_seq={}, expert_cache={})",
                                            dev.device_name(),
                                            dev.device_ordinal(),
                                            gpu_model.vram_weight_bytes() as f64 / (1024.0 * 1024.0),
                                            kv.max_seq(),
                                            gpu_model.expert_cache_mode().as_str(),
                                        );
                                        if prewarm_flag || hot_experts_path.is_some() {
                                            let manifest_opt = hot_experts_path
                                                .as_deref()
                                                .and_then(|p| HotExpertManifest::load(p).ok())
                                                .or_else(|| gpu_model.default_bias_hot_expert_manifest(96));
                                            if let Some(m) = manifest_opt {
                                                let t_pw = std::time::Instant::now();
                                                match gpu_model.prewarm_experts_blocking(&m, None) {
                                                    Ok(n) if n > 0 => eprintln!(
                                                        "Pre-warmed {n} hot experts into wired pool in {:.2}s",
                                                        t_pw.elapsed().as_secs_f64()
                                                    ),
                                                    Ok(_) => {}
                                                    Err(e) => eprintln!("Pre-warm warning: {e}"),
                                                }
                                            }
                                        }
                                        let Pipeline { model: _drop_cpu, tokenizer } = pipeline;
                                        drop(_drop_cpu);
                                        let mut gpu_pipeline = GpuChatPipeline {
                                            model: GpuChatModel { gpu: gpu_model, kv },
                                            tokenizer,
                                        };
                                        run_chat_loop!(
                                            gpu_pipeline,
                                            template,
                                            config,
                                            system_msg,
                                            user_state,
                                            library,
                                            calibration_name,
                                            profiles_path,
                                            cache_path,
                                            cache_threshold
                                        );
                                        if let Some(ref hp) = hot_experts_path {
                                            if let Some(exported) = gpu_pipeline.model.gpu.export_hot_expert_manifest(128) {
                                                let mut merged = HotExpertManifest::load(hp).unwrap_or_default();
                                                merged.merge_counts(&exported, 0.8, 128);
                                                if let Err(e) = merged.save(hp) {
                                                    eprintln!("Warning: failed to save hot-expert manifest {}: {e}", hp.display());
                                                } else {
                                                    eprintln!("Saved hot-expert manifest -> {}", hp.display());
                                                }
                                            }
                                        }
                                        return;
                                    }
                                    Err(e) => {
                                        eprintln!(
                                            "GPU KV cache allocation failed ({e}); falling back to CPU."
                                        );
                                    }
                                }
                            }
                            Err(e) => {
                                eprintln!(
                                    "GPU model upload unavailable ({e}); falling back to CPU."
                                );
                            }
                        },
                        Err(e) => {
                            eprintln!(
                                "GPU device '{device_spec}' unavailable ({e}); falling back to CPU."
                            );
                        }
                    }
                }
            }
        }

        run_chat_loop!(pipeline, template, config, system_msg, user_state, library, calibration_name, profiles_path, cache_path, cache_threshold);
    }
}
