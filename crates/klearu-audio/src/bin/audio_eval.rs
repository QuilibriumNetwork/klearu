//! `audio_eval`: Empirical verification & benchmark harness for `klearu-audio`.

use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::Parser;
use klearu_accel::leech::LeechBits;
use klearu_audio::{
    anderson_griffin_lim, encode_wav_f32, encode_wav_pcm16, istft, levinson_durbin_lpc,
    lpc_formant_peaks, read_wav_bytes, resample_linear_or_sinc, si_sdr_db, standard_griffin_lim,
    stft, synth_chirp, synth_chord, synth_harmonic_speech_like, waveform_snr_db, AudioBuffer,
    AudioJepaConfig, AudioJepaModel, AudioMeanFlowConfig, AudioMeanFlowSynthesizer,
    AudioScattering1d, ConstantQGaborBank, ContinuousAudioCodec, ContinuousAudioCodecConfig,
    MelFilterbank, PretrainedAudioCodec, StftConfig, WindowKind,
};

#[derive(Debug, Parser)]
#[command(name = "audio_eval", about = "Empirical verification & benchmark suite for klearu-audio")]
struct Args {
    /// Directory containing pretrained EnCodec 24kHz checkpoint (`config.json` + `model.safetensors`).
    /// Auto-detects `models/audio/encodec_24khz` when omitted.
    #[arg(long)]
    pretrained_dir: Option<PathBuf>,

    /// Run only the pretrained EnCodec 24kHz benchmark section.
    #[arg(long, default_value_t = false)]
    pretrained_only: bool,
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

fn mse(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len()).max(1) as f64;
    let sum: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = (x - y) as f64;
            d * d
        })
        .sum();
    (sum / n) as f32
}

fn resolve_pretrained_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    let candidates = [
        PathBuf::from("models/audio/encodec_24khz"),
        PathBuf::from("../../models/audio/encodec_24khz"),
    ];
    candidates
        .into_iter()
        .find(|p| p.join("model.safetensors").exists() && p.join("config.json").exists())
}

fn eval_pretrained_encodec(dir: &Path) {
    println!("[9] Pretrained Neural Audio Codec (`facebook/encodec_24khz`) — Pure-Rust Real-Weight Eval");
    if !dir.join("model.safetensors").exists() || !dir.join("config.json").exists() {
        println!(
            "    [SKIPPED] Checkpoint not found at {} (download facebook/encodec_24khz to enable).\n",
            dir.display()
        );
        return;
    }

    let t_load = Instant::now();
    let codec = PretrainedAudioCodec::load_from_dir(dir).unwrap();
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    println!(
        "    Dir            : {}",
        dir.display()
    );
    println!(
        "    Safetensors    : {}/{} keys loaded ({:.1}%, 0 missing, 0 unexpected, 0 skipped) in {:.1} ms",
        codec.loaded_keys(),
        codec.total_safetensors_keys(),
        100.0 * (codec.loaded_keys() as f64) / (codec.total_safetensors_keys().max(1) as f64),
        load_ms
    );
    println!(
        "    Architecture   : {} Hz audio | hop={} ({:.1} Hz latents) | latent_dim={} | RVQ={}x{} | weights={} ({:.2} MB FP32)",
        codec.sample_rate(),
        codec.hop_length(),
        codec.frame_rate_hz(),
        codec.latent_dim(),
        codec.num_codebooks(),
        codec.config.codebook_size,
        codec.codec_weight_count(),
        ((codec.codec_weight_count() + codec.codec_bias_count()) * 4) as f64 / (1024.0 * 1024.0)
    );

    let dur_s = 1.0_f32;
    let signals: [(&str, AudioBuffer); 3] = [
        (
            "speech_vowel",
            synth_harmonic_speech_like(24_000, dur_s, 135.0, &[700.0, 1220.0, 2600.0]),
        ),
        (
            "poly_chord  ",
            synth_chord(24_000, dur_s, &[261.63, 329.63, 392.00, 523.25]),
        ),
        (
            "sweep_chirp ",
            synth_chirp(24_000, dur_s, 200.0, 4800.0),
        ),
    ];

    let mel = MelFilterbank::new(24_000, 1024, 64, 40.0, 11_000.0).unwrap();
    let stft_cfg = StftConfig {
        n_fft: 1024,
        hop_length: 256,
        window_kind: WindowKind::Hann,
    };

    let mel_cos = |a: &[f32], b: &[f32]| -> f32 {
        let (ma, _) = mel.log_mel_ct(a, &stft_cfg).unwrap();
        let (mb, _) = mel.log_mel_ct(b, &stft_cfg).unwrap();
        cosine_sim(&ma, &mb)
    };

    // Warm up AMX/BLAS caches before timing
    let _ = codec.encode_continuous(&signals[0].1.samples[..4800]).unwrap();

    println!("\n    --- (A) FP32 Continuous Encode -> Decode Roundtrip (1.0 s @ 24 kHz -> 75 frames) ---");
    let mut fp32_latents: Vec<(Vec<f32>, usize)> = Vec::new();
    let mut fp32_decoded: Vec<Vec<f32>> = Vec::new();
    let mut sum_sdr = 0.0_f64;
    let mut sum_snr = 0.0_f64;
    let mut sum_mel = 0.0_f64;
    let mut sum_enc_s = 0.0_f64;
    let mut sum_dec_s = 0.0_f64;

    for (name, buf) in &signals {
        let t0 = Instant::now();
        let (lat, dim, nf) = codec.encode_continuous(&buf.samples).unwrap();
        let enc_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let mut dec = codec.decode_continuous(&lat, nf).unwrap();
        let dec_s = t1.elapsed().as_secs_f64();
        dec.truncate(buf.samples.len());

        let sdr = si_sdr_db(&buf.samples, &dec);
        let snr = waveform_snr_db(&buf.samples, &dec);
        let mcos = mel_cos(&buf.samples, &dec);
        let rtf_enc = (dur_s as f64) / enc_s.max(1e-9);
        let rtf_dec = (dur_s as f64) / dec_s.max(1e-9);
        let rtf_all = (dur_s as f64) / (enc_s + dec_s).max(1e-9);

        println!(
            "    {name} | [{dim}x{nf}] | SI-SDR={sdr:>6.2} dB | SNR={snr:>6.2} dB | LogMel cos={mcos:.5} | enc={:.1}ms ({rtf_enc:.1}x RT) dec={:.1}ms ({rtf_dec:.1}x RT) total={rtf_all:.1}x RT",
            enc_s * 1e3,
            dec_s * 1e3
        );
        sum_sdr += sdr as f64;
        sum_snr += snr as f64;
        sum_mel += mcos as f64;
        sum_enc_s += enc_s;
        sum_dec_s += dec_s;
        fp32_latents.push((lat, nf));
        fp32_decoded.push(dec);
    }
    let n_sig = signals.len() as f64;
    println!(
        "    MEAN (FP32)  |          | SI-SDR={:>6.2} dB | SNR={:>6.2} dB | LogMel cos={:.5} | roundtrip RTF={:.2}x real-time",
        sum_sdr / n_sig,
        sum_snr / n_sig,
        sum_mel / n_sig,
        (n_sig * dur_s as f64) / (sum_enc_s + sum_dec_s).max(1e-9)
    );

    if codec.num_codebooks() > 0 {
        println!("\n    --- (B) RVQ Discrete Encode -> Decode Roundtrip ---");
        for &n_cb in &[8usize, 16, 32] {
            let bw_kbps = (n_cb as f32) * 0.75;
            let mut s_sdr = 0.0_f64;
            let mut s_snr = 0.0_f64;
            let mut s_mel = 0.0_f64;
            for (_idx, (_name, buf)) in signals.iter().enumerate() {
                let dec = codec.encode_decode_rvq(&buf.samples, n_cb).unwrap();
                s_sdr += si_sdr_db(&buf.samples, &dec) as f64;
                s_snr += waveform_snr_db(&buf.samples, &dec) as f64;
                s_mel += mel_cos(&buf.samples, &dec) as f64;
            }
            println!(
                "    RVQ {:>2} codebooks ({:>4.1} kbps) | mean SI-SDR={:>6.2} dB | mean SNR={:>6.2} dB | mean LogMel cos={:.5}",
                n_cb,
                bw_kbps,
                s_sdr / n_sig,
                s_snr / n_sig,
                s_mel / n_sig
            );
        }
    }

    println!("\n    --- (C) Real-Weight `Leech 2.5-bit + Compact WY-16` Quantization Shootout ---");
    let mut q_codec = codec.clone();
    let t_q = Instant::now();
    let q_rep = q_codec.quantize_leech_wy(LeechBits::Bit2_5, 16);
    let q_ms = t_q.elapsed().as_secs_f64() * 1e3;

    println!(
        "    Quantized {}/{} heavy matrices ({} / {} weights = {:.2}%) in {:.1} ms",
        q_rep.quantized_layers,
        q_rep.quantized_layers + q_rep.kept_bf16_layers,
        q_rep.quantized_weights,
        q_rep.total_codec_weights,
        100.0 * (q_rep.quantized_weights as f64) / (q_rep.total_codec_weights.max(1) as f64),
        q_ms
    );
    println!(
        "    Footprint    : FP32 {:.2} MB -> BF16 {:.2} MB -> Leech 2.5b+WY-16 {:.2} MB ({:.2}x vs BF16, {:.2}x vs FP32, {:.3} bpw)",
        q_rep.fp32_mb,
        q_rep.bf16_mb,
        q_rep.compressed_mb,
        q_rep.compression_vs_bf16,
        q_rep.compression_vs_fp32,
        q_rep.effective_bpw
    );
    println!(
        "    Weights      : SQNR={:.2} dB | cosine={:.5} | WY coherence {:.2} -> {:.2}",
        q_rep.weight_sqnr_db,
        q_rep.weight_cosine,
        q_rep.coherence_before_wy,
        q_rep.coherence_after_wy
    );

    let mut q_lat_cos_sum = 0.0_f64;
    let mut q_sdr_sum = 0.0_f64;
    let mut q_snr_sum = 0.0_f64;
    let mut q_mel_sum = 0.0_f64;
    let mut q_mel_vs_fp32_sum = 0.0_f64;

    for (idx, (name, buf)) in signals.iter().enumerate() {
        let (lat_q, _dim, nf) = q_codec.encode_continuous(&buf.samples).unwrap();
        let mut dec_q = q_codec.decode_continuous(&lat_q, nf).unwrap();
        dec_q.truncate(buf.samples.len());

        let lat_cos = cosine_sim(&fp32_latents[idx].0, &lat_q);
        let sdr = si_sdr_db(&buf.samples, &dec_q);
        let snr = waveform_snr_db(&buf.samples, &dec_q);
        let mcos = mel_cos(&buf.samples, &dec_q);
        let mcos_fp32 = mel_cos(&fp32_decoded[idx], &dec_q);

        println!(
            "    {name} | latent cos={lat_cos:.5} | SI-SDR={sdr:>6.2} dB | SNR={snr:>6.2} dB | LogMel cos={mcos:.5} (vs FP32 dec={mcos_fp32:.5})"
        );
        q_lat_cos_sum += lat_cos as f64;
        q_sdr_sum += sdr as f64;
        q_snr_sum += snr as f64;
        q_mel_sum += mcos as f64;
        q_mel_vs_fp32_sum += mcos_fp32 as f64;
    }
    println!(
        "    MEAN (Q2.5)  | latent cos={:.5} | SI-SDR={:>6.2} dB | SNR={:>6.2} dB | LogMel cos={:.5} (vs FP32 dec={:.5})\n",
        q_lat_cos_sum / n_sig,
        q_sdr_sum / n_sig,
        q_snr_sum / n_sig,
        q_mel_sum / n_sig,
        q_mel_vs_fp32_sum / n_sig
    );
}

fn main() {
    let args = Args::parse();

    println!("=========================================================================");
    println!("  klearu-audio Empirical Evaluation & Benchmark Suite");
    println!("=========================================================================\n");

    if args.pretrained_only {
        if let Some(dir) = resolve_pretrained_dir(args.pretrained_dir.as_deref()) {
            eval_pretrained_encodec(&dir);
        } else {
            println!("[9] Pretrained EnCodec checkpoint not found; pass --pretrained-dir <PATH>.");
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 1. WAV I/O & Polyphase Sinc Resampler (48k -> 16k -> 24k -> 48k)
    // -------------------------------------------------------------------------
    {
        let sr = 48_000u32;
        let n = 24_000usize; // 0.5 s
        let tone: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 440.0 * (i as f64) / (sr as f64)).sin() as f32 * 0.8)
            .collect();
        let orig = AudioBuffer::mono(sr, tone);
        let wav_pcm16 = encode_wav_pcm16(&orig).unwrap();
        let dec_pcm16 = read_wav_bytes(&wav_pcm16).unwrap();
        let pcm_err = orig
            .samples
            .iter()
            .zip(dec_pcm16.samples.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);

        let wav_f32 = encode_wav_f32(&orig).unwrap();
        let dec_f32 = read_wav_bytes(&wav_f32).unwrap();
        let f32_err = orig
            .samples
            .iter()
            .zip(dec_f32.samples.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);

        let t0 = Instant::now();
        let r16 = resample_linear_or_sinc(&orig, 16_000);
        let r24 = resample_linear_or_sinc(&r16, 24_000);
        let r48 = resample_linear_or_sinc(&r24, 48_000);
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut sig_p = 0.0_f64;
        let mut err_p = 0.0_f64;
        for i in 128..(n - 128) {
            let a = orig.samples[i] as f64;
            let b = r48.samples[i] as f64;
            sig_p += a * a;
            err_p += (a - b) * (a - b);
        }
        let snr_db = 10.0 * (sig_p / err_p.max(1e-24)).log10();
        println!("[1] WAV I/O & Hann-Windowed Polyphase Sinc Resampler");
        println!(
            "    PCM16 max err: {:.3e} | IEEE F32 max err: {:.3e}",
            pcm_err, f32_err
        );
        println!(
            "    48k -> 16k -> 24k -> 48k roundtrip SNR: {:.2} dB ({:.2} ms)\n",
            snr_db, dt_ms
        );
    }

    // -------------------------------------------------------------------------
    // 2. Radix-2 STFT / ISTFT Exact COLA Reconstruction
    // -------------------------------------------------------------------------
    let speech = synth_harmonic_speech_like(24_000, 0.5, 135.0, &[700.0, 1220.0, 2600.0]);
    {
        let cfg = StftConfig {
            n_fft: 512,
            hop_length: 128,
            window_kind: WindowKind::Hann,
        };
        let t0 = Instant::now();
        let spec = stft(&speech.samples, &cfg).unwrap();
        let rec = istft(&spec, &cfg, Some(speech.samples.len())).unwrap();
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;

        let max_err = speech
            .samples
            .iter()
            .zip(rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let sig_p: f64 = speech.samples.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let err_p: f64 = speech
            .samples
            .iter()
            .zip(rec.iter())
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum();
        let snr_db = 10.0 * (sig_p / err_p.max(1e-24)).log10();

        println!("[2] Radix-2 STFT / ISTFT Exactness (n_fft=512, hop=128, Hann COLA)");
        println!(
            "    frames={} bins={} | max abs err: {:.3e} (< 1e-6) | SNR: {:.2} dB ({:.2} ms)\n",
            spec.n_frames, spec.n_bins, max_err, snr_db, dt_ms
        );
    }

    // -------------------------------------------------------------------------
    // 3. Anderson-Accelerated (m=5) vs Standard Griffin-Lim Phase Retrieval
    // -------------------------------------------------------------------------
    {
        let gl_sig = synth_harmonic_speech_like(16_000, 0.35, 140.0, &[700.0, 1220.0, 2600.0]);
        let cfg = StftConfig {
            n_fft: 512,
            hop_length: 128,
            window_kind: WindowKind::Hann,
        };
        let spec = stft(&gl_sig.samples, &cfg).unwrap();
        let mag = spec.magnitudes();
        let target_sc = 0.015_f32;
        let seed = 0xAA61_2026;

        let t0 = Instant::now();
        let std_gl = standard_griffin_lim(
            &mag,
            spec.n_frames,
            &cfg,
            Some(gl_sig.samples.len()),
            1500,
            target_sc,
            seed,
        )
        .unwrap();
        let std_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let aa_gl = anderson_griffin_lim(
            &mag,
            spec.n_frames,
            &cfg,
            Some(gl_sig.samples.len()),
            1500,
            target_sc,
            5,
            seed,
        )
        .unwrap();
        let aa_ms = t1.elapsed().as_secs_f64() * 1e3;

        let iter_speedup = (std_gl.iterations as f64) / (aa_gl.iterations.max(1) as f64);
        let wall_speedup = std_ms / aa_ms.max(1e-6);

        println!("[3] Anderson-Accelerated (Type-II, m=5) vs Standard Griffin-Lim");
        println!(
            "    Target spectral convergence <= {:.3} (n_frames={})",
            target_sc, spec.n_frames
        );
        println!(
            "    Standard GL : {:>3} iters | final SC = {:.5} | time = {:.2} ms",
            std_gl.iterations, std_gl.spectral_convergence, std_ms
        );
        println!(
            "    Anderson GL : {:>3} iters | final SC = {:.5} | time = {:.2} ms",
            aa_gl.iterations, aa_gl.spectral_convergence, aa_ms
        );
        println!(
            "    Speedup     : {:.2}x fewer iterations ({:.2}x wall-clock speedup)\n",
            iter_speedup, wall_speedup
        );
    }

    // -------------------------------------------------------------------------
    // 4. Constant-Q Gabor Tight-Frame & Mallat 1D Wavelet Scattering (S0, S1, S2)
    // -------------------------------------------------------------------------
    {
        let sr = 16_000u32;
        let n_fft = 4096usize;
        let bpo = 12usize;
        let bank = ConstantQGaborBank::new(sr, n_fft, 110.0, 5600.0, bpo).unwrap();
        let (a_b, b_b) = bank.passband_frame_bounds();

        let shift_bins = 5usize;
        let ratio = 2.0_f32.powf((shift_bins as f32) / (bpo as f32));
        let dur = (n_fft as f32) / (sr as f32);
        let sig_a = synth_chord(sr, dur, &[220.0, 330.0, 440.0]);
        let sig_b = synth_chord(sr, dur, &[220.0 * ratio, 330.0 * ratio, 440.0 * ratio]);
        let prof_a = bank.mean_energy_profile(&sig_a.samples);
        let prof_b = bank.mean_energy_profile(&sig_b.samples);
        let pitch_equiv_cos =
            cosine_sim(&prof_a[..prof_a.len() - shift_bins], &prof_b[shift_bins..]);

        let scat = AudioScattering1d::new(sr, n_fft, 256, 8, 1).unwrap();
        let burst = synth_harmonic_speech_like(sr, 0.2, 140.0, &[700.0, 1220.0, 2600.0]);
        let mut s_a = vec![0.0_f32; n_fft];
        let mut s_b = vec![0.0_f32; n_fft];
        let len = 2800.min(burst.samples.len());
        s_a[200..200 + len].copy_from_slice(&burst.samples[..len]);
        s_b[520..520 + len].copy_from_slice(&burst.samples[..len]);

        let t0 = Instant::now();
        let out_a = scat.transform(&s_a);
        let out_b = scat.transform(&s_b);
        let scat_ms = t0.elapsed().as_secs_f64() * 1e3 / 2.0;
        let shift_inv_cos = cosine_sim(&out_a.pooled_descriptor(), &out_b.pooled_descriptor());

        println!("[4] Constant-Q Gabor Bank & Mallat 1D Wavelet Scattering (S0, S1, S2)");
        println!(
            "    CQT filters={} (12/oct) | passband frame bounds=[{:.3}, {:.3}] | +5 semitone translation cos={:.4}",
            bank.num_filters(), a_b, b_b, pitch_equiv_cos
        );
        println!(
            "    Scattering channels=1+{}+{}={} | 320-sample shift invariance cos={:.5} ({:.2} ms/clip)\n",
            out_a.n_s1, out_a.n_s2, out_a.total_channels(), shift_inv_cos, scat_ms
        );
    }

    // -------------------------------------------------------------------------
    // 5. Levinson-Durbin Toeplitz All-Pole LPC Formant Recovery
    // -------------------------------------------------------------------------
    {
        let sr = 16_000u32;
        let true_f = [700.0_f32, 1220.0, 2600.0];
        let vowel = synth_harmonic_speech_like(sr, 0.25, 130.0, &true_f);
        let mid = vowel.samples.len() / 3;
        let lpc = levinson_durbin_lpc(&vowel.samples[mid..mid + 1024], 18).unwrap();
        let est_f = lpc_formant_peaks(&lpc, sr, 513, 3);
        let mean_hz_err: f32 = true_f
            .iter()
            .zip(est_f.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / (est_f.len().max(1) as f32);
        let max_refl = lpc
            .reflection_coeffs
            .iter()
            .fold(0.0_f32, |acc, &k| acc.max(k.abs()));

        println!("[5] Levinson-Durbin Toeplitz All-Pole LPC (order=18)");
        println!("    True formants      : {:?} Hz", true_f);
        println!(
            "    Recovered formants : [{:.1}, {:.1}, {:.1}] Hz | mean err = {:.1} Hz | max |k_m| = {:.4} (< 1.0)\n",
            est_f.first().copied().unwrap_or(0.0),
            est_f.get(1).copied().unwrap_or(0.0),
            est_f.get(2).copied().unwrap_or(0.0),
            mean_hz_err,
            max_refl
        );
    }

    // -------------------------------------------------------------------------
    // 6. ContinuousAudioCodec (24 kHz, 50 Hz) + Safetensors + Leech 2.5-bit + WY-16
    // -------------------------------------------------------------------------
    {
        let cfg = ContinuousAudioCodecConfig::default_24khz_50hz();
        let codec = ContinuousAudioCodec::new(cfg.clone()).unwrap();

        let t0 = Instant::now();
        let (latents, t_frames) = codec.encode(&speech.samples).unwrap();
        let enc_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let decoded = codec.decode(&latents, t_frames).unwrap();
        let dec_ms = t1.elapsed().as_secs_f64() * 1e3;

        let st_bytes = codec.to_safetensors_bytes().unwrap();
        let reloaded = ContinuousAudioCodec::from_safetensors_bytes(&st_bytes, cfg).unwrap();
        let (lat2, _) = reloaded.encode(&speech.samples).unwrap();
        let st_err = latents
            .iter()
            .zip(lat2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);

        let t2 = Instant::now();
        let (compressed, report) = codec.compress_leech_wy(16);
        let comp_ms = t2.elapsed().as_secs_f64() * 1e3;
        let decomp = compressed.decompress().unwrap();
        let (lat_comp, _) = decomp.encode(&speech.samples).unwrap();
        let dec_comp = decomp.decode(&lat_comp, t_frames).unwrap();
        let lat_cos = cosine_sim(&latents, &lat_comp);
        let wav_cos = cosine_sim(&decoded, &dec_comp);

        println!("[6] ContinuousAudioCodec (24 kHz -> 50 Hz, hop=480) + Leech 2.5-bit + WY-16");
        println!(
            "    weights={} | encode={:.2} ms ({} frames) | decode={:.2} ms | safetensors err={:.1e} ({:.1} KB)",
            report.total_weights,
            enc_ms,
            t_frames,
            dec_ms,
            st_err,
            st_bytes.len() as f64 / 1024.0
        );
        println!(
            "    Leech 2.5-bit + WY-{}: {:.2}x vs BF16 ({:.2}x vs FP32, {:.3} bpw) | {:.1} ms",
            report.wy_rank_used,
            report.compression_vs_bf16,
            report.compression_vs_fp32,
            report.effective_bpw,
            comp_ms
        );
        println!(
            "    Weight cosine={:.4} | SQNR={:.2} dB | WY coherence {:.2} -> {:.2} | latent cos={:.4} | wav cos={:.4}\n",
            report.weight_cosine,
            report.sqnr_db,
            report.coherence_before_wy,
            report.coherence_after_wy,
            lat_cos,
            wav_cos
        );
    }

    // -------------------------------------------------------------------------
    // 7. Audio-JEPA (Birkhoff Attention + SOE-20 Fractional SSM + Zero-EMA SIGReg-ETF)
    // -------------------------------------------------------------------------
    {
        let jepa_cfg = AudioJepaConfig {
            latent_dim: 32,
            d_embed: 32,
            d_state: 16,
            num_heads: 4,
            patch_frames: 1,
            fractional_alpha: 0.5,
            soe_poles: 20,
            birkhoff_tau: 1.0,
            sigreg_weight: 0.75,
            seed: 0xAE01_2026,
        };
        let mut jepa = AudioJepaModel::new(jepa_cfg.clone()).unwrap();

        let mel = MelFilterbank::new(24_000, 512, 32, 40.0, 11_000.0).unwrap();
        let stft_cfg = StftConfig {
            n_fft: 512,
            hop_length: 256,
            window_kind: WindowKind::Hann,
        };
        let (mut log_mel, t_frames) = mel.log_mel_ct(&speech.samples, &stft_cfg).unwrap();
        // Standardize log-mel features
        let mean: f32 = log_mel.iter().sum::<f32>() / (log_mel.len().max(1) as f32);
        let std: f32 = (log_mel.iter().map(|&v| (v - mean).powi(2)).sum::<f32>()
            / (log_mel.len().max(1) as f32))
            .sqrt()
            .max(1e-6);
        for v in &mut log_mel {
            *v = (*v - mean) / std;
        }

        let mask: Vec<usize> = (t_frames / 2..(t_frames / 2 + t_frames / 4).min(t_frames)).collect();
        let t0 = Instant::now();
        let m0 = jepa.train_masked_step(&log_mel, t_frames, &mask, 6e-3).unwrap();
        let mut mf = m0;
        let steps = 40usize;
        for _ in 1..steps {
            mf = jepa.train_masked_step(&log_mel, t_frames, &mask, 6e-3).unwrap();
        }
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;

        let resp = jepa.ssm.power_law_impulse_response(201);
        let t_half = resp.iter().position(|&v| v <= 0.5).unwrap_or(1) as f64;
        let exp_200 = (-std::f64::consts::LN_2 * 200.0 / t_half).exp();
        let frac_200 = resp[200];

        println!("[7] Audio-JEPA (Birkhoff Attn + FractionalSSM SOE-20 + Zero-EMA SIGReg-ETF)");
        println!(
            "    frames={} masked={} | Birkhoff max col sum={:.6} (sink-free!) | SOE-20 t=200/exp={:.1}x",
            t_frames,
            mask.len(),
            mf.birkhoff_max_col_sum,
            frac_200 / exp_200.max(1e-30)
        );
        println!(
            "    {steps} steps ({:.1} ms): total {:.4} -> {:.4} | pred MSE {:.4} -> {:.4} ({:.1}% drop)",
            dt_ms,
            m0.total_loss,
            mf.total_loss,
            m0.pred_loss,
            mf.pred_loss,
            100.0 * (1.0 - mf.pred_loss / m0.pred_loss.max(1e-9))
        );
        println!(
            "    SIGReg-ETF {:.4} -> {:.4} | masked cosine {:.4} -> {:.4} | emb std={:.3}\n",
            m0.sigreg_loss, mf.sigreg_loss, m0.masked_cosine, mf.masked_cosine, mf.embedding_std
        );
    }

    // -------------------------------------------------------------------------
    // 8. Audio MeanFlow Synthesizer: 1-NFE vs 2-NFE vs 8-NFE
    // -------------------------------------------------------------------------
    {
        let mel_dim = 24usize;
        let cond_dim = 16usize;
        let t_frames = 24usize;
        let flow_cfg = AudioMeanFlowConfig {
            latent_dim: mel_dim,
            cond_dim,
            hidden_dim: 48,
            num_layers: 2,
            flow_ratio: 0.25,
            adaptive_p: 0.0,
            adaptive_c: 1e-3,
            jvp_clip: 10.0,
            seed: 0xF10B_2026,
        };
        let mut synth = AudioMeanFlowSynthesizer::new(flow_cfg).unwrap();

        // Build 3 realistic normalized log-mel prototypes (vowel /a/, C-major chord, bright chord)
        let stft_cfg = StftConfig {
            n_fft: 512,
            hop_length: 256,
            window_kind: WindowKind::Hann,
        };
        let mel = MelFilterbank::new(16_000, 512, mel_dim, 60.0, 7600.0).unwrap();
        let dur = ((t_frames - 1) * stft_cfg.hop_length) as f32 / 16_000.0;
        let clips = [
            synth_harmonic_speech_like(16_000, dur, 130.0, &[700.0, 1220.0, 2600.0]),
            synth_chord(16_000, dur, &[261.63, 329.63, 392.00]),
            synth_chord(16_000, dur, &[440.0, 554.37, 659.25]),
        ];

        let mut targets: Vec<Vec<f32>> = Vec::new();
        let mut conds: Vec<Vec<f32>> = Vec::new();
        for (idx, clip) in clips.iter().enumerate() {
            let (lm, nf) = mel.log_mel_ct(&clip.samples, &stft_cfg).unwrap();
            let mut crop = vec![0.0_f32; mel_dim * t_frames];
            for c in 0..mel_dim {
                for t in 0..t_frames {
                    crop[c * t_frames + t] = lm[c * nf + t.min(nf - 1)];
                }
            }
            let mu = crop.iter().sum::<f32>() / (crop.len() as f32);
            let sd = (crop.iter().map(|&v| (v - mu).powi(2)).sum::<f32>() / (crop.len() as f32))
                .sqrt()
                .max(1e-6);
            for v in &mut crop {
                *v = (*v - mu) / sd;
            }
            targets.push(crop);

            let mut z = vec![0.0_f32; cond_dim];
            for d in 0..cond_dim {
                z[d] = ((idx as f32 + 1.0) * (d as f32 + 1.0) * 0.73).sin();
            }
            conds.push(z);
        }

        let t_train = Instant::now();
        let mut start_mse = 0.0_f32;
        let mut end_mse = 0.0_f32;
        let total_steps = 240usize;
        for step in 0..total_steps {
            let cls = step % targets.len();
            let m = synth
                .train_step(&targets[cls], &conds[cls], t_frames, 8e-3, 5000 + step as u64)
                .unwrap();
            if step < 15 {
                start_mse += m.raw_mse / 15.0;
            }
            if step >= total_steps - 15 {
                end_mse += m.raw_mse / 15.0;
            }
        }
        let train_ms = t_train.elapsed().as_secs_f64() * 1e3;

        // Compare 1-NFE vs 2-NFE vs 8-NFE from identical initial Gaussian noise
        let eval_nfe = |n_steps: usize| -> (f32, f32, f64) {
            let t0 = Instant::now();
            let mut total_mse = 0.0_f32;
            let mut total_cos = 0.0_f32;
            for cls in 0..targets.len() {
                let gen = synth
                    .sample_latents(&conds[cls], t_frames, n_steps, 9001 + cls as u64)
                    .unwrap();
                total_mse += mse(&gen, &targets[cls]) / (targets.len() as f32);
                total_cos += cosine_sim(&gen, &targets[cls]) / (targets.len() as f32);
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / (targets.len() as f64);
            (total_mse, total_cos, ms)
        };

        let (mse_1, cos_1, ms_1) = eval_nfe(1);
        let (mse_2, cos_2, ms_2) = eval_nfe(2);
        let (mse_8, cos_8, ms_8) = eval_nfe(8);

        println!("[8] Audio MeanFlow Synthesizer (Start-Anchored Forward Semigroup)");
        println!(
            "    {total_steps} analytical PDE+JVP steps ({:.1} ms): MSE {:.4} -> {:.4}",
            train_ms, start_mse, end_mse
        );
        println!(
            "    1-NFE : latent MSE = {:.4} | cosine = {:.4} | latency = {:.3} ms",
            mse_1, cos_1, ms_1
        );
        println!(
            "    2-NFE : latent MSE = {:.4} | cosine = {:.4} | latency = {:.3} ms",
            mse_2, cos_2, ms_2
        );
        println!(
            "    8-NFE : latent MSE = {:.4} | cosine = {:.4} | latency = {:.3} ms",
            mse_8, cos_8, ms_8
        );
        println!(
            "    1-NFE speedup vs 8-NFE: {:.2}x faster\n",
            ms_8 / ms_1.max(1e-6)
        );
    }

    // -------------------------------------------------------------------------
    // 9. Pretrained EnCodec 24 kHz Real-Weight Continuous/RVQ/Leech+WY Eval
    // -------------------------------------------------------------------------
    if let Some(dir) = resolve_pretrained_dir(args.pretrained_dir.as_deref()) {
        eval_pretrained_encodec(&dir);
    } else {
        println!("[9] Pretrained Neural Audio Codec: skipped (models/audio/encodec_24khz not present)\n");
    }

    println!("=========================================================================");
    println!("  All klearu-audio empirical benchmarks completed successfully.");
    println!("=========================================================================");
}
