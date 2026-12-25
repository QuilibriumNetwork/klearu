//! `audio_synth`: Synthesize a WAV file from a text/class seed via 1-step or 2-step
//! Start-Anchored Forward Audio MeanFlow + Anderson-Accelerated Griffin–Lim or
//! ContinuousAudioCodec decoding.

use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, ValueEnum};
use klearu_audio::{
    read_wav, synth_chord, synth_harmonic_speech_like, write_wav_pcm16, AudioBuffer,
    AudioMeanFlowConfig, AudioMeanFlowSynthesizer, ContinuousAudioCodec,
    ContinuousAudioCodecConfig, MelFilterbank, StftConfig, WaveformDecoder, WindowKind,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SynthMode {
    /// Generate log-Mel latents in 1–2 NFE and invert phase via Type-II Anderson Griffin–Lim.
    MelAgl,
    /// Generate continuous codec latents in 1–2 NFE and decode via ContinuousAudioCodec.
    Codec,
}

#[derive(Debug, Parser)]
#[command(
    name = "audio_synth",
    about = "Synthesize WAV audio via 1-2 step Audio MeanFlow + Anderson Griffin-Lim or Continuous Codec"
)]
struct Args {
    /// Text prompt or class seed hashed into the semantic conditioning vector z_cond.
    #[arg(long, default_value = "warm harmonic vowel chord")]
    prompt: String,

    /// Number of Forward MeanFlow semigroup NFE steps (1 or 2 typical).
    #[arg(long, default_value_t = 2)]
    steps: usize,

    /// Output WAV file path.
    #[arg(long, default_value = "/tmp/klearu_audio_synth.wav")]
    out: PathBuf,

    /// Waveform actualization backend (`mel-agl` or `codec`).
    #[arg(long, value_enum, default_value_t = SynthMode::MelAgl)]
    mode: SynthMode,

    /// Target audio duration in seconds.
    #[arg(long, default_value_t = 0.75)]
    duration: f32,

    /// Output sample rate in Hz (`16000`, `24000`, or `48000`).
    #[arg(long, default_value_t = 24_000)]
    sample_rate: u32,
}

fn fnv1a_hash(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn prompt_to_cond(prompt: &str, cond_dim: usize) -> (Vec<f32>, u64) {
    let seed = fnv1a_hash(prompt);
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = Vec::with_capacity(cond_dim);
    let mut norm_sq = 0.0_f64;
    for _ in 0..cond_dim {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = state;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let v = (((x ^ (x >> 31)) >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        norm_sq += (v as f64) * (v as f64);
        z.push(v);
    }
    let inv = (1.0 / norm_sq.sqrt().max(1e-9)) as f32;
    for v in &mut z {
        *v *= inv * (cond_dim as f32).sqrt() * 0.5;
    }
    (z, seed)
}

fn main() {
    let args = Args::parse();
    let steps = args.steps.max(1);
    let duration = args.duration.clamp(0.1, 10.0);
    let sr = args.sample_rate.max(8_000);
    let cond_dim = 16usize;
    let (z_cond, seed) = prompt_to_cond(&args.prompt, cond_dim);

    let t_total = Instant::now();
    let audio_buf: AudioBuffer = match args.mode {
        SynthMode::MelAgl => {
            let n_mels = 32usize;
            let stft_cfg = StftConfig {
                n_fft: 512,
                hop_length: 256,
                window_kind: WindowKind::Hann,
            };
            let mel = MelFilterbank::new(sr, stft_cfg.n_fft, n_mels, 50.0, (sr as f32) * 0.46)
                .expect("valid MelFilterbank");

            // Build a seed-conditioned harmonic prototype target so the freshly-initialized
            // MeanFlow learns a musically structured manifold for this prompt before sampling.
            let base_hz = 180.0 + ((seed % 260) as f32);
            let target_sig = if seed % 2 == 0 {
                synth_chord(sr, duration, &[base_hz, base_hz * 1.25, base_hz * 1.5])
            } else {
                synth_harmonic_speech_like(sr, duration, 110.0 + ((seed % 70) as f32), &[700.0, 1220.0, 2600.0])
            };
            let (raw_mel, t_frames) = mel
                .log_mel_ct(&target_sig.samples, &stft_cfg)
                .expect("log_mel_ct");
            let mu = raw_mel.iter().sum::<f32>() / (raw_mel.len().max(1) as f32);
            let sd = (raw_mel.iter().map(|&v| (v - mu).powi(2)).sum::<f32>()
                / (raw_mel.len().max(1) as f32))
                .sqrt()
                .max(1e-6);
            let norm_mel: Vec<f32> = raw_mel.iter().map(|&v| (v - mu) / sd).collect();

            let cfg = AudioMeanFlowConfig {
                latent_dim: n_mels,
                cond_dim,
                hidden_dim: 48,
                num_layers: 2,
                flow_ratio: 0.3,
                adaptive_p: 0.0,
                adaptive_c: 1e-3,
                jvp_clip: 10.0,
                seed: seed ^ 0xF10B_0001,
            };
            let mut synth = AudioMeanFlowSynthesizer::new(cfg).expect("AudioMeanFlowSynthesizer");
            for s in 0..80usize {
                let _ = synth
                    .train_step(&norm_mel, &z_cond, t_frames, 1.0e-2, seed + s as u64)
                    .expect("train_step");
            }

            let t_gen = Instant::now();
            let gen_norm = synth
                .sample_latents(&z_cond, t_frames, steps, seed ^ 0x5EED_0002)
                .expect("sample_latents");
            let gen_log_mel: Vec<f32> = gen_norm.iter().map(|&v| v * sd + mu).collect();
            let mag = mel
                .invert_log_mel_ct(&gen_log_mel, t_frames)
                .expect("invert_log_mel_ct");
            let expected_len = (duration * sr as f32).round() as usize;
            let gl = klearu_audio::anderson_griffin_lim(
                &mag,
                t_frames,
                &stft_cfg,
                Some(expected_len),
                35,
                0.015,
                5,
                seed ^ 0xA611_0003,
            )
            .expect("anderson_griffin_lim");
            let gen_ms = t_gen.elapsed().as_secs_f64() * 1e3;
            println!(
                "Synthesized via Mel + Anderson-GL ({steps}-NFE, AGL {} iters, SC={:.4}, gen+phase={:.1} ms)",
                gl.iterations, gl.spectral_convergence, gen_ms
            );
            AudioBuffer::mono(sr, gl.waveform).peak_normalize(0.85)
        }
        SynthMode::Codec => {
            let mut codec_cfg = ContinuousAudioCodecConfig::default_24khz_50hz();
            codec_cfg.sample_rate = sr;
            codec_cfg.latent_dim = 32;
            let codec = ContinuousAudioCodec::new(codec_cfg.clone()).expect("ContinuousAudioCodec");
            let hop = codec_cfg.hop_length();
            let t_frames = ((duration * sr as f32).round() as usize).div_ceil(hop).max(4);

            let flow_cfg = AudioMeanFlowConfig {
                latent_dim: codec_cfg.latent_dim,
                cond_dim,
                hidden_dim: 48,
                num_layers: 2,
                seed: seed ^ 0xC0DE_0001,
                ..AudioMeanFlowConfig::default()
            };
            let synth = AudioMeanFlowSynthesizer::new(flow_cfg).expect("AudioMeanFlowSynthesizer");
            let t_gen = Instant::now();
            let buf = synth
                .synthesize_audio_buffer(
                    &z_cond,
                    t_frames,
                    steps,
                    seed ^ 0xC0DE_0002,
                    sr,
                    &WaveformDecoder::Codec(&codec),
                )
                .expect("synthesize_audio_buffer");
            let gen_ms = t_gen.elapsed().as_secs_f64() * 1e3;
            println!(
                "Synthesized via ContinuousAudioCodec ({steps}-NFE, {} frames @ {:.1} Hz, {:.1} ms)",
                t_frames,
                codec_cfg.frame_rate_hz(),
                gen_ms
            );
            buf
        }
    };

    write_wav_pcm16(&args.out, &audio_buf).expect("write_wav_pcm16");
    let verified = read_wav(&args.out).expect("verify read_wav");
    println!(
        "Wrote {} ({} Hz, {} ch, {} samples, {:.3} s, RMS={:.4}, peak={:.4}, total={:.1} ms)",
        args.out.display(),
        verified.sample_rate,
        verified.channels,
        verified.samples.len(),
        verified.duration_secs(),
        verified.rms(),
        verified.peak(),
        t_total.elapsed().as_secs_f64() * 1e3
    );
}
