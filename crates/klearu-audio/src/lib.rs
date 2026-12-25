//! `klearu-audio`: 100% pure-Rust continuous audio modality stack for Klearu.
//!
//! ## Modules
//! - [`error`]: Unified [`AudioError`] and [`Result`].
//! - [`io`]: [`AudioBuffer`], pure-Rust RIFF/WAVE PCM16 & IEEE float32 I/O, Hann-windowed
//!   polyphase sinc resampler (`16k / 24k / 48k Hz`), and synthetic signal generators.
//! - [`spectral`]: Radix-2 STFT/ISTFT (`klearu_accel::ldr`), Mel & Constant-Q Gabor
//!   tight-frame filterbanks, Mallat 2-layer 1D wavelet scattering (`S_0, S_1, S_2`),
//!   Levinson–Durbin Toeplitz LPC formant analysis, and Type-II **Anderson-Accelerated
//!   Griffin–Lim** phase retrieval.
//! - [`codec`]: [`ContinuousAudioCodec`] (strided 1D-Conv encoder / transposed 1D-Conv
//!   decoder at `12.5–50 Hz`), `safetensors` checkpoint I/O, and **`Leech 2.5-bit + Compact WY-16`**
//!   weight compression via `klearu_accel::{leech, wy}`.
//! - [`encodec`]: 100% native pure-Rust pretrained neural audio codec ([`PretrainedAudioCodec`],
//!   `facebook/encodec_24khz` at `24 kHz` / `75 Hz` continuous latents + 32-codebook RVQ +
//!   real-weight `Leech 2.5-bit + Compact WY-16` quantization).
//! - [`audio_jepa`]: Zero-EMA [`AudioJepaModel`] combining Birkhoff–Sinkhorn doubly-stochastic
//!   attention (`klearu_accel::birkhoff`), Caputo `FractionalSsmLayer` (`SOE-20`,
//!   `klearu_accel::fractional_ssm`), and Cramér–Wold `SIGReg-ETF` (`klearu_accel::etf`).
//! - [`audio_flow`]: 1–2 Step Start-Anchored Forward MeanFlow [`AudioMeanFlowSynthesizer`]
//!   with exact forward-mode JVP training, semigroup sampling, and waveform actualization.
//! - [`natural_audio`]: Real ESC-50 environmental audio manifold ([`RealAudioBank`]) anchored in
//!   `EnCodec-24kHz` continuous latent space plus pure-Rust formant/diphone speech vocalization
//!   ([`synthesize_speech_wav`]).
//! - [`bark`]: 100% pure-Rust **Suno Bark** (`suno/bark-small` & `suno/bark`) 3-stage
//!   semantic → coarse → fine generative audio & speech synthesizer feeding directly into
//!   [`PretrainedAudioCodec`] (`facebook/encodec_24khz` RVQ-8).

pub mod audio_flow;
pub mod audio_jepa;
pub mod bark;
#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
pub(crate) mod bark_gpu;
pub mod codec;
pub mod encodec;
pub mod error;
pub mod io;
pub mod natural_audio;
pub mod pytorch_bin;
pub mod spectral;

pub use audio_flow::{
    AudioMeanFlowConfig, AudioMeanFlowMetrics, AudioMeanFlowSynthesizer, WaveformDecoder,
};
pub use audio_jepa::{
    sample_block_mask, AudioJepaConfig, AudioJepaMetrics, AudioJepaModel, AudioSigRegEtf,
};
pub use bark::{
    normalize_bark_prompt, split_bark_chunks, BarkCausalModel, BarkConfig, BarkFineModel,
    BarkGenerateConfig, BarkGenerationOutput, BarkModel, BarkSubModelConfig, BarkVoicePreset,
    BARK_DEFAULT_CHUNK_MAX_CHARS, BARK_DEFAULT_PAUSE_MS, BARK_MAX_SINGLE_CHUNK_SECS,
    BARK_SAMPLE_RATE,
};
pub use pytorch_bin::{parse_npy_i64, PyTorchArchive, TensorArchive, TensorDtype};
pub use codec::{
    compress_matrix_leech_wy, CodecCompressionReport, CompressedAudioCodec, ContinuousAudioCodec,
    ContinuousAudioCodecConfig, LeechWyMatrix, LeechWyMatrixStats,
};
pub use encodec::{
    apply_weight_norm_dim0, get_extra_padding_for_conv1d, pad1d_channel, si_sdr_db,
    waveform_snr_db, CodecQuantReport, EncodecCodebook, EncodecConfig, EncodecConv1d,
    EncodecConvTranspose1d, EncodecDecoderStage, EncodecEncoderStage, EncodecLstm,
    EncodecResnetBlock, EncodecRvq, LstmLayer, PretrainedAudioCodec, QuantizedCodecMatrix,
};
pub use error::{AudioError, Result};
pub use io::{
    encode_wav_f32, encode_wav_pcm16, read_wav, read_wav_bytes, resample_linear_or_sinc,
    resample_sinc, synth_chord, synth_chirp, synth_harmonic_speech_like, write_wav_f32,
    write_wav_pcm16, AudioBuffer,
};
pub use natural_audio::{
    synthesize_speech_wav, Esc50ManifestEntry, RealAudioBank, RealAudioClip,
    NATURAL_AUDIO_SAMPLE_RATE,
};
pub use spectral::{
    anderson_griffin_lim, istft, levinson_durbin_from_autocorr, levinson_durbin_lpc,
    lpc_formant_peaks, lpc_spectral_envelope, standard_griffin_lim, stft, AudioScattering1d,
    ComplexSpectrogram, ConstantQGaborBank, GriffinLimResult, LpcResult, MelFilterbank,
    Scattering1dOutput, StftConfig, WindowKind,
};
