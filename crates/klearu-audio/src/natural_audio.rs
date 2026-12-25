//! Real natural environmental audio manifold (`RealAudioBank` backed by ESC-50 recordings +
//! pretrained `EnCodec-24kHz` continuous latent anchoring) and a zero-dependency pure-Rust
//! formant/diphone speech vocalizer ([`synthesize_speech_wav`]).

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::encodec::PretrainedAudioCodec;
use crate::error::{AudioError, Result};
use crate::io::{read_wav, resample_linear_or_sinc, AudioBuffer};

/// Canonical sample rate for EnCodec-24kHz natural audio actualization.
pub const NATURAL_AUDIO_SAMPLE_RATE: u32 = 24_000;
/// Gentle `10 ms` cosine fade-in / fade-out applied to synthesized audio waveforms.
const OUTPUT_FADE_SECS: f32 = 0.010;
/// Target peak amplitude for normalized audio buffers.
const TARGET_PEAK_AMPLITUDE: f32 = 0.85;

// ===========================================================================
// 1. ESC-50 Real Environmental Audio Bank + EnCodec-24kHz Manifold Actualizer
// ===========================================================================

/// Single entry in `data/audio/esc50/manifest.json` mapping an ESC-50 WAV recording
/// to one of Klearu's 12 COCO-12 visual-linguistic semantic categories.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Esc50ManifestEntry {
    pub category_id: usize,
    pub category_name: String,
    pub esc50_class: String,
    pub filename: String,
    pub rel_path: String,
}

/// Real natural environmental audio clip resampled to `24 kHz` mono, peak-normalized,
/// with optional cached `EnCodec-24kHz` continuous pre-quantizer latents `([128, T], T)`.
#[derive(Debug, Clone)]
pub struct RealAudioClip {
    pub category_id: usize,
    pub esc50_class: String,
    pub audio_24k: AudioBuffer,
    pub encodec_latents_ct: Option<(Vec<f32>, usize)>,
}

/// Bank of real natural environmental recordings (ESC-50) indexed by COCO-12 `category_id`,
/// supporting fast `EnCodec-24kHz` continuous-latent manifold anchoring modulated by
/// MeanFlow audio latents.
#[derive(Debug, Clone)]
pub struct RealAudioBank {
    clips_by_category: BTreeMap<usize, Vec<RealAudioClip>>,
    category_names: BTreeMap<usize, String>,
    max_clip_secs: f32,
}

impl RealAudioBank {
    /// Load real ESC-50 environmental WAV recordings from `esc50_dir` using `manifest.json`.
    ///
    /// For each WAV file:
    /// 1. Decodes PCM/float WAV via [`read_wav`] and downmixes to mono,
    /// 2. Locates the most energetic `max_clip_secs` active window (via exact O(N) sliding RMS
    ///    prefix sums so sparse sounds like dog barks, cat meows, or car horns never land on
    ///    silent lead-in!),
    /// 3. Resamples cleanly to `24_000 Hz` via [`resample_linear_or_sinc`],
    /// 4. Applies an `8 ms` cosine boundary fade and peak-normalizes to `0.85`.
    pub fn load_from_dir(esc50_dir: &Path, max_clip_secs: f32) -> Result<Self> {
        if !max_clip_secs.is_finite() || max_clip_secs <= 0.0 {
            return Err(AudioError::InvalidConfig(format!(
                "max_clip_secs must be positive and finite, got {max_clip_secs}"
            )));
        }

        let manifest_path = esc50_dir.join("manifest.json");
        let manifest_str = fs::read_to_string(&manifest_path).map_err(|e| {
            AudioError::InvalidConfig(format!(
                "failed to read ESC-50 manifest {}: {e}",
                manifest_path.display()
            ))
        })?;
        let entries: Vec<Esc50ManifestEntry> =
            serde_json::from_str(&manifest_str).map_err(|e| {
                AudioError::InvalidConfig(format!(
                    "failed to parse ESC-50 manifest {}: {e}",
                    manifest_path.display()
                ))
            })?;
        if entries.is_empty() {
            return Err(AudioError::InvalidConfig(format!(
                "ESC-50 manifest {} contains 0 entries",
                manifest_path.display()
            )));
        }

        let clip_secs = max_clip_secs.clamp(0.25, 10.0);

        // Decode, extract active peak-RMS window, and sinc-resample all clips in parallel.
        let loaded: Vec<Result<(Esc50ManifestEntry, RealAudioClip)>> = entries
            .into_par_iter()
            .map(|entry| {
                let wav_path = esc50_dir.join(&entry.rel_path);
                let raw = read_wav(&wav_path)?;
                let mono = raw.to_mono();
                if mono.samples.is_empty() {
                    return Err(AudioError::InvalidWav(format!(
                        "ESC-50 WAV {} has 0 samples",
                        wav_path.display()
                    )));
                }

                let active_24k = extract_active_window_24k(&mono, clip_secs);
                let clip = RealAudioClip {
                    category_id: entry.category_id,
                    esc50_class: entry.esc50_class.clone(),
                    audio_24k: active_24k,
                    encodec_latents_ct: None,
                };
                Ok((entry, clip))
            })
            .collect();

        let mut clips_by_category: BTreeMap<usize, Vec<RealAudioClip>> = BTreeMap::new();
        let mut category_names: BTreeMap<usize, String> = BTreeMap::new();
        for item in loaded {
            let (entry, clip) = item?;
            category_names
                .entry(entry.category_id)
                .or_insert(entry.category_name);
            clips_by_category
                .entry(entry.category_id)
                .or_default()
                .push(clip);
        }

        Ok(Self {
            clips_by_category,
            category_names,
            max_clip_secs: clip_secs,
        })
    }

    /// Number of semantic categories loaded in this bank.
    #[inline]
    pub fn num_categories(&self) -> usize {
        self.clips_by_category.len()
    }

    /// Total number of real audio clips loaded across all categories.
    pub fn total_clips(&self) -> usize {
        self.clips_by_category.values().map(Vec::len).sum()
    }

    /// Configured maximum active clip duration in seconds.
    #[inline]
    pub fn max_clip_secs(&self) -> f32 {
        self.max_clip_secs
    }

    /// Sorted list of loaded category IDs.
    pub fn category_ids(&self) -> Vec<usize> {
        self.clips_by_category.keys().copied().collect()
    }

    /// Whether `category_id` has at least one loaded real audio clip.
    #[inline]
    pub fn has_category(&self, category_id: usize) -> bool {
        self.clips_by_category
            .get(&category_id)
            .map_or(false, |v| !v.is_empty())
    }

    /// Category name from the manifest, if present.
    #[inline]
    pub fn category_name(&self, category_id: usize) -> Option<&str> {
        self.category_names.get(&category_id).map(String::as_str)
    }

    /// Slice of real audio clips loaded for `category_id`.
    #[inline]
    pub fn clips_for_category(&self, category_id: usize) -> Option<&[RealAudioClip]> {
        self.clips_by_category.get(&category_id).map(Vec::as_slice)
    }

    /// Number of clips that currently have precomputed EnCodec continuous latents cached.
    pub fn precomputed_count(&self) -> usize {
        self.clips_by_category
            .values()
            .flat_map(|v| v.iter())
            .filter(|c| c.encodec_latents_ct.is_some())
            .count()
    }

    /// Precompute real `128`-dim `75 Hz` EnCodec continuous latents `[128, T]` for one
    /// representative high-energy clip per category so natural-manifold audio actualization
    /// executes in milliseconds (decode-only path).
    ///
    /// Returns the number of clips encoded (or already cached).
    pub fn precompute_encodec_latents(&mut self, codec: &PretrainedAudioCodec) -> Result<usize> {
        self.precompute_encodec_latents_per_category(codec, 1)
    }

    /// Precompute real `128`-dim `75 Hz` EnCodec continuous latents for up to
    /// `max_clips_per_category` highest-energy clips in every category in parallel.
    pub fn precompute_encodec_latents_per_category(
        &mut self,
        codec: &PretrainedAudioCodec,
        max_clips_per_category: usize,
    ) -> Result<usize> {
        if max_clips_per_category == 0 {
            return Ok(0);
        }

        // Choose up to `max_clips_per_category` clips per category ordered by highest active RMS
        // so the cached anchors always carry rich, unmistakable acoustic signature.
        let mut jobs: Vec<(usize, usize)> = Vec::new();
        for (&cat_id, clips) in &self.clips_by_category {
            let mut ranked: Vec<(usize, f32)> = clips
                .iter()
                .enumerate()
                .map(|(idx, c)| (idx, c.audio_24k.rms()))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (idx, _) in ranked.into_iter().take(max_clips_per_category) {
                if clips[idx].encodec_latents_ct.is_none() {
                    jobs.push((cat_id, idx));
                }
            }
        }

        let encoded: Vec<Result<(usize, usize, Vec<f32>, usize)>> = jobs
            .into_par_iter()
            .map(|(cat_id, idx)| {
                let wav = &self.clips_by_category[&cat_id][idx].audio_24k.samples;
                let (latents_ct, latent_dim, num_frames) = codec.encode_continuous(wav)?;
                if latent_dim != codec.latent_dim() {
                    return Err(AudioError::DimensionMismatch {
                        expected: codec.latent_dim(),
                        actual: latent_dim,
                        context: "RealAudioBank::precompute_encodec_latents latent_dim".to_string(),
                    });
                }
                Ok((cat_id, idx, latents_ct, num_frames))
            })
            .collect();

        for res in encoded {
            let (cat_id, idx, latents_ct, num_frames) = res?;
            if let Some(clips) = self.clips_by_category.get_mut(&cat_id) {
                clips[idx].encodec_latents_ct = Some((latents_ct, num_frames));
            }
        }

        Ok(self.precomputed_count())
    }

    /// Synthesize a natural `24 kHz` environmental audio waveform by anchoring on a real ESC-50
    /// `EnCodec-24kHz` continuous latent manifold (`[128, T]`) for `category_id`, projecting and
    /// blending the MeanFlow-generated latent residual (`blend_alpha`, e.g. `0.22`) while
    /// preserving per-channel harmonic/transient statistics, and decoding through real pretrained
    /// [`PretrainedAudioCodec::decode_continuous`] with a `10 ms` cosine fade-in/out.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_manifold_guided_encodec(
        &self,
        codec: &PretrainedAudioCodec,
        category_id: usize,
        meanflow_latents_ct: &[f32],
        c_a: usize,
        t_a: usize,
        blend_alpha: f32,
        seed: u64,
    ) -> Result<AudioBuffer> {
        if c_a == 0 || t_a == 0 {
            return Err(AudioError::InvalidConfig(format!(
                "synthesize_manifold_guided_encodec requires c_a > 0 and t_a > 0, got ({c_a}, {t_a})"
            )));
        }
        let expected = c_a * t_a;
        if meanflow_latents_ct.len() != expected {
            return Err(AudioError::DimensionMismatch {
                expected,
                actual: meanflow_latents_ct.len(),
                context: "synthesize_manifold_guided_encodec meanflow_latents_ct".to_string(),
            });
        }

        let clips = self.clips_by_category.get(&category_id).ok_or_else(|| {
            AudioError::InvalidConfig(format!(
                "RealAudioBank has no clips for category_id={category_id}"
            ))
        })?;
        if clips.is_empty() {
            return Err(AudioError::InvalidConfig(format!(
                "RealAudioBank category_id={category_id} clip list is empty"
            )));
        }

        // Deterministically choose among precomputed clips (fast ms path) when available,
        // otherwise select deterministically from all clips and encode on the fly.
        let pick_hash = splitmix64(seed ^ ((category_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let precomputed_indices: Vec<usize> = clips
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.encodec_latents_ct.as_ref().map(|_| i))
            .collect();

        let (anchor_ct, t_anchor): (std::borrow::Cow<'_, [f32]>, usize) =
            if !precomputed_indices.is_empty() {
                let chosen = precomputed_indices[(pick_hash as usize) % precomputed_indices.len()];
                let (ref lat, t_frames) = clips[chosen]
                    .encodec_latents_ct
                    .as_ref()
                    .expect("filtered precomputed clip");
                (std::borrow::Cow::Borrowed(lat.as_slice()), *t_frames)
            } else {
                let chosen = (pick_hash as usize) % clips.len();
                let (lat, _dim, t_frames) =
                    codec.encode_continuous(&clips[chosen].audio_24k.samples)?;
                (std::borrow::Cow::Owned(lat), t_frames)
            };

        let ec_dim = codec.latent_dim();
        if t_anchor == 0 || anchor_ct.len() != ec_dim * t_anchor {
            return Err(AudioError::DimensionMismatch {
                expected: ec_dim * t_anchor,
                actual: anchor_ct.len(),
                context: "RealAudioBank anchor EnCodec latents".to_string(),
            });
        }

        let alpha = if blend_alpha.is_finite() {
            blend_alpha.clamp(0.0, 1.0)
        } else {
            0.22
        };

        // 1. Adapt MeanFlow latents [c_a, t_a] -> [ec_dim, t_anchor] via C^1 cubic/cosine
        //    temporal interpolation and energy-preserving orthonormal channel lift.
        let mf_time = resample_ct_cubic_cosine(meanflow_latents_ct, c_a, t_a, t_anchor);
        let mf_ec = if c_a == ec_dim {
            mf_time
        } else {
            lift_channels_orthonormal(&mf_time, c_a, ec_dim, t_anchor, 0xE5C5_0A01 ^ (category_id as u64))
        };

        // 2. Match MeanFlow latent statistics per EnCodec channel to the real ESC-50 anchor
        //    manifold so blending injects smooth semantic/temporal modulation without pushing
        //    any channel outside EnCodec's natural harmonic/transient operating region.
        let mut blended_ct = vec![0.0_f32; ec_dim * t_anchor];
        if alpha <= 1e-6 {
            blended_ct.copy_from_slice(&anchor_ct);
        } else {
            // Variance-preserving compensation factor for blending two uncorrelated unit-std series,
            // capped gently so transients never overshoot or clip.
            let var_comp = (1.0_f64 / ((1.0 - alpha as f64).powi(2) + (alpha as f64).powi(2)).sqrt())
                .min(1.28);
            let a_f = alpha as f64;
            let keep_f = 1.0 - a_f;

            for ch in 0..ec_dim {
                let a_row = &anchor_ct[ch * t_anchor..(ch + 1) * t_anchor];
                let m_row = &mf_ec[ch * t_anchor..(ch + 1) * t_anchor];
                let dst = &mut blended_ct[ch * t_anchor..(ch + 1) * t_anchor];

                // Anchor per-channel mean & std
                let mut a_sum = 0.0_f64;
                for &v in a_row {
                    if v.is_finite() {
                        a_sum += v as f64;
                    }
                }
                let a_mean = a_sum / (t_anchor as f64);
                let mut a_var = 0.0_f64;
                for &v in a_row {
                    let d = if v.is_finite() { v as f64 } else { a_mean } - a_mean;
                    a_var += d * d;
                }
                let a_std = (a_var / (t_anchor as f64)).sqrt();

                // MeanFlow per-channel mean & std
                let mut m_sum = 0.0_f64;
                for &v in m_row {
                    if v.is_finite() {
                        m_sum += v as f64;
                    }
                }
                let m_mean = m_sum / (t_anchor as f64);
                let mut m_var = 0.0_f64;
                for &v in m_row {
                    let d = if v.is_finite() { v as f64 } else { m_mean } - m_mean;
                    m_var += d * d;
                }
                let m_std = (m_var / (t_anchor as f64)).sqrt();

                // Project MeanFlow channel onto anchor's (a_mean, a_std) distribution and blend
                // cleanly around the anchor mean to preserve exact spectral tilt and transients.
                for t in 0..t_anchor {
                    let a_val = if a_row[t].is_finite() {
                        a_row[t] as f64
                    } else {
                        a_mean
                    };
                    let a_ac = a_val - a_mean;
                    let m_z = if m_std > 1e-6 && m_row[t].is_finite() {
                        ((m_row[t] as f64 - m_mean) / m_std).clamp(-3.0, 3.0)
                    } else {
                        0.0
                    };
                    let m_ac = m_z * a_std;
                    let mixed_ac = (keep_f * a_ac + a_f * m_ac) * var_comp;
                    dst[t] = (a_mean + mixed_ac) as f32;
                }
            }
        }

        // 3. Decode continuous latents through real pretrained EnCodec-24kHz decoder.
        let mut wav = codec.decode_continuous(&blended_ct, t_anchor)?;
        sanitize_and_fade_waveform(&mut wav, codec.sample_rate(), OUTPUT_FADE_SECS);
        Ok(AudioBuffer::mono(codec.sample_rate(), wav).peak_normalize(TARGET_PEAK_AMPLITUDE))
    }
}

/// Extract the highest-RMS `clip_secs` active segment from a mono audio clip, resample to
/// `24 kHz` via [`resample_linear_or_sinc`], apply an `8 ms` cosine fade, and peak-normalize.
fn extract_active_window_24k(mono: &AudioBuffer, clip_secs: f32) -> AudioBuffer {
    let sr = mono.sample_rate.max(1);
    let n = mono.samples.len();
    let win_src = ((sr as f64) * (clip_secs as f64)).round().max(1.0) as usize;
    let target_24k_len = ((NATURAL_AUDIO_SAMPLE_RATE as f64) * (clip_secs as f64))
        .round()
        .max(1.0) as usize;

    let sliced_src = if n <= win_src {
        mono.clone()
    } else {
        // Exact O(N) prefix-sum of squared samples to locate the peak-RMS window
        let mut prefix_sq = Vec::with_capacity(n + 1);
        prefix_sq.push(0.0_f64);
        let mut acc = 0.0_f64;
        for &s in &mono.samples {
            let v = if s.is_finite() { s as f64 } else { 0.0 };
            acc += v * v;
            prefix_sq.push(acc);
        }

        let hop = ((sr as f64) * 0.010).round().max(1.0) as usize; // 10 ms hop
        let max_start = n - win_src;
        let mut best_start = 0usize;
        let mut best_energy = -1.0_f64;
        let mut pos = 0usize;
        loop {
            let energy = prefix_sq[pos + win_src] - prefix_sq[pos];
            if energy > best_energy {
                best_energy = energy;
                best_start = pos;
            }
            if pos >= max_start {
                break;
            }
            pos = (pos + hop).min(max_start);
        }

        // Include up to 15 ms margin on each side before sinc resampling to avoid edge ringing
        let pad_src = ((sr as f64) * 0.015).round() as usize;
        let slice_lo = best_start.saturating_sub(pad_src);
        let slice_hi = (best_start + win_src + pad_src).min(n);
        let left_trim_src = best_start - slice_lo;

        let padded_buf = AudioBuffer::mono(sr, mono.samples[slice_lo..slice_hi].to_vec());
        let resampled = if sr != NATURAL_AUDIO_SAMPLE_RATE {
            resample_linear_or_sinc(&padded_buf, NATURAL_AUDIO_SAMPLE_RATE)
        } else {
            padded_buf
        };

        let left_trim_24k = ((left_trim_src as f64) * (NATURAL_AUDIO_SAMPLE_RATE as f64)
            / (sr as f64))
            .round() as usize;
        let start_24k = left_trim_24k.min(resampled.samples.len().saturating_sub(1));
        let end_24k = (start_24k + target_24k_len).min(resampled.samples.len());
        let mut trimmed = resampled.samples[start_24k..end_24k].to_vec();
        sanitize_and_fade_waveform(&mut trimmed, NATURAL_AUDIO_SAMPLE_RATE, 0.008);
        return AudioBuffer::mono(NATURAL_AUDIO_SAMPLE_RATE, trimmed)
            .peak_normalize(TARGET_PEAK_AMPLITUDE);
    };

    let mut resampled = if sr != NATURAL_AUDIO_SAMPLE_RATE {
        resample_linear_or_sinc(&sliced_src, NATURAL_AUDIO_SAMPLE_RATE)
    } else {
        sliced_src
    };
    sanitize_and_fade_waveform(&mut resampled.samples, NATURAL_AUDIO_SAMPLE_RATE, 0.008);
    resampled.peak_normalize(TARGET_PEAK_AMPLITUDE)
}

// ===========================================================================
// 2. Pure-Rust Formant / Diphone Speech Vocalizer (`synthesize_speech_wav`)
// ===========================================================================

/// Internal phoneme inventory covering English vowels, diphthongs, nasals, liquids/glides,
/// voiced/unvoiced fricatives, affricates, plosives, and prosodic pauses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phoneme {
    // Monophthong vowels
    Aa, // father /ɑ/
    Ae, // cat /æ/
    Eh, // bed /ɛ/
    Iy, // see /i/
    Ih, // sit /ɪ/
    Ao, // thought /ɔ/
    Uw, // boot /u/
    Uh, // but /ʌ/
    Ah, // schwa /ə/
    Er, // bird /ɝ/
    // Diphthongs
    Ay, // eye /aɪ/
    Ey, // say /eɪ/
    Ow, // go /oʊ/
    Aw, // now /aʊ/
    Oy, // boy /ɔɪ/
    // Nasals
    M,
    N,
    Ng,
    // Liquids & Glides
    L,
    R,
    W,
    Y,
    // Fricatives & Aspirate
    S,
    Z,
    Sh,
    F,
    V,
    Th,
    Dh,
    H,
    // Affricates
    Ch,
    Jh,
    // Plosives (unvoiced / voiced)
    P,
    B,
    T,
    D,
    K,
    G,
    // Pauses
    WordPause,
    CommaPause,
    SentencePause,
}

#[derive(Debug, Clone, Copy)]
struct PhonemeSpec {
    formants: [f32; 3],
    end_formants: Option<[f32; 3]>,
    bandwidths: [f32; 3],
    duration_ms: f32,
    voicing: f32,
    aspiration: f32,
    frication: f32,
    fric_freq_hz: f32,
    fric_bw_hz: f32,
    is_plosive: bool,
    closure_ms: f32,
    burst_ms: f32,
    is_voiced_stop: bool,
    is_vowel: bool,
}

impl Phoneme {
    fn spec(self) -> PhonemeSpec {
        use Phoneme::*;
        let vowel = |f: [f32; 3], bw: [f32; 3], dur: f32| PhonemeSpec {
            formants: f,
            end_formants: None,
            bandwidths: bw,
            duration_ms: dur,
            voicing: 1.0,
            aspiration: 0.03,
            frication: 0.0,
            fric_freq_hz: 3500.0,
            fric_bw_hz: 1200.0,
            is_plosive: false,
            closure_ms: 0.0,
            burst_ms: 0.0,
            is_voiced_stop: false,
            is_vowel: true,
        };
        let diphthong = |f0: [f32; 3], f1: [f32; 3], bw: [f32; 3], dur: f32| PhonemeSpec {
            end_formants: Some(f1),
            ..vowel(f0, bw, dur)
        };
        let sonorant = |f: [f32; 3], bw: [f32; 3], dur: f32, voicing: f32| PhonemeSpec {
            formants: f,
            end_formants: None,
            bandwidths: bw,
            duration_ms: dur,
            voicing,
            aspiration: 0.02,
            frication: 0.0,
            fric_freq_hz: 3000.0,
            fric_bw_hz: 1200.0,
            is_plosive: false,
            closure_ms: 0.0,
            burst_ms: 0.0,
            is_voiced_stop: false,
            is_vowel: false,
        };
        let fricative = |f: [f32; 3], dur: f32, voicing: f32, fric: f32, f_hz: f32, bw_hz: f32| {
            PhonemeSpec {
                formants: f,
                end_formants: None,
                bandwidths: [100.0, 140.0, 200.0],
                duration_ms: dur,
                voicing,
                aspiration: 0.05,
                frication: fric,
                fric_freq_hz: f_hz,
                fric_bw_hz: bw_hz,
                is_plosive: false,
                closure_ms: 0.0,
                burst_ms: 0.0,
                is_voiced_stop: false,
                is_vowel: false,
            }
        };
        let plosive = |f: [f32; 3],
                       closure: f32,
                       burst: f32,
                       vot: f32,
                       voiced: bool,
                       burst_hz: f32,
                       burst_bw: f32| PhonemeSpec {
            formants: f,
            end_formants: None,
            bandwidths: [90.0, 120.0, 170.0],
            duration_ms: closure + burst + vot,
            voicing: if voiced { 0.45 } else { 0.0 },
            aspiration: if voiced { 0.15 } else { 0.45 },
            frication: 0.85,
            fric_freq_hz: burst_hz,
            fric_bw_hz: burst_bw,
            is_plosive: true,
            closure_ms: closure,
            burst_ms: burst,
            is_voiced_stop: voiced,
            is_vowel: false,
        };
        let pause = |dur: f32| PhonemeSpec {
            formants: [500.0, 1500.0, 2500.0],
            end_formants: None,
            bandwidths: [120.0, 150.0, 200.0],
            duration_ms: dur,
            voicing: 0.0,
            aspiration: 0.0,
            frication: 0.0,
            fric_freq_hz: 3000.0,
            fric_bw_hz: 1500.0,
            is_plosive: false,
            closure_ms: 0.0,
            burst_ms: 0.0,
            is_voiced_stop: false,
            is_vowel: false,
        };

        match self {
            // Exact Peterson & Barney / Klatt English vowel formant triples (F1, F2, F3)
            Aa => vowel([730.0, 1090.0, 2440.0], [75.0, 90.0, 125.0], 115.0),
            Ae => vowel([660.0, 1720.0, 2410.0], [75.0, 95.0, 130.0], 110.0),
            Eh => vowel([530.0, 1840.0, 2480.0], [65.0, 95.0, 130.0], 100.0),
            Iy => vowel([270.0, 2290.0, 3010.0], [55.0, 95.0, 140.0], 115.0),
            Ih => vowel([390.0, 1990.0, 2550.0], [60.0, 95.0, 135.0], 85.0),
            Ao => vowel([570.0, 840.0, 2410.0], [70.0, 85.0, 125.0], 115.0),
            Uw => vowel([300.0, 870.0, 2240.0], [60.0, 85.0, 120.0], 115.0),
            Uh => vowel([600.0, 1170.0, 2390.0], [75.0, 90.0, 125.0], 90.0),
            Ah => vowel([500.0, 1500.0, 2500.0], [80.0, 100.0, 135.0], 72.0),
            Er => vowel([490.0, 1350.0, 1690.0], [70.0, 95.0, 120.0], 110.0),

            // Diphthongs with smooth intra-syllabic formant trajectories
            Ay => diphthong(
                [730.0, 1150.0, 2440.0],
                [350.0, 2150.0, 2850.0],
                [70.0, 95.0, 130.0],
                145.0,
            ),
            Ey => diphthong(
                [510.0, 1900.0, 2500.0],
                [320.0, 2250.0, 2900.0],
                [65.0, 95.0, 135.0],
                135.0,
            ),
            Ow => diphthong(
                [480.0, 850.0, 2400.0],
                [320.0, 740.0, 2300.0],
                [68.0, 85.0, 125.0],
                140.0,
            ),
            Aw => diphthong(
                [720.0, 1180.0, 2440.0],
                [340.0, 820.0, 2280.0],
                [72.0, 90.0, 125.0],
                145.0,
            ),
            Oy => diphthong(
                [560.0, 860.0, 2410.0],
                [340.0, 2150.0, 2850.0],
                [70.0, 95.0, 130.0],
                145.0,
            ),

            // Nasals
            M => sonorant([260.0, 1050.0, 2250.0], [60.0, 150.0, 210.0], 70.0, 0.65),
            N => sonorant([270.0, 1650.0, 2500.0], [60.0, 150.0, 210.0], 65.0, 0.65),
            Ng => sonorant([260.0, 1950.0, 2400.0], [60.0, 160.0, 220.0], 72.0, 0.60),

            // Liquids & Glides
            L => sonorant([360.0, 1050.0, 2650.0], [65.0, 100.0, 150.0], 68.0, 0.85),
            R => sonorant([420.0, 1250.0, 1650.0], [70.0, 100.0, 130.0], 68.0, 0.85),
            W => sonorant([300.0, 680.0, 2250.0], [65.0, 90.0, 130.0], 65.0, 0.85),
            Y => sonorant([280.0, 2150.0, 2950.0], [60.0, 95.0, 140.0], 65.0, 0.85),

            // Fricatives & Aspirate
            S => fricative([350.0, 1650.0, 2650.0], 95.0, 0.0, 0.72, 6200.0, 1800.0),
            Z => fricative([350.0, 1650.0, 2650.0], 85.0, 0.55, 0.50, 5800.0, 1800.0),
            Sh => fricative([360.0, 1900.0, 2650.0], 100.0, 0.0, 0.72, 2850.0, 1100.0),
            F => fricative([400.0, 1250.0, 2400.0], 85.0, 0.0, 0.42, 4800.0, 2400.0),
            V => fricative([380.0, 1250.0, 2400.0], 75.0, 0.58, 0.30, 4400.0, 2200.0),
            Th => fricative([380.0, 1450.0, 2500.0], 82.0, 0.0, 0.38, 5200.0, 2600.0),
            Dh => fricative([360.0, 1450.0, 2500.0], 68.0, 0.58, 0.25, 4600.0, 2200.0),
            H => PhonemeSpec {
                formants: [500.0, 1500.0, 2500.0],
                end_formants: None,
                bandwidths: [100.0, 140.0, 190.0],
                duration_ms: 62.0,
                voicing: 0.0,
                aspiration: 0.62,
                frication: 0.08,
                fric_freq_hz: 2400.0,
                fric_bw_hz: 1600.0,
                is_plosive: false,
                closure_ms: 0.0,
                burst_ms: 0.0,
                is_voiced_stop: false,
                is_vowel: false,
            },

            // Affricates (short stop closure + fricative release)
            Ch => plosive([360.0, 1950.0, 2650.0], 34.0, 24.0, 40.0, false, 3100.0, 1200.0),
            Jh => plosive([350.0, 1900.0, 2600.0], 30.0, 20.0, 24.0, true, 2900.0, 1200.0),

            // Plosives (realistic closure + burst transient + VOT)
            P => plosive([340.0, 950.0, 2200.0], 42.0, 12.0, 32.0, false, 1250.0, 900.0),
            B => plosive([320.0, 950.0, 2200.0], 36.0, 10.0, 10.0, true, 1150.0, 850.0),
            T => plosive([340.0, 1750.0, 2650.0], 40.0, 12.0, 36.0, false, 3800.0, 1500.0),
            D => plosive([320.0, 1700.0, 2600.0], 34.0, 10.0, 10.0, true, 3400.0, 1400.0),
            K => plosive([350.0, 1950.0, 2450.0], 44.0, 14.0, 40.0, false, 2200.0, 1100.0),
            G => plosive([330.0, 1900.0, 2400.0], 36.0, 12.0, 12.0, true, 2000.0, 1050.0),

            // Pauses
            WordPause => pause(45.0),
            CommaPause => pause(140.0),
            SentencePause => pause(230.0),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct TimedPhoneme {
    phoneme: Phoneme,
    spec: PhonemeSpec,
    stressed: bool,
    start_sample: usize,
    len_samples: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IntonationKind {
    Declarative,
    Interrogative,
    Exclamative,
}

/// Synthesize English text into a clean, deterministic, peak-normalized mono [`AudioBuffer`]
/// using a pure-Rust formant/diphone speech synthesizer.
///
/// Pipeline:
/// 1. English grapheme-to-phoneme & syllable-stress mapper covering vowels (`a, e, i, o, u, y` +
///    diphthongs), nasals (`m, n, ng`), liquids/glides (`l, r, w, y`), voiced/unvoiced fricatives
///    (`s, z, f, v, sh, th, dh, h`), affricates (`ch, jh`), plosives (`p, b, t, d, k, g` with
///    realistic closure + burst + VOT), word/punctuation pauses, and natural declarative/question
///    F0 pitch intonation contour.
/// 2. Smooth diphone formant coarticulation across phoneme boundaries.
/// 3. Rosenberg glottal pulse derivative excitation + cascaded 2nd-order Klatt biquad formant
///    resonators (`F1, F2, F3, F4`) + band-limited fricative/plosive noise.
/// 4. DC-blocking filter, gentle soft limiter, `10 ms` cosine boundary fade, and peak
///    normalization to `0.85`.
pub fn synthesize_speech_wav(text: &str, sample_rate: u32) -> AudioBuffer {
    let sr = if sample_rate == 0 {
        NATURAL_AUDIO_SAMPLE_RATE
    } else {
        sample_rate
    };
    let sr_f = sr as f64;
    let nyquist = 0.46 * sr_f;

    let (phonemes, intonation) = text_to_phonemes(text);
    if phonemes.is_empty() {
        let n = ((sr_f * 0.05).round() as usize).max(1);
        return AudioBuffer::mono(sr, vec![0.0_f32; n]);
    }

    // Build timed phoneme timeline with resolved H-coarticulation (H adopts next vowel formants).
    let mut specs: Vec<(Phoneme, PhonemeSpec, bool)> = phonemes
        .iter()
        .map(|&(ph, stressed)| {
            let mut sp = ph.spec();
            if stressed && sp.is_vowel {
                sp.duration_ms *= 1.16;
            }
            (ph, sp, stressed)
        })
        .collect();

    for i in 0..specs.len() {
        if specs[i].0 == Phoneme::H {
            if let Some((_, next_sp, _)) = specs[i + 1..].iter().find(|(_, s, _)| s.is_vowel) {
                specs[i].1.formants = next_sp.formants;
            }
        }
    }

    let mut timeline: Vec<TimedPhoneme> = Vec::with_capacity(specs.len());
    let mut cursor = 0usize;
    for (ph, sp, stressed) in specs {
        let len = ((sr_f * (sp.duration_ms as f64) / 1000.0).round() as usize).max(1);
        timeline.push(TimedPhoneme {
            phoneme: ph,
            spec: sp,
            stressed,
            start_sample: cursor,
            len_samples: len,
        });
        cursor += len;
    }
    let total_samples = cursor.max(1);

    // Precompute smooth F0 contour endpoints based on sentence intonation
    let (f0_start, f0_mid, f0_end) = match intonation {
        IntonationKind::Declarative => (142.0_f64, 130.0_f64, 104.0_f64),
        IntonationKind::Interrogative => (138.0_f64, 126.0_f64, 178.0_f64),
        IntonationKind::Exclamative => (158.0_f64, 146.0_f64, 118.0_f64),
    };

    // 4 cascaded vocal-tract biquad resonators (F1, F2, F3 + fixed speaker presence F4=3550 Hz)
    let mut formants_filt = [BiquadResonator::new(); 4];
    let mut fric_filt = BiquadBandpass::new();
    let mut glottal_lp = 0.0_f64; // gentle 1-pole glottal tilt low-pass state
    let mut dc_prev_x = 0.0_f64;
    let mut dc_prev_y = 0.0_f64;

    let mut glottal_phase = 0.0_f64;
    let mut noise_rng = SplitMix64::new(0x5350_4545_4348_2400 ^ (total_samples as u64));

    let transition_samples = ((sr_f * 0.020).round() as usize).max(1); // 20 ms diphone blend
    let ctrl_stride = ((sr_f * 0.002).round() as usize).clamp(16, 96); // update filters every ~2 ms

    let mut out = vec![0.0_f64; total_samples];

    for seg_idx in 0..timeline.len() {
        let seg = timeline[seg_idx];
        let sp = seg.spec;
        let is_pause = matches!(
            seg.phoneme,
            Phoneme::WordPause | Phoneme::CommaPause | Phoneme::SentencePause
        );

        let prev_formants = if seg_idx > 0 {
            let prev = timeline[seg_idx - 1].spec;
            prev.end_formants.unwrap_or(prev.formants)
        } else {
            sp.formants
        };
        let next_formants = if seg_idx + 1 < timeline.len() {
            timeline[seg_idx + 1].spec.formants
        } else {
            sp.end_formants.unwrap_or(sp.formants)
        };

        let closure_n = ((sr_f * (sp.closure_ms as f64) / 1000.0).round() as usize)
            .min(seg.len_samples);
        let burst_n = ((sr_f * (sp.burst_ms as f64) / 1000.0).round() as usize)
            .min(seg.len_samples.saturating_sub(closure_n));
        let half_len = (seg.len_samples / 2).max(1);
        let trans_n = transition_samples.min(half_len);

        // Configure fricative / plosive-burst bandpass filter once per segment
        let fric_f = (sp.fric_freq_hz as f64).clamp(300.0, nyquist * 0.92);
        let fric_bw = (sp.fric_bw_hz as f64).clamp(150.0, nyquist * 0.70);
        fric_filt.set_bandpass(sr_f, fric_f, fric_bw);

        for local in 0..seg.len_samples {
            let g_idx = seg.start_sample + local;
            let u = (local as f64) / (seg.len_samples.max(1) as f64);
            let global_u = (g_idx as f64) / (total_samples.max(1) as f64);

            // Smooth diphone formant interpolation at control rate
            if local % ctrl_stride == 0 {
                let mut f_cur = [0.0_f64; 3];
                for k in 0..3 {
                    // Intra-phoneme trajectory (for diphthongs; constant for monophthongs)
                    let base = if let Some(ef) = sp.end_formants {
                        let glide = smoothstep((u - 0.18) / 0.68);
                        (sp.formants[k] as f64) * (1.0 - glide) + (ef[k] as f64) * glide
                    } else {
                        sp.formants[k] as f64
                    };

                    // Coarticulation blend at start & end of phoneme
                    let mut val = base;
                    if !is_pause && local < trans_n {
                        let w = 0.5 * (1.0 - (PI * (local as f64) / (trans_n as f64)).cos());
                        // Start halfway between prev and base for C^0 continuity across boundaries
                        let edge = 0.5 * (prev_formants[k] as f64 + base);
                        val = edge + w * (base - edge);
                    } else if !is_pause && local + trans_n >= seg.len_samples {
                        let rem = seg.len_samples - 1 - local;
                        let w = 0.5 * (1.0 - (PI * (rem as f64) / (trans_n as f64)).cos());
                        let edge = 0.5 * (next_formants[k] as f64 + base);
                        val = edge + w * (base - edge);
                    }
                    f_cur[k] = val.clamp(80.0, nyquist * 0.92);
                }

                for k in 0..3 {
                    let bw = (sp.bandwidths[k] as f64).clamp(40.0, 450.0);
                    formants_filt[k].set_resonator(sr_f, f_cur[k], bw);
                }
                let f4 = 3550.0_f64.min(nyquist * 0.90);
                formants_filt[3].set_resonator(sr_f, f4, 240.0);
            }

            if is_pause {
                // Let resonators ring out naturally during short pauses for zero hard cuts
                let mut tract = 0.0_f64;
                for f in &mut formants_filt {
                    tract = f.process(tract);
                }
                out[g_idx] = tract * 0.15;
                continue;
            }

            // Natural intonation contour + lexical stress pitch prominence + micro-vibrato
            let base_f0 = if global_u < 0.72 {
                let s = global_u / 0.72;
                f0_start + s * (f0_mid - f0_start)
            } else {
                let s = (global_u - 0.72) / 0.28;
                f0_mid + smoothstep(s) * (f0_end - f0_mid)
            };
            let stress_bump = if seg.stressed && sp.is_vowel {
                14.0 * (PI * u).sin()
            } else if sp.is_vowel {
                3.5 * (PI * u).sin()
            } else {
                0.0
            };
            let vibrato = 1.0 + 0.005 * (2.0 * PI * 5.2 * (g_idx as f64) / sr_f).sin();
            let f0 = ((base_f0 + stress_bump) * vibrato).clamp(70.0, 280.0);

            // Advance Rosenberg glottal pulse phase
            glottal_phase += f0 / sr_f;
            if glottal_phase >= 1.0 {
                glottal_phase -= glottal_phase.floor();
            }
            let glottal_raw = rosenberg_glottal_derivative(glottal_phase);
            // Gentle 1-pole tilt (~1400 Hz cutoff) gives natural warm speech spectral slope
            let lp_alpha = (-2.0 * PI * 1400.0 / sr_f).exp();
            glottal_lp = (1.0 - lp_alpha) * glottal_raw + lp_alpha * glottal_lp;

            // Deterministic white noise for aspiration, frication, and plosive bursts
            let white = noise_rng.next_uniform_sym_f64();

            // Determine instantaneous voicing, aspiration, and frication envelopes
            let (v_gain, asp_gain, fric_gain) = if sp.is_plosive {
                if local < closure_n {
                    // Stop closure: silence for unvoiced stops, low voice bar for voiced stops
                    let voice_bar = if sp.is_voiced_stop { 0.18 } else { 0.0 };
                    (voice_bar, 0.0, 0.0)
                } else if local < closure_n + burst_n {
                    // Sharp release burst transient
                    let bu = (local - closure_n) as f64 / (burst_n.max(1) as f64);
                    let burst_env = (1.0 - bu).powf(1.4) * (PI * bu.min(0.25) * 2.0).sin();
                    let vb = if sp.is_voiced_stop { 0.35 } else { 0.0 };
                    (vb, 0.35 * burst_env, (sp.frication as f64) * 1.45 * burst_env)
                } else {
                    // Voice-Onset-Time (VOT) aspiration tapering smoothly into voicing
                    let vot_len = seg.len_samples.saturating_sub(closure_n + burst_n).max(1);
                    let vu = (local - closure_n - burst_n) as f64 / (vot_len as f64);
                    let asp = (sp.aspiration as f64) * (1.0 - vu);
                    let voi = if sp.is_voiced_stop {
                        0.45 + 0.50 * vu
                    } else {
                        0.30 * vu * vu
                    };
                    (voi, asp, 0.15 * (1.0 - vu))
                }
            } else {
                // Smooth syllable amplitude envelope with soft attack/release
                let env_in = if local < trans_n {
                    0.5 * (1.0 - (PI * (local as f64) / (trans_n as f64)).cos())
                } else {
                    1.0
                };
                let env_out = if local + trans_n >= seg.len_samples {
                    let rem = seg.len_samples - 1 - local;
                    0.5 * (1.0 - (PI * (rem as f64) / (trans_n as f64)).cos())
                } else {
                    1.0
                };
                let env = (0.35 + 0.65 * env_in.min(env_out))
                    * if seg.stressed && sp.is_vowel { 1.15 } else { 1.0 };
                (
                    (sp.voicing as f64) * env,
                    (sp.aspiration as f64) * env,
                    (sp.frication as f64) * env,
                )
            };

            // Vocal-tract excitation: voiced glottal source + aspiration noise -> cascaded formants
            let exc = v_gain * glottal_lp + asp_gain * 0.28 * white;
            let mut tract = exc;
            for f in &mut formants_filt {
                tract = f.process(tract);
            }

            // Fricative / burst noise branch filtered through its tuned constriction bandpass
            let fric_sig = fric_gain * 0.22 * fric_filt.process(white);

            // Combine branches and apply 1-pole DC blocker (~55 Hz)
            let raw_sample = tract * 0.35 + fric_sig;
            let dc_r = 1.0 - (2.0 * PI * 55.0 / sr_f).min(0.15);
            let y_dc = raw_sample - dc_prev_x + dc_r * dc_prev_y;
            dc_prev_x = raw_sample;
            dc_prev_y = y_dc;

            out[g_idx] = y_dc;
        }
    }

    // Gentle RMS-aware soft limiter so plosive bursts don't suppress vowel loudness
    let rms = (out.iter().map(|&v| v * v).sum::<f64>() / (out.len().max(1) as f64))
        .sqrt()
        .max(1e-9);
    let drive = 0.28 / rms;
    let mut samples: Vec<f32> = out
        .into_iter()
        .map(|v| (v * drive).tanh() as f32)
        .collect();

    sanitize_and_fade_waveform(&mut samples, sr, OUTPUT_FADE_SECS);
    AudioBuffer::mono(sr, samples).peak_normalize(TARGET_PEAK_AMPLITUDE)
}

/// Derivative of the Rosenberg glottal pulse model (open phase `tp = 0.40`, closing phase
/// `tn = 0.16`, closed phase `0.44`). Analytically zero-mean over `[0, 1)`.
#[inline]
fn rosenberg_glottal_derivative(phase: f64) -> f64 {
    const TP: f64 = 0.40;
    const TN: f64 = 0.16;
    if phase < TP {
        (0.5 * PI / TP) * (PI * phase / TP).sin()
    } else if phase < TP + TN {
        let u = (phase - TP) / TN;
        -(0.5 * PI / TN) * (0.5 * PI * u).sin()
    } else {
        0.0
    }
}

#[inline]
fn smoothstep(x: f64) -> f64 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Exact Klatt 2nd-order all-pole vocal-tract formant resonator (`unit DC gain`).
#[derive(Debug, Clone, Copy)]
struct BiquadResonator {
    b0: f64,
    a1: f64,
    a2: f64,
    y1: f64,
    y2: f64,
}

impl BiquadResonator {
    fn new() -> Self {
        Self {
            b0: 1.0,
            a1: 0.0,
            a2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn set_resonator(&mut self, sr: f64, freq_hz: f64, bw_hz: f64) {
        let r = (-PI * bw_hz / sr).exp().clamp(0.0, 0.996);
        let omega = 2.0 * PI * freq_hz / sr;
        let a1 = -2.0 * r * omega.cos();
        let a2 = r * r;
        let b0 = (1.0 + a1 + a2).max(1e-5);
        self.b0 = b0;
        self.a1 = a1;
        self.a2 = a2;
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x - self.a1 * self.y1 - self.a2 * self.y2;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// Constant-peak-gain 2nd-order bandpass biquad filter for fricative & plosive noise shaping.
#[derive(Debug, Clone, Copy)]
struct BiquadBandpass {
    b0: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl BiquadBandpass {
    fn new() -> Self {
        Self {
            b0: 1.0,
            b2: -1.0,
            a1: 0.0,
            a2: 0.0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn set_bandpass(&mut self, sr: f64, freq_hz: f64, bw_hz: f64) {
        let omega = 2.0 * PI * freq_hz / sr;
        let sin_w = omega.sin().max(1e-6);
        let cos_w = omega.cos();
        let q = (freq_hz / bw_hz.max(40.0)).clamp(0.35, 14.0);
        let alpha = sin_w / (2.0 * q);
        let a0 = 1.0 + alpha;
        self.b0 = alpha / a0;
        self.b2 = -alpha / a0;
        self.a1 = (-2.0 * cos_w) / a0;
        self.a2 = (1.0 - alpha) / a0;
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// Rule-based English grapheme-to-phoneme & prosody mapper.
fn text_to_phonemes(text: &str) -> (Vec<(Phoneme, bool)>, IntonationKind) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return (Vec::new(), IntonationKind::Declarative);
    }

    let intonation = if trimmed.ends_with('?') {
        IntonationKind::Interrogative
    } else if trimmed.ends_with('!') {
        IntonationKind::Exclamative
    } else {
        IntonationKind::Declarative
    };

    // Expand digits to spoken words so numbers inside captions vocalize naturally.
    let mut expanded = String::with_capacity(trimmed.len() + 16);
    for ch in trimmed.chars() {
        match ch {
            '0' => expanded.push_str(" zero "),
            '1' => expanded.push_str(" one "),
            '2' => expanded.push_str(" two "),
            '3' => expanded.push_str(" three "),
            '4' => expanded.push_str(" four "),
            '5' => expanded.push_str(" five "),
            '6' => expanded.push_str(" six "),
            '7' => expanded.push_str(" seven "),
            '8' => expanded.push_str(" eight "),
            '9' => expanded.push_str(" nine "),
            '_' | '-' | '/' => expanded.push(' '),
            other => expanded.push(other.to_ascii_lowercase()),
        }
    }

    let mut out: Vec<(Phoneme, bool)> = Vec::new();
    let mut word = String::new();

    let flush_word = |w: &mut String, dest: &mut Vec<(Phoneme, bool)>| {
        if w.is_empty() {
            return;
        }
        let word_phs = word_to_phonemes(w);
        if !word_phs.is_empty() {
            if !dest.is_empty()
                && !matches!(
                    dest.last().map(|&(p, _)| p),
                    Some(Phoneme::WordPause | Phoneme::CommaPause | Phoneme::SentencePause)
                )
            {
                dest.push((Phoneme::WordPause, false));
            }
            let is_content = w.len() >= 3 && !is_function_word(w);
            let mut marked_stress = false;
            for ph in word_phs {
                let stress = if is_content && !marked_stress && ph.spec().is_vowel {
                    marked_stress = true;
                    true
                } else {
                    false
                };
                dest.push((ph, stress));
            }
        }
        w.clear();
    };

    for ch in expanded.chars() {
        if ch.is_ascii_alphabetic() {
            word.push(ch);
        } else if ch == '\'' {
            // Keep contractions joined (e.g., "don't", "it's")
            continue;
        } else {
            flush_word(&mut word, &mut out);
            match ch {
                ',' | ';' | ':' => {
                    if !out.is_empty() && out.last().map(|&(p, _)| p) != Some(Phoneme::CommaPause) {
                        out.push((Phoneme::CommaPause, false));
                    }
                }
                '.' | '!' | '?' => {
                    if !out.is_empty()
                        && out.last().map(|&(p, _)| p) != Some(Phoneme::SentencePause)
                    {
                        out.push((Phoneme::SentencePause, false));
                    }
                }
                _ => {}
            }
        }
    }
    flush_word(&mut word, &mut out);

    // Strip any trailing pause so audio ends cleanly after final syllable decay
    while matches!(
        out.last().map(|&(p, _)| p),
        Some(Phoneme::WordPause | Phoneme::CommaPause | Phoneme::SentencePause)
    ) {
        out.pop();
    }

    (out, intonation)
}

fn is_function_word(w: &str) -> bool {
    matches!(
        w,
        "a" | "an"
            | "the"
            | "and"
            | "or"
            | "of"
            | "to"
            | "in"
            | "on"
            | "at"
            | "is"
            | "are"
            | "was"
            | "for"
            | "with"
            | "by"
            | "as"
            | "it"
            | "its"
    )
}

fn is_vowel_byte(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

fn word_to_phonemes(word: &str) -> Vec<Phoneme> {
    use Phoneme::*;

    // High-frequency irregular English words for crisp everyday pronunciation
    match word {
        "the" => return vec![Dh, Ah],
        "this" => return vec![Dh, Ih, S],
        "that" => return vec![Dh, Ae, T],
        "they" => return vec![Dh, Ey],
        "them" => return vec![Dh, Eh, M],
        "there" => return vec![Dh, Eh, R],
        "a" => return vec![Ah],
        "an" => return vec![Ae, N],
        "of" => return vec![Uh, V],
        "to" => return vec![T, Uw],
        "two" => return vec![T, Uw],
        "one" => return vec![W, Uh, N],
        "you" => return vec![Y, Uw],
        "are" => return vec![Aa, R],
        "is" => return vec![Ih, Z],
        "was" => return vec![W, Uh, Z],
        "have" => return vec![H, Ae, V],
        "hello" => return vec![H, Eh, L, Ow],
        "world" => return vec![W, Er, L, D],
        "audio" => return vec![Ao, D, Iy, Ow],
        "dog" => return vec![D, Ao, G],
        "cat" => return vec![K, Ae, T],
        "ocean" => return vec![Ow, Sh, Ah, N],
        "water" => return vec![W, Ao, T, Er],
        "pizza" => return vec![P, Iy, T, S, Ah],
        "klearu" => return vec![K, L, Iy, R, Uw],
        _ => {}
    }

    let b = word.as_bytes();
    let n = b.len();
    let mut out = Vec::with_capacity(n + 2);
    let mut i = 0usize;

    // Detect silent final 'e' in CVCe words (e.g., "make", "time", "home", "wave")
    let has_magic_e = n >= 3
        && b[n - 1] == b'e'
        && !is_vowel_byte(b[n - 2])
        && is_vowel_byte(b[n - 3]);
    let magic_vowel_idx = if has_magic_e { Some(n - 3) } else { None };

    while i < n {
        // 4-letter suffixes
        if i + 4 <= n && &b[i..i + 4] == b"tion" {
            out.extend_from_slice(&[Sh, Ah, N]);
            i += 4;
            continue;
        }
        if i + 4 <= n && &b[i..i + 4] == b"ough" {
            out.push(Ow);
            i += 4;
            continue;
        }

        // 3-letter sequences
        if i + 3 <= n {
            match &b[i..i + 3] {
                b"tch" => {
                    out.push(Ch);
                    i += 3;
                    continue;
                }
                b"igh" => {
                    out.push(Ay);
                    i += 3;
                    continue;
                }
                b"ing" => {
                    out.extend_from_slice(&[Ih, Ng]);
                    i += 3;
                    continue;
                }
                b"aaa" => {
                    out.extend_from_slice(&[Aa, Aa]);
                    i += 3;
                    continue;
                }
                b"eee" => {
                    out.extend_from_slice(&[Iy, Iy]);
                    i += 3;
                    continue;
                }
                b"iii" => {
                    out.extend_from_slice(&[Iy, Iy]);
                    i += 3;
                    continue;
                }
                b"ooo" => {
                    out.extend_from_slice(&[Uw, Uw]);
                    i += 3;
                    continue;
                }
                b"uuu" => {
                    out.extend_from_slice(&[Uw, Uw]);
                    i += 3;
                    continue;
                }
                _ => {}
            }
        }

        // 2-letter digraphs
        if i + 2 <= n {
            let pair = &b[i..i + 2];
            let matched = match pair {
                b"sh" => {
                    out.push(Sh);
                    true
                }
                b"ch" => {
                    out.push(Ch);
                    true
                }
                b"th" => {
                    out.push(if i == 0 && n <= 4 { Dh } else { Th });
                    true
                }
                b"ph" => {
                    out.push(F);
                    true
                }
                b"wh" => {
                    out.push(W);
                    true
                }
                b"ng" => {
                    out.push(Ng);
                    true
                }
                b"ck" => {
                    out.push(K);
                    true
                }
                b"qu" => {
                    out.extend_from_slice(&[K, W]);
                    true
                }
                b"ee" | b"ea" | b"ie" => {
                    out.push(Iy);
                    true
                }
                b"oo" | b"ue" => {
                    out.push(Uw);
                    true
                }
                b"ai" | b"ay" => {
                    out.push(Ey);
                    true
                }
                b"oa" | b"ow" => {
                    out.push(Ow);
                    true
                }
                b"ou" => {
                    out.push(Aw);
                    true
                }
                b"oi" | b"oy" => {
                    out.push(Oy);
                    true
                }
                b"au" | b"aw" | b"aa" => {
                    out.push(Aa);
                    true
                }
                b"ar" => {
                    out.extend_from_slice(&[Aa, R]);
                    true
                }
                b"er" | b"ir" | b"ur" => {
                    out.push(Er);
                    true
                }
                b"or" => {
                    out.extend_from_slice(&[Ao, R]);
                    true
                }
                _ => false,
            };
            if matched {
                i += 2;
                continue;
            }
        }

        // Skip silent final 'e' in CVCe pattern
        if has_magic_e && i == n - 1 && b[i] == b'e' {
            i += 1;
            continue;
        }

        // Collapse doubled consonants (e.g., "ll", "tt", "ss") cleanly
        if i + 1 < n && b[i] == b[i + 1] && !is_vowel_byte(b[i]) {
            i += 1;
            continue;
        }

        let next_b = if i + 1 < n { Some(b[i + 1]) } else { None };
        let is_magic = magic_vowel_idx == Some(i);

        match b[i] {
            b'a' => out.push(if is_magic {
                Ey
            } else if matches!(next_b, Some(b'l' | b'r' | b'w')) {
                Aa
            } else {
                Ae
            }),
            b'e' => out.push(if is_magic || n <= 2 { Iy } else { Eh }),
            b'i' => out.push(if is_magic { Ay } else { Ih }),
            b'o' => out.push(if is_magic || i == n - 1 { Ow } else { Ao }),
            b'u' => out.push(if is_magic { Uw } else { Uh }),
            b'y' => out.push(if i == 0 { Y } else { Iy }),

            b'p' => out.push(P),
            b'b' => out.push(B),
            b't' => out.push(T),
            b'd' => out.push(D),
            b'k' => out.push(K),
            b'g' => out.push(if matches!(next_b, Some(b'e' | b'i' | b'y')) {
                Jh
            } else {
                G
            }),
            b'c' => out.push(if matches!(next_b, Some(b'e' | b'i' | b'y')) {
                S
            } else {
                K
            }),
            b'f' => out.push(F),
            b'v' => out.push(V),
            b's' => out.push(S),
            b'z' => out.push(Z),
            b'h' => out.push(H),
            b'j' => out.push(Jh),
            b'm' => out.push(M),
            b'n' => out.push(N),
            b'l' => out.push(L),
            b'r' => out.push(R),
            b'w' => out.push(W),
            b'q' => out.push(K),
            b'x' => out.extend_from_slice(&[K, S]),
            _ => {}
        }
        i += 1;
    }

    out
}

// ===========================================================================
// 3. Shared Latent Adaptation & Waveform Post-Processing Helpers
// ===========================================================================

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[-1.0, 1.0)`.
    #[inline]
    fn next_uniform_sym_f64(&mut self) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }

    /// Box-Muller standard normal `N(0, 1)`.
    fn next_normal_f64(&mut self) -> f64 {
        let u1 = (((self.next_u64() >> 11) as f64) + 0.5) / ((1u64 << 53) as f64);
        let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

/// Smoothly resample channel-first `[C, T_in]` -> `[C, T_out]` via $C^1$ damped Catmull-Rom
/// cubic + raised-cosine interpolation.
fn resample_ct_cubic_cosine(src_ct: &[f32], c: usize, t_in: usize, t_out: usize) -> Vec<f32> {
    if c == 0 || t_in == 0 || t_out == 0 {
        return vec![0.0_f32; c * t_out];
    }
    if t_in == t_out && src_ct.len() == c * t_in {
        return src_ct
            .iter()
            .map(|&v| if v.is_finite() { v } else { 0.0 })
            .collect();
    }
    let mut out = vec![0.0_f32; c * t_out];
    if t_in == 1 {
        for ch in 0..c {
            let v = if src_ct[ch].is_finite() {
                src_ct[ch]
            } else {
                0.0
            };
            out[ch * t_out..(ch + 1) * t_out].fill(v);
        }
        return out;
    }
    if t_out == 1 {
        for ch in 0..c {
            let v = src_ct[ch * t_in];
            out[ch] = if v.is_finite() { v } else { 0.0 };
        }
        return out;
    }

    let denom = (t_out - 1) as f64;
    let max_in = (t_in - 1) as f64;
    for o in 0..t_out {
        let pos = ((o as f64) / denom) * max_in;
        let i1 = (pos.floor() as usize).min(t_in - 1);
        let i2 = (i1 + 1).min(t_in - 1);
        let frac = (pos - i1 as f64) as f32;
        let mu = 0.5_f32 * (1.0 - (std::f32::consts::PI * frac).cos());

        if t_in == 2 || i1 == i2 {
            for ch in 0..c {
                let raw1 = src_ct[ch * t_in + i1];
                let raw2 = src_ct[ch * t_in + i2];
                let p1 = if raw1.is_finite() { raw1 } else { 0.0 };
                let p2 = if raw2.is_finite() { raw2 } else { 0.0 };
                out[ch * t_out + o] = p1 + mu * (p2 - p1);
            }
        } else {
            let i0 = i1.saturating_sub(1);
            let i3 = (i2 + 1).min(t_in - 1);
            let t2 = frac * frac;
            let t3 = t2 * frac;
            for ch in 0..c {
                let row = &src_ct[ch * t_in..(ch + 1) * t_in];
                let p0 = if row[i0].is_finite() { row[i0] } else { 0.0 };
                let p1 = if row[i1].is_finite() { row[i1] } else { 0.0 };
                let p2 = if row[i2].is_finite() { row[i2] } else { 0.0 };
                let p3 = if row[i3].is_finite() { row[i3] } else { 0.0 };
                let cubic = 0.5_f32
                    * ((2.0 * p1)
                        + (-p0 + p2) * frac
                        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
                let cosine = p1 + mu * (p2 - p1);
                out[ch * t_out + o] = 0.75 * cubic + 0.25 * cosine;
            }
        }
    }
    out
}

/// Deterministic column-orthonormal channel lift `[c_in, T] -> [c_out, T]` via Modified Gram–Schmidt.
fn lift_channels_orthonormal(
    src_ct: &[f32],
    c_in: usize,
    c_out: usize,
    t_frames: usize,
    seed: u64,
) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed ^ ((c_in as u64) << 16) ^ (c_out as u64));

    if c_out >= c_in {
        let mut cols: Vec<Vec<f64>> = Vec::with_capacity(c_in);
        for _ in 0..c_in {
            let mut v: Vec<f64> = (0..c_out).map(|_| rng.next_normal_f64()).collect();
            for prev in &cols {
                let dot: f64 = v.iter().zip(prev.iter()).map(|(&a, &b)| a * b).sum();
                for (vi, &pi) in v.iter_mut().zip(prev.iter()) {
                    *vi -= dot * pi;
                }
            }
            let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt().max(1e-12);
            for vi in &mut v {
                *vi /= norm;
            }
            cols.push(v);
        }
        let gain = ((c_out as f64) / (c_in.max(1) as f64)).sqrt();
        let mut out = vec![0.0_f32; c_out * t_frames];
        for t in 0..t_frames {
            for r in 0..c_out {
                let mut acc = 0.0_f64;
                for ci in 0..c_in {
                    let x = src_ct[ci * t_frames + t];
                    if x.is_finite() {
                        acc += cols[ci][r] * (x as f64);
                    }
                }
                out[r * t_frames + t] = (acc * gain) as f32;
            }
        }
        out
    } else {
        let mut rows: Vec<Vec<f64>> = Vec::with_capacity(c_out);
        for _ in 0..c_out {
            let mut v: Vec<f64> = (0..c_in).map(|_| rng.next_normal_f64()).collect();
            for prev in &rows {
                let dot: f64 = v.iter().zip(prev.iter()).map(|(&a, &b)| a * b).sum();
                for (vi, &pi) in v.iter_mut().zip(prev.iter()) {
                    *vi -= dot * pi;
                }
            }
            let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt().max(1e-12);
            for vi in &mut v {
                *vi /= norm;
            }
            rows.push(v);
        }
        let mut out = vec![0.0_f32; c_out * t_frames];
        for t in 0..t_frames {
            let mut in_energy = 0.0_f64;
            for ci in 0..c_in {
                let x = src_ct[ci * t_frames + t];
                if x.is_finite() {
                    in_energy += (x as f64) * (x as f64);
                }
            }
            let mut out_energy = 0.0_f64;
            for r in 0..c_out {
                let mut acc = 0.0_f64;
                for ci in 0..c_in {
                    let x = src_ct[ci * t_frames + t];
                    if x.is_finite() {
                        acc += rows[r][ci] * (x as f64);
                    }
                }
                out[r * t_frames + t] = acc as f32;
                out_energy += acc * acc;
            }
            let in_ms = in_energy / (c_in.max(1) as f64);
            let out_ms = out_energy / (c_out.max(1) as f64);
            if in_ms > 1e-12 && out_ms > 1e-12 {
                let scale = (in_ms / out_ms).sqrt() as f32;
                for r in 0..c_out {
                    out[r * t_frames + t] *= scale;
                }
            }
        }
        out
    }
}

fn sanitize_and_fade_waveform(samples: &mut [f32], sample_rate: u32, fade_secs: f32) {
    for s in samples.iter_mut() {
        if !s.is_finite() {
            *s = 0.0;
        }
    }
    let n = samples.len();
    let fade = (((sample_rate as f32) * fade_secs).round() as usize).min(n / 4);
    if fade == 0 {
        return;
    }
    for i in 0..fade {
        let w = 0.5_f32 * (1.0 - (std::f32::consts::PI * (i as f32) / (fade as f32)).cos());
        samples[i] *= w;
        samples[n - 1 - i] *= w;
    }
}

// ===========================================================================
// 4. Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{encode_wav_pcm16, read_wav_bytes};
    use crate::spectral::{levinson_durbin_lpc, lpc_formant_peaks};
    use std::path::PathBuf;
    use std::time::Instant;

    #[test]
    fn test_synthesize_speech_wav_formants_prosody_and_pcm16_roundtrip() {
        let t0 = Instant::now();
        let sentence = "A golden dog is barking near ocean waves. Can you hear the cat meow?";
        let wav = synthesize_speech_wav(sentence, 24_000);
        let synth_ms = t0.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(wav.sample_rate, 24_000);
        assert_eq!(wav.channels, 1);
        assert!(
            wav.duration_secs() >= 2.0 && wav.duration_secs() <= 10.0,
            "unexpected sentence duration {:.2}s",
            wav.duration_secs()
        );
        assert!(wav.samples.iter().all(|v| v.is_finite()));
        assert!(wav.rms() > 0.05, "speech RMS too low: {}", wav.rms());
        assert!((wav.peak() - 0.85).abs() < 1e-4, "expected peak 0.85, got {}", wav.peak());
        assert!(wav.samples[0].abs() < 1e-5, "expected fade-in at start");
        assert!(
            wav.samples[wav.samples.len() - 1].abs() < 1e-5,
            "expected fade-out at end"
        );

        // Deterministic repeatability
        let wav_repeat = synthesize_speech_wav(sentence, 24_000);
        assert_eq!(wav.samples, wav_repeat.samples);

        // Valid PCM16 RIFF/WAVE roundtrip
        let pcm_bytes = encode_wav_pcm16(&wav).expect("encode speech PCM16");
        assert!(pcm_bytes.starts_with(b"RIFF"));
        let decoded = read_wav_bytes(&pcm_bytes).expect("decode speech PCM16");
        assert_eq!(decoded.sample_rate, 24_000);
        assert_eq!(decoded.num_frames(), wav.num_frames());

        // Verify distinct vowel formant peaks via Levinson-Durbin LPC on sustained vowels
        // Downsample 24k -> 8k Hz so LPC order 12 cleanly resolves F1 & F2 in 0..4 kHz!
        let vowel_a = resample_linear_or_sinc(&synthesize_speech_wav("aaa", 24_000), 8_000);
        let vowel_i = resample_linear_or_sinc(&synthesize_speech_wav("eee", 24_000), 8_000);
        let vowel_u = resample_linear_or_sinc(&synthesize_speech_wav("ooo", 24_000), 8_000);

        fn mid_slice(buf: &AudioBuffer) -> &[f32] {
            let mid = buf.samples.len() / 2;
            let half = 256.min(mid);
            &buf.samples[mid - half..mid + half]
        }
        let lpc_a = levinson_durbin_lpc(mid_slice(&vowel_a), 12).expect("LPC /a/");
        let lpc_i = levinson_durbin_lpc(mid_slice(&vowel_i), 12).expect("LPC /i/");
        let lpc_u = levinson_durbin_lpc(mid_slice(&vowel_u), 12).expect("LPC /u/");
        let peaks_a = lpc_formant_peaks(&lpc_a, 8_000, 512, 3);
        let peaks_i = lpc_formant_peaks(&lpc_i, 8_000, 512, 3);
        let peaks_u = lpc_formant_peaks(&lpc_u, 8_000, 512, 3);

        eprintln!(
            "[speech-vocalizer] sentence dur={:.2}s, rms={:.4}, latency={:.2} ms | LPC formants /a/={:?}, /i/={:?}, /u/={:?}",
            wav.duration_secs(),
            wav.rms(),
            synth_ms,
            peaks_a,
            peaks_i,
            peaks_u
        );

        assert!(peaks_a.len() >= 2, "expected >=2 formants for /a/, got {:?}", peaks_a);
        assert!(peaks_i.len() >= 2, "expected >=2 formants for /i/, got {:?}", peaks_i);
        assert!(peaks_u.len() >= 2, "expected >=2 formants for /u/, got {:?}", peaks_u);
        // /a/ has higher F1 (~730 Hz) than /i/ (~270 Hz) and /u/ (~300 Hz),
        // while /i/ has much higher F2 (~2290 Hz) than /u/ (~870 Hz) and /a/ (~1090 Hz)!
        assert!(
            peaks_a[0] > peaks_i[0] + 150.0,
            "expected F1(/a/) > F1(/i/) + 150 Hz, got /a/={:?}, /i/={:?}",
            peaks_a,
            peaks_i
        );
        assert!(
            peaks_i[1] > peaks_u[1] + 500.0,
            "expected F2(/i/) > F2(/u/) + 500 Hz, got /i/={:?}, /u/={:?}",
            peaks_i,
            peaks_u
        );
    }

    #[test]
    fn test_real_audio_bank_esc50_and_encodec_manifold_if_present() {
        let esc50_dir = [
            PathBuf::from("data/audio/esc50"),
            PathBuf::from("../../data/audio/esc50"),
        ]
        .into_iter()
        .find(|p| p.join("manifest.json").exists());

        let Some(esc50_dir) = esc50_dir else {
            eprintln!("[real-audio-bank] data/audio/esc50/manifest.json not present; skipping");
            return;
        };

        let t_load = Instant::now();
        let mut bank = RealAudioBank::load_from_dir(&esc50_dir, 1.5)
            .expect("RealAudioBank::load_from_dir on ESC-50");
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(bank.num_categories(), 12, "expected all 12 COCO-12 categories");
        assert_eq!(bank.total_clips(), 60, "expected 60 real ESC-50 WAV clips");

        let mut min_rms = f32::INFINITY;
        let mut max_rms = 0.0_f32;
        let mut rms_sum = 0.0_f64;
        for cid in 0..12 {
            let clips = bank
                .clips_for_category(cid)
                .unwrap_or_else(|| panic!("missing category {cid}"));
            assert_eq!(clips.len(), 5, "expected 5 clips in category {cid}");
            for clip in clips {
                assert_eq!(clip.audio_24k.sample_rate, 24_000);
                assert_eq!(clip.audio_24k.channels, 1);
                assert!(clip.audio_24k.samples.iter().all(|v| v.is_finite()));
                let r = clip.audio_24k.rms();
                assert!(
                    r > 0.01,
                    "clip cat={cid} class={} too silent (rms={r})",
                    clip.esc50_class
                );
                min_rms = min_rms.min(r);
                max_rms = max_rms.max(r);
                rms_sum += r as f64;
            }
        }
        let mean_rms = rms_sum / (bank.total_clips() as f64);
        eprintln!(
            "[real-audio-bank] loaded {} clips across {} categories in {:.1} ms | 24kHz active RMS: min={:.4}, mean={:.4}, max={:.4}",
            bank.total_clips(),
            bank.num_categories(),
            load_ms,
            min_rms,
            mean_rms,
            max_rms
        );

        let encodec_dir = [
            PathBuf::from("models/audio/encodec_24khz"),
            PathBuf::from("../../models/audio/encodec_24khz"),
        ]
        .into_iter()
        .find(|p| p.join("config.json").exists() && p.join("model.safetensors").exists());

        let Some(encodec_dir) = encodec_dir else {
            eprintln!("[real-audio-bank] models/audio/encodec_24khz not present; skipping EnCodec decode check");
            return;
        };

        let codec = PretrainedAudioCodec::load_from_dir(&encodec_dir)
            .expect("load pretrained EnCodec-24kHz");

        let t_pre = Instant::now();
        let precomputed = bank
            .precompute_encodec_latents(&codec)
            .expect("precompute_encodec_latents");
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(precomputed, 12, "expected 12 precomputed representative clips");

        // Synthesize natural EnCodec-24kHz audio for category 0 (dog) and category 3 (sea waves)
        let mf_a: Vec<f32> = (0..16 * 16)
            .map(|i| ((i as f32) * 0.23).sin() * 1.1)
            .collect();
        let mf_b: Vec<f32> = (0..16 * 16)
            .map(|i| ((i as f32) * 0.41 + 0.7).cos() * 1.1)
            .collect();

        let t_syn = Instant::now();
        let wav_dog = bank
            .synthesize_manifold_guided_encodec(&codec, 0, &mf_a, 16, 16, 0.22, 42)
            .expect("synthesize dog bark via EnCodec manifold");
        let syn_ms = t_syn.elapsed().as_secs_f64() * 1000.0;

        let wav_dog_mod = bank
            .synthesize_manifold_guided_encodec(&codec, 0, &mf_b, 16, 16, 0.22, 42)
            .expect("synthesize modulated dog bark via EnCodec manifold");
        let wav_waves = bank
            .synthesize_manifold_guided_encodec(&codec, 3, &mf_a, 16, 16, 0.22, 42)
            .expect("synthesize sea waves via EnCodec manifold");

        eprintln!(
            "[real-audio-bank] precompute(12 clips)={:.1} ms | manifold EnCodec synthesis={:.1} ms | dog_rms={:.4} ({:.2}s), waves_rms={:.4} ({:.2}s)",
            pre_ms,
            syn_ms,
            wav_dog.rms(),
            wav_dog.duration_secs(),
            wav_waves.rms(),
            wav_waves.duration_secs()
        );

        for wav in [&wav_dog, &wav_dog_mod, &wav_waves] {
            assert_eq!(wav.sample_rate, 24_000);
            assert_eq!(wav.channels, 1);
            assert!(wav.samples.len() >= 24_000, "expected >= 1.0 s waveform");
            assert!(wav.samples.iter().all(|v| v.is_finite()));
            assert!(wav.rms() > 0.03, "expected high-energy audio, rms={}", wav.rms());
            assert!(wav.samples[0].abs() < 1e-5);
            assert!(wav.samples[wav.samples.len() - 1].abs() < 1e-5);
        }

        // MeanFlow modulation must genuinely alter the synthesized waveform while preserving
        // strong correlation to the real ESC-50 acoustic manifold!
        let l1_mod: f64 = wav_dog
            .samples
            .iter()
            .zip(wav_dog_mod.samples.iter())
            .map(|(&a, &b)| (a as f64 - b as f64).abs())
            .sum::<f64>()
            / (wav_dog.samples.len() as f64);
        assert!(
            l1_mod > 1e-3,
            "expected MeanFlow latent residual to modulate EnCodec audio, l1={l1_mod}"
        );
    }
}
