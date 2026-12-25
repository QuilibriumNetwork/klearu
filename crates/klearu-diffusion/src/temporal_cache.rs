//! Temporal trajectory extrapolation (TaylorSeer) and UNet DeepCache state.
//!
//! Classic TeaCache reuses the previous step's cached residual unchanged
//! (`F(t) ≈ F(s₀)`, 0th-order hold). Across larger step gaps or steeper velocity
//! trajectories, 0th-order hold introduces noticeable lag error.
//!
//! TaylorSeer replaces 0th-order reuse with exact Newton/Lagrange polynomial
//! extrapolation over the last 1–3 computed feature states `(F(s₀), F(s₁), F(s₂))`
//! at their actual (potentially non-uniform) step indices `s₀ > s₁ > s₂`:
//!
//! - [`TaylorOrder::Zero`]:   `F(t) = F(s₀)` (classic TeaCache, zero overhead)
//! - [`TaylorOrder::First`]:  linear extrapolation through `(s₁, s₀)`
//! - [`TaylorOrder::Second`]: quadratic Lagrange extrapolation through `(s₂, s₁, s₀)`
//!
//! Because Lagrange weights always satisfy `w₀ + w₁ + w₂ = 1`, GPU evaluation
//! rewrites the linear combination as:
//! `F(t) = F₀ + w₁·F₁ + w₂·F₂ − (w₁ + w₂)·F₀`
//! which executes cleanly on Metal using only `clone_data` + `eadd_scaled_f16_gpu`
//! with zero new GPU kernels.
//!
//! Also provides [`DeepCacheConfig`] and [`DeepCacheState`] for SD 1.5 / SDXL
//! UNet skip-branch feature caching with TaylorSeer extrapolation.

/// Polynomial extrapolation order for temporal feature caching (TaylorSeer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaylorOrder {
    /// 0th-order hold (`F(t) = F(s₀)`): classic TeaCache reuse.
    Zero = 0,
    /// 1st-order linear extrapolation from the last 2 computed steps.
    First = 1,
    /// 2nd-order quadratic extrapolation from the last 3 computed steps.
    Second = 2,
}

impl TaylorOrder {
    /// Parse `"0"`, `"1"`, or `"2"` (trimmed) into a [`TaylorOrder`].
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "0" => Some(Self::Zero),
            "1" => Some(Self::First),
            "2" => Some(Self::Second),
            _ => None,
        }
    }

    /// Resolve order from a model-specific environment variable (e.g.
    /// `"KLEARU_HIDREAM_TAYLOR_ORDER"`), falling back to the global
    /// `"KLEARU_TAYLOR_ORDER"`, and finally `default_order`.
    pub fn from_env_keys(model_order_env: &str, default_order: Self) -> Self {
        std::env::var(model_order_env)
            .ok()
            .and_then(|v| Self::parse(&v))
            .or_else(|| {
                std::env::var("KLEARU_TAYLOR_ORDER")
                    .ok()
                    .and_then(|v| Self::parse(&v))
            })
            .unwrap_or(default_order)
    }

    /// Maximum number of computed history entries needed for this order.
    #[inline]
    pub const fn max_history(self) -> usize {
        match self {
            Self::Zero => 1,
            Self::First => 2,
            Self::Second => 3,
        }
    }
}

/// Maximum number of computed history entries needed for rational AAA / Loewner
/// extrapolation (5 snapshots support up to degree-(2,2) rational interpolants).
pub const RATIONAL_MAX_HISTORY: usize = 5;

/// Temporal feature extrapolation method for TeaCache / TaylorSeer / DeepCache.
///
/// Defaults to polynomial [`ExtrapolationMode::Taylor`] for 100% backward compatibility.
/// Opt into pole-guarded rational extrapolation via `KLEARU_TAYLOR_MODE=aaa|loewner`
/// (or per-model overrides `KLEARU_HIDREAM_TAYLOR_MODE`, `KLEARU_FLUX_TAYLOR_MODE`,
/// `KLEARU_KREA2_TAYLOR_MODE`, `KLEARU_SD_DEEPCACHE_MODE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtrapolationMode {
    /// Exact Newton/Lagrange polynomial extrapolation (TaylorSeer).
    Taylor(TaylorOrder),
    /// Nakatsukasa–Sète–Trefethen (2018) greedy AAA barycentric rational extrapolation.
    AaaRational,
    /// Mayo–Antoulas (2007) interlaced Loewner barycentric rational extrapolation.
    Loewner,
}

impl ExtrapolationMode {
    /// Parse `"taylor"`, `"taylor0"`, `"taylor1"`, `"taylor2"`, `"aaa"`, or `"loewner"`
    /// (case-insensitive, trimmed), using `taylor_order` when `"taylor"` is specified.
    pub fn parse_with_order(raw: &str, taylor_order: TaylorOrder) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "taylor" | "poly" | "polynomial" => Some(Self::Taylor(taylor_order)),
            "taylor0" | "0" => Some(Self::Taylor(TaylorOrder::Zero)),
            "taylor1" | "1" => Some(Self::Taylor(TaylorOrder::First)),
            "taylor2" | "2" => Some(Self::Taylor(TaylorOrder::Second)),
            "aaa" | "aaa_rational" | "aaa-rational" | "rational" => Some(Self::AaaRational),
            "loewner" | "loewner_rational" | "loewner-rational" => Some(Self::Loewner),
            _ => None,
        }
    }

    /// Resolve extrapolation mode from a model-specific mode env var (e.g.
    /// `"KLEARU_HIDREAM_TAYLOR_MODE"`), falling back to `"KLEARU_TAYLOR_MODE"`,
    /// and finally `ExtrapolationMode::Taylor(order)` where `order` is resolved
    /// via [`TaylorOrder::from_env_keys`].
    pub fn from_env_keys(
        model_mode_env: &str,
        model_order_env: &str,
        default_order: TaylorOrder,
    ) -> Self {
        let order = TaylorOrder::from_env_keys(model_order_env, default_order);
        std::env::var(model_mode_env)
            .ok()
            .and_then(|v| Self::parse_with_order(&v, order))
            .or_else(|| {
                std::env::var("KLEARU_TAYLOR_MODE")
                    .ok()
                    .and_then(|v| Self::parse_with_order(&v, order))
            })
            .unwrap_or(Self::Taylor(order))
    }

    /// Maximum number of computed history entries needed for this mode.
    #[inline]
    pub const fn max_history(self) -> usize {
        match self {
            Self::Taylor(o) => o.max_history(),
            Self::AaaRational | Self::Loewner => RATIONAL_MAX_HISTORY,
        }
    }

    /// Whether this mode uses data-driven rational (AAA or Loewner) weights.
    #[inline]
    pub const fn is_rational(self) -> bool {
        matches!(self, Self::AaaRational | Self::Loewner)
    }

    /// Whether this mode is 0th-order hold (classic TeaCache reuse).
    #[inline]
    pub const fn is_zero_order(self) -> bool {
        matches!(self, Self::Taylor(TaylorOrder::Zero))
    }

    /// Corresponding [`TaylorOrder`] (returns [`TaylorOrder::Second`] for rational modes).
    #[inline]
    pub const fn taylor_order(self) -> TaylorOrder {
        match self {
            Self::Taylor(o) => o,
            Self::AaaRational | Self::Loewner => TaylorOrder::Second,
        }
    }
}

/// Default upper bound on `|w_i|` before gracefully downgrading extrapolation
/// order (`Second → First → Zero`) to prevent Runge overshoot over long skips.
pub const DEFAULT_MAX_WEIGHT_ABS: f32 = 4.0;

/// Compute exact Lagrange/Newton polynomial extrapolation weights for `target_step`.
///
/// # Ordering Convention
/// `sample_steps` MUST be ordered **newest-first**: `[s0, s1, s2]` with
/// `s0 > s1 > s2` (so index `0` is always the most recently computed step).
///
/// # Returns
/// `(weights, count)` where `count ∈ 0..=3` is the number of active weights
/// (`weights[0..count]` sum to `1.0` whenever `count >= 1`, and unused entries
/// are `0.0`).
///
/// # Stability Guard
/// If any computed `|w_i| > max_weight_abs` (or denominators vanish because of
/// duplicate step indices), the order gracefully falls back:
/// `Second → First → Zero` (`[1.0, 0.0, 0.0]`, count `1`).
pub fn lagrange_extrapolation_weights(
    sample_steps: &[usize],
    target_step: usize,
    order: TaylorOrder,
    max_weight_abs: f32,
) -> ([f32; 3], usize) {
    if sample_steps.is_empty() {
        return ([0.0, 0.0, 0.0], 0);
    }
    if order == TaylorOrder::Zero || sample_steps.len() == 1 {
        return ([1.0, 0.0, 0.0], 1);
    }

    let t = target_step as f64;
    let s0 = sample_steps[0] as f64;
    let s1 = sample_steps[1] as f64;

    if order == TaylorOrder::Second && sample_steps.len() >= 3 {
        let s2 = sample_steps[2] as f64;
        let d0 = (s0 - s1) * (s0 - s2);
        let d1 = (s1 - s0) * (s1 - s2);
        let d2 = (s2 - s0) * (s2 - s1);
        if d0 != 0.0 && d1 != 0.0 && d2 != 0.0 {
            let w0 = (((t - s1) * (t - s2)) / d0) as f32;
            let w1 = (((t - s0) * (t - s2)) / d1) as f32;
            let w2 = (((t - s0) * (t - s1)) / d2) as f32;
            if w0.is_finite()
                && w1.is_finite()
                && w2.is_finite()
                && w0.abs() <= max_weight_abs
                && w1.abs() <= max_weight_abs
                && w2.abs() <= max_weight_abs
            {
                return ([w0, w1, w2], 3);
            }
        }
    }

    // 1st-order linear extrapolation (or stability fallback from Second).
    let h = s0 - s1;
    if h != 0.0 {
        let d = t - s0;
        let w0 = (1.0 + d / h) as f32;
        let w1 = (-d / h) as f32;
        if w0.is_finite()
            && w1.is_finite()
            && w0.abs() <= max_weight_abs
            && w1.abs() <= max_weight_abs
        {
            return ([w0, w1, 0.0], 2);
        }
    }

    // 0th-order fallback.
    ([1.0, 0.0, 0.0], 1)
}

/// Compute extrapolation weights of length `history_steps.len()` for `target_step`
/// under polynomial (`Taylor`) or pole-guarded rational (`AaaRational` / `Loewner`) modes.
///
/// # Ordering Convention
/// `history_steps` (and optional `history_samples_opt`) MUST be ordered **newest-first**
/// (`history_steps[0]` is the most recently computed step).
///
/// # Guarantees
/// - Weights sum to `1.0` (exact partition of unity) whenever `history_steps` is non-empty,
///   so GPU evaluation reuses the exact same `clone_data` + `eadd_scaled_f16_gpu` path
///   with zero new GPU allocations or kernels.
/// - Every weight is finite and bounded by [`DEFAULT_MAX_WEIGHT_ABS`]; if a rational pole
///   approaches `target_step` or fewer than 3 trajectory samples are available, smoothly
///   falls back to clamped 2nd → 1st → 0th-order Taylor weights.
pub fn compute_extrapolation_weights(
    mode: ExtrapolationMode,
    history_steps: &[usize],
    history_samples_opt: Option<&[&[f32]]>,
    target_step: usize,
) -> Vec<f32> {
    let n = history_steps.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 || mode.is_zero_order() {
        let mut out = vec![0.0_f32; n];
        out[0] = 1.0;
        return out;
    }

    match mode {
        ExtrapolationMode::Taylor(order) => {
            let (w3, count) = lagrange_extrapolation_weights(
                &history_steps[..n.min(3)],
                target_step,
                order,
                DEFAULT_MAX_WEIGHT_ABS,
            );
            let mut out = vec![0.0_f32; n];
            for i in 0..count {
                out[i] = w3[i];
            }
            out
        }
        ExtrapolationMode::AaaRational | ExtrapolationMode::Loewner => {
            if n >= 3 {
                if let Some(samples) = history_samples_opt {
                    if samples.len() == n
                        && !samples[0].is_empty()
                        && samples.iter().all(|s| s.len() == samples[0].len())
                    {
                        let times: Vec<f64> = history_steps.iter().map(|&s| s as f64).collect();
                        let surr = match mode {
                            ExtrapolationMode::AaaRational => {
                                crate::ode_exotic::LoewnerSurrogate::fit(
                                    &times,
                                    samples,
                                    1e-12,
                                    RATIONAL_MAX_HISTORY,
                                )
                            }
                            ExtrapolationMode::Loewner => {
                                crate::ode_exotic::LoewnerSurrogate::fit_loewner(
                                    &times,
                                    samples,
                                    RATIONAL_MAX_HISTORY,
                                )
                            }
                            ExtrapolationMode::Taylor(_) => unreachable!(),
                        };
                        let w_f64 = surr.extrapolate_weights(
                            &times,
                            target_step as f64,
                            DEFAULT_MAX_WEIGHT_ABS as f64,
                        );
                        let w_f32: Vec<f32> = w_f64.into_iter().map(|v| v as f32).collect();
                        let sum: f32 = w_f32.iter().copied().sum();
                        if w_f32.len() == n
                            && w_f32
                                .iter()
                                .all(|v| v.is_finite() && v.abs() <= DEFAULT_MAX_WEIGHT_ABS + 1e-4)
                            && (sum - 1.0).abs() <= 1e-3
                        {
                            return w_f32;
                        }
                    }
                }
            }
            // Fewer than 3 samples, no sample trajectory provided, or pole fallback:
            // smoothly degrade to clamped 2nd -> 1st -> 0th order Lagrange/Taylor weights.
            let (w3, count) = lagrange_extrapolation_weights(
                &history_steps[..n.min(3)],
                target_step,
                TaylorOrder::Second,
                DEFAULT_MAX_WEIGHT_ABS,
            );
            let mut out = vec![0.0_f32; n];
            for i in 0..count {
                out[i] = w3[i];
            }
            out
        }
    }
}

/// CPU f32 trajectory extrapolation into `out` under any [`ExtrapolationMode`].
///
/// `history_newest_first` contains 1–[`RATIONAL_MAX_HISTORY`] `(slice, step_idx)` entries
/// ordered newest-first (`history_newest_first[0]` is the most recently computed step).
pub fn extrapolate_f32_with_mode(
    history_newest_first: &[(&[f32], usize)],
    target_step: usize,
    mode: ExtrapolationMode,
    out: &mut [f32],
) {
    assert!(
        !history_newest_first.is_empty(),
        "extrapolate_f32_with_mode requires at least one history sample"
    );
    let n = history_newest_first.len().min(mode.max_history());
    let mut steps = Vec::with_capacity(n);
    for &(slice, step) in &history_newest_first[..n] {
        debug_assert_eq!(slice.len(), out.len());
        steps.push(step);
    }

    let samples: Vec<&[f32]> = if mode.is_rational() {
        history_newest_first[..n].iter().map(|(s, _)| *s).collect()
    } else {
        Vec::new()
    };
    let samples_opt = if mode.is_rational() {
        Some(samples.as_slice())
    } else {
        None
    };

    let w = compute_extrapolation_weights(mode, &steps, samples_opt, target_step);
    let active: Vec<(usize, f32)> = w
        .iter()
        .enumerate()
        .filter_map(|(i, &wi)| if wi.abs() > 1e-12 { Some((i, wi)) } else { None })
        .collect();

    match active.as_slice() {
        [] => out.copy_from_slice(history_newest_first[0].0),
        [(i0, w0)] if (*w0 - 1.0).abs() <= 1e-6 => {
            out.copy_from_slice(history_newest_first[*i0].0);
        }
        [(i0, w0), (i1, w1)] => {
            let f0 = history_newest_first[*i0].0;
            let f1 = history_newest_first[*i1].0;
            let (w0, w1) = (*w0, *w1);
            for i in 0..out.len() {
                out[i] = w0 * f0[i] + w1 * f1[i];
            }
        }
        [(i0, w0), (i1, w1), (i2, w2)] => {
            let f0 = history_newest_first[*i0].0;
            let f1 = history_newest_first[*i1].0;
            let f2 = history_newest_first[*i2].0;
            let (w0, w1, w2) = (*w0, *w1, *w2);
            for i in 0..out.len() {
                out[i] = w0 * f0[i] + w1 * f1[i] + w2 * f2[i];
            }
        }
        _ => {
            out.fill(0.0);
            for &(idx, wi) in &active {
                let src = history_newest_first[idx].0;
                for i in 0..out.len() {
                    out[i] += wi * src[i];
                }
            }
        }
    }
}

/// CPU f32 trajectory extrapolation into `out`.
///
/// `history_newest_first` contains 1–3 `(slice, step_idx)` entries ordered
/// newest-first (`history_newest_first[0]` is the most recently computed step).
/// Every slice in `history_newest_first` must have the same length as `out`.
pub fn extrapolate_f32(
    history_newest_first: &[(&[f32], usize)],
    target_step: usize,
    order: TaylorOrder,
    out: &mut [f32],
) {
    assert!(
        !history_newest_first.is_empty(),
        "extrapolate_f32 requires at least one history sample"
    );
    let n = history_newest_first.len().min(3);
    let mut steps = [0usize; 3];
    for i in 0..n {
        steps[i] = history_newest_first[i].1;
        debug_assert_eq!(history_newest_first[i].0.len(), out.len());
    }

    let (w, count) = lagrange_extrapolation_weights(
        &steps[..n],
        target_step,
        order,
        DEFAULT_MAX_WEIGHT_ABS,
    );

    match count {
        1 => {
            out.copy_from_slice(history_newest_first[0].0);
        }
        2 => {
            let f0 = history_newest_first[0].0;
            let f1 = history_newest_first[1].0;
            let (w0, w1) = (w[0], w[1]);
            for i in 0..out.len() {
                out[i] = w0 * f0[i] + w1 * f1[i];
            }
        }
        3 => {
            let f0 = history_newest_first[0].0;
            let f1 = history_newest_first[1].0;
            let f2 = history_newest_first[2].0;
            let (w0, w1, w2) = (w[0], w[1], w[2]);
            for i in 0..out.len() {
                out[i] = w0 * f0[i] + w1 * f1[i] + w2 * f2[i];
            }
        }
        _ => unreachable!(),
    }
}

/// GPU trajectory extrapolation under any [`ExtrapolationMode`], returning a fresh
/// pooled [`GpuTensor`].
///
/// Exploits the partition-of-unity identity $\sum_k w_k = 1$ shared by BOTH Lagrange
/// polynomials and AAA/Loewner barycentric rational approximators:
/// - pick anchor `base` with largest `|w[base]|`
/// - `out = F_base.clone_data()`
/// - `out += w_i · F_i` for every active `i != base`
/// - `out += -(sum_{i != base} w_i) · F_base`
///
/// Zero new GPU kernels and zero extra scratch buffers beyond `out`.
#[cfg(feature = "metal")]
pub fn extrapolate_gpu_with_mode(
    history_newest_first: &[(&crate::metal_backend::GpuTensor, usize)],
    history_samples_opt: Option<&[&[f32]]>,
    target_step: usize,
    mode: ExtrapolationMode,
) -> crate::metal_backend::GpuTensor {
    use crate::metal_backend::eadd_scaled_f16_gpu;

    assert!(
        !history_newest_first.is_empty(),
        "extrapolate_gpu_with_mode requires at least one history sample"
    );
    let n = history_newest_first.len().min(mode.max_history());
    let mut steps = Vec::with_capacity(n);
    for &(tensor, step) in &history_newest_first[..n] {
        debug_assert_eq!(tensor.elements(), history_newest_first[0].0.elements());
        steps.push(step);
    }

    let trimmed_samples = history_samples_opt.map(|s| &s[..s.len().min(n)]);
    let w = compute_extrapolation_weights(mode, &steps, trimmed_samples, target_step);

    // Choose anchor tensor with largest weight magnitude (always index 0 for standard Taylor).
    let mut base = 0usize;
    let mut best_abs = -1.0_f32;
    for (i, &wi) in w.iter().enumerate() {
        if wi.abs() > best_abs {
            best_abs = wi.abs();
            base = i;
        }
    }

    let mut out = history_newest_first[base].0.clone_data();
    let mut w_other_sum = 0.0_f32;
    for (i, &wi) in w.iter().enumerate() {
        if i != base && wi.abs() > 1e-12 {
            eadd_scaled_f16_gpu(&mut out, history_newest_first[i].0, wi);
            w_other_sum += wi;
        }
    }
    if w_other_sum.abs() > 1e-12 {
        eadd_scaled_f16_gpu(&mut out, history_newest_first[base].0, -w_other_sum);
    }
    out
}

/// GPU trajectory extrapolation returning a fresh pooled [`GpuTensor`].
///
/// `history_newest_first` contains 1–3 `(&GpuTensor, step_idx)` entries ordered
/// newest-first, all with identical shape and `GpuDtype::F16` storage.
///
/// Exploits the partition-of-unity identity `w₀ + w₁ + w₂ = 1`:
/// - `out = F₀.clone_data()`
/// - `out += w₁ · F₁` (and `out += w₂ · F₂` when `count == 3`)
/// - `out += -(w₁ + w₂) · F₀`
///
/// This computes `w₀·F₀ + w₁·F₁ + w₂·F₂` in at most 3 `eadd_scaled_f16_gpu`
/// dispatches without requiring any extra Metal kernels or scratch buffers.
#[cfg(feature = "metal")]
pub fn extrapolate_gpu(
    history_newest_first: &[(&crate::metal_backend::GpuTensor, usize)],
    target_step: usize,
    order: TaylorOrder,
) -> crate::metal_backend::GpuTensor {
    use crate::metal_backend::eadd_scaled_f16_gpu;

    assert!(
        !history_newest_first.is_empty(),
        "extrapolate_gpu requires at least one history sample"
    );
    let n = history_newest_first.len().min(3);
    let mut steps = [0usize; 3];
    for i in 0..n {
        steps[i] = history_newest_first[i].1;
        debug_assert_eq!(
            history_newest_first[i].0.elements(),
            history_newest_first[0].0.elements()
        );
    }

    let (w, count) = lagrange_extrapolation_weights(
        &steps[..n],
        target_step,
        order,
        DEFAULT_MAX_WEIGHT_ABS,
    );

    let mut out = history_newest_first[0].0.clone_data();
    if count <= 1 {
        return out;
    }

    let mut w_other_sum = 0.0_f32;
    for i in 1..count {
        let wi = w[i];
        if wi != 0.0 {
            eadd_scaled_f16_gpu(&mut out, history_newest_first[i].0, wi);
            w_other_sum += wi;
        }
    }
    if w_other_sum != 0.0 {
        eadd_scaled_f16_gpu(&mut out, history_newest_first[0].0, -w_other_sum);
    }
    out
}

/// Generic reusable temporal step cache storing computed `(value, step_idx)`
/// samples (newest-first) gated by accumulated relative L1 conditioning drift.
pub struct TaylorStepCache<T> {
    pub threshold: f32,
    pub order: TaylorOrder,
    pub mode: ExtrapolationMode,
    prev_cond: Option<Vec<f32>>,
    accum_delta: f32,
    step_idx: usize,
    /// Newest-first history ring of `(cached_value, step_idx)`.
    history: Vec<(T, usize)>,
    /// Optional newest-first conditioning vectors at computed keyframes (populated only for rational modes).
    cond_history: Vec<Vec<f32>>,
    pub hits: usize,
    pub total: usize,
}

impl<T> TaylorStepCache<T> {
    pub fn new(threshold: f32, order: TaylorOrder) -> Self {
        Self::with_mode(threshold, ExtrapolationMode::Taylor(order))
    }

    pub fn with_mode(threshold: f32, mode: ExtrapolationMode) -> Self {
        Self {
            threshold,
            order: mode.taylor_order(),
            mode,
            prev_cond: None,
            accum_delta: 0.0,
            step_idx: 0,
            history: Vec::with_capacity(mode.max_history()),
            cond_history: if mode.is_rational() {
                Vec::with_capacity(mode.max_history())
            } else {
                Vec::new()
            },
            hits: 0,
            total: 0,
        }
    }

    /// Clear all cached history and reset step counters.
    pub fn reset(&mut self) {
        self.prev_cond = None;
        self.accum_delta = 0.0;
        self.step_idx = 0;
        self.history.clear();
        self.cond_history.clear();
        self.hits = 0;
        self.total = 0;
    }

    /// Current step index assigned by the most recent [`Self::should_skip`] call.
    #[inline]
    pub fn current_step(&self) -> usize {
        self.step_idx
    }

    /// Relative L1 distance `sum |a - b| / sum |b|`.
    pub fn rel_l1(a: &[f32], b: &[f32]) -> f32 {
        if a.len() != b.len() {
            return f32::INFINITY;
        }
        let (mut num, mut den) = (0.0_f64, 0.0_f64);
        for (&x, &y) in a.iter().zip(b) {
            num += (x - y).abs() as f64;
            den += y.abs() as f64;
        }
        if den > 1e-12 {
            (num / den) as f32
        } else {
            f32::INFINITY
        }
    }

    /// Decide whether the current step can skip full compute and extrapolate from
    /// history. Advances `step_idx` and `total`.
    ///
    /// If the cached history fails `expected_check` (e.g. shape/batch changed),
    /// stale entries are cleared so subsequent `push_computed` calls maintain a
    /// homogeneous history.
    pub fn should_skip(
        &mut self,
        cond: &[f32],
        can_skip: bool,
        expected_check: impl Fn(&T) -> bool,
    ) -> bool {
        self.step_idx = self.total;
        self.total += 1;

        let delta = match &self.prev_cond {
            Some(prev) if prev.len() == cond.len() => Self::rel_l1(cond, prev),
            _ => f32::INFINITY,
        };
        self.prev_cond = Some(cond.to_vec());

        if self.history.first().is_some_and(|(v, _)| !expected_check(v)) {
            self.history.clear();
            self.cond_history.clear();
        }

        let has_cache = !self.history.is_empty();
        if can_skip && has_cache && (self.accum_delta + delta) < self.threshold {
            self.accum_delta += delta;
            self.hits += 1;
            true
        } else {
            self.accum_delta = 0.0;
            false
        }
    }

    /// Record a freshly computed feature/residual for the current step.
    pub fn push_computed(&mut self, val: T) {
        let max_hist = self.mode.max_history();
        self.history.insert(0, (val, self.step_idx));
        self.history.truncate(max_hist);
        if self.mode.is_rational() {
            if let Some(cond) = &self.prev_cond {
                self.cond_history.insert(0, cond.clone());
                self.cond_history.truncate(max_hist);
            }
        }
    }

    /// Borrow stored history entries newest-first.
    #[inline]
    pub fn history(&self) -> &[(T, usize)] {
        &self.history
    }

    /// Borrow stored history as `(&T, step_idx)` pairs (newest-first).
    pub fn history_refs(&self) -> Vec<(&T, usize)> {
        self.history.iter().map(|(v, s)| (v, *s)).collect()
    }

    /// Borrow the most recently computed cached value, if any.
    #[inline]
    pub fn latest(&self) -> Option<&T> {
        self.history.first().map(|(v, _)| v)
    }
}

impl TaylorStepCache<Vec<f32>> {
    /// Extrapolate the cached CPU `Vec<f32>` history to `self.current_step()` into `out`.
    pub fn extrapolate_cpu(&self, out: &mut [f32]) {
        let refs: Vec<(&[f32], usize)> = self
            .history
            .iter()
            .map(|(v, s)| (v.as_slice(), *s))
            .collect();
        extrapolate_f32_with_mode(&refs, self.step_idx, self.mode, out);
    }
}

#[cfg(feature = "metal")]
impl TaylorStepCache<crate::metal_backend::GpuTensor> {
    /// Extrapolate the cached GPU history to `self.current_step()`.
    pub fn extrapolate_gpu(&self) -> crate::metal_backend::GpuTensor {
        let refs: Vec<(&crate::metal_backend::GpuTensor, usize)> =
            self.history.iter().map(|(t, s)| (t, *s)).collect();
        if self.mode.is_rational() && self.cond_history.len() == self.history.len() {
            let cond_refs: Vec<&[f32]> =
                self.cond_history.iter().map(|c| c.as_slice()).collect();
            extrapolate_gpu_with_mode(&refs, Some(&cond_refs), self.step_idx, self.mode)
        } else {
            extrapolate_gpu_with_mode(&refs, None, self.step_idx, self.mode)
        }
    }

    /// Add the cached or extrapolated residual into `dst` in-place.
    /// When `mode == Taylor(Zero)` or fewer than 2 history entries exist, adds the
    /// newest cached residual directly with zero extra allocation.
    pub fn apply_cached_gpu(&self, dst: &mut crate::metal_backend::GpuTensor) {
        use crate::metal_backend::eadd_f16_gpu;
        if !self.mode.is_zero_order() && self.history.len() >= 2 {
            let extrap = self.extrapolate_gpu();
            eadd_f16_gpu(dst, &extrap);
        } else {
            let (latest, _) = self
                .history
                .first()
                .expect("TaylorStepCache::apply_cached_gpu requires non-empty history");
            eadd_f16_gpu(dst, latest);
        }
    }
}

/// Configuration for SD 1.5 / SDXL UNet DeepCache skip-branch feature caching.
///
/// DeepCache computes the full UNet once every `interval` steps and caches the
/// high-level feature map produced by the deep U-Net trunk right before the
/// shallow `branch` up-block(s). On intermediate steps, only the shallow outer
/// down/up block(s) run while the deep trunk output is extrapolated via
/// TaylorSeer or rational AAA/Loewner extrapolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeepCacheConfig {
    /// Run the full UNet every `interval` steps (e.g. `2` or `3`). Values `<= 1`
    /// disable DeepCache.
    pub interval: usize,
    /// Skip branch depth: `0` = shallowest branch caching `up[n-2]` output,
    /// `1` = next branch caching `up[n-3]`, clamped to `n_blocks - 2`.
    pub branch: usize,
    /// Temporal extrapolation order for cached trunk features.
    pub order: TaylorOrder,
    /// Temporal extrapolation mode (`Taylor`, `AaaRational`, or `Loewner`).
    pub mode: ExtrapolationMode,
}

impl DeepCacheConfig {
    pub const fn new(interval: usize, branch: usize, order: TaylorOrder) -> Self {
        Self {
            interval,
            branch,
            order,
            mode: ExtrapolationMode::Taylor(order),
        }
    }

    pub const fn with_mode(interval: usize, branch: usize, mode: ExtrapolationMode) -> Self {
        Self {
            interval,
            branch,
            order: mode.taylor_order(),
            mode,
        }
    }

    /// Build from environment variables:
    /// - `KLEARU_SD_DEEPCACHE=<interval>` (must be `>= 2` to enable)
    /// - `KLEARU_SD_DEEPCACHE_BRANCH=<0|1>` (default `0`)
    /// - `KLEARU_SD_DEEPCACHE_MODE=<taylor|aaa|loewner>` (fallback `KLEARU_TAYLOR_MODE`, default `taylor`)
    /// - `KLEARU_SD_DEEPCACHE_ORDER=<0|1|2>` (fallback `KLEARU_TAYLOR_ORDER`, default `Second`)
    pub fn from_env() -> Option<Self> {
        let interval = std::env::var("KLEARU_SD_DEEPCACHE")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 1)?;
        let branch = std::env::var("KLEARU_SD_DEEPCACHE_BRANCH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let mode = ExtrapolationMode::from_env_keys(
            "KLEARU_SD_DEEPCACHE_MODE",
            "KLEARU_SD_DEEPCACHE_ORDER",
            TaylorOrder::Second,
        );
        Some(Self::with_mode(interval, branch, mode))
    }

    /// Whether DeepCache is active (`interval > 1`).
    #[inline]
    pub const fn is_enabled(&self) -> bool {
        self.interval > 1
    }

    /// Clamp `branch` to `0..=n_blocks.saturating_sub(2)`.
    #[inline]
    pub const fn clamped_branch(&self, n_blocks: usize) -> usize {
        let max_b = n_blocks.saturating_sub(2);
        if self.branch < max_b {
            self.branch
        } else {
            max_b
        }
    }
}

/// Maximum strided elements sampled from each cached GPU trunk tensor to fit
/// shared-denominator AAA / Loewner rational surrogates on CPU (~16 KB, <5 µs).
#[cfg(feature = "metal")]
const DEEPCACHE_GPU_SKETCH_ELEMS: usize = 4096;

/// Per-generation mutable state for SD 1.5 / SDXL UNet DeepCache (CPU and GPU).
pub struct DeepCacheState {
    pub config: DeepCacheConfig,
    step_idx: usize,
    /// Newest-first CPU trunk feature history `(feature, step_idx)` (up to `max_history`).
    cpu_history: Vec<(Vec<f32>, usize)>,
    /// Newest-first detached GPU trunk feature history `(feature, step_idx)` (up to `max_history`).
    #[cfg(feature = "metal")]
    gpu_history: Vec<(crate::metal_backend::GpuTensor, usize)>,
    /// Newest-first strided CPU sketches aligned 1-to-1 with `gpu_history`
    /// (populated only when `config.mode.is_rational()`).
    #[cfg(feature = "metal")]
    gpu_sketches: Vec<Option<Vec<f32>>>,
    pub hits: usize,
    pub total: usize,
}

impl DeepCacheState {
    pub fn new(config: DeepCacheConfig) -> Self {
        let cap = config.mode.max_history();
        Self {
            config,
            step_idx: 0,
            cpu_history: Vec::with_capacity(cap),
            #[cfg(feature = "metal")]
            gpu_history: Vec::with_capacity(cap),
            #[cfg(feature = "metal")]
            gpu_sketches: if config.mode.is_rational() {
                Vec::with_capacity(cap)
            } else {
                Vec::new()
            },
            hits: 0,
            total: 0,
        }
    }

    /// Build from [`DeepCacheConfig::from_env`].
    pub fn from_env() -> Option<Self> {
        DeepCacheConfig::from_env().map(Self::new)
    }

    /// Clear cached trunk features and reset step counters.
    pub fn reset(&mut self) {
        self.step_idx = 0;
        self.cpu_history.clear();
        #[cfg(feature = "metal")]
        {
            self.gpu_history.clear();
            self.gpu_sketches.clear();
        }
        self.hits = 0;
        self.total = 0;
    }

    /// Current step index assigned by the most recent [`Self::should_skip`] call.
    #[inline]
    pub fn current_step(&self) -> usize {
        self.step_idx
    }

    /// Decide whether the current UNet step should skip the deep trunk and
    /// extrapolate cached features instead.
    ///
    /// Always returns `false` when:
    /// - `config.interval <= 1`
    /// - `is_first_or_last` is `true`
    /// - `has_controlnet` is `true` (ControlNet injects residuals into deep blocks)
    /// - `step_idx % interval == 0` (scheduled full refresh keyframe)
    /// - No shape-matching cached feature exists yet.
    pub fn should_skip(
        &mut self,
        is_first_or_last: bool,
        has_controlnet: bool,
        expected_elems: usize,
        is_gpu: bool,
    ) -> bool {
        self.step_idx = self.total;
        self.total += 1;

        let has_valid_cache = if is_gpu {
            #[cfg(feature = "metal")]
            {
                if self
                    .gpu_history
                    .first()
                    .is_some_and(|(t, _)| t.elements() != expected_elems)
                {
                    self.gpu_history.clear();
                    self.gpu_sketches.clear();
                }
                !self.gpu_history.is_empty()
            }
            #[cfg(not(feature = "metal"))]
            {
                let _ = expected_elems;
                false
            }
        } else {
            if self
                .cpu_history
                .first()
                .is_some_and(|(v, _)| v.len() != expected_elems)
            {
                self.cpu_history.clear();
            }
            !self.cpu_history.is_empty()
        };

        if self.config.interval <= 1 || is_first_or_last || has_controlnet || !has_valid_cache {
            return false;
        }

        if self.step_idx % self.config.interval != 0 {
            self.hits += 1;
            true
        } else {
            false
        }
    }

    /// Store a freshly computed CPU trunk feature for the current step.
    pub fn store_cpu(&mut self, feat: Vec<f32>) {
        if self
            .cpu_history
            .first()
            .is_some_and(|(v, _)| v.len() != feat.len())
        {
            self.cpu_history.clear();
        }
        self.cpu_history.insert(0, (feat, self.step_idx));
        self.cpu_history.truncate(self.config.mode.max_history());
    }

    /// Extrapolate cached CPU trunk features to the current step.
    pub fn extrapolate_cpu(&self) -> Vec<f32> {
        let len = self
            .cpu_history
            .first()
            .expect("DeepCacheState::extrapolate_cpu called with empty cache")
            .0
            .len();
        let refs: Vec<(&[f32], usize)> = self
            .cpu_history
            .iter()
            .map(|(v, s)| (v.as_slice(), *s))
            .collect();
        let mut out = vec![0.0_f32; len];
        extrapolate_f32_with_mode(&refs, self.step_idx, self.config.mode, &mut out);
        out
    }

    /// Store a freshly computed GPU trunk feature for the current step,
    /// detaching its buffer from the scratch pool so it survives across steps.
    #[cfg(feature = "metal")]
    pub fn store_gpu(&mut self, feat: crate::metal_backend::GpuTensor) {
        use crate::metal_backend::GpuTensor;
        let shape = feat.shape.clone();
        let dtype = feat.dtype;
        let detached = GpuTensor::from_buffer(feat.into_buffer(), shape, dtype);
        if self
            .gpu_history
            .first()
            .is_some_and(|(t, _)| t.elements() != detached.elements())
        {
            self.gpu_history.clear();
            self.gpu_sketches.clear();
        }
        let max_hist = self.config.mode.max_history();
        self.gpu_history.insert(0, (detached, self.step_idx));
        self.gpu_history.truncate(max_hist);
        if self.config.mode.is_rational() {
            self.gpu_sketches.insert(0, None);
            self.gpu_sketches.truncate(max_hist);
        }
    }

    /// Materialize strided CPU trajectory sketches for any cached GPU trunk
    /// features that do not yet have one. Call right after the step's final
    /// `download_to_f32()` / `flush()` completes so zero extra GPU flushes occur.
    #[cfg(feature = "metal")]
    pub fn capture_gpu_sketches_after_flush(&mut self) {
        if !self.config.mode.is_rational() {
            return;
        }
        for ((tensor, _), slot) in self.gpu_history.iter().zip(self.gpu_sketches.iter_mut()) {
            if slot.is_none() {
                *slot = Some(tensor.read_strided_sample_f32_unflushed(DEEPCACHE_GPU_SKETCH_ELEMS));
            }
        }
    }

    /// Extrapolate cached GPU trunk features to the current step, returning a
    /// fresh pooled [`GpuTensor`] safe for in-place downstream mutations.
    #[cfg(feature = "metal")]
    pub fn extrapolate_gpu(&self) -> crate::metal_backend::GpuTensor {
        assert!(
            !self.gpu_history.is_empty(),
            "DeepCacheState::extrapolate_gpu called with empty cache"
        );
        let refs: Vec<(&crate::metal_backend::GpuTensor, usize)> =
            self.gpu_history.iter().map(|(t, s)| (t, *s)).collect();
        if self.config.mode.is_rational() && self.gpu_history.len() >= 3 {
            let all_cached = self.gpu_sketches.len() == self.gpu_history.len()
                && self.gpu_sketches.iter().all(|s| s.is_some());
            if all_cached {
                let sketch_refs: Vec<&[f32]> = self
                    .gpu_sketches
                    .iter()
                    .map(|s| s.as_deref().unwrap())
                    .collect();
                return extrapolate_gpu_with_mode(
                    &refs,
                    Some(&sketch_refs),
                    self.step_idx,
                    self.config.mode,
                );
            }
            // Standalone fallback if caller did not invoke capture_gpu_sketches_after_flush().
            let owned: Vec<Vec<f32>> = self
                .gpu_history
                .iter()
                .enumerate()
                .map(|(i, (t, _))| {
                    if let Some(Some(cached)) = self.gpu_sketches.get(i) {
                        cached.clone()
                    } else {
                        t.download_strided_sample_f32(DEEPCACHE_GPU_SKETCH_ELEMS)
                    }
                })
                .collect();
            let sketch_refs: Vec<&[f32]> = owned.iter().map(|v| v.as_slice()).collect();
            return extrapolate_gpu_with_mode(
                &refs,
                Some(&sketch_refs),
                self.step_idx,
                self.config.mode,
            );
        }
        extrapolate_gpu_with_mode(&refs, None, self.step_idx, self.config.mode)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len());
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            assert!(
                (g - e).abs() <= tol,
                "mismatch at idx {i}: got={g}, expected={e}, diff={}",
                (g - e).abs()
            );
        }
    }

    #[test]
    fn taylor_order_parse_and_max_history() {
        assert_eq!(TaylorOrder::parse("0"), Some(TaylorOrder::Zero));
        assert_eq!(TaylorOrder::parse(" 1 "), Some(TaylorOrder::First));
        assert_eq!(TaylorOrder::parse("2"), Some(TaylorOrder::Second));
        assert_eq!(TaylorOrder::parse("3"), None);
        assert_eq!(TaylorOrder::parse(""), None);
        assert_eq!(TaylorOrder::Zero.max_history(), 1);
        assert_eq!(TaylorOrder::First.max_history(), 2);
        assert_eq!(TaylorOrder::Second.max_history(), 3);
    }

    #[test]
    fn lagrange_exact_constant_linear_quadratic_uniform_and_nonuniform() {
        // Vector quadratic trajectory: f_k(t) = a_k * t^2 + b_k * t + c_k
        let a = [0.75_f32, -1.25, 0.0, 2.5];
        let b = [-2.0_f32, 0.5, 3.0, -0.25];
        let c = [10.0_f32, -4.0, 1.5, 0.0];
        let eval_quad = |t: usize| -> Vec<f32> {
            let tf = t as f32;
            (0..4).map(|k| a[k] * tf * tf + b[k] * tf + c[k]).collect()
        };
        let eval_lin = |t: usize| -> Vec<f32> {
            let tf = t as f32;
            (0..4).map(|k| b[k] * tf + c[k]).collect()
        };

        // 0th order exact on constant trajectory.
        let v0 = c.to_vec();
        let mut out = vec![0.0_f32; 4];
        extrapolate_f32(&[(&v0, 2), (&v0, 0)], 5, TaylorOrder::Zero, &mut out);
        assert_close(&out, &c, 1e-6);

        // 1st order exact on linear trajectory with non-uniform gap: steps [5, 2] -> target 7.
        let l5 = eval_lin(5);
        let l2 = eval_lin(2);
        extrapolate_f32(&[(&l5, 5), (&l2, 2)], 7, TaylorOrder::First, &mut out);
        assert_close(&out, &eval_lin(7), 1e-5);

        // 2nd order exact on quadratic trajectory with uniform steps [2, 1, 0] -> target 3.
        let q2 = eval_quad(2);
        let q1 = eval_quad(1);
        let q0 = eval_quad(0);
        extrapolate_f32(
            &[(&q2, 2), (&q1, 1), (&q0, 0)],
            3,
            TaylorOrder::Second,
            &mut out,
        );
        assert_close(&out, &eval_quad(3), 1e-4);

        // 2nd order exact on quadratic trajectory with NON-UNIFORM steps [5, 2, 0] -> target 6.
        let q5 = eval_quad(5);
        let q2 = eval_quad(2);
        let q0 = eval_quad(0);
        extrapolate_f32(
            &[(&q5, 5), (&q2, 2), (&q0, 0)],
            6,
            TaylorOrder::Second,
            &mut out,
        );
        assert_close(&out, &eval_quad(6), 1e-4);

        // Weights always sum to 1.0.
        let (w, count) = lagrange_extrapolation_weights(&[5, 2, 0], 6, TaylorOrder::Second, 4.0);
        assert_eq!(count, 3);
        assert!((w[0] + w[1] + w[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn lagrange_stability_fallback_and_degenerate_steps() {
        // Uniform [2, 1, 0] extrapolating far to target=4:
        // quadratic w0 = (3*4)/(1*2) = 6.0 > 4.0 -> falls back to First:
        // linear w0 = 1 + 2/1 = 3.0, w1 = -2.0 (both <= 4.0).
        let (w, count) = lagrange_extrapolation_weights(&[2, 1, 0], 4, TaylorOrder::Second, 4.0);
        assert_eq!(count, 2);
        assert!((w[0] - 3.0).abs() < 1e-6);
        assert!((w[1] + 2.0).abs() < 1e-6);
        assert_eq!(w[2], 0.0);

        // Extrapolating even farther to target=10:
        // linear w0 = 1 + 8/1 = 9.0 > 4.0 -> falls back to Zero ([1, 0, 0], 1).
        let (w, count) = lagrange_extrapolation_weights(&[2, 1, 0], 10, TaylorOrder::Second, 4.0);
        assert_eq!(count, 1);
        assert_eq!(w, [1.0, 0.0, 0.0]);

        // Duplicate steps never produce NaN/Inf.
        let (w, count) = lagrange_extrapolation_weights(&[3, 3, 1], 4, TaylorOrder::Second, 4.0);
        assert_eq!(count, 1);
        assert_eq!(w, [1.0, 0.0, 0.0]);

        // Empty steps safe.
        let (w, count) = lagrange_extrapolation_weights(&[], 1, TaylorOrder::Second, 4.0);
        assert_eq!(count, 0);
        assert_eq!(w, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn taylor_step_cache_hit_miss_and_shape_invalidation() {
        let mut cache: TaylorStepCache<Vec<f32>> = TaylorStepCache::new(0.15, TaylorOrder::Second);
        let traj = |step: usize| -> Vec<f32> {
            let t = step as f32;
            vec![0.5 * t * t + 2.0 * t + 1.0, -0.25 * t * t + t - 3.0]
        };

        // Steps 0, 1, 2: large cond jumps force full compute so history fills to 3 samples.
        let conds = [
            vec![1.0_f32, 0.0], // step 0: can_skip=false -> miss
            vec![2.0, 0.0],     // step 1: rel_l1=1.0 -> miss
            vec![4.0, 0.0],     // step 2: rel_l1=1.0 -> miss
            vec![4.2, 0.0],     // step 3: rel_l1=0.05 < 0.15 -> hit! (exact quadratic)
            vec![4.4, 0.0],     // step 4: accum=0.05 + 0.0476 < 0.15 -> hit!
            vec![4.8, 0.0],     // step 5: accum=0.0976 + 0.0909 > 0.15 -> miss
        ];

        for (i, cond) in conds.iter().enumerate() {
            let can_skip = i > 0;
            let skip = cache.should_skip(cond, can_skip, |v| v.len() == 2);
            assert_eq!(cache.current_step(), i);
            match i {
                0 | 1 | 2 | 5 => {
                    assert!(!skip, "step {i} should miss");
                    cache.push_computed(traj(i));
                }
                3 => {
                    assert!(skip, "step 3 should hit");
                    let mut out = vec![0.0_f32; 2];
                    cache.extrapolate_cpu(&mut out);
                    assert_close(&out, &traj(3), 1e-4);
                }
                4 => {
                    assert!(skip, "step 4 should hit");
                    let mut out = vec![0.0_f32; 2];
                    cache.extrapolate_cpu(&mut out);
                    assert!(out.iter().all(|v| v.is_finite()));
                }
                _ => unreachable!(),
            }
        }
        assert_eq!(cache.total, 6);
        assert_eq!(cache.hits, 2);
        assert_eq!(cache.history().len(), 3);
        assert_eq!(cache.history()[0].1, 5);

        // Shape mismatch invalidates old history cleanly.
        let skip = cache.should_skip(&[4.81, 0.0], true, |v| v.len() == 4);
        assert!(!skip);
        assert!(cache.history().is_empty());
        cache.push_computed(vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(cache.history().len(), 1);
    }

    #[test]
    fn deepcache_interval_skipping_and_extrapolation() {
        let cfg = DeepCacheConfig::new(3, 1, TaylorOrder::Second);
        assert!(cfg.is_enabled());
        assert_eq!(cfg.clamped_branch(3), 1);
        assert_eq!(cfg.clamped_branch(2), 0);

        let mut dc = DeepCacheState::new(cfg);
        let n_steps = 10;
        let trunk_fn = |step: usize| -> Vec<f32> {
            let t = step as f32;
            vec![0.1 * t * t - 1.5 * t + 5.0, 0.2 * t * t + 0.5 * t - 2.0, 3.0]
        };

        let mut skipped_steps = Vec::new();
        for step in 0..n_steps {
            let is_first_or_last = step == 0 || step + 1 == n_steps;
            let skip = dc.should_skip(is_first_or_last, false, 3, false);
            assert_eq!(dc.current_step(), step);
            if skip {
                skipped_steps.push(step);
                let pred = dc.extrapolate_cpu();
                assert_eq!(pred.len(), 3);
                // Once 3 keyframes exist (steps 0, 3, 6), step 7 and 8 are exact quadratic!
                if step >= 7 {
                    assert_close(&pred, &trunk_fn(step), 1e-4);
                }
            } else {
                dc.store_cpu(trunk_fn(step));
            }
        }

        // Keyframes at 0, 3, 6, 9 (last); skips at 1, 2, 4, 5, 7, 8.
        assert_eq!(skipped_steps, vec![1, 2, 4, 5, 7, 8]);
        assert_eq!(dc.total, n_steps);
        assert_eq!(dc.hits, 6);

        // ControlNet always forces full compute even on non-keyframe steps.
        dc.reset();
        assert!(!dc.should_skip(false, false, 3, false)); // step 0
        dc.store_cpu(trunk_fn(0));
        assert!(!dc.should_skip(false, true, 3, false)); // step 1 blocked by ControlNet
        assert_eq!(dc.hits, 0);

        // Interval <= 1 disables skipping completely.
        let mut disabled = DeepCacheState::new(DeepCacheConfig::new(1, 0, TaylorOrder::Zero));
        assert!(!disabled.config.is_enabled());
        assert!(!disabled.should_skip(false, false, 3, false));
        disabled.store_cpu(trunk_fn(0));
        assert!(!disabled.should_skip(false, false, 3, false));
        assert_eq!(disabled.hits, 0);
    }

    #[test]
    fn extrapolation_mode_parse_and_rational_weights_beat_taylor2() {
        assert_eq!(
            ExtrapolationMode::parse_with_order("taylor", TaylorOrder::Second),
            Some(ExtrapolationMode::Taylor(TaylorOrder::Second))
        );
        assert_eq!(
            ExtrapolationMode::parse_with_order("AAA", TaylorOrder::Zero),
            Some(ExtrapolationMode::AaaRational)
        );
        assert_eq!(
            ExtrapolationMode::parse_with_order(" loewner ", TaylorOrder::Second),
            Some(ExtrapolationMode::Loewner)
        );
        assert_eq!(
            ExtrapolationMode::parse_with_order("invalid", TaylorOrder::Second),
            None
        );
        assert_eq!(ExtrapolationMode::AaaRational.max_history(), RATIONAL_MAX_HISTORY);
        assert_eq!(ExtrapolationMode::Loewner.max_history(), RATIONAL_MAX_HISTORY);
        assert!(ExtrapolationMode::AaaRational.is_rational());
        assert!(!ExtrapolationMode::Taylor(TaylorOrder::Second).is_rational());

        // Stiff exponential trajectory evaluated newest-first at steps [8, 6, 4, 2, 0] -> target 10.
        let traj = |step: usize| -> Vec<f32> {
            let t = step as f64 * 0.25;
            vec![
                (-1.3 * t).exp() as f32,
                (1.0 / (0.35 + t)) as f32,
                ((-1.3 * t).exp() + 0.5 / (0.35 + t)) as f32,
            ]
        };
        let steps = [8usize, 6, 4, 2, 0];
        let snaps: Vec<Vec<f32>> = steps.iter().map(|&s| traj(s)).collect();
        let snap_refs: Vec<&[f32]> = snaps.iter().map(|v| v.as_slice()).collect();
        let hist: Vec<(&[f32], usize)> = steps
            .iter()
            .enumerate()
            .map(|(i, &s)| (snaps[i].as_slice(), s))
            .collect();
        let target = 10usize;
        let truth = traj(target);

        let w_aaa = compute_extrapolation_weights(
            ExtrapolationMode::AaaRational,
            &steps,
            Some(&snap_refs),
            target,
        );
        let w_loew = compute_extrapolation_weights(
            ExtrapolationMode::Loewner,
            &steps,
            Some(&snap_refs),
            target,
        );
        assert_eq!(w_aaa.len(), 5);
        assert_eq!(w_loew.len(), 5);
        assert!((w_aaa.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!((w_loew.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!(w_aaa.iter().all(|v| v.abs() <= DEFAULT_MAX_WEIGHT_ABS + 1e-4));
        assert!(w_loew.iter().all(|v| v.abs() <= DEFAULT_MAX_WEIGHT_ABS + 1e-4));

        // Compare extrapolation error: AAA and Loewner must strongly beat Taylor2.
        let mut out_t2 = vec![0.0_f32; 3];
        let mut out_aaa = vec![0.0_f32; 3];
        let mut out_loew = vec![0.0_f32; 3];
        extrapolate_f32_with_mode(
            &hist,
            target,
            ExtrapolationMode::Taylor(TaylorOrder::Second),
            &mut out_t2,
        );
        extrapolate_f32_with_mode(&hist, target, ExtrapolationMode::AaaRational, &mut out_aaa);
        extrapolate_f32_with_mode(&hist, target, ExtrapolationMode::Loewner, &mut out_loew);

        let l2 = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f32>()
                .sqrt()
        };
        let err_t2 = l2(&out_t2, &truth);
        let err_aaa = l2(&out_aaa, &truth);
        let err_loew = l2(&out_loew, &truth);
        assert!(
            err_t2 / err_aaa.max(1e-9) > 5.0,
            "AAA ({err_aaa:.3e}) must beat Taylor2 ({err_t2:.3e}) by >5x"
        );
        assert!(
            err_t2 / err_loew.max(1e-9) > 5.0,
            "Loewner ({err_loew:.3e}) must beat Taylor2 ({err_t2:.3e}) by >5x"
        );

        // None samples cleanly falls back to bounded partition-of-unity weights.
        let w_none = compute_extrapolation_weights(
            ExtrapolationMode::AaaRational,
            &steps,
            None,
            target,
        );
        assert_eq!(w_none.len(), 5);
        assert!((w_none.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(w_none.iter().all(|v| v.is_finite() && v.abs() <= DEFAULT_MAX_WEIGHT_ABS));
    }

    #[test]
    fn taylor_step_cache_and_deepcache_rational_modes_work_end_to_end() {
        let mut cache: TaylorStepCache<Vec<f32>> =
            TaylorStepCache::with_mode(0.10, ExtrapolationMode::AaaRational);
        let traj = |step: usize| -> Vec<f32> {
            let t = step as f64 * 0.3;
            vec![(1.0 / (0.5 + t)) as f32, (-0.9 * t).exp() as f32]
        };
        // Feed 5 keyframes (steps 0..4) with big cond jumps so history fills, then skip at step 5.
        for s in 0..5 {
            let cond = vec![(1u32 << s) as f32, 0.0];
            assert!(!cache.should_skip(&cond, s > 0, |v| v.len() == 2));
            cache.push_computed(traj(s));
        }
        assert_eq!(cache.history().len(), 5);
        assert!(cache.should_skip(&[16.2, 0.0], true, |v| v.len() == 2));
        let mut out = vec![0.0_f32; 2];
        cache.extrapolate_cpu(&mut out);
        let truth = traj(5);
        let err: f32 = out
            .iter()
            .zip(&truth)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        assert!(err < 5e-3, "TaylorStepCache AAA error too large: {err:.3e}");

        // DeepCacheState with Loewner mode.
        let mut dc = DeepCacheState::new(DeepCacheConfig::with_mode(
            2,
            0,
            ExtrapolationMode::Loewner,
        ));
        for step in 0..10 {
            let skip = dc.should_skip(step == 0 || step == 9, false, 2, false);
            if skip {
                let pred = dc.extrapolate_cpu();
                assert_eq!(pred.len(), 2);
                assert!(pred.iter().all(|v| v.is_finite()));
            } else {
                dc.store_cpu(traj(step));
            }
        }
        assert_eq!(dc.hits, 4);
    }

    #[cfg(feature = "metal")]
    #[test]
    fn deepcache_gpu_rational_modes_use_feature_sketches_and_beat_taylor2() {
        use crate::metal_backend::GpuTensor;

        // Stiff rational + exponential trajectory across 64 channels (bf16 GPU tensors).
        let traj = |step: usize| -> Vec<f32> {
            let t = step as f64 * 0.25;
            (0..64)
                .map(|k| {
                    let phase = 0.35 + 0.01 * (k % 8) as f64;
                    ((-1.3 * t).exp() + 0.5 / (phase + t)) as f32
                })
                .collect()
        };

        let run_mode = |mode: ExtrapolationMode| -> Vec<f32> {
            let mut dc = DeepCacheState::new(DeepCacheConfig::with_mode(2, 0, mode));
            let mut pred_step9 = Vec::new();
            for step in 0..10 {
                let skip = dc.should_skip(false, false, 64, true);
                if skip {
                    let out = dc.extrapolate_gpu().download_to_f32();
                    if step == 9 {
                        pred_step9 = out;
                    }
                } else {
                    let g = GpuTensor::upload_f32_as_f16(vec![1, 64], &traj(step));
                    dc.store_gpu(g);
                    dc.capture_gpu_sketches_after_flush();
                }
            }
            pred_step9
        };

        let truth = traj(9);
        let p_t2 = run_mode(ExtrapolationMode::Taylor(TaylorOrder::Second));
        let p_aaa = run_mode(ExtrapolationMode::AaaRational);
        let p_loew = run_mode(ExtrapolationMode::Loewner);

        let l2 = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f32>()
                .sqrt()
        };
        let err_t2 = l2(&p_t2, &truth);
        let err_aaa = l2(&p_aaa, &truth);
        let err_loew = l2(&p_loew, &truth);
        let diff_aaa_t2 = l2(&p_aaa, &p_t2);
        let diff_loew_t2 = l2(&p_loew, &p_t2);

        assert!(diff_aaa_t2 > 1e-3, "GPU AAA must not silently equal Taylor2 (diff={diff_aaa_t2})");
        assert!(diff_loew_t2 > 1e-3, "GPU Loewner must not silently equal Taylor2 (diff={diff_loew_t2})");
        assert!(
            err_aaa < err_t2,
            "GPU AAA ({err_aaa:.4}) should beat Taylor2 ({err_t2:.4}) on stiff trajectory"
        );
        assert!(
            err_loew < err_t2,
            "GPU Loewner ({err_loew:.4}) should beat Taylor2 ({err_t2:.4}) on stiff trajectory"
        );
    }
}
