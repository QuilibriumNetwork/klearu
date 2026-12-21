use std::sync::OnceLock;

use klearu_accel::bf16::{
    bf16_dot_f32_simd, bf16_panel64_sparse_axpy_simd, bf16_panel64_sparse_input_simd,
    bf16_to_f32_slice, ContiguousBf16WeightStore,
};
use klearu_accel::blas::sgemm_nt;
use klearu_accel::e8::{
    choose_hadamard_block_size, e8_panel64_sparse_axpy_simd, e8_panel64_sparse_input_simd,
    fwht_block_inplace, fwht_rows_inplace, ContiguousE8WeightStore, E8Bits, HadamardMode,
    PackedE8ColumnPanels, PreparedE8Input, DEFAULT_HADAMARD_BLOCK,
};
use klearu_accel::leech::{ContiguousLeechWeightStore, LeechBits};
use klearu_accel::memory::ContiguousWeightStore;
use klearu_accel::simd::{
    dense_dot_dense_simd, f32_panel64_sparse_axpy_simd, f32_panel64_sparse_input_simd,
    gemv_4rows_simd,
};
use klearu_accel::wy::CompactWy;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Output width of each cache-line-tiled column panel (64 BF16 = 128B = 1 Apple Silicon cache line;
/// 64 FP32 = 256B = 2 cache lines; 64 accumulators fit in 16 NEON / 8 AVX2 registers).
const PANEL_W: usize = 64;

/// Cache-line-tiled transposed weight layout `[num_panels][in_features][64]`
/// where `num_panels = out_features.div_ceil(64)`.
///
/// Parallelizing over panels gives every core a sequential forward scan over its
/// own contiguous `[in_features][64]` strip with zero 4KB stride conflicts, zero
/// heap allocations, and register-resident 64-wide FP32 accumulation.
#[derive(Debug, Clone)]
enum PackedColumnPanels {
    F32 {
        data: Vec<f32>,
        in_features: usize,
        out_features: usize,
    },
    Bf16 {
        data: Vec<half::bf16>,
        in_features: usize,
        out_features: usize,
    },
    E8(PackedE8ColumnPanels),
}

impl PackedColumnPanels {
    fn from_f32(store: &ContiguousWeightStore) -> Self {
        let out_features = store.num_neurons();
        let in_features = store.neuron_dim();
        let num_panels = out_features.div_ceil(PANEL_W);
        let panel_stride = in_features * PANEL_W;
        let mut data = vec![0.0f32; num_panels * panel_stride];
        if panel_stride > 0 {
            let fill_panel = |p: usize, panel: &mut [f32]| {
                let r0 = p * PANEL_W;
                let r_end = (r0 + PANEL_W).min(out_features);
                for c0 in (0..in_features).step_by(64) {
                    let c_end = (c0 + 64).min(in_features);
                    for r in r0..r_end {
                        let local = r - r0;
                        let src = store.get_weights(r);
                        for c in c0..c_end {
                            panel[c * PANEL_W + local] = src[c];
                        }
                    }
                }
            };
            #[cfg(feature = "parallel")]
            data.par_chunks_mut(panel_stride)
                .enumerate()
                .for_each(|(p, panel)| fill_panel(p, panel));
            #[cfg(not(feature = "parallel"))]
            for (p, panel) in data.chunks_mut(panel_stride).enumerate() {
                fill_panel(p, panel);
            }
        }
        Self::F32 {
            data,
            in_features,
            out_features,
        }
    }

    fn from_bf16(store: &ContiguousBf16WeightStore) -> Self {
        let out_features = store.num_rows();
        let in_features = store.row_dim();
        let num_panels = out_features.div_ceil(PANEL_W);
        let panel_stride = in_features * PANEL_W;
        let mut data = vec![half::bf16::ZERO; num_panels * panel_stride];
        if panel_stride > 0 {
            let fill_panel = |p: usize, panel: &mut [half::bf16]| {
                let r0 = p * PANEL_W;
                let r_end = (r0 + PANEL_W).min(out_features);
                for c0 in (0..in_features).step_by(64) {
                    let c_end = (c0 + 64).min(in_features);
                    for r in r0..r_end {
                        let local = r - r0;
                        let src = store.row(r);
                        for c in c0..c_end {
                            panel[c * PANEL_W + local] = src[c];
                        }
                    }
                }
            };
            #[cfg(feature = "parallel")]
            data.par_chunks_mut(panel_stride)
                .enumerate()
                .for_each(|(p, panel)| fill_panel(p, panel));
            #[cfg(not(feature = "parallel"))]
            for (p, panel) in data.chunks_mut(panel_stride).enumerate() {
                fill_panel(p, panel);
            }
        }
        Self::Bf16 {
            data,
            in_features,
            out_features,
        }
    }

    fn zeros_f32(in_features: usize, out_features: usize) -> Self {
        let num_panels = out_features.div_ceil(PANEL_W);
        Self::F32 {
            data: vec![0.0f32; num_panels * in_features * PANEL_W],
            in_features,
            out_features,
        }
    }

    fn col_l2_norms(&self) -> Vec<f32> {
        match self {
            PackedColumnPanels::F32 {
                data,
                in_features,
                out_features,
            } => {
                let mut sq = vec![0.0f32; *in_features];
                let num_panels = out_features.div_ceil(PANEL_W);
                let panel_stride = *in_features * PANEL_W;
                for p in 0..num_panels {
                    let panel = &data[p * panel_stride..(p + 1) * panel_stride];
                    for (c, s) in sq.iter_mut().enumerate() {
                        let row = &panel[c * PANEL_W..(c + 1) * PANEL_W];
                        *s += dense_dot_dense_simd(row, row);
                    }
                }
                for s in &mut sq {
                    *s = s.sqrt();
                }
                sq
            }
            PackedColumnPanels::Bf16 {
                data,
                in_features,
                out_features,
            } => {
                let mut sq = vec![0.0f32; *in_features];
                let num_panels = out_features.div_ceil(PANEL_W);
                let panel_stride = *in_features * PANEL_W;
                for p in 0..num_panels {
                    let panel = &data[p * panel_stride..(p + 1) * panel_stride];
                    for (c, s) in sq.iter_mut().enumerate() {
                        let row = &panel[c * PANEL_W..(c + 1) * PANEL_W];
                        *s += klearu_accel::bf16::bf16_dot_bf16_simd(row, row);
                    }
                }
                for s in &mut sq {
                    *s = s.sqrt();
                }
                sq
            }
            PackedColumnPanels::E8(panels) => panels.col_l2_norms(),
        }
    }
}

/// Bias-free linear layer supporting both FP32 (`ContiguousWeightStore`) and
/// native BF16 (`ContiguousBf16WeightStore`) storage, batched BLAS GEMM prefill,
/// and lazily-transposed SIMD AXPY sparse projections.
///
/// Weight layout: `[out_features × in_features]` (row-major, each row is one output neuron).
/// When loaded from a BF16 safetensors checkpoint, `weights_bf16` holds the compact
/// 2-byte weights and `weights` is left empty (0 bytes allocated) for an instant
/// 2× RAM and memory-bandwidth reduction.
pub struct Linear {
    /// FP32 weight store `[out_features × in_features]` (0-row sentinel when BF16/E8-backed).
    pub weights: ContiguousWeightStore,
    /// Native BF16 weight store `[out_features × in_features]` (2× smaller than FP32).
    pub weights_bf16: Option<ContiguousBf16WeightStore>,
    /// Native Hadamard + $E_8$ lattice quantized weight store (`5×–7×` smaller than BF16).
    pub weights_e8: Option<ContiguousE8WeightStore>,
    /// Native Hadamard + Leech $\Lambda_{24}$ lattice quantized weight store (`6×–9.6×` smaller than BF16).
    pub weights_leech: Option<ContiguousLeechWeightStore>,
    /// Optional Compact WY orthogonal input pre-conditioner $Q = I - Y T Y^T$
    /// (stored weights are $W' = W Q$; forward applies $X' = X Q$ so $(XQ)(WQ)^T = X W^T$).
    pub input_wy: Option<CompactWy>,
    /// Pre-quantized weights for Q32.32 MPC: each f32 weight → `(w as f64 * 2^32).round() as i64`.
    /// Layout mirrors `weights` (same stride). Call `sync_q32()` after modifying weights.
    pub weights_q32: Vec<i64>,
    /// Lazily-built cache-line-tiled transposed column panels `[num_panels][in_features][64]`.
    weights_t: OnceLock<PackedColumnPanels>,
    /// Lazily-computed column L2 norms `||W[:, i]||_2` (`len = in_features`).
    col_norms: OnceLock<Vec<f32>>,
    in_features: usize,
    out_features: usize,
}

impl Linear {
    /// Minimum total MACs (out × in) before switching to rayon parallelism.
    #[cfg(feature = "parallel")]
    const PARALLEL_THRESHOLD: usize = 131_072;

    /// Allocate a zero-initialized FP32 linear layer `[out_features × in_features]`.
    pub fn new(in_features: usize, out_features: usize) -> Self {
        let store = ContiguousWeightStore::new(out_features, in_features);
        Self {
            weights: store,
            weights_bf16: None,
            weights_e8: None,
            weights_leech: None,
            input_wy: None,
            weights_q32: Vec::new(),
            weights_t: OnceLock::new(),
            col_norms: OnceLock::new(),
            in_features,
            out_features,
        }
    }

    /// Create an empty placeholder linear layer (0 bytes allocated) for weight
    /// loaders that will immediately populate either FP32, BF16, or E8 storage
    /// without peak-allocating an FP32 buffer first.
    pub(crate) fn new_placeholder(in_features: usize, out_features: usize) -> Self {
        Self {
            weights: ContiguousWeightStore::new(0, 0),
            weights_bf16: None,
            weights_e8: None,
            weights_leech: None,
            input_wy: None,
            weights_q32: Vec::new(),
            weights_t: OnceLock::new(),
            col_norms: OnceLock::new(),
            in_features,
            out_features,
        }
    }

    /// Construct a `Linear` layer directly from an FP32 `ContiguousWeightStore`.
    pub fn from_f32(store: ContiguousWeightStore) -> Self {
        let out_features = store.num_neurons();
        let in_features = store.neuron_dim();
        Self {
            weights: store,
            weights_bf16: None,
            weights_e8: None,
            weights_leech: None,
            input_wy: None,
            weights_q32: Vec::new(),
            weights_t: OnceLock::new(),
            col_norms: OnceLock::new(),
            in_features,
            out_features,
        }
    }

    /// Construct a `Linear` layer directly from a native BF16 `ContiguousBf16WeightStore`.
    pub fn from_bf16(store: ContiguousBf16WeightStore) -> Self {
        let out_features = store.num_rows();
        let in_features = store.row_dim();
        Self {
            weights: ContiguousWeightStore::new(0, 0),
            weights_bf16: Some(store),
            weights_e8: None,
            weights_leech: None,
            input_wy: None,
            weights_q32: Vec::new(),
            weights_t: OnceLock::new(),
            col_norms: OnceLock::new(),
            in_features,
            out_features,
        }
    }

    /// Construct a `Linear` layer directly from a Hadamard + $E_8$ quantized weight store.
    pub fn from_e8(store: ContiguousE8WeightStore) -> Self {
        let out_features = store.num_rows();
        let in_features = store.row_dim();
        Self {
            weights: ContiguousWeightStore::new(0, 0),
            weights_bf16: None,
            weights_e8: Some(store),
            weights_leech: None,
            input_wy: None,
            weights_q32: Vec::new(),
            weights_t: OnceLock::new(),
            col_norms: OnceLock::new(),
            in_features,
            out_features,
        }
    }

    /// Construct a `Linear` layer directly from a Hadamard + Leech $\Lambda_{24}$ quantized store.
    pub fn from_leech(store: ContiguousLeechWeightStore) -> Self {
        let out_features = store.num_rows();
        let in_features = store.row_dim();
        Self {
            weights: ContiguousWeightStore::new(0, 0),
            weights_bf16: None,
            weights_e8: None,
            weights_leech: Some(store),
            input_wy: None,
            weights_q32: Vec::new(),
            weights_t: OnceLock::new(),
            col_norms: OnceLock::new(),
            in_features,
            out_features,
        }
    }

    /// Replace weights with an FP32 store (dropping any BF16/E8/Leech store, WY rotation, and cached transpose/norms).
    pub fn set_f32(&mut self, store: ContiguousWeightStore) {
        assert_eq!(store.num_neurons(), self.out_features);
        assert_eq!(store.neuron_dim(), self.in_features);
        self.weights = store;
        self.weights_bf16 = None;
        self.weights_e8 = None;
        self.weights_leech = None;
        self.input_wy = None;
        self.invalidate_caches();
    }

    /// Replace weights with a native BF16 store (freeing any FP32/E8/Leech buffer, WY rotation, and cached transpose/norms).
    pub fn set_bf16(&mut self, store: ContiguousBf16WeightStore) {
        assert_eq!(store.num_rows(), self.out_features);
        assert_eq!(store.row_dim(), self.in_features);
        self.weights = ContiguousWeightStore::new(0, 0);
        self.weights_bf16 = Some(store);
        self.weights_e8 = None;
        self.weights_leech = None;
        self.input_wy = None;
        self.invalidate_caches();
    }

    /// Replace weights with a Hadamard + $E_8$ quantized store (freeing FP32/BF16/Leech buffers and WY rotation).
    pub fn set_e8(&mut self, store: ContiguousE8WeightStore) {
        assert_eq!(store.num_rows(), self.out_features);
        assert_eq!(store.row_dim(), self.in_features);
        self.weights = ContiguousWeightStore::new(0, 0);
        self.weights_bf16 = None;
        self.weights_e8 = Some(store);
        self.weights_leech = None;
        self.input_wy = None;
        self.invalidate_caches();
    }

    /// Replace weights with a Hadamard + Leech $\Lambda_{24}$ quantized store (`6×–9.6×` smaller than BF16).
    pub fn set_leech(&mut self, store: ContiguousLeechWeightStore) {
        assert_eq!(store.num_rows(), self.out_features);
        assert_eq!(store.row_dim(), self.in_features);
        self.weights = ContiguousWeightStore::new(0, 0);
        self.weights_bf16 = None;
        self.weights_e8 = None;
        self.weights_leech = Some(store);
        self.input_wy = None;
        self.invalidate_caches();
    }

    /// Fit a rank-`rank` Compact WY orthogonal outlier pre-conditioner $Q = I - Y T Y^T$ on
    /// the layer's weights, rotate the weights in-place ($W' = W Q$), and store $Q$ in
    /// `self.input_wy` so forward passes apply $X' = X Q$ ($(XQ)(WQ)^T = X W^T$ identically).
    ///
    /// Preserves the active storage format (FP32, BF16, E8, or Leech) and re-packs
    /// `weights_t` if transposed panels were already materialized.
    pub fn apply_wy_precondition(&mut self, rank: usize) {
        if rank == 0 || self.is_unpopulated() || self.in_features <= 1 {
            return;
        }
        let out_f = self.out_features;
        let in_f = self.in_features;

        let mut w_f32 = self.to_f32_row_major();
        if let Some(prev_wy) = self.input_wy.take() {
            let mut w_orig = vec![0.0f32; out_f * in_f];
            prev_wy.apply(&w_f32, out_f, &mut w_orig);
            w_f32 = w_orig;
        }

        let had_transposed = self.weights_t.get().is_some();
        let had_q32 = !self.weights_q32.is_empty();

        if let Some(ref leech) = self.weights_leech {
            let bits = leech.bits();
            let hadamard = leech.hadamard();
            let (w_rot, wy) = fit_wy_for_hadamard(&w_f32, out_f, in_f, rank, hadamard);
            let Some(wy) = wy else {
                return;
            };
            let store =
                ContiguousLeechWeightStore::from_f32_row_major(out_f, in_f, &w_rot, bits, hadamard);
            self.set_leech(store);
            self.input_wy = Some(wy);
        } else if let Some(ref e8) = self.weights_e8 {
            let bits = e8.bits();
            let hadamard = e8.hadamard();
            let (w_rot, wy) = fit_wy_for_hadamard(&w_f32, out_f, in_f, rank, hadamard);
            let Some(wy) = wy else {
                return;
            };
            let store =
                ContiguousE8WeightStore::from_f32_row_major(out_f, in_f, &w_rot, bits, hadamard);
            self.set_e8(store);
            self.input_wy = Some(wy);
            if hadamard == HadamardMode::Left {
                let panels = PackedE8ColumnPanels::from_f32_row_major(
                    out_f,
                    in_f,
                    &w_rot,
                    bits,
                    HadamardMode::Left,
                );
                let _ = self.weights_t.set(PackedColumnPanels::E8(panels));
            }
        } else {
            let (w_rot, wy) = fit_wy_for_hadamard(&w_f32, out_f, in_f, rank, HadamardMode::None);
            let Some(wy) = wy else {
                return;
            };
            if self.weights_bf16.is_some() {
                let store = ContiguousBf16WeightStore::from_f32_row_major(out_f, in_f, &w_rot);
                self.set_bf16(store);
            } else {
                let store = ContiguousWeightStore::from_row_major(out_f, in_f, &w_rot);
                self.set_f32(store);
            }
            self.input_wy = Some(wy);
        }

        if had_transposed {
            self.prepare_transposed();
        }
        if had_q32 {
            self.sync_q32();
        }
    }

    /// Quantize this layer in-place into Hadamard + zero-LUT Leech $\Lambda_{24}$ lattice storage,
    /// optionally fitting and applying a rank-`wy_rank` Compact WY outlier pre-conditioner
    /// ($W' = W Q$) BEFORE Hadamard + Leech quantization.
    ///
    /// When `hadamard` includes a right-side block FWHT (`HadamardMode::Right` / `Both`),
    /// fits WY on $W H_R^T$ and conjugates by $H_R$ ($\tilde{Q} = H_R Q_{\text{WY}} H_R$) so
    /// block-FWHT never collapses WY's flat Walsh/DCT targets back into coordinate spikes.
    ///
    /// When `wy_rank == 0`, preserves any existing `self.input_wy` if already applied.
    pub fn quantize_to_leech_with_wy(
        &mut self,
        bits: LeechBits,
        hadamard: HadamardMode,
        wy_rank: usize,
    ) {
        if self.is_unpopulated() {
            return;
        }
        let out_f = self.out_features;
        let in_f = self.in_features;

        if wy_rank == 0 {
            if let Some(ref leech) = self.weights_leech {
                if leech.bits() == bits && leech.hadamard() == hadamard {
                    return;
                }
            }
            let flat = self.to_f32_row_major();
            let existing_wy = self.input_wy.take();
            if let Some(prev_wy) = existing_wy {
                if hadamard.has_right()
                    && choose_hadamard_block_size(in_f, DEFAULT_HADAMARD_BLOCK) > 1
                {
                    let mut w_orig = vec![0.0f32; out_f * in_f];
                    prev_wy.apply(&flat, out_f, &mut w_orig);
                    let (w_for_quant, new_wy) =
                        fit_wy_for_hadamard(&w_orig, out_f, in_f, prev_wy.k, hadamard);
                    let store = ContiguousLeechWeightStore::from_f32_row_major(
                        out_f,
                        in_f,
                        &w_for_quant,
                        bits,
                        hadamard,
                    );
                    self.set_leech(store);
                    self.input_wy = new_wy;
                    return;
                }
                let store = ContiguousLeechWeightStore::from_f32_row_major(
                    out_f, in_f, &flat, bits, hadamard,
                );
                self.set_leech(store);
                self.input_wy = Some(prev_wy);
                return;
            }
            let store = ContiguousLeechWeightStore::from_f32_row_major(
                out_f, in_f, &flat, bits, hadamard,
            );
            self.set_leech(store);
            return;
        }

        let mut w_f32 = self.to_f32_row_major();
        if let Some(prev_wy) = self.input_wy.take() {
            let mut w_orig = vec![0.0f32; out_f * in_f];
            prev_wy.apply(&w_f32, out_f, &mut w_orig);
            w_f32 = w_orig;
        }

        let (w_for_quant, new_wy) =
            fit_wy_for_hadamard(&w_f32, out_f, in_f, wy_rank, hadamard);

        let store = ContiguousLeechWeightStore::from_f32_row_major(
            out_f,
            in_f,
            &w_for_quant,
            bits,
            hadamard,
        );
        self.set_leech(store);
        self.input_wy = new_wy;
    }

    /// Quantize this layer in-place into Hadamard + zero-LUT Leech $\Lambda_{24}$ lattice storage
    /// (`LeechBits::Bit1_5` = `1.667 bpw`, `9.60×` smaller than BF16;
    /// `LeechBits::Bit2_5` = `2.667 bpw`, `6.00×` smaller than BF16).
    pub fn quantize_to_leech(&mut self, bits: LeechBits, hadamard: HadamardMode) {
        self.quantize_to_leech_with_wy(bits, hadamard, 0);
    }

    /// Quantize this layer in-place into Hadamard + $E_8$ lattice storage, optionally fitting
    /// and applying a rank-`wy_rank` Compact WY outlier pre-conditioner ($W' = W Q$) BEFORE
    /// Hadamard + $E_8$ quantization.
    ///
    /// When `hadamard` includes a right-side block FWHT (`HadamardMode::Right` / `Both`),
    /// fits WY on $W H_R^T$ and conjugates by $H_R$ ($\tilde{Q} = H_R Q_{\text{WY}} H_R$) so
    /// block-FWHT stacks cleanly with WY instead of cancelling it.
    ///
    /// When `wy_rank == 0`, preserves any existing `self.input_wy` if already applied.
    pub fn quantize_to_e8_with_wy(
        &mut self,
        bits: E8Bits,
        hadamard: HadamardMode,
        wy_rank: usize,
    ) {
        if self.is_unpopulated() {
            return;
        }
        let out_f = self.out_features;
        let in_f = self.in_features;

        if wy_rank == 0 {
            if let Some(ref e8) = self.weights_e8 {
                if e8.bits() == bits && e8.hadamard() == hadamard {
                    return;
                }
            }
            let flat = self.to_f32_row_major();
            let existing_wy = self.input_wy.take();
            let (w_for_quant, final_wy) = if let Some(prev_wy) = existing_wy {
                if hadamard.has_right()
                    && choose_hadamard_block_size(in_f, DEFAULT_HADAMARD_BLOCK) > 1
                {
                    let mut w_orig = vec![0.0f32; out_f * in_f];
                    prev_wy.apply(&flat, out_f, &mut w_orig);
                    fit_wy_for_hadamard(&w_orig, out_f, in_f, prev_wy.k, hadamard)
                } else {
                    (flat, Some(prev_wy))
                }
            } else {
                (flat, None)
            };
            let store = ContiguousE8WeightStore::from_f32_row_major(
                out_f,
                in_f,
                &w_for_quant,
                bits,
                hadamard,
            );
            self.set_e8(store);
            self.input_wy = final_wy;
            if hadamard == HadamardMode::Left {
                let panels = PackedE8ColumnPanels::from_f32_row_major(
                    out_f,
                    in_f,
                    &w_for_quant,
                    bits,
                    HadamardMode::Left,
                );
                let _ = self.weights_t.set(PackedColumnPanels::E8(panels));
            }
            return;
        }

        let mut w_f32 = self.to_f32_row_major();
        if let Some(prev_wy) = self.input_wy.take() {
            let mut w_orig = vec![0.0f32; out_f * in_f];
            prev_wy.apply(&w_f32, out_f, &mut w_orig);
            w_f32 = w_orig;
        }

        let (w_for_quant, new_wy) =
            fit_wy_for_hadamard(&w_f32, out_f, in_f, wy_rank, hadamard);

        let store = ContiguousE8WeightStore::from_f32_row_major(
            out_f,
            in_f,
            &w_for_quant,
            bits,
            hadamard,
        );
        self.set_e8(store);
        self.input_wy = new_wy;
        if hadamard == HadamardMode::Left {
            let panels = PackedE8ColumnPanels::from_f32_row_major(
                out_f,
                in_f,
                &w_for_quant,
                bits,
                HadamardMode::Left,
            );
            let _ = self.weights_t.set(PackedColumnPanels::E8(panels));
        }
    }

    /// Quantize this layer in-place from FP32 or BF16 into Hadamard + $E_8$ lattice storage,
    /// immediately freeing the larger FP32/BF16 buffer (`5×–14×` RAM reduction).
    ///
    /// When `hadamard == HadamardMode::Left` (the `down_proj` CATS layout), also caches
    /// single-pass [`PackedE8ColumnPanels`] directly from the unquantized source weights so
    /// sparse CATS/TEAL accumulation avoids double quantization error.
    pub fn quantize_to_e8(&mut self, bits: E8Bits, hadamard: HadamardMode) {
        self.quantize_to_e8_with_wy(bits, hadamard, 0);
    }

    /// Load native BF16 little-endian bytes `[out_features × in_features]` directly
    /// without upcasting to FP32.
    pub fn load_bf16_le_bytes(&mut self, bytes: &[u8]) {
        let store =
            ContiguousBf16WeightStore::from_bf16_le_bytes(self.out_features, self.in_features, bytes);
        self.set_bf16(store);
    }

    /// Returns `true` if weights are stored natively in BF16.
    #[inline]
    pub fn is_bf16(&self) -> bool {
        self.weights_bf16.is_some()
    }

    /// Returns `true` if weights are stored in Hadamard + $E_8$ lattice format.
    #[inline]
    pub fn is_e8(&self) -> bool {
        self.weights_e8.is_some()
    }

    /// Returns `true` if weights are stored in Hadamard + Leech $\Lambda_{24}$ lattice format.
    #[inline]
    pub fn is_leech(&self) -> bool {
        self.weights_leech.is_some()
    }

    /// Returns `true` if a Compact WY input pre-conditioner is attached to this layer.
    #[inline]
    pub fn has_wy(&self) -> bool {
        self.input_wy.is_some()
    }

    /// Active primary weight storage size in bytes (including any Compact WY pre-conditioner,
    /// excluding optional lazy transpose cache).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        let weight_bytes = if let Some(ref leech) = self.weights_leech {
            leech.memory_bytes()
        } else if let Some(ref e8) = self.weights_e8 {
            e8.memory_bytes()
        } else if let Some(ref bf) = self.weights_bf16 {
            bf.num_rows() * bf.stride() * 2
        } else {
            self.weights.as_raw_slice().len() * 4
        };
        let wy_bytes = self
            .input_wy
            .as_ref()
            .map_or(0, |wy| (wy.y.len() + wy.t.len()) * std::mem::size_of::<f32>());
        weight_bytes + wy_bytes
    }

    /// Returns `true` if neither FP32, BF16, E8, nor Leech storage has been populated yet.
    #[inline]
    fn is_unpopulated(&self) -> bool {
        self.weights_leech.is_none()
            && self.weights_e8.is_none()
            && self.weights_bf16.is_none()
            && self.weights.num_neurons() != self.out_features
    }

    /// Materialize FP32 weights from BF16, E8, or Leech storage (no-op if already FP32).
    pub fn materialize_f32(&mut self) {
        if let Some(leech) = self.weights_leech.take() {
            let flat = leech.to_f32_row_major();
            self.weights = ContiguousWeightStore::from_row_major(
                self.out_features,
                self.in_features,
                &flat,
            );
            self.invalidate_caches();
        } else if let Some(e8) = self.weights_e8.take() {
            let flat = e8.to_f32_row_major();
            self.weights = ContiguousWeightStore::from_row_major(
                self.out_features,
                self.in_features,
                &flat,
            );
            self.invalidate_caches();
        } else if let Some(bf) = self.weights_bf16.take() {
            let flat = bf.to_f32_row_major();
            self.weights = ContiguousWeightStore::from_row_major(
                self.out_features,
                self.in_features,
                &flat,
            );
            self.invalidate_caches();
        } else if self.weights.num_neurons() != self.out_features {
            self.weights = ContiguousWeightStore::new(self.out_features, self.in_features);
            self.invalidate_caches();
        }
    }

    /// Extract a flat row-major FP32 copy `[out_features × in_features]` regardless of backing storage.
    pub fn to_f32_row_major(&self) -> Vec<f32> {
        if let Some(ref leech) = self.weights_leech {
            leech.to_f32_row_major()
        } else if let Some(ref e8) = self.weights_e8 {
            e8.to_f32_row_major()
        } else if let Some(ref bf) = self.weights_bf16 {
            bf.to_f32_row_major()
        } else if self.weights.num_neurons() == self.out_features {
            let mut out = vec![0.0f32; self.out_features * self.in_features];
            for r in 0..self.out_features {
                out[r * self.in_features..(r + 1) * self.in_features]
                    .copy_from_slice(self.weights.get_weights(r));
            }
            out
        } else {
            vec![0.0f32; self.out_features * self.in_features]
        }
    }

    /// Clear lazily cached transposed weights and column L2 norms (call if mutating
    /// `self.weights` directly after already invoking sparse/CATS operations).
    pub fn invalidate_caches(&mut self) {
        self.weights_t = OnceLock::new();
        self.col_norms = OnceLock::new();
    }

    /// Eagerly precompute transposed weights and column L2 norms (avoids first-token
    /// latency when sparse MLP or TEAL is enabled).
    pub fn prepare_transposed(&self) {
        if !self.is_unpopulated() {
            let _ = self.transposed();
            let _ = self.col_l2_norms();
        }
    }

    /// Count `(nonzero_elements, total_logical_elements)` across active weight storage.
    pub fn nonzero_counts(&self) -> (usize, usize) {
        let total = self.out_features * self.in_features;
        if let Some(ref e8) = self.weights_e8 {
            let flat = e8.to_f32_row_major();
            let nz = flat.iter().filter(|&&v| v != 0.0).count();
            (nz, total)
        } else if let Some(ref bf) = self.weights_bf16 {
            let mut nz = 0usize;
            for r in 0..self.out_features {
                nz += bf.row(r).iter().filter(|v| v.to_f32() != 0.0).count();
            }
            (nz, total)
        } else if self.weights.num_neurons() == self.out_features {
            let mut nz = 0usize;
            for r in 0..self.out_features {
                nz += self
                    .weights
                    .get_weights(r)
                    .iter()
                    .filter(|&&v| v != 0.0)
                    .count();
            }
            (nz, total)
        } else {
            (0, total)
        }
    }

    /// Synchronize `weights_q32` from current weights (supports both FP32 and BF16).
    /// Must be called after modifying weights and before MPC inference.
    /// No-op on WASM (q32 computed on-the-fly instead).
    pub fn sync_q32(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(ref bf) = self.weights_bf16 {
                let stride = ContiguousWeightStore::new(1, self.in_features).stride();
                self.weights_q32.clear();
                self.weights_q32.resize(self.out_features * stride, 0);
                for r in 0..self.out_features {
                    let row = bf.row(r);
                    let dst = &mut self.weights_q32[r * stride..r * stride + self.in_features];
                    for (d, s) in dst.iter_mut().zip(row.iter()) {
                        *d = (s.to_f32() as f64 * 4294967296.0).round() as i64;
                    }
                }
            } else {
                let raw = self.weights.as_raw_slice();
                self.weights_q32.resize(raw.len(), 0);
                for (dst, &src) in self.weights_q32.iter_mut().zip(raw.iter()) {
                    *dst = (src as f64 * 4294967296.0).round() as i64;
                }
            }
        }
    }

    /// Get Q32.32 pre-quantized weights. Returns cached weights on native,
    /// computes on-the-fly on WASM (slower but saves ~2× memory).
    pub fn q32_weights(&self) -> std::borrow::Cow<'_, [i64]> {
        if !self.weights_q32.is_empty() {
            std::borrow::Cow::Borrowed(&self.weights_q32)
        } else if let Some(ref bf) = self.weights_bf16 {
            let stride = ContiguousWeightStore::new(1, self.in_features).stride();
            let mut q32 = vec![0i64; self.out_features * stride];
            for r in 0..self.out_features {
                let row = bf.row(r);
                let dst = &mut q32[r * stride..r * stride + self.in_features];
                for (d, s) in dst.iter_mut().zip(row.iter()) {
                    *d = (s.to_f32() as f64 * 4294967296.0).round() as i64;
                }
            }
            std::borrow::Cow::Owned(q32)
        } else {
            let raw = self.weights.as_raw_slice();
            let q32: Vec<i64> = raw
                .iter()
                .map(|&v| (v as f64 * 4294967296.0).round() as i64)
                .collect();
            std::borrow::Cow::Owned(q32)
        }
    }

    #[inline]
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    #[inline]
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Return (lazily initializing if needed) the cache-line-tiled transposed column panels.
    fn transposed(&self) -> &PackedColumnPanels {
        self.weights_t.get_or_init(|| {
            if let Some(ref leech) = self.weights_leech {
                let flat = leech.to_f32_row_major();
                let store = ContiguousWeightStore::from_row_major(
                    self.out_features,
                    self.in_features,
                    &flat,
                );
                PackedColumnPanels::from_f32(&store)
            } else if let Some(ref e8) = self.weights_e8 {
                PackedColumnPanels::E8(e8.to_packed_column_panels())
            } else if let Some(ref bf) = self.weights_bf16 {
                PackedColumnPanels::from_bf16(bf)
            } else if self.weights.num_neurons() == self.out_features {
                PackedColumnPanels::from_f32(&self.weights)
            } else {
                PackedColumnPanels::zeros_f32(self.in_features, self.out_features)
            }
        })
    }

    /// Return (lazily initializing if needed) the L2 norm of each column `||W[:, i]||_2`
    /// (`len == in_features`).
    pub fn col_l2_norms(&self) -> &[f32] {
        self.col_norms.get_or_init(|| {
            if let Some(wt) = self.weights_t.get() {
                return wt.col_l2_norms();
            }
            if let Some(ref leech) = self.weights_leech {
                let full = leech.to_f32_row_major();
                let mut sq = vec![0.0f32; self.in_features];
                for r in 0..self.out_features {
                    let row = &full[r * self.in_features..(r + 1) * self.in_features];
                    for (acc, &v) in sq.iter_mut().zip(row.iter()) {
                        *acc += v * v;
                    }
                }
                for v in &mut sq {
                    *v = v.sqrt();
                }
                sq
            } else if let Some(ref e8) = self.weights_e8 {
                e8.col_l2_norms()
            } else if let Some(ref bf) = self.weights_bf16 {
                let mut sq = vec![0.0f32; self.in_features];
                for r in 0..self.out_features {
                    let row = bf.row(r);
                    for (acc, w) in sq.iter_mut().zip(row.iter()) {
                        let f = w.to_f32();
                        *acc += f * f;
                    }
                }
                for v in &mut sq {
                    *v = v.sqrt();
                }
                sq
            } else if self.weights.num_neurons() == self.out_features {
                self.weights.col_l2_norms()
            } else {
                vec![0.0; self.in_features]
            }
        })
    }

    /// Compute the dot product of a single output row with `input` (supports FP32, BF16, E8, and Leech).
    #[inline]
    pub fn dot_row(&self, row: usize, input: &[f32]) -> f32 {
        debug_assert_eq!(input.len(), self.in_features);
        let mut x_wy_buf;
        let input: &[f32] = if let Some(ref wy) = self.input_wy {
            x_wy_buf = vec![0.0f32; self.in_features];
            wy.apply_inverse(input, 1, &mut x_wy_buf);
            &x_wy_buf
        } else {
            input
        };
        if let Some(ref leech) = self.weights_leech {
            if leech.left_block() > 1 {
                let mut full_out = vec![0.0f32; self.out_features];
                self.forward_raw(input, &mut full_out);
                return full_out[row];
            }
            if leech.right_block() > 1 {
                let mut x_rot = input.to_vec();
                fwht_block_inplace(&mut x_rot, leech.right_block());
                leech.dot_rotated_row(row, &x_rot)
            } else {
                leech.dot_rotated_row(row, input)
            }
        } else if let Some(ref e8) = self.weights_e8 {
            if e8.left_block() > 1 {
                let mut full_out = vec![0.0f32; self.out_features];
                self.forward_raw(input, &mut full_out);
                return full_out[row];
            }
            if e8.right_block() > 1 {
                let mut x_rot = input.to_vec();
                fwht_block_inplace(&mut x_rot, e8.right_block());
                e8.dot_rotated_row(row, &x_rot)
            } else {
                e8.dot_rotated_row(row, input)
            }
        } else if let Some(ref bf) = self.weights_bf16 {
            bf16_dot_f32_simd(bf.row(row), input)
        } else if self.weights.num_neurons() == self.out_features {
            dense_dot_dense_simd(self.weights.get_weights(row), input)
        } else {
            0.0
        }
    }

    /// Dense forward: `output[i] = dot(weights[i], input)` for all output neurons.
    /// Uses 4-row tiled SIMD GEMV (FP32), SIMD BF16 dot (BF16), or zero-LUT fused
    /// Hadamard + $E_8$/Leech lattice SIMD dot, auto-parallelized with rayon.
    pub fn forward(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_features);
        debug_assert!(output.len() >= self.out_features);
        if self.out_features == 0 {
            return;
        }
        if let Some(ref wy) = self.input_wy {
            let mut x_wy = vec![0.0f32; self.in_features];
            wy.apply_inverse(input, 1, &mut x_wy);
            self.forward_raw(&x_wy, output);
        } else {
            self.forward_raw(input, output);
        }
    }

    /// Dense forward assuming any `input_wy` rotation has already been applied to `input`.
    fn forward_raw(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_features);
        debug_assert!(output.len() >= self.out_features);
        let out_f = self.out_features;
        if out_f == 0 {
            return;
        }
        let out = &mut output[..out_f];

        if let Some(ref leech) = self.weights_leech {
            let mut x_rot_buf;
            let x_eff: &[f32] = if leech.right_block() > 1 {
                x_rot_buf = input.to_vec();
                fwht_block_inplace(&mut x_rot_buf, leech.right_block());
                &x_rot_buf
            } else {
                input
            };
            #[cfg(feature = "parallel")]
            if out_f * self.in_features >= Self::PARALLEL_THRESHOLD {
                out.par_chunks_mut(64)
                    .enumerate()
                    .for_each(|(chunk_idx, chunk)| {
                        let base = chunk_idx * 64;
                        let quads = chunk.len() / 4;
                        for q in 0..quads {
                            let dots = leech.dot_rotated_4rows(base + q * 4, x_eff);
                            chunk[q * 4] = dots[0];
                            chunk[q * 4 + 1] = dots[1];
                            chunk[q * 4 + 2] = dots[2];
                            chunk[q * 4 + 3] = dots[3];
                        }
                        for local in (quads * 4)..chunk.len() {
                            chunk[local] = leech.dot_rotated_row(base + local, x_eff);
                        }
                    });
            } else {
                let quads = out_f / 4;
                for q in 0..quads {
                    let r = q * 4;
                    let dots = leech.dot_rotated_4rows(r, x_eff);
                    out[r] = dots[0];
                    out[r + 1] = dots[1];
                    out[r + 2] = dots[2];
                    out[r + 3] = dots[3];
                }
                for r in (quads * 4)..out_f {
                    out[r] = leech.dot_rotated_row(r, x_eff);
                }
            }
            #[cfg(not(feature = "parallel"))]
            {
                let quads = out_f / 4;
                for q in 0..quads {
                    let r = q * 4;
                    let dots = leech.dot_rotated_4rows(r, x_eff);
                    out[r] = dots[0];
                    out[r + 1] = dots[1];
                    out[r + 2] = dots[2];
                    out[r + 3] = dots[3];
                }
                for r in (quads * 4)..out_f {
                    out[r] = leech.dot_rotated_row(r, x_eff);
                }
            }
            if leech.left_block() > 1 {
                fwht_block_inplace(out, leech.left_block());
            }
            return;
        }

        if let Some(ref e8) = self.weights_e8 {
            let mut x_rot_buf;
            let x_eff: &[f32] = if e8.right_block() > 1 {
                x_rot_buf = input.to_vec();
                fwht_block_inplace(&mut x_rot_buf, e8.right_block());
                &x_rot_buf
            } else {
                input
            };
            let prepared = PreparedE8Input::from_rotated(x_eff);
            #[cfg(feature = "parallel")]
            if out_f * self.in_features >= Self::PARALLEL_THRESHOLD {
                out.par_chunks_mut(64)
                    .enumerate()
                    .for_each(|(chunk_idx, chunk)| {
                        let base = chunk_idx * 64;
                        let len = chunk.len();
                        let quads = len / 4;
                        for q in 0..quads {
                            let dots = e8.dot_prepared_4rows(base + q * 4, &prepared);
                            chunk[q * 4] = dots[0];
                            chunk[q * 4 + 1] = dots[1];
                            chunk[q * 4 + 2] = dots[2];
                            chunk[q * 4 + 3] = dots[3];
                        }
                        for local in (quads * 4)..len {
                            chunk[local] = e8.dot_prepared_row(base + local, &prepared);
                        }
                    });
            } else {
                let quads = out_f / 4;
                for q in 0..quads {
                    let r = q * 4;
                    let dots = e8.dot_prepared_4rows(r, &prepared);
                    out[r] = dots[0];
                    out[r + 1] = dots[1];
                    out[r + 2] = dots[2];
                    out[r + 3] = dots[3];
                }
                for r in (quads * 4)..out_f {
                    out[r] = e8.dot_prepared_row(r, &prepared);
                }
            }
            #[cfg(not(feature = "parallel"))]
            {
                let quads = out_f / 4;
                for q in 0..quads {
                    let r = q * 4;
                    let dots = e8.dot_prepared_4rows(r, &prepared);
                    out[r] = dots[0];
                    out[r + 1] = dots[1];
                    out[r + 2] = dots[2];
                    out[r + 3] = dots[3];
                }
                for r in (quads * 4)..out_f {
                    out[r] = e8.dot_prepared_row(r, &prepared);
                }
            }
            if e8.left_block() > 1 {
                fwht_block_inplace(out, e8.left_block());
            }
            return;
        }

        if let Some(ref bf) = self.weights_bf16 {
            #[cfg(feature = "parallel")]
            if out_f * self.in_features >= Self::PARALLEL_THRESHOLD {
                out.par_chunks_mut(64)
                    .enumerate()
                    .for_each(|(chunk_idx, chunk)| {
                        let base = chunk_idx * 64;
                        for (local, o) in chunk.iter_mut().enumerate() {
                            *o = bf16_dot_f32_simd(bf.row(base + local), input);
                        }
                    });
                return;
            }
            for (r, o) in out.iter_mut().enumerate() {
                *o = bf16_dot_f32_simd(bf.row(r), input);
            }
            return;
        }

        if self.weights.num_neurons() != out_f {
            out.fill(0.0);
            return;
        }

        #[cfg(feature = "parallel")]
        if out_f * self.in_features >= Self::PARALLEL_THRESHOLD {
            let weights = &self.weights;
            out.par_chunks_mut(64)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * 64;
                    let len = chunk.len();
                    let quads = len / 4;
                    for q in 0..quads {
                        let r = base + q * 4;
                        let dots = gemv_4rows_simd(
                            weights.get_weights(r),
                            weights.get_weights(r + 1),
                            weights.get_weights(r + 2),
                            weights.get_weights(r + 3),
                            input,
                        );
                        chunk[q * 4] = dots[0];
                        chunk[q * 4 + 1] = dots[1];
                        chunk[q * 4 + 2] = dots[2];
                        chunk[q * 4 + 3] = dots[3];
                    }
                    for local in (quads * 4)..len {
                        chunk[local] = dense_dot_dense_simd(weights.get_weights(base + local), input);
                    }
                });
            return;
        }

        let quads = out_f / 4;
        for q in 0..quads {
            let r = q * 4;
            let dots = gemv_4rows_simd(
                self.weights.get_weights(r),
                self.weights.get_weights(r + 1),
                self.weights.get_weights(r + 2),
                self.weights.get_weights(r + 3),
                input,
            );
            out[r] = dots[0];
            out[r + 1] = dots[1];
            out[r + 2] = dots[2];
            out[r + 3] = dots[3];
        }
        for r in (quads * 4)..out_f {
            out[r] = dense_dot_dense_simd(self.weights.get_weights(r), input);
        }
    }

    /// Batched dense forward for prompt prefill: `out[seq_len, out_features] = x[seq_len, in_features] * W^T`.
    ///
    /// Uses `klearu_accel::blas::sgemm_nt` (Apple Accelerate AMX `cblas_sgemm` on macOS,
    /// tiled SIMD fallback elsewhere). For BF16 weights with `seq_len >= 8`, unpacks
    /// weights in L2-resident tiles of 256 rows before calling `sgemm_nt`.
    pub fn forward_batch(&self, x: &[f32], seq_len: usize, out: &mut [f32]) {
        let in_f = self.in_features;
        let out_f = self.out_features;
        debug_assert_eq!(x.len(), seq_len * in_f);
        debug_assert!(out.len() >= seq_len * out_f);

        if seq_len == 0 || out_f == 0 {
            return;
        }
        if seq_len == 1 {
            self.forward(x, out);
            return;
        }

        let mut x_wy_buf;
        let x: &[f32] = if let Some(ref wy) = self.input_wy {
            x_wy_buf = vec![0.0f32; seq_len * in_f];
            wy.apply_inverse(x, seq_len, &mut x_wy_buf);
            &x_wy_buf
        } else {
            x
        };

        if let Some(ref leech) = self.weights_leech {
            if seq_len >= 8 && in_f > 0 {
                let mut x_rot_buf;
                let x_eff: &[f32] = if leech.right_block() > 1 {
                    x_rot_buf = x.to_vec();
                    let rb = leech.right_block();
                    for s in 0..seq_len {
                        fwht_block_inplace(&mut x_rot_buf[s * in_f..(s + 1) * in_f], rb);
                    }
                    &x_rot_buf
                } else {
                    x
                };
                const ROW_TILE: usize = 256;
                let tile_cap = ROW_TILE.min(out_f);
                let mut tile_f32 = vec![0.0f32; tile_cap * in_f];
                let mut r0 = 0usize;
                while r0 < out_f {
                    let rows = (out_f - r0).min(ROW_TILE);
                    #[cfg(feature = "parallel")]
                    {
                        tile_f32[..rows * in_f]
                            .par_chunks_mut(in_f)
                            .enumerate()
                            .for_each(|(local, dst)| {
                                leech.dequantize_rotated_row(r0 + local, dst);
                            });
                    }
                    #[cfg(not(feature = "parallel"))]
                    for local in 0..rows {
                        leech.dequantize_rotated_row(
                            r0 + local,
                            &mut tile_f32[local * in_f..(local + 1) * in_f],
                        );
                    }
                    sgemm_nt(
                        seq_len,
                        rows,
                        in_f,
                        1.0,
                        x_eff,
                        in_f,
                        &tile_f32[..rows * in_f],
                        in_f,
                        0.0,
                        &mut out[r0..],
                        out_f,
                    );
                    r0 += rows;
                }
                if leech.left_block() > 1 {
                    let lb = leech.left_block();
                    for s in 0..seq_len {
                        fwht_block_inplace(&mut out[s * out_f..(s + 1) * out_f], lb);
                    }
                }
            } else {
                for s in 0..seq_len {
                    self.forward_raw(
                        &x[s * in_f..(s + 1) * in_f],
                        &mut out[s * out_f..(s + 1) * out_f],
                    );
                }
            }
            return;
        }

        if let Some(ref e8) = self.weights_e8 {
            if seq_len >= 8 && in_f > 0 {
                let mut x_rot_buf;
                let x_eff: &[f32] = if e8.right_block() > 1 {
                    x_rot_buf = x.to_vec();
                    let rb = e8.right_block();
                    for s in 0..seq_len {
                        fwht_block_inplace(&mut x_rot_buf[s * in_f..(s + 1) * in_f], rb);
                    }
                    &x_rot_buf
                } else {
                    x
                };
                const ROW_TILE: usize = 256;
                let tile_cap = ROW_TILE.min(out_f);
                let mut tile_f32 = vec![0.0f32; tile_cap * in_f];
                let mut r0 = 0usize;
                while r0 < out_f {
                    let rows = (out_f - r0).min(ROW_TILE);
                    #[cfg(feature = "parallel")]
                    {
                        tile_f32[..rows * in_f]
                            .par_chunks_mut(in_f)
                            .enumerate()
                            .for_each(|(local, dst)| {
                                e8.dequantize_rotated_row(r0 + local, dst);
                            });
                    }
                    #[cfg(not(feature = "parallel"))]
                    for local in 0..rows {
                        e8.dequantize_rotated_row(
                            r0 + local,
                            &mut tile_f32[local * in_f..(local + 1) * in_f],
                        );
                    }
                    sgemm_nt(
                        seq_len,
                        rows,
                        in_f,
                        1.0,
                        x_eff,
                        in_f,
                        &tile_f32[..rows * in_f],
                        in_f,
                        0.0,
                        &mut out[r0..],
                        out_f,
                    );
                    r0 += rows;
                }
                if e8.left_block() > 1 {
                    let lb = e8.left_block();
                    for s in 0..seq_len {
                        fwht_block_inplace(&mut out[s * out_f..(s + 1) * out_f], lb);
                    }
                }
            } else {
                for s in 0..seq_len {
                    self.forward_raw(
                        &x[s * in_f..(s + 1) * in_f],
                        &mut out[s * out_f..(s + 1) * out_f],
                    );
                }
            }
            return;
        }

        if let Some(ref bf) = self.weights_bf16 {
            if seq_len >= 8 && in_f > 0 {
                const ROW_TILE: usize = 256;
                let tile_cap = ROW_TILE.min(out_f);
                let mut tile_f32 = vec![0.0f32; tile_cap * in_f];
                let mut r0 = 0usize;
                while r0 < out_f {
                    let rows = (out_f - r0).min(ROW_TILE);
                    for local in 0..rows {
                        bf16_to_f32_slice(
                            bf.row(r0 + local),
                            &mut tile_f32[local * in_f..(local + 1) * in_f],
                        );
                    }
                    sgemm_nt(
                        seq_len,
                        rows,
                        in_f,
                        1.0,
                        x,
                        in_f,
                        &tile_f32[..rows * in_f],
                        in_f,
                        0.0,
                        &mut out[r0..],
                        out_f,
                    );
                    r0 += rows;
                }
            } else {
                for s in 0..seq_len {
                    self.forward_raw(
                        &x[s * in_f..(s + 1) * in_f],
                        &mut out[s * out_f..(s + 1) * out_f],
                    );
                }
            }
            return;
        }

        if self.weights.num_neurons() != out_f {
            out[..seq_len * out_f].fill(0.0);
            return;
        }

        sgemm_nt(
            seq_len,
            out_f,
            in_f,
            1.0,
            x,
            in_f,
            self.weights.as_raw_slice(),
            self.weights.stride(),
            0.0,
            out,
            out_f,
        );
    }

    /// Sparse output forward: only compute selected output row indices.
    pub fn forward_sparse(&self, input: &[f32], indices: &[usize], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_features);
        debug_assert!(output.len() >= indices.len());
        let k = indices.len();
        if k == 0 {
            return;
        }
        let out = &mut output[..k];

        let mut x_wy_buf;
        let input: &[f32] = if let Some(ref wy) = self.input_wy {
            x_wy_buf = vec![0.0f32; self.in_features];
            wy.apply_inverse(input, 1, &mut x_wy_buf);
            &x_wy_buf
        } else {
            input
        };

        if let Some(ref leech) = self.weights_leech {
            if leech.left_block() > 1 {
                let mut full_out = vec![0.0f32; self.out_features];
                self.forward_raw(input, &mut full_out);
                for (o, &row) in out.iter_mut().zip(indices.iter()) {
                    *o = full_out[row];
                }
                return;
            }
            let mut x_rot_buf;
            let x_eff: &[f32] = if leech.right_block() > 1 {
                x_rot_buf = input.to_vec();
                fwht_block_inplace(&mut x_rot_buf, leech.right_block());
                &x_rot_buf
            } else {
                input
            };
            #[cfg(feature = "parallel")]
            if k * self.in_features >= Self::PARALLEL_THRESHOLD {
                out.par_chunks_mut(32)
                    .zip(indices.par_chunks(32))
                    .for_each(|(o_chunk, i_chunk)| {
                        let quads = i_chunk.len() / 4;
                        for q in 0..quads {
                            let i0 = q * 4;
                            let dots = leech.dot_rotated_4indices(
                                [i_chunk[i0], i_chunk[i0 + 1], i_chunk[i0 + 2], i_chunk[i0 + 3]],
                                x_eff,
                            );
                            o_chunk[i0] = dots[0];
                            o_chunk[i0 + 1] = dots[1];
                            o_chunk[i0 + 2] = dots[2];
                            o_chunk[i0 + 3] = dots[3];
                        }
                        for local in (quads * 4)..i_chunk.len() {
                            o_chunk[local] = leech.dot_rotated_row(i_chunk[local], x_eff);
                        }
                    });
                return;
            }
            let quads = k / 4;
            for q in 0..quads {
                let i0 = q * 4;
                let dots = leech.dot_rotated_4indices(
                    [indices[i0], indices[i0 + 1], indices[i0 + 2], indices[i0 + 3]],
                    x_eff,
                );
                out[i0] = dots[0];
                out[i0 + 1] = dots[1];
                out[i0 + 2] = dots[2];
                out[i0 + 3] = dots[3];
            }
            for i in (quads * 4)..k {
                out[i] = leech.dot_rotated_row(indices[i], x_eff);
            }
            return;
        }

        if let Some(ref e8) = self.weights_e8 {
            if e8.left_block() > 1 {
                let mut full_out = vec![0.0f32; self.out_features];
                self.forward_raw(input, &mut full_out);
                for (o, &row) in out.iter_mut().zip(indices.iter()) {
                    *o = full_out[row];
                }
                return;
            }
            let mut x_rot_buf;
            let x_eff: &[f32] = if e8.right_block() > 1 {
                x_rot_buf = input.to_vec();
                fwht_block_inplace(&mut x_rot_buf, e8.right_block());
                &x_rot_buf
            } else {
                input
            };
            let prepared = PreparedE8Input::from_rotated(x_eff);
            #[cfg(feature = "parallel")]
            if k * self.in_features >= Self::PARALLEL_THRESHOLD {
                out.par_chunks_mut(32)
                    .zip(indices.par_chunks(32))
                    .for_each(|(o_chunk, i_chunk)| {
                        let quads = i_chunk.len() / 4;
                        for q in 0..quads {
                            let i0 = q * 4;
                            let dots = e8.dot_prepared_4indices(
                                [
                                    i_chunk[i0],
                                    i_chunk[i0 + 1],
                                    i_chunk[i0 + 2],
                                    i_chunk[i0 + 3],
                                ],
                                &prepared,
                            );
                            o_chunk[i0] = dots[0];
                            o_chunk[i0 + 1] = dots[1];
                            o_chunk[i0 + 2] = dots[2];
                            o_chunk[i0 + 3] = dots[3];
                        }
                        for local in (quads * 4)..i_chunk.len() {
                            o_chunk[local] = e8.dot_prepared_row(i_chunk[local], &prepared);
                        }
                    });
                return;
            }
            let quads = k / 4;
            for q in 0..quads {
                let i0 = q * 4;
                let dots = e8.dot_prepared_4indices(
                    [
                        indices[i0],
                        indices[i0 + 1],
                        indices[i0 + 2],
                        indices[i0 + 3],
                    ],
                    &prepared,
                );
                out[i0] = dots[0];
                out[i0 + 1] = dots[1];
                out[i0 + 2] = dots[2];
                out[i0 + 3] = dots[3];
            }
            for i in (quads * 4)..k {
                out[i] = e8.dot_prepared_row(indices[i], &prepared);
            }
            return;
        }

        if let Some(ref bf) = self.weights_bf16 {
            #[cfg(feature = "parallel")]
            if k * self.in_features >= Self::PARALLEL_THRESHOLD {
                out.par_chunks_mut(32)
                    .zip(indices.par_chunks(32))
                    .for_each(|(o_chunk, i_chunk)| {
                        for (o, &row) in o_chunk.iter_mut().zip(i_chunk.iter()) {
                            *o = bf16_dot_f32_simd(bf.row(row), input);
                        }
                    });
                return;
            }
            for (o, &row) in out.iter_mut().zip(indices.iter()) {
                *o = bf16_dot_f32_simd(bf.row(row), input);
            }
            return;
        }

        if self.weights.num_neurons() != self.out_features {
            out.fill(0.0);
            return;
        }

        #[cfg(feature = "parallel")]
        if k * self.in_features >= Self::PARALLEL_THRESHOLD {
            let weights = &self.weights;
            out.par_chunks_mut(32)
                .zip(indices.par_chunks(32))
                .for_each(|(o_chunk, i_chunk)| {
                    let len = o_chunk.len();
                    let quads = len / 4;
                    for q in 0..quads {
                        let base = q * 4;
                        let dots = gemv_4rows_simd(
                            weights.get_weights(i_chunk[base]),
                            weights.get_weights(i_chunk[base + 1]),
                            weights.get_weights(i_chunk[base + 2]),
                            weights.get_weights(i_chunk[base + 3]),
                            input,
                        );
                        o_chunk[base] = dots[0];
                        o_chunk[base + 1] = dots[1];
                        o_chunk[base + 2] = dots[2];
                        o_chunk[base + 3] = dots[3];
                    }
                    for local in (quads * 4)..len {
                        o_chunk[local] =
                            dense_dot_dense_simd(weights.get_weights(i_chunk[local]), input);
                    }
                });
            return;
        }

        let quads = k / 4;
        for q in 0..quads {
            let base = q * 4;
            let dots = gemv_4rows_simd(
                self.weights.get_weights(indices[base]),
                self.weights.get_weights(indices[base + 1]),
                self.weights.get_weights(indices[base + 2]),
                self.weights.get_weights(indices[base + 3]),
                input,
            );
            out[base] = dots[0];
            out[base + 1] = dots[1];
            out[base + 2] = dots[2];
            out[base + 3] = dots[3];
        }
        for i in (quads * 4)..k {
            out[i] = dense_dot_dense_simd(self.weights.get_weights(indices[i]), input);
        }
    }

    /// Sparse input accumulation via lazily-built cache-line-tiled column panels
    /// and register-resident 64-wide SIMD accumulation:
    /// `output[0..out_features] = sum_i values[i] * W[:, active_cols[i]]`.
    pub fn forward_axpy_sparse(&self, active_cols: &[usize], values: &[f32], output: &mut [f32]) {
        debug_assert_eq!(active_cols.len(), values.len());
        debug_assert!(output.len() >= self.out_features);
        let out_f = self.out_features;
        let out = &mut output[..out_f];

        if active_cols.is_empty() || out_f == 0 || self.is_unpopulated() {
            out.fill(0.0);
            return;
        }

        if self.input_wy.is_some() {
            let mut full_x = vec![0.0f32; self.in_features];
            for (&col, &val) in active_cols.iter().zip(values.iter()) {
                full_x[col] += val;
            }
            self.forward(&full_x, out);
            return;
        }

        let panels = self.transposed();
        let panel_stride = self.in_features * PANEL_W;

        let run_panel = |panel_idx: usize, out_chunk: &mut [f32]| {
            let off = panel_idx * panel_stride;
            let mut acc = [0.0f32; PANEL_W];
            match panels {
                PackedColumnPanels::F32 { data, .. } => {
                    f32_panel64_sparse_axpy_simd(
                        &data[off..off + panel_stride],
                        active_cols,
                        values,
                        &mut acc,
                    );
                }
                PackedColumnPanels::Bf16 { data, .. } => {
                    bf16_panel64_sparse_axpy_simd(
                        &data[off..off + panel_stride],
                        active_cols,
                        values,
                        &mut acc,
                    );
                }
                PackedColumnPanels::E8(ep) => {
                    let (pc, ps) = ep.panel_slices(panel_idx);
                    e8_panel64_sparse_axpy_simd(pc, ps, ep.bits(), active_cols, values, &mut acc);
                }
            }
            out_chunk.copy_from_slice(&acc[..out_chunk.len()]);
        };

        #[cfg(feature = "parallel")]
        if active_cols.len() * out_f >= Self::PARALLEL_THRESHOLD && out_f > PANEL_W {
            out.par_chunks_mut(PANEL_W)
                .enumerate()
                .for_each(|(panel_idx, out_chunk)| run_panel(panel_idx, out_chunk));
        } else {
            for (panel_idx, out_chunk) in out.chunks_mut(PANEL_W).enumerate() {
                run_panel(panel_idx, out_chunk);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (panel_idx, out_chunk) in out.chunks_mut(PANEL_W).enumerate() {
            run_panel(panel_idx, out_chunk);
        }

        if let PackedColumnPanels::E8(ep) = panels {
            if ep.left_block() > 1 {
                fwht_block_inplace(out, ep.left_block());
            }
        }
    }

    /// TEAL sparse-input forward: compute `output = sum_{j in active_in} input[j] * W[:, j]`
    /// using cache-line-tiled column panels and register-resident 64-wide SIMD accumulation.
    pub fn forward_sparse_input(&self, input: &[f32], active_in: &[usize], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_features);
        debug_assert!(output.len() >= self.out_features);
        let out_f = self.out_features;
        let out = &mut output[..out_f];

        if active_in.is_empty() || out_f == 0 || self.is_unpopulated() {
            out.fill(0.0);
            return;
        }

        if let Some(ref wy) = self.input_wy {
            let mut x_masked = vec![0.0f32; self.in_features];
            for &j in active_in {
                x_masked[j] = input[j];
            }
            let mut x_wy = vec![0.0f32; self.in_features];
            wy.apply_inverse(&x_masked, 1, &mut x_wy);
            self.forward_raw(&x_wy, out);
            return;
        }

        let panels = self.transposed();
        let panel_stride = self.in_features * PANEL_W;

        let run_panel = |panel_idx: usize, out_chunk: &mut [f32]| {
            let off = panel_idx * panel_stride;
            let mut acc = [0.0f32; PANEL_W];
            match panels {
                PackedColumnPanels::F32 { data, .. } => {
                    f32_panel64_sparse_input_simd(
                        &data[off..off + panel_stride],
                        active_in,
                        input,
                        &mut acc,
                    );
                }
                PackedColumnPanels::Bf16 { data, .. } => {
                    bf16_panel64_sparse_input_simd(
                        &data[off..off + panel_stride],
                        active_in,
                        input,
                        &mut acc,
                    );
                }
                PackedColumnPanels::E8(ep) => {
                    let (pc, ps) = ep.panel_slices(panel_idx);
                    e8_panel64_sparse_input_simd(pc, ps, ep.bits(), active_in, input, &mut acc);
                }
            }
            out_chunk.copy_from_slice(&acc[..out_chunk.len()]);
        };

        #[cfg(feature = "parallel")]
        if active_in.len() * out_f >= Self::PARALLEL_THRESHOLD && out_f > PANEL_W {
            out.par_chunks_mut(PANEL_W)
                .enumerate()
                .for_each(|(panel_idx, out_chunk)| run_panel(panel_idx, out_chunk));
        } else {
            for (panel_idx, out_chunk) in out.chunks_mut(PANEL_W).enumerate() {
                run_panel(panel_idx, out_chunk);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (panel_idx, out_chunk) in out.chunks_mut(PANEL_W).enumerate() {
            run_panel(panel_idx, out_chunk);
        }

        if let PackedColumnPanels::E8(ep) = panels {
            if ep.left_block() > 1 {
                fwht_block_inplace(out, ep.left_block());
            }
        }
    }

    /// Block-sparse input forward (used by sparse attention `o_proj` over active head blocks):
    /// `output[j] = sum_{idx, blk = active_blocks[idx]} dot(W[j, blk*bs..(blk+1)*bs], active_values[idx*bs..(idx+1)*bs])`.
    /// Works seamlessly for both FP32 and native BF16 weights without transposing `o_proj`.
    pub fn forward_sparse_blocks(
        &self,
        active_blocks: &[usize],
        block_size: usize,
        active_values: &[f32],
        output: &mut [f32],
    ) {
        let out_f = self.out_features;
        debug_assert_eq!(active_values.len(), active_blocks.len() * block_size);
        debug_assert!(output.len() >= out_f);
        let out = &mut output[..out_f];

        if active_blocks.is_empty() || block_size == 0 || out_f == 0 || self.is_unpopulated() {
            out.fill(0.0);
            return;
        }

        if self.weights_leech.is_some() || self.weights_e8.is_some() || self.input_wy.is_some() {
            let mut full_x = vec![0.0f32; self.in_features];
            for (idx, &blk) in active_blocks.iter().enumerate() {
                let dst = &mut full_x[blk * block_size..(blk + 1) * block_size];
                dst.copy_from_slice(&active_values[idx * block_size..(idx + 1) * block_size]);
            }
            self.forward(&full_x, out);
            return;
        }

        if let Some(ref bf) = self.weights_bf16 {
            let compute_row = |j: usize| -> f32 {
                let w = bf.row(j);
                let mut sum = 0.0f32;
                for (idx, &blk) in active_blocks.iter().enumerate() {
                    let w_blk = &w[blk * block_size..(blk + 1) * block_size];
                    let a_blk = &active_values[idx * block_size..(idx + 1) * block_size];
                    sum += bf16_dot_f32_simd(w_blk, a_blk);
                }
                sum
            };
            #[cfg(feature = "parallel")]
            if out_f * active_blocks.len() * block_size >= Self::PARALLEL_THRESHOLD {
                out.par_chunks_mut(32)
                    .enumerate()
                    .for_each(|(chunk_idx, chunk)| {
                        let base = chunk_idx * 32;
                        for (local, o) in chunk.iter_mut().enumerate() {
                            *o = compute_row(base + local);
                        }
                    });
                return;
            }
            for (j, o) in out.iter_mut().enumerate() {
                *o = compute_row(j);
            }
            return;
        }

        let weights = &self.weights;
        let compute_row = |j: usize| -> f32 {
            let w = weights.get_weights(j);
            let mut sum = 0.0f32;
            for (idx, &blk) in active_blocks.iter().enumerate() {
                let w_blk = &w[blk * block_size..(blk + 1) * block_size];
                let a_blk = &active_values[idx * block_size..(idx + 1) * block_size];
                sum += dense_dot_dense_simd(w_blk, a_blk);
            }
            sum
        };
        #[cfg(feature = "parallel")]
        if out_f * active_blocks.len() * block_size >= Self::PARALLEL_THRESHOLD {
            out.par_chunks_mut(32)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * 32;
                    for (local, o) in chunk.iter_mut().enumerate() {
                        *o = compute_row(base + local);
                    }
                });
            return;
        }
        for (j, o) in out.iter_mut().enumerate() {
            *o = compute_row(j);
        }
    }
}

/// Fit a rank-`wy_rank` Compact WY input pre-conditioner `Q_pre` on `w_orig[out_f, in_f]`
/// compatible with an optional right-side block-FWHT `H_R` (`hadamard.has_right()`).
///
/// When `hadamard.has_right()` and `rb = choose_hadamard_block_size(in_f, DEFAULT_HADAMARD_BLOCK) > 1`,
/// naive `(W Q_wy) H_R^T` suffers Walsh–Hadamard cancellation because `CompactWy::fit_outlier_alignment`
/// maps dominant right singular vectors onto flat Walsh–Hadamard / DCT DC targets that `H_R` collapses
/// back into coordinate spikes. Fitting `Q_post` on `W H_R^T` and conjugating by the symmetric
/// orthogonal matrix `H_R` (`Q_pre = H_R Q_post H_R = I - (H_R Y) T (H_R Y)^T`) guarantees
/// `(W Q_pre) H_R^T = (W H_R^T) Q_post` identically while preserving the standard `Linear::forward`
/// pipeline (`x -> x Q_pre -> (x Q_pre) H_R^T`).
fn fit_wy_for_hadamard(
    w_orig: &[f32],
    out_f: usize,
    in_f: usize,
    wy_rank: usize,
    hadamard: HadamardMode,
) -> (Vec<f32>, Option<CompactWy>) {
    if wy_rank == 0 || in_f <= 1 {
        return (w_orig.to_vec(), None);
    }
    let rb = if hadamard.has_right() {
        choose_hadamard_block_size(in_f, DEFAULT_HADAMARD_BLOCK)
    } else {
        1
    };
    if rb > 1 {
        let mut w_h = w_orig.to_vec();
        fwht_rows_inplace(&mut w_h, out_f, in_f, rb);
        let coh_before = klearu_accel::wy::peak_coherence(&w_h);
        let mut wy = CompactWy::fit_outlier_alignment(&w_h, out_f, in_f, wy_rank);
        if wy.k == 0 {
            return (w_orig.to_vec(), None);
        }
        let mut w_post = vec![0.0f32; out_f * in_f];
        wy.apply_right(&w_h, out_f, &mut w_post);
        let coh_after = klearu_accel::wy::peak_coherence(&w_post);
        if coh_after >= coh_before {
            return (w_orig.to_vec(), None);
        }
        // Conjugate Y -> H_R Y so Q_pre = H_R Q_post H_R and W_pre = W Q_pre = W_post H_R.
        let k = wy.k;
        let mut col = vec![0.0f32; in_f];
        for j in 0..k {
            for r in 0..in_f {
                col[r] = wy.y[r * k + j];
            }
            fwht_block_inplace(&mut col, rb);
            for r in 0..in_f {
                wy.y[r * k + j] = col[r];
            }
        }
        fwht_rows_inplace(&mut w_post, out_f, in_f, rb);
        (w_post, Some(wy))
    } else {
        let wy = CompactWy::fit_outlier_alignment(w_orig, out_f, in_f, wy_rank);
        if wy.k == 0 {
            return (w_orig.to_vec(), None);
        }
        let mut w_rot = vec![0.0f32; out_f * in_f];
        wy.apply_right(w_orig, out_f, &mut w_rot);
        (w_rot, Some(wy))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_forward() {
        let mut linear = Linear::new(4, 3);
        linear.weights.set_weights(0, &[1.0, 0.0, 0.0, 0.0]);
        linear.weights.set_weights(1, &[0.0, 1.0, 0.0, 0.0]);
        linear.weights.set_weights(2, &[0.0, 0.0, 1.0, 0.0]);

        let input = vec![10.0, 20.0, 30.0, 40.0];
        let mut output = vec![0.0; 3];
        linear.forward(&input, &mut output);

        assert!((output[0] - 10.0).abs() < 1e-5);
        assert!((output[1] - 20.0).abs() < 1e-5);
        assert!((output[2] - 30.0).abs() < 1e-5);
    }

    #[test]
    fn test_linear_dot_product() {
        let mut linear = Linear::new(4, 2);
        linear.weights.set_weights(0, &[1.0, 2.0, 3.0, 4.0]);
        linear.weights.set_weights(1, &[4.0, 3.0, 2.0, 1.0]);

        let input = vec![1.0, 1.0, 1.0, 1.0];
        let mut output = vec![0.0; 2];
        linear.forward(&input, &mut output);

        assert!((output[0] - 10.0).abs() < 1e-4);
        assert!((output[1] - 10.0).abs() < 1e-4);
    }

    #[test]
    fn test_linear_sparse_matches_dense() {
        let mut linear = Linear::new(4, 4);
        for i in 0..4 {
            let mut w = vec![0.0; 4];
            w[i] = 1.0;
            linear.weights.set_weights(i, &w);
        }

        let input = vec![10.0, 20.0, 30.0, 40.0];

        let mut dense_out = vec![0.0; 4];
        linear.forward(&input, &mut dense_out);

        let indices = vec![1, 3];
        let mut sparse_out = vec![0.0; 2];
        linear.forward_sparse(&input, &indices, &mut sparse_out);

        assert!((sparse_out[0] - dense_out[1]).abs() < 1e-5);
        assert!((sparse_out[1] - dense_out[3]).abs() < 1e-5);
    }

    #[test]
    fn test_linear_bf16_matches_f32_forward_and_axpy() {
        let (in_f, out_f) = (37, 29);
        let raw: Vec<f32> = (0..out_f * in_f)
            .map(|i| ((i as f32) * 0.13).sin() * 0.5)
            .collect();
        let f32_lin = Linear::from_f32(ContiguousWeightStore::from_row_major(out_f, in_f, &raw));
        let bf16_lin = Linear::from_bf16(ContiguousBf16WeightStore::from_f32_row_major(
            out_f, in_f, &raw,
        ));
        assert!(bf16_lin.is_bf16());
        assert_eq!(bf16_lin.weights.total_elements(), 0);

        let input: Vec<f32> = (0..in_f).map(|i| ((i as f32) * 0.21).cos()).collect();
        let mut out_f32 = vec![0.0f32; out_f];
        let mut out_bf16 = vec![0.0f32; out_f];
        f32_lin.forward(&input, &mut out_f32);
        bf16_lin.forward(&input, &mut out_bf16);

        for i in 0..out_f {
            assert!(
                (out_f32[i] - out_bf16[i]).abs() < 0.05,
                "row {i}: f32={} bf16={}",
                out_f32[i],
                out_bf16[i]
            );
        }

        // AXPY over all columns must match dense forward for both F32 and BF16.
        let all_cols: Vec<usize> = (0..in_f).collect();
        let mut axpy_f32 = vec![0.0f32; out_f];
        let mut axpy_bf16 = vec![0.0f32; out_f];
        f32_lin.forward_axpy_sparse(&all_cols, &input, &mut axpy_f32);
        bf16_lin.forward_axpy_sparse(&all_cols, &input, &mut axpy_bf16);

        for i in 0..out_f {
            assert!((out_f32[i] - axpy_f32[i]).abs() < 1e-4);
            assert!((out_bf16[i] - axpy_bf16[i]).abs() < 1e-4);
        }
    }

    #[test]
    fn test_linear_forward_batch_matches_single_token_f32_and_bf16() {
        let (seq_len, in_f, out_f) = (12, 33, 45);
        let raw: Vec<f32> = (0..out_f * in_f)
            .map(|i| ((i as f32) * 0.07).sin())
            .collect();
        let x: Vec<f32> = (0..seq_len * in_f)
            .map(|i| ((i as f32) * 0.19).cos())
            .collect();

        for lin in [
            Linear::from_f32(ContiguousWeightStore::from_row_major(out_f, in_f, &raw)),
            Linear::from_bf16(ContiguousBf16WeightStore::from_f32_row_major(
                out_f, in_f, &raw,
            )),
        ] {
            let mut batch_out = vec![0.0f32; seq_len * out_f];
            lin.forward_batch(&x, seq_len, &mut batch_out);

            let mut single_out = vec![0.0f32; out_f];
            for s in 0..seq_len {
                lin.forward(&x[s * in_f..(s + 1) * in_f], &mut single_out);
                for o in 0..out_f {
                    let got = batch_out[s * out_f + o];
                    let want = single_out[o];
                    assert!(
                        (got - want).abs() < 1e-3,
                        "is_bf16={} s={s} o={o}: batch={got} single={want}",
                        lin.is_bf16()
                    );
                }
            }
        }
    }

    #[test]
    fn test_linear_e8_forward_batch_sparse_and_axpy() {
        let (seq_len, in_f, out_f) = (10, 128, 128);
        let mut s = 0xCAFE_BABE_1234_5678u64;
        let mut next = || -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.4
        };
        let raw: Vec<f32> = (0..out_f * in_f).map(|_| next()).collect();
        let x_batch: Vec<f32> = (0..seq_len * in_f).map(|_| next()).collect();
        let x0 = &x_batch[..in_f];

        let f32_lin = Linear::from_f32(ContiguousWeightStore::from_row_major(out_f, in_f, &raw));
        let mut ref_out = vec![0.0f32; out_f];
        f32_lin.forward(x0, &mut ref_out);

        for (bits, mode) in [
            (E8Bits::Bit3, HadamardMode::Right),
            (E8Bits::Bit3, HadamardMode::Left),
            (E8Bits::Bit2, HadamardMode::Left),
            (E8Bits::Bit2, HadamardMode::Right),
        ] {
            let mut lin = Linear::from_bf16(ContiguousBf16WeightStore::from_f32_row_major(
                out_f, in_f, &raw,
            ));
            let bf16_bytes = lin.memory_bytes();
            lin.quantize_to_e8(bits, mode);
            assert!(lin.is_e8());
            assert!(!lin.is_bf16());
            assert!(lin.memory_bytes() * 4 < bf16_bytes);

            let mut out = vec![0.0f32; out_f];
            lin.forward(x0, &mut out);

            // Batched prefill matches single-token decode closely
            let mut batch_out = vec![0.0f32; seq_len * out_f];
            lin.forward_batch(&x_batch, seq_len, &mut batch_out);
            for i in 0..out_f {
                assert!(
                    (batch_out[i] - out[i]).abs() < 1e-3,
                    "bits={bits:?} mode={mode:?} i={i}: batch={} single={}",
                    batch_out[i],
                    out[i]
                );
            }

            // Sparse output rows match dense forward
            let rows = vec![0, 5, 17, 63, 127];
            let mut sparse_out = vec![0.0f32; rows.len()];
            lin.forward_sparse(x0, &rows, &mut sparse_out);
            for (k, &r) in rows.iter().enumerate() {
                assert!((sparse_out[k] - out[r]).abs() < 1e-3);
            }

            // Panel-64 sparse AXPY over all columns tracks FP32 reference closely
            let all_cols: Vec<usize> = (0..in_f).collect();
            let mut axpy_out = vec![0.0f32; out_f];
            lin.forward_axpy_sparse(&all_cols, x0, &mut axpy_out);
            let err_sq: f32 = ref_out
                .iter()
                .zip(axpy_out.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum();
            let ref_sq: f32 = ref_out.iter().map(|a| a * a).sum();
            let rel_err = (err_sq / ref_sq).sqrt();
            // Left-H builds single-pass E8 panels (~0.18); Right-H re-quantizes across orthogonal axis (~0.28)
            let bound = match (bits, mode) {
                (E8Bits::Bit3, HadamardMode::Left) => 0.22,
                (E8Bits::Bit3, _) => 0.32,
                (E8Bits::Bit2, HadamardMode::Left) => 0.45,
                (E8Bits::Bit2, _) => 0.56,
            };
            assert!(rel_err < bound, "bits={bits:?} mode={mode:?} rel_err={rel_err}");
        }
    }

    fn rel_l2_error(want: &[f32], got: &[f32]) -> f32 {
        let err_sq: f64 = want
            .iter()
            .zip(got.iter())
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum();
        let ref_sq: f64 = want.iter().map(|&a| (a as f64).powi(2)).sum();
        (err_sq / ref_sq.max(1e-24)).sqrt() as f32
    }

    #[test]
    fn test_linear_apply_wy_precondition_exact_forward_and_batch() {
        let (out_f, in_f, seq_len) = (64, 64, 12);
        let mut s = 0x1357_2468_ABCD_EF01u64;
        let mut next = || -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };

        // Heavy-tail spiked matrix: mild background + 3 massive outlier columns.
        let mut raw = vec![0.0f32; out_f * in_f];
        for v in &mut raw {
            *v = next() * 0.15;
        }
        for r in 0..out_f {
            raw[r * in_f + 7] += 18.0 * (0.5 + next().abs());
            raw[r * in_f + 29] -= 15.0 * (0.5 + next().abs());
            raw[r * in_f + 41] += 12.0 * next();
        }

        let x_batch: Vec<f32> = (0..seq_len * in_f).map(|_| next()).collect();
        let x0 = &x_batch[..in_f];

        let mut lin = Linear::from_f32(ContiguousWeightStore::from_row_major(out_f, in_f, &raw));
        let bytes_before = lin.memory_bytes();
        let coh_before = klearu_accel::wy::peak_coherence(&raw);

        let mut ref_single = vec![0.0f32; out_f];
        lin.forward(x0, &mut ref_single);
        let mut ref_batch = vec![0.0f32; seq_len * out_f];
        lin.forward_batch(&x_batch, seq_len, &mut ref_batch);
        let mut ref_small_batch = vec![0.0f32; 4 * out_f];
        lin.forward_batch(&x_batch[..4 * in_f], 4, &mut ref_small_batch);

        let sparse_rows = vec![0, 5, 19, 31, 63];
        let mut ref_sparse = vec![0.0f32; sparse_rows.len()];
        lin.forward_sparse(x0, &sparse_rows, &mut ref_sparse);

        let active_in: Vec<usize> = (0..in_f).step_by(2).collect();
        let mut ref_sparse_in = vec![0.0f32; out_f];
        lin.forward_sparse_input(x0, &active_in, &mut ref_sparse_in);

        let active_vals: Vec<f32> = active_in.iter().map(|&j| x0[j]).collect();
        let mut ref_axpy = vec![0.0f32; out_f];
        lin.forward_axpy_sparse(&active_in, &active_vals, &mut ref_axpy);

        let active_blocks = vec![1, 3, 6];
        let block_size = 8;
        let mut block_vals = Vec::with_capacity(active_blocks.len() * block_size);
        for &b in &active_blocks {
            block_vals.extend_from_slice(&x0[b * block_size..(b + 1) * block_size]);
        }
        let mut ref_blocks = vec![0.0f32; out_f];
        lin.forward_sparse_blocks(&active_blocks, block_size, &block_vals, &mut ref_blocks);

        // Apply rank-4 Compact WY pre-conditioning.
        lin.apply_wy_precondition(4);
        assert!(lin.has_wy());
        let wy = lin.input_wy.as_ref().unwrap();
        let expected_wy_bytes = (wy.y.len() + wy.t.len()) * std::mem::size_of::<f32>();
        assert_eq!(lin.memory_bytes(), bytes_before + expected_wy_bytes);

        let coh_after = klearu_accel::wy::peak_coherence(&lin.to_f32_row_major());
        assert!(
            coh_after < coh_before * 0.45,
            "expected WY coherence reduction: before={coh_before:.3}, after={coh_after:.3}"
        );

        // Exact forward, batch (SGEMM and small-batch), sparse, dot_row, sparse_input, axpy, blocks.
        let mut got_single = vec![0.0f32; out_f];
        lin.forward(x0, &mut got_single);
        assert!(
            rel_l2_error(&ref_single, &got_single) < 1e-4,
            "WY forward rel_err={}",
            rel_l2_error(&ref_single, &got_single)
        );

        let mut got_batch = vec![0.0f32; seq_len * out_f];
        lin.forward_batch(&x_batch, seq_len, &mut got_batch);
        assert!(
            rel_l2_error(&ref_batch, &got_batch) < 1e-4,
            "WY forward_batch rel_err={}",
            rel_l2_error(&ref_batch, &got_batch)
        );

        let mut got_small_batch = vec![0.0f32; 4 * out_f];
        lin.forward_batch(&x_batch[..4 * in_f], 4, &mut got_small_batch);
        assert!(rel_l2_error(&ref_small_batch, &got_small_batch) < 1e-4);

        let mut got_sparse = vec![0.0f32; sparse_rows.len()];
        lin.forward_sparse(x0, &sparse_rows, &mut got_sparse);
        assert!(rel_l2_error(&ref_sparse, &got_sparse) < 1e-4);

        for &r in &sparse_rows {
            let d = lin.dot_row(r, x0);
            assert!(
                (d - ref_single[r]).abs() < 1e-3,
                "dot_row({r}): got={d}, want={}",
                ref_single[r]
            );
        }

        let mut got_sparse_in = vec![0.0f32; out_f];
        lin.forward_sparse_input(x0, &active_in, &mut got_sparse_in);
        assert!(rel_l2_error(&ref_sparse_in, &got_sparse_in) < 1e-4);

        let mut got_axpy = vec![0.0f32; out_f];
        lin.forward_axpy_sparse(&active_in, &active_vals, &mut got_axpy);
        assert!(rel_l2_error(&ref_axpy, &got_axpy) < 1e-4);

        let mut got_blocks = vec![0.0f32; out_f];
        lin.forward_sparse_blocks(&active_blocks, block_size, &block_vals, &mut got_blocks);
        assert!(rel_l2_error(&ref_blocks, &got_blocks) < 1e-4);

        // Re-applying WY on an already-WY layer remains exact.
        lin.apply_wy_precondition(6);
        let mut got_reapplied = vec![0.0f32; out_f];
        lin.forward(x0, &mut got_reapplied);
        assert!(rel_l2_error(&ref_single, &got_reapplied) < 1e-4);

        // BF16 backing stays BF16, re-packs transposed cache if initialized, and stays accurate.
        let mut bf_lin = Linear::from_bf16(ContiguousBf16WeightStore::from_f32_row_major(
            out_f, in_f, &raw,
        ));
        bf_lin.prepare_transposed();
        bf_lin.apply_wy_precondition(4);
        assert!(bf_lin.is_bf16());
        assert!(bf_lin.has_wy());
        assert!(bf_lin.weights_t.get().is_some());
        let mut got_bf_single = vec![0.0f32; out_f];
        bf_lin.forward(x0, &mut got_bf_single);
        assert!(
            rel_l2_error(&ref_single, &got_bf_single) < 1e-2,
            "BF16 WY rel_err={}",
            rel_l2_error(&ref_single, &got_bf_single)
        );
        let mut got_bf_batch = vec![0.0f32; seq_len * out_f];
        bf_lin.forward_batch(&x_batch, seq_len, &mut got_bf_batch);
        assert!(rel_l2_error(&ref_batch, &got_bf_batch) < 1e-2);
    }

    #[test]
    fn test_linear_wy_precondition_improves_leech_and_e8_on_outlier_matrix() {
        let (out_f, in_f, seq_len) = (96, 96, 12);
        let mut s = 0xBEEF_CAFE_0123_4567u64;
        let mut next = || -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };

        // Construct an outlier-spiked LLM weight matrix with both:
        // (1) a massive low-frequency / DC-aligned outlier mode (which block-FWHT concentrates),
        // (2) concentrated column spikes inside a single block (so block-FWHT cannot balance across groups).
        let mut raw = vec![0.0f32; out_f * in_f];
        for v in &mut raw {
            *v = next() * 0.15;
        }
        for r in 0..out_f {
            let dc_amp = 4.0 * (0.5 + next().abs());
            for c in 0..in_f {
                raw[r * in_f + c] += dc_amp;
            }
            raw[r * in_f + 5] += 25.0 * (0.4 + next().abs());
            raw[r * in_f + 11] -= 20.0 * (0.4 + next().abs());
        }

        let x_batch: Vec<f32> = (0..seq_len * in_f).map(|_| next()).collect();
        let x0 = &x_batch[..in_f];

        let ref_lin = Linear::from_f32(ContiguousWeightStore::from_row_major(out_f, in_f, &raw));
        let mut ref_batch = vec![0.0f32; seq_len * out_f];
        ref_lin.forward_batch(&x_batch, seq_len, &mut ref_batch);

        // 1. Leech Lambda_24 (2.5 bpw): WY pre-conditioning improves over plain Hadamard+Leech.
        let mut leech_plain = Linear::from_bf16(ContiguousBf16WeightStore::from_f32_row_major(
            out_f, in_f, &raw,
        ));
        leech_plain.quantize_to_leech(LeechBits::Bit2_5, HadamardMode::Right);
        let mut out_leech_plain = vec![0.0f32; seq_len * out_f];
        leech_plain.forward_batch(&x_batch, seq_len, &mut out_leech_plain);
        let err_leech_plain = rel_l2_error(&ref_batch, &out_leech_plain);

        let mut leech_wy = Linear::from_bf16(ContiguousBf16WeightStore::from_f32_row_major(
            out_f, in_f, &raw,
        ));
        leech_wy.quantize_to_leech_with_wy(LeechBits::Bit2_5, HadamardMode::Right, 4);
        assert!(leech_wy.is_leech() && leech_wy.has_wy());
        let mut out_leech_wy = vec![0.0f32; seq_len * out_f];
        leech_wy.forward_batch(&x_batch, seq_len, &mut out_leech_wy);
        let err_leech_wy = rel_l2_error(&ref_batch, &out_leech_wy);
        assert!(
            err_leech_wy < err_leech_plain,
            "expected WY+Leech ({err_leech_wy:.4}) < plain Leech ({err_leech_plain:.4})"
        );

        // Verify single, sparse, and dot_row match batched output on WY+Leech.
        let mut single_leech = vec![0.0f32; out_f];
        leech_wy.forward(x0, &mut single_leech);
        assert!(rel_l2_error(&out_leech_wy[..out_f], &single_leech) < 1e-3);
        let rows = vec![0, 11, 47, 95];
        let mut sparse_leech = vec![0.0f32; rows.len()];
        leech_wy.forward_sparse(x0, &rows, &mut sparse_leech);
        for (k, &r) in rows.iter().enumerate() {
            assert!((sparse_leech[k] - single_leech[r]).abs() < 1e-3);
            assert!((leech_wy.dot_row(r, x0) - single_leech[r]).abs() < 1e-3);
        }

        // Verify two-step apply_wy_precondition -> quantize_to_leech preserves input_wy and improves.
        let mut leech_two_step = Linear::from_bf16(ContiguousBf16WeightStore::from_f32_row_major(
            out_f, in_f, &raw,
        ));
        leech_two_step.apply_wy_precondition(4);
        leech_two_step.quantize_to_leech(LeechBits::Bit2_5, HadamardMode::Right);
        assert!(leech_two_step.is_leech() && leech_two_step.has_wy());
        let mut out_two_step = vec![0.0f32; seq_len * out_f];
        leech_two_step.forward_batch(&x_batch, seq_len, &mut out_two_step);
        assert!(rel_l2_error(&ref_batch, &out_two_step) < err_leech_plain);

        // 2. E8 (Bit3 Right): WY pre-conditioning improves over plain Hadamard+E8.
        let mut e8_plain = Linear::from_bf16(ContiguousBf16WeightStore::from_f32_row_major(
            out_f, in_f, &raw,
        ));
        e8_plain.quantize_to_e8(E8Bits::Bit3, HadamardMode::Right);
        let mut out_e8_plain = vec![0.0f32; seq_len * out_f];
        e8_plain.forward_batch(&x_batch, seq_len, &mut out_e8_plain);
        let err_e8_plain = rel_l2_error(&ref_batch, &out_e8_plain);

        let mut e8_wy = Linear::from_bf16(ContiguousBf16WeightStore::from_f32_row_major(
            out_f, in_f, &raw,
        ));
        e8_wy.quantize_to_e8_with_wy(E8Bits::Bit3, HadamardMode::Right, 4);
        assert!(e8_wy.is_e8() && e8_wy.has_wy());
        let mut out_e8_wy = vec![0.0f32; seq_len * out_f];
        e8_wy.forward_batch(&x_batch, seq_len, &mut out_e8_wy);
        let err_e8_wy = rel_l2_error(&ref_batch, &out_e8_wy);
        assert!(
            err_e8_wy < err_e8_plain,
            "expected WY+E8 ({err_e8_wy:.4}) < plain E8 ({err_e8_plain:.4})"
        );

        // 3. E8 (Bit3 Left, CATS down_proj layout): WY slashes error dramatically where right-FWHT cannot run.
        let mut e8_left_plain = Linear::from_bf16(ContiguousBf16WeightStore::from_f32_row_major(
            out_f, in_f, &raw,
        ));
        e8_left_plain.quantize_to_e8(E8Bits::Bit3, HadamardMode::Left);
        let mut out_e8_l_plain = vec![0.0f32; seq_len * out_f];
        e8_left_plain.forward_batch(&x_batch, seq_len, &mut out_e8_l_plain);
        let err_e8_l_plain = rel_l2_error(&ref_batch, &out_e8_l_plain);

        let mut e8_left_wy = Linear::from_bf16(ContiguousBf16WeightStore::from_f32_row_major(
            out_f, in_f, &raw,
        ));
        e8_left_wy.quantize_to_e8_with_wy(E8Bits::Bit3, HadamardMode::Left, 4);
        assert!(e8_left_wy.is_e8() && e8_left_wy.has_wy());
        let mut single_e8_l = vec![0.0f32; out_f];
        e8_left_wy.forward(x0, &mut single_e8_l);
        let mut batch_e8_l = vec![0.0f32; seq_len * out_f];
        e8_left_wy.forward_batch(&x_batch, seq_len, &mut batch_e8_l);
        let err_e8_l_wy = rel_l2_error(&ref_batch, &batch_e8_l);
        assert!(
            err_e8_l_wy < err_e8_l_plain,
            "expected WY+E8(Left) ({err_e8_l_wy:.4}) < plain E8(Left) ({err_e8_l_plain:.4})"
        );
        assert!(rel_l2_error(&single_e8_l, &batch_e8_l[..out_f]) < 1e-3);
        let mut sparse_e8_l = vec![0.0f32; rows.len()];
        e8_left_wy.forward_sparse(x0, &rows, &mut sparse_e8_l);
        for (k, &r) in rows.iter().enumerate() {
            assert!((sparse_e8_l[k] - single_e8_l[r]).abs() < 1e-3);
            assert!((e8_left_wy.dot_row(r, x0) - single_e8_l[r]).abs() < 1e-3);
        }
    }
}
