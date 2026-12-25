// ============================================================================
// Klearu Core Neural Network, LLM, Diffusion & Vision AMD HIP Kernels (`nn_kernels.hip`)
//   - True dual-wavefront support:
//       * AMD CDNA (Wave64: MI100 / MI210 / MI250X / MI300X / MI325X)
//       * AMD RDNA (Wave32: RX 6000 / 7000 / 9000)
//   - 29 `extern "C" __global__ __launch_bounds__(256)` kernels with exact
//     1-to-1 C ABI, symbol names, parameter order, flags, and bit-for-bit math
//     parity with `cuda/nn_kernels.cu`:
//       1.  rms_norm_bf16
//       2.  rms_norm_wf32_bf16
//       3.  layer_norm_bf16
//       4.  group_norm_silu_bf16
//       5.  silu_bf16
//       6.  gelu_bf16
//       7.  quick_gelu_bf16
//       8.  swiglu_bf16
//       9.  swiglu_split_bf16
//       10. geglu_split_bf16
//       11. sigmoid_gate_bf16
//       12. rope_1d_bf16
//       13. rope_2d_pairs_bf16
//       14. flash_attention_gqa_bf16
//       15. softmax_rows_scaled_bf16
//       16. modulate_rows_bf16
//       17. gate_rows_add_bf16
//       18. permute_lh_to_hl_bf16
//       19. permute_hl_to_lh_bf16
//       20. split_3_bf16
//       21. add_bias_rows_bf16
//       22. eadd_bf16
//       23. emul_bf16
//       24. embedding_lookup_bf16
//       25. kv_cache_append_bf16
//       26. im2col_nhwc_bf16
//       27. nearest_upsample_2x_bf16
//       28. nchw_nhwc_convert_bf16
//       29. cat_channels_nchw_bf16
//   - Zero external SDK includes under HIPRTC (`__HIPCC_RTC__`).
// ============================================================================

#if !defined(KLEARU_EXOTIC_INLINE_COMMON) && !defined(KLEARU_EXOTIC_HIP_COMMON_HPP)
#include "exotic_common.hpp"
#endif

// ============================================================================
// 1. RMSNorm BF16 (`rms_norm_bf16`)
//    Supports `x == out` in-place and `weight == nullptr` (unit RMSNorm).
//    Grid: (rows, 1, 1), Block: (tpg, 1, 1) with tpg in 32..=256.
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void rms_norm_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    uint32_t rows,
    uint32_t dim,
    float eps
) {
    const uint32_t row = blockIdx.x;
    if (row >= rows || dim == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t base = static_cast<uint64_t>(row) * static_cast<uint64_t>(dim);

    __shared__ float partial[32];
    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += tpg) {
        const float v = klearu_bf16_to_f32(x[base + i]);
        ss += v * v;
    }
    const float total = block_reduce_sum(ss, partial);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);

    if (weight != nullptr) {
        for (uint32_t i = tid; i < dim; i += tpg) {
            const float v = klearu_bf16_to_f32(x[base + i]);
            const float w = klearu_bf16_to_f32(weight[i]);
            out[base + i] = klearu_f32_to_bf16(v * inv * w);
        }
    } else {
        for (uint32_t i = tid; i < dim; i += tpg) {
            const float v = klearu_bf16_to_f32(x[base + i]);
            out[base + i] = klearu_f32_to_bf16(v * inv);
        }
    }
}

// ============================================================================
// 2. RMSNorm BF16 with FP32 Weight (`rms_norm_wf32_bf16`)
//    Supports `x == out` in-place and `weight_f32 == nullptr` (unit RMSNorm).
//    Grid: (rows, 1, 1), Block: (tpg, 1, 1) with tpg in 32..=256.
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void rms_norm_wf32_bf16(
    const uint16_t* x,
    const float* weight_f32,
    uint16_t* out,
    uint32_t rows,
    uint32_t dim,
    float eps
) {
    const uint32_t row = blockIdx.x;
    if (row >= rows || dim == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t base = static_cast<uint64_t>(row) * static_cast<uint64_t>(dim);

    __shared__ float partial[32];
    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += tpg) {
        const float v = klearu_bf16_to_f32(x[base + i]);
        ss += v * v;
    }
    const float total = block_reduce_sum(ss, partial);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);

    if (weight_f32 != nullptr) {
        for (uint32_t i = tid; i < dim; i += tpg) {
            const float v = klearu_bf16_to_f32(x[base + i]);
            out[base + i] = klearu_f32_to_bf16(v * inv * weight_f32[i]);
        }
    } else {
        for (uint32_t i = tid; i < dim; i += tpg) {
            const float v = klearu_bf16_to_f32(x[base + i]);
            out[base + i] = klearu_f32_to_bf16(v * inv);
        }
    }
}

// ============================================================================
// 3. LayerNorm BF16 (`layer_norm_bf16`)
//    flags: bit0 = has_weight, bit1 = has_bias. Supports `x == out` in-place.
//    Grid: (rows, 1, 1), Block: (tpg, 1, 1) with tpg in 32..=256.
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void layer_norm_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    const uint16_t* bias,
    uint16_t* out,
    uint32_t rows,
    uint32_t dim,
    float eps,
    uint32_t flags
) {
    const uint32_t row = blockIdx.x;
    if (row >= rows || dim == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t base = static_cast<uint64_t>(row) * static_cast<uint64_t>(dim);
    const bool has_weight = ((flags & 1u) != 0u) && (weight != nullptr);
    const bool has_bias   = (((flags >> 1u) & 1u) != 0u) && (bias != nullptr);

    __shared__ float partial[32];

    if (dim <= 2048u && tpg == 256u) {
        float vals[8];
        float ls = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t i = tid + k * 256u;
            const float v = (i < dim) ? klearu_bf16_to_f32(x[base + i]) : 0.0f;
            vals[k] = v;
            ls += v;
        }
        const float mean = block_reduce_sum(ls, partial) / static_cast<float>(dim);
        float lv = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t i = tid + k * 256u;
            if (i < dim) {
                const float diff = vals[k] - mean;
                lv += diff * diff;
            }
        }
        const float var = block_reduce_sum(lv, partial) / static_cast<float>(dim);
        const float inv_std = rsqrtf(var + eps);
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t i = tid + k * 256u;
            if (i < dim) {
                float y = (vals[k] - mean) * inv_std;
                if (has_weight) y *= klearu_bf16_to_f32(weight[i]);
                if (has_bias)   y += klearu_bf16_to_f32(bias[i]);
                out[base + i] = klearu_f32_to_bf16(y);
            }
        }
        return;
    }

    float ls = 0.0f;
    for (uint32_t i = tid; i < dim; i += tpg) {
        ls += klearu_bf16_to_f32(x[base + i]);
    }
    const float mean = block_reduce_sum(ls, partial) / static_cast<float>(dim);

    float lv = 0.0f;
    for (uint32_t i = tid; i < dim; i += tpg) {
        const float diff = klearu_bf16_to_f32(x[base + i]) - mean;
        lv += diff * diff;
    }
    const float var = block_reduce_sum(lv, partial) / static_cast<float>(dim);
    const float inv_std = rsqrtf(var + eps);

    for (uint32_t i = tid; i < dim; i += tpg) {
        float y = (klearu_bf16_to_f32(x[base + i]) - mean) * inv_std;
        if (has_weight) y *= klearu_bf16_to_f32(weight[i]);
        if (has_bias)   y += klearu_bf16_to_f32(bias[i]);
        out[base + i] = klearu_f32_to_bf16(y);
    }
}

// ============================================================================
// 4. Fused GroupNorm [+ SiLU] BF16 in NCHW layout (`group_norm_silu_bf16`)
//    Supports `x == out` in-place, optional `weight` and `bias`.
//    Grid: (N * num_groups, 1, 1), Block: (tpg, 1, 1) with tpg in 32..=256.
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void group_norm_silu_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    const uint16_t* bias,
    uint16_t* out,
    uint32_t N,
    uint32_t C,
    uint32_t HW,
    uint32_t num_groups,
    float eps,
    uint32_t apply_silu
) {
    const uint32_t group_idx = blockIdx.x;
    const uint32_t total_groups = N * num_groups;
    if (group_idx >= total_groups || num_groups == 0u || C == 0u || HW == 0u) return;

    const uint32_t cg = C / num_groups;
    const uint64_t group_size = static_cast<uint64_t>(cg) * static_cast<uint64_t>(HW);
    if (group_size == 0ull) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t group_offset = static_cast<uint64_t>(group_idx) * group_size;
    const uint32_t g = group_idx % num_groups;

    __shared__ float partial[32];

    float ls = 0.0f;
    for (uint64_t i = static_cast<uint64_t>(tid); i < group_size; i += static_cast<uint64_t>(tpg)) {
        ls += klearu_bf16_to_f32(x[group_offset + i]);
    }
    const float mean = block_reduce_sum(ls, partial) / static_cast<float>(group_size);

    float lv = 0.0f;
    for (uint64_t i = static_cast<uint64_t>(tid); i < group_size; i += static_cast<uint64_t>(tpg)) {
        const float diff = klearu_bf16_to_f32(x[group_offset + i]) - mean;
        lv += diff * diff;
    }
    const float var = block_reduce_sum(lv, partial) / static_cast<float>(group_size);
    const float inv_std = rsqrtf(var + eps);

    for (uint32_t ci = 0u; ci < cg; ++ci) {
        const uint32_t ch = g * cg + ci;
        const float wv = (weight != nullptr) ? klearu_bf16_to_f32(weight[ch]) : 1.0f;
        const float bv = (bias != nullptr) ? klearu_bf16_to_f32(bias[ch]) : 0.0f;
        const float sc = inv_std * wv;
        const float sh = bv - mean * sc;
        const uint64_t c_off = group_offset + static_cast<uint64_t>(ci) * static_cast<uint64_t>(HW);
        if (apply_silu != 0u) {
            for (uint32_t j = tid; j < HW; j += tpg) {
                const float nval = klearu_bf16_to_f32(x[c_off + j]) * sc + sh;
                out[c_off + j] = klearu_f32_to_bf16(nval / (1.0f + expf(-nval)));
            }
        } else {
            for (uint32_t j = tid; j < HW; j += tpg) {
                const float nval = klearu_bf16_to_f32(x[c_off + j]) * sc + sh;
                out[c_off + j] = klearu_f32_to_bf16(nval);
            }
        }
    }
}

// Overflow-safe sigmoid and GELU helpers matching Metal and CUDA bit-for-bit.
__device__ __forceinline__ float klearu_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        const float e = (x > 80.0f) ? 0.0f : expf(-x);
        return 1.0f / (1.0f + e);
    } else {
        const float e = (x < -80.0f) ? 0.0f : expf(x);
        return e / (1.0f + e);
    }
}

__device__ __forceinline__ float klearu_gelu_f32(float v) {
    if (v >= 10.0f) return v;
    if (v <= -10.0f) return 0.0f;
    const float k_sqrt_2_over_pi = 0.7978845608028654f;
    const float arg = klearu_clamp_f32(
        k_sqrt_2_over_pi * (v + 0.044715f * v * v * v),
        -10.0f,
        10.0f
    );
    return 0.5f * v * (1.0f + tanhf(arg));
}

// ============================================================================
// 5. In-Place SiLU BF16 (`silu_bf16`): x = x * sigmoid(x)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void silu_bf16(
    uint16_t* x,
    uint32_t total
) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= static_cast<uint64_t>(total)) return;

    const float v = klearu_bf16_to_f32(x[idx]);
    x[idx] = klearu_f32_to_bf16(v * klearu_sigmoid_f32(v));
}

// ============================================================================
// 6. In-Place GELU BF16 (`gelu_bf16`): tanh approximation matching Metal
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void gelu_bf16(
    uint16_t* x,
    uint32_t total
) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= static_cast<uint64_t>(total)) return;

    const float v = klearu_bf16_to_f32(x[idx]);
    x[idx] = klearu_f32_to_bf16(klearu_gelu_f32(v));
}

// ============================================================================
// 7. In-Place QuickGELU BF16 (`quick_gelu_bf16`): x * sigmoid(1.702 * x)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void quick_gelu_bf16(
    uint16_t* x,
    uint32_t total
) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= static_cast<uint64_t>(total)) return;

    const float v = klearu_bf16_to_f32(x[idx]);
    x[idx] = klearu_f32_to_bf16(v * klearu_sigmoid_f32(1.702f * v));
}

// ============================================================================
// 8. Fused SwiGLU BF16 (`swiglu_bf16`): out = silu(gate) * up
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void swiglu_bf16(
    const uint16_t* gate,
    const uint16_t* up,
    uint16_t* out,
    uint32_t total
) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= static_cast<uint64_t>(total)) return;

    const float g = klearu_bf16_to_f32(gate[idx]);
    const float u = klearu_bf16_to_f32(up[idx]);
    out[idx] = klearu_f32_to_bf16((g * klearu_sigmoid_f32(g)) * u);
}

// ============================================================================
// 9. Split SwiGLU BF16 (`swiglu_split_bf16`):
//    gate_up[rows, 2*inter] -> out[rows, inter] = silu(first_half) * second_half
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void swiglu_split_bf16(
    const uint16_t* gate_up,
    uint16_t* out,
    uint32_t rows,
    uint32_t inter
) {
    if (inter == 0u) return;
    const uint64_t total = static_cast<uint64_t>(rows) * static_cast<uint64_t>(inter);
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total) return;

    const uint64_t r = idx / static_cast<uint64_t>(inter);
    const uint64_t c = idx % static_cast<uint64_t>(inter);
    const uint64_t in_row = r * (static_cast<uint64_t>(inter) * 2ull);
    const float g = klearu_bf16_to_f32(gate_up[in_row + c]);
    const float u = klearu_bf16_to_f32(gate_up[in_row + static_cast<uint64_t>(inter) + c]);
    out[idx] = klearu_f32_to_bf16((g * klearu_sigmoid_f32(g)) * u);
}

// ============================================================================
// 10. Split GeGLU BF16 (`geglu_split_bf16`):
//     x_gate[rows, 2*inter] -> out[rows, inter] = first_half * gelu(second_half)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void geglu_split_bf16(
    const uint16_t* x_gate,
    uint16_t* out,
    uint32_t rows,
    uint32_t inter
) {
    if (inter == 0u) return;
    const uint64_t total = static_cast<uint64_t>(rows) * static_cast<uint64_t>(inter);
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total) return;

    const uint64_t r = idx / static_cast<uint64_t>(inter);
    const uint64_t c = idx % static_cast<uint64_t>(inter);
    const uint64_t in_row = r * (static_cast<uint64_t>(inter) * 2ull);
    const float a = klearu_bf16_to_f32(x_gate[in_row + c]);
    const float b = klearu_bf16_to_f32(x_gate[in_row + static_cast<uint64_t>(inter) + c]);
    out[idx] = klearu_f32_to_bf16(a * klearu_gelu_f32(b));
}

// ============================================================================
// 11. Sigmoid Gate BF16 (`sigmoid_gate_bf16`): out = x * sigmoid(gate)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void sigmoid_gate_bf16(
    const uint16_t* x,
    const uint16_t* gate,
    uint16_t* out,
    uint32_t total
) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= static_cast<uint64_t>(total)) return;

    const float xv = klearu_bf16_to_f32(x[idx]);
    const float gv = klearu_bf16_to_f32(gate[idx]);
    out[idx] = klearu_f32_to_bf16(xv * klearu_sigmoid_f32(gv));
}

// ============================================================================
// 12. 1D Rotary Position Embedding BF16 (`rope_1d_bf16`)
//     cos_tab / sin_tab: [max_seq, head_dim / 2] FP32.
//     interleaved: bit0 = 0 (NeoX half-split) / 1 (interleaved pairs),
//                  bit1 = 0 (LH [seq, n_heads, head_dim]) / 1 (HL [n_heads, seq, head_dim]).
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void rope_1d_bf16(
    uint16_t* x,
    const float* cos_tab,
    const float* sin_tab,
    uint32_t seq,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t pos_offset,
    uint32_t interleaved
) {
    const uint32_t hd2 = head_dim >> 1u;
    if (hd2 == 0u || seq == 0u || n_heads == 0u) return;

    const uint64_t total_pairs = static_cast<uint64_t>(seq)
                               * static_cast<uint64_t>(n_heads)
                               * static_cast<uint64_t>(hd2);
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total_pairs) return;

    const uint32_t k = static_cast<uint32_t>(idx % static_cast<uint64_t>(hd2));
    const uint64_t nh_t = idx / static_cast<uint64_t>(hd2);
    const bool hl_layout = ((interleaved >> 1u) & 1u) != 0u;

    uint32_t t = 0u;
    uint32_t h = 0u;
    uint64_t base = 0ull;
    if (!hl_layout) {
        h = static_cast<uint32_t>(nh_t % static_cast<uint64_t>(n_heads));
        t = static_cast<uint32_t>(nh_t / static_cast<uint64_t>(n_heads));
        base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads)
              + static_cast<uint64_t>(h)) * static_cast<uint64_t>(head_dim);
    } else {
        t = static_cast<uint32_t>(nh_t % static_cast<uint64_t>(seq));
        h = static_cast<uint32_t>(nh_t / static_cast<uint64_t>(seq));
        base = (static_cast<uint64_t>(h) * static_cast<uint64_t>(seq)
              + static_cast<uint64_t>(t)) * static_cast<uint64_t>(head_dim);
    }

    const uint64_t tab_idx = (static_cast<uint64_t>(pos_offset) + static_cast<uint64_t>(t))
                           * static_cast<uint64_t>(hd2) + static_cast<uint64_t>(k);
    const float c = cos_tab[tab_idx];
    const float s = sin_tab[tab_idx];

    uint64_t i0 = 0ull;
    uint64_t i1 = 0ull;
    if ((interleaved & 1u) == 0u) {
        i0 = base + static_cast<uint64_t>(k);
        i1 = base + static_cast<uint64_t>(hd2 + k);
    } else {
        i0 = base + static_cast<uint64_t>(2u * k);
        i1 = i0 + 1ull;
    }

    const float x0 = klearu_bf16_to_f32(x[i0]);
    const float x1 = klearu_bf16_to_f32(x[i1]);
    x[i0] = klearu_f32_to_bf16(x0 * c - x1 * s);
    x[i1] = klearu_f32_to_bf16(x0 * s + x1 * c);
}

// ============================================================================
// 13. 2D/ND Interleaved-Pair RoPE BF16 (`rope_2d_pairs_bf16`)
//     cos_sin: [seq, head_dim] FP32 packed `(cos, sin)` pairs.
//     layout:  0 = LH [seq, n_heads * head_dim], 1 = HL [n_heads, seq, head_dim].
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void rope_2d_pairs_bf16(
    uint16_t* x,
    const float* cos_sin,
    uint32_t seq,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t layout
) {
    const uint32_t hd2 = head_dim >> 1u;
    if (hd2 == 0u || seq == 0u || n_heads == 0u) return;

    const uint64_t total_pairs = static_cast<uint64_t>(seq)
                               * static_cast<uint64_t>(n_heads)
                               * static_cast<uint64_t>(hd2);
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total_pairs) return;

    const uint32_t k = static_cast<uint32_t>(idx % static_cast<uint64_t>(hd2));
    const uint64_t nh_t = idx / static_cast<uint64_t>(hd2);

    uint32_t t = 0u;
    uint32_t h = 0u;
    uint64_t base = 0ull;
    if (layout == 0u) {
        h = static_cast<uint32_t>(nh_t % static_cast<uint64_t>(n_heads));
        t = static_cast<uint32_t>(nh_t / static_cast<uint64_t>(n_heads));
        base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads)
              + static_cast<uint64_t>(h)) * static_cast<uint64_t>(head_dim)
             + static_cast<uint64_t>(2u * k);
    } else {
        t = static_cast<uint32_t>(nh_t % static_cast<uint64_t>(seq));
        h = static_cast<uint32_t>(nh_t / static_cast<uint64_t>(seq));
        base = (static_cast<uint64_t>(h) * static_cast<uint64_t>(seq)
              + static_cast<uint64_t>(t)) * static_cast<uint64_t>(head_dim)
             + static_cast<uint64_t>(2u * k);
    }

    const uint64_t cs_off = static_cast<uint64_t>(t) * static_cast<uint64_t>(head_dim)
                          + static_cast<uint64_t>(2u * k);
    const float c = cos_sin[cs_off];
    const float s = cos_sin[cs_off + 1ull];

    const float a = klearu_bf16_to_f32(x[base]);
    const float b = klearu_bf16_to_f32(x[base + 1ull]);
    x[base]        = klearu_f32_to_bf16(a * c - b * s);
    x[base + 1ull] = klearu_f32_to_bf16(a * s + b * c);
}

// ============================================================================
// 14. General Online-Softmax GQA FlashAttention BF16 (`flash_attention_gqa_bf16`)
//     HL layout: Q/O [n_q_heads, L_q, head_dim], K/V [n_kv_heads, L_kv, head_dim].
//     Supports arbitrary head_dim in 1..=256 (32, 64, 80, 96, 128, 256, ...),
//     native GQA (n_q_heads / n_kv_heads), and 3 mask modes:
//       0 = None (bidirectional, 0..L_kv)
//       1 = Causal (k <= causal_offset + q)
//       2 = HybridPrefixCausal (prefix_len = causal_offset:
//           q < prefix_len => k <= q, q >= prefix_len => 0..L_kv)
//     Grid: (L_q, n_q_heads, 1), Block: (256, 1, 1) -> 8 x 32-lane sub-waves.
//     Uses `subwave32_reduce_sum` (`__shfl_xor(..., 32)`) so lanes 0..31 and
//     32..63 inside a CDNA Wave64 wavefront reduce independently with ZERO
//     cross-sub-wave contamination, and natively maps to Wave32 on RDNA.
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void flash_attention_gqa_bf16(
    const uint16_t* Q,
    const uint16_t* K,
    const uint16_t* V,
    uint16_t* O,
    uint32_t L_q,
    uint32_t L_kv,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    float scale,
    uint32_t mask_mode,
    uint32_t causal_offset
) {
    const uint32_t lq = blockIdx.x;
    const uint32_t qh = blockIdx.y;
    if (lq >= L_q || qh >= n_q_heads || head_dim == 0u || head_dim > 256u || n_kv_heads == 0u) {
        return;
    }

    const uint32_t tid  = threadIdx.x;
    const uint32_t sw   = tid >> 5u;   // 0..7 (8 x 32-lane sub-wave workers)
    const uint32_t lane = tid & 31u;   // 0..31

    const uint32_t gqa_ratio = n_q_heads / n_kv_heads;
    const uint32_t kvh = (gqa_ratio > 0u) ? (qh / gqa_ratio) : 0u;
    const uint64_t q_row = (static_cast<uint64_t>(qh) * static_cast<uint64_t>(L_q)
                          + static_cast<uint64_t>(lq)) * static_cast<uint64_t>(head_dim);
    const uint64_t kv_head_base = static_cast<uint64_t>(kvh)
                                * static_cast<uint64_t>(L_kv)
                                * static_cast<uint64_t>(head_dim);

    __shared__ float q_smem[256];
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][256];

    if (tid < head_dim) {
        q_smem[tid] = klearu_bf16_to_f32(Q[q_row + tid]) * scale;
    }
    __syncthreads();

    const uint32_t n_chunks = (head_dim + 31u) >> 5u;
    float q_reg[8];
    float o_reg[8];
    #pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        const uint32_t d = lane + (c << 5u);
        q_reg[c] = (d < head_dim) ? q_smem[d] : 0.0f;
        o_reg[c] = 0.0f;
    }

    uint32_t kv_end = L_kv;
    if (mask_mode == 1u) {
        const uint64_t lim = static_cast<uint64_t>(causal_offset)
                           + static_cast<uint64_t>(lq) + 1ull;
        kv_end = (lim < static_cast<uint64_t>(L_kv)) ? static_cast<uint32_t>(lim) : L_kv;
    } else if (mask_mode == 2u) {
        if (lq < causal_offset) {
            const uint64_t lim = static_cast<uint64_t>(lq) + 1ull;
            kv_end = (lim < static_cast<uint64_t>(L_kv)) ? static_cast<uint32_t>(lim) : L_kv;
        }
    }

    float m_w = klearu_neg_inf();
    float l_w = 0.0f;

    const uint32_t kv_iters = (kv_end + 7u) >> 3u;
    for (uint32_t it = 0u; it < kv_iters; ++it) {
        const uint32_t lk = (it << 3u) + sw;
        const bool valid = (lk < kv_end);
        const uint64_t kv_row = kv_head_base + static_cast<uint64_t>(lk) * static_cast<uint64_t>(head_dim);

        float dot = 0.0f;
        if (valid) {
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint32_t d = lane + (c << 5u);
                if (d < head_dim) {
                    dot += q_reg[c] * klearu_bf16_to_f32(K[kv_row + d]);
                }
            }
        }
        const float s = subwave32_reduce_sum(dot);

        if (valid) {
            const float m_new = fmaxf(m_w, s);
            const float d_old = m_w - m_new;
            const float d_cur = s - m_new;
            const float alpha = (m_w == klearu_neg_inf() || !klearu_isfinite(d_old))
                ? 0.0f
                : expf(d_old);
            const float p = klearu_isfinite(d_cur) ? expf(d_cur) : 0.0f;
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint32_t d = lane + (c << 5u);
                if (d < head_dim) {
                    o_reg[c] = o_reg[c] * alpha + p * klearu_bf16_to_f32(V[kv_row + d]);
                }
            }
            l_w = l_w * alpha + p;
            m_w = m_new;
        }
    }

    if (lane == 0u) {
        sm_m[sw] = m_w;
        sm_l[sw] = l_w;
    }
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t d = lane + (c << 5u);
        if (d < head_dim) {
            sm_o[sw][d] = o_reg[c];
        }
    }
    __syncthreads();

    if (tid < head_dim) {
        float m_all = klearu_neg_inf();
        #pragma unroll
        for (uint32_t s_i = 0u; s_i < 8u; ++s_i) {
            if (sm_l[s_i] > 0.0f) {
                m_all = fmaxf(m_all, sm_m[s_i]);
            }
        }
        float out_val = 0.0f;
        if (klearu_isfinite(m_all)) {
            float l_all = 0.0f;
            float o_all = 0.0f;
            #pragma unroll
            for (uint32_t s_i = 0u; s_i < 8u; ++s_i) {
                if (sm_l[s_i] > 0.0f) {
                    const float w = expf(sm_m[s_i] - m_all);
                    l_all += sm_l[s_i] * w;
                    o_all += sm_o[s_i][tid] * w;
                }
            }
            if (l_all > 0.0f) {
                out_val = o_all / l_all;
            }
        }
        O[q_row + tid] = klearu_f32_to_bf16(out_val);
    }
}

// ============================================================================
// 15. Scaled Row-Wise Softmax BF16 (`softmax_rows_scaled_bf16`)
//     Grid: (rows, 1, 1), Block: (tpg, 1, 1) with tpg in 32..=256.
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void softmax_rows_scaled_bf16(
    uint16_t* x,
    uint32_t rows,
    uint32_t cols,
    float scale
) {
    const uint32_t row = blockIdx.x;
    if (row >= rows || cols == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t base = static_cast<uint64_t>(row) * static_cast<uint64_t>(cols);

    __shared__ float partial[32];

    float lm = klearu_neg_inf();
    for (uint32_t j = tid; j < cols; j += tpg) {
        lm = fmaxf(lm, klearu_bf16_to_f32(x[base + j]) * scale);
    }
    const float m = block_reduce_max(lm, partial);

    float lsum = 0.0f;
    for (uint32_t j = tid; j < cols; j += tpg) {
        const float diff = klearu_bf16_to_f32(x[base + j]) * scale - m;
        lsum += klearu_isfinite(diff) ? expf(diff) : 0.0f;
    }
    const float sum = block_reduce_sum(lsum, partial);
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

    for (uint32_t j = tid; j < cols; j += tpg) {
        const float diff = klearu_bf16_to_f32(x[base + j]) * scale - m;
        const float e = klearu_isfinite(diff) ? expf(diff) : 0.0f;
        x[base + j] = klearu_f32_to_bf16(e * inv);
    }
}

// ============================================================================
// 16. AdaLN Modulate Rows BF16 (`modulate_rows_bf16`)
//     out[r, c] = x[r, c] * (1 + scale[idx]) + shift[idx]
//     broadcast_row != 0 => [1, dim] broadcast; broadcast_row == 0 => [rows, dim].
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void modulate_rows_bf16(
    const uint16_t* x,
    const uint16_t* shift,
    const uint16_t* scale,
    uint16_t* out,
    uint32_t rows,
    uint32_t dim,
    uint32_t broadcast_row
) {
    if (dim == 0u) return;
    const uint64_t total = static_cast<uint64_t>(rows) * static_cast<uint64_t>(dim);
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total) return;

    const uint64_t p_idx = (broadcast_row != 0u) ? (idx % static_cast<uint64_t>(dim)) : idx;
    const float xv = klearu_bf16_to_f32(x[idx]);
    const float sh = (shift != nullptr) ? klearu_bf16_to_f32(shift[p_idx]) : 0.0f;
    const float sc = (scale != nullptr) ? klearu_bf16_to_f32(scale[p_idx]) : 0.0f;
    out[idx] = klearu_f32_to_bf16(xv * (1.0f + sc) + sh);
}

// ============================================================================
// 17. Gated Residual Add Rows BF16 (`gate_rows_add_bf16`)
//     residual[r, c] += x[r, c] * gate[idx]
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void gate_rows_add_bf16(
    uint16_t* residual,
    const uint16_t* x,
    const uint16_t* gate,
    uint32_t rows,
    uint32_t dim,
    uint32_t broadcast_row
) {
    if (dim == 0u) return;
    const uint64_t total = static_cast<uint64_t>(rows) * static_cast<uint64_t>(dim);
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total) return;

    const uint64_t g_idx = (broadcast_row != 0u) ? (idx % static_cast<uint64_t>(dim)) : idx;
    const float rv = klearu_bf16_to_f32(residual[idx]);
    const float xv = klearu_bf16_to_f32(x[idx]);
    const float gv = klearu_bf16_to_f32(gate[g_idx]);
    residual[idx] = klearu_f32_to_bf16(rv + xv * gv);
}

// ============================================================================
// 18. Permute LH -> HL BF16 (`permute_lh_to_hl_bf16`)
//     src[seq, n_heads, head_dim] -> dst[n_heads, seq, head_dim]
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void permute_lh_to_hl_bf16(
    const uint16_t* src,
    uint16_t* dst,
    uint32_t seq,
    uint32_t n_heads,
    uint32_t head_dim
) {
    if (seq == 0u || n_heads == 0u || head_dim == 0u) return;
    const uint64_t total = static_cast<uint64_t>(seq)
                         * static_cast<uint64_t>(n_heads)
                         * static_cast<uint64_t>(head_dim);
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total) return;

    const uint64_t ld  = static_cast<uint64_t>(seq) * static_cast<uint64_t>(head_dim);
    const uint64_t h   = idx / ld;
    const uint64_t rem = idx % ld;
    const uint64_t t   = rem / static_cast<uint64_t>(head_dim);
    const uint64_t d   = rem % static_cast<uint64_t>(head_dim);
    dst[idx] = src[(t * static_cast<uint64_t>(n_heads) + h) * static_cast<uint64_t>(head_dim) + d];
}

// ============================================================================
// 19. Permute HL -> LH BF16 (`permute_hl_to_lh_bf16`)
//     src[n_heads, seq, head_dim] -> dst[seq, n_heads, head_dim]
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void permute_hl_to_lh_bf16(
    const uint16_t* src,
    uint16_t* dst,
    uint32_t seq,
    uint32_t n_heads,
    uint32_t head_dim
) {
    if (seq == 0u || n_heads == 0u || head_dim == 0u) return;
    const uint64_t total = static_cast<uint64_t>(seq)
                         * static_cast<uint64_t>(n_heads)
                         * static_cast<uint64_t>(head_dim);
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total) return;

    const uint64_t inner = static_cast<uint64_t>(n_heads) * static_cast<uint64_t>(head_dim);
    const uint64_t t   = idx / inner;
    const uint64_t rem = idx % inner;
    const uint64_t h   = rem / static_cast<uint64_t>(head_dim);
    const uint64_t d   = rem % static_cast<uint64_t>(head_dim);
    dst[idx] = src[(h * static_cast<uint64_t>(seq) + t) * static_cast<uint64_t>(head_dim) + d];
}

// ============================================================================
// 20. Fused 3-Way Column Split BF16 (`split_3_bf16`)
//     src[rows, da + db + dc] -> a[rows, da], b[rows, db], c[rows, dc]
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void split_3_bf16(
    const uint16_t* src,
    uint16_t* a,
    uint16_t* b,
    uint16_t* c,
    uint32_t rows,
    uint32_t da,
    uint32_t db,
    uint32_t dc
) {
    const uint64_t stride = static_cast<uint64_t>(da)
                          + static_cast<uint64_t>(db)
                          + static_cast<uint64_t>(dc);
    if (stride == 0ull) return;
    const uint64_t total = static_cast<uint64_t>(rows) * stride;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total) return;

    const uint64_t r = idx / stride;
    const uint64_t col = idx % stride;
    const uint16_t v = src[idx];
    if (col < static_cast<uint64_t>(da)) {
        a[r * static_cast<uint64_t>(da) + col] = v;
    } else if (col < static_cast<uint64_t>(da) + static_cast<uint64_t>(db)) {
        b[r * static_cast<uint64_t>(db) + (col - static_cast<uint64_t>(da))] = v;
    } else {
        c[r * static_cast<uint64_t>(dc) + (col - static_cast<uint64_t>(da) - static_cast<uint64_t>(db))] = v;
    }
}

// ============================================================================
// 21. Add Per-Column Bias to Every Row BF16 (`add_bias_rows_bf16`)
//     x[r, c] += bias[c]
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void add_bias_rows_bf16(
    uint16_t* x,
    const uint16_t* bias,
    uint32_t rows,
    uint32_t dim
) {
    if (dim == 0u) return;
    const uint64_t total = static_cast<uint64_t>(rows) * static_cast<uint64_t>(dim);
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total) return;

    const uint64_t col = idx % static_cast<uint64_t>(dim);
    x[idx] = klearu_f32_to_bf16(klearu_bf16_to_f32(x[idx]) + klearu_bf16_to_f32(bias[col]));
}

// ============================================================================
// 22. In-Place Elementwise Add BF16 (`eadd_bf16`): dst[i] += src[i]
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void eadd_bf16(
    uint16_t* dst,
    const uint16_t* src,
    uint32_t total
) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= static_cast<uint64_t>(total)) return;

    dst[idx] = klearu_f32_to_bf16(klearu_bf16_to_f32(dst[idx]) + klearu_bf16_to_f32(src[idx]));
}

// ============================================================================
// 23. Elementwise Multiply BF16 (`emul_bf16`): out[i] = a[i] * b[i]
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void emul_bf16(
    const uint16_t* a,
    const uint16_t* b,
    uint16_t* out,
    uint32_t total
) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= static_cast<uint64_t>(total)) return;

    out[idx] = klearu_f32_to_bf16(klearu_bf16_to_f32(a[idx]) * klearu_bf16_to_f32(b[idx]));
}

// ============================================================================
// 24. Token Embedding Table Lookup BF16 (`embedding_lookup_bf16`)
//     out[t, d] = table[token_ids[t], d]
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void embedding_lookup_bf16(
    const uint16_t* table,
    const uint32_t* token_ids,
    uint16_t* out,
    uint32_t seq,
    uint32_t dim
) {
    if (dim == 0u) return;
    const uint64_t total = static_cast<uint64_t>(seq) * static_cast<uint64_t>(dim);
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total) return;

    const uint64_t t = idx / static_cast<uint64_t>(dim);
    const uint64_t d = idx % static_cast<uint64_t>(dim);
    const uint32_t tok = token_ids[t];
    out[idx] = table[static_cast<uint64_t>(tok) * static_cast<uint64_t>(dim) + d];
}

// ============================================================================
// 25. Zero-Sync KV-Cache Append BF16 (`kv_cache_append_bf16`)
//     src_hl[n_kv_heads, src_len, head_dim]
//       -> cache_hl[n_kv_heads, cache_max_seq, head_dim] at cache_offset.
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void kv_cache_append_bf16(
    const uint16_t* src_hl,
    uint16_t* cache_hl,
    uint32_t n_kv_heads,
    uint32_t src_len,
    uint32_t cache_max_seq,
    uint32_t cache_offset,
    uint32_t head_dim
) {
    if (n_kv_heads == 0u || src_len == 0u || head_dim == 0u) return;
    const uint64_t total = static_cast<uint64_t>(n_kv_heads)
                         * static_cast<uint64_t>(src_len)
                         * static_cast<uint64_t>(head_dim);
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total) return;

    const uint64_t sd  = static_cast<uint64_t>(src_len) * static_cast<uint64_t>(head_dim);
    const uint64_t h   = idx / sd;
    const uint64_t rem = idx % sd;
    const uint64_t s   = rem / static_cast<uint64_t>(head_dim);
    const uint64_t d   = rem % static_cast<uint64_t>(head_dim);
    const uint64_t dst_pos = static_cast<uint64_t>(cache_offset) + s;
    if (dst_pos < static_cast<uint64_t>(cache_max_seq)) {
        cache_hl[(h * static_cast<uint64_t>(cache_max_seq) + dst_pos)
                 * static_cast<uint64_t>(head_dim) + d] = src_hl[idx];
    }
}

// ============================================================================
// 26. NHWC im2col BF16 (`im2col_nhwc_bf16`)
//     x_nhwc[N, H, W, C_in] -> col[N * out_h * out_w, C_in * kH * kW]
//     Inner column order is `(ci, ky, kx)` matching PyTorch/Klearu OIHW weights
//     `[C_out, C_in, kH, kW]` directly via `sgemm_bf16_nt(col, weight, out_nhwc)`.
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void im2col_nhwc_bf16(
    const uint16_t* x_nhwc,
    uint16_t* col,
    uint32_t N,
    uint32_t H,
    uint32_t W,
    uint32_t C_in,
    uint32_t kH,
    uint32_t kW,
    uint32_t stride_h,
    uint32_t stride_w,
    uint32_t pad_h,
    uint32_t pad_w,
    uint32_t out_h,
    uint32_t out_w
) {
    if (N == 0u || C_in == 0u || kH == 0u || kW == 0u || out_h == 0u || out_w == 0u) return;
    const uint64_t k_col = static_cast<uint64_t>(C_in)
                         * static_cast<uint64_t>(kH)
                         * static_cast<uint64_t>(kW);
    const uint64_t out_hw = static_cast<uint64_t>(out_h) * static_cast<uint64_t>(out_w);
    const uint64_t m_rows = static_cast<uint64_t>(N) * out_hw;
    const uint64_t total = m_rows * k_col;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total) return;

    const uint64_t row = idx / k_col;
    const uint64_t kk  = idx % k_col;

    const uint64_t n    = row / out_hw;
    const uint64_t orem = row % out_hw;
    const uint32_t oy   = static_cast<uint32_t>(orem / static_cast<uint64_t>(out_w));
    const uint32_t ox   = static_cast<uint32_t>(orem % static_cast<uint64_t>(out_w));

    const uint64_t khw  = static_cast<uint64_t>(kH) * static_cast<uint64_t>(kW);
    const uint32_t ci   = static_cast<uint32_t>(kk / khw);
    const uint64_t krem = kk % khw;
    const uint32_t ky   = static_cast<uint32_t>(krem / static_cast<uint64_t>(kW));
    const uint32_t kx   = static_cast<uint32_t>(krem % static_cast<uint64_t>(kW));

    const int32_t y_in = static_cast<int32_t>(oy * stride_h + ky) - static_cast<int32_t>(pad_h);
    const int32_t x_in = static_cast<int32_t>(ox * stride_w + kx) - static_cast<int32_t>(pad_w);

    if (y_in < 0 || y_in >= static_cast<int32_t>(H)
        || x_in < 0 || x_in >= static_cast<int32_t>(W)) {
        col[idx] = 0u;
    } else {
        const uint64_t src_idx = (((n * static_cast<uint64_t>(H) + static_cast<uint64_t>(y_in))
                                 * static_cast<uint64_t>(W) + static_cast<uint64_t>(x_in))
                                 * static_cast<uint64_t>(C_in)) + static_cast<uint64_t>(ci);
        col[idx] = x_nhwc[src_idx];
    }
}

// ============================================================================
// 27. Nearest-Neighbor 2x Upsample NCHW BF16 (`nearest_upsample_2x_bf16`)
//     src[N, C, H, W] -> dst[N, C, 2*H, 2*W]
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void nearest_upsample_2x_bf16(
    const uint16_t* src,
    uint16_t* dst,
    uint32_t N,
    uint32_t C,
    uint32_t H,
    uint32_t W
) {
    if (N == 0u || C == 0u || H == 0u || W == 0u) return;
    const uint64_t hw = static_cast<uint64_t>(H) * static_cast<uint64_t>(W);
    const uint64_t total_in = static_cast<uint64_t>(N) * static_cast<uint64_t>(C) * hw;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total_in) return;

    const uint64_t nc  = idx / hw;
    const uint64_t rem = idx % hw;
    const uint64_t hi  = rem / static_cast<uint64_t>(W);
    const uint64_t wi  = rem % static_cast<uint64_t>(W);

    const uint16_t v  = src[idx];
    const uint64_t h2 = static_cast<uint64_t>(H) * 2ull;
    const uint64_t w2 = static_cast<uint64_t>(W) * 2ull;
    const uint64_t out_base = (nc * h2 + hi * 2ull) * w2 + wi * 2ull;
    dst[out_base]             = v;
    dst[out_base + 1ull]      = v;
    dst[out_base + w2]        = v;
    dst[out_base + w2 + 1ull] = v;
}

// ============================================================================
// 28. NCHW <-> NHWC Layout Conversion BF16 (`nchw_nhwc_convert_bf16`)
//     to_nhwc != 0: src[N, C, H, W] -> dst[N, H, W, C]
//     to_nhwc == 0: src[N, H, W, C] -> dst[N, C, H, W]
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void nchw_nhwc_convert_bf16(
    const uint16_t* src,
    uint16_t* dst,
    uint32_t N,
    uint32_t C,
    uint32_t H,
    uint32_t W,
    uint32_t to_nhwc
) {
    if (N == 0u || C == 0u || H == 0u || W == 0u) return;
    const uint64_t hw  = static_cast<uint64_t>(H) * static_cast<uint64_t>(W);
    const uint64_t chw = static_cast<uint64_t>(C) * hw;
    const uint64_t total = static_cast<uint64_t>(N) * chw;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total) return;

    const uint64_t ni  = idx / chw;
    const uint64_t pos = idx % chw;
    if (to_nhwc != 0u) {
        const uint64_t j  = pos / static_cast<uint64_t>(C);
        const uint64_t ci = pos % static_cast<uint64_t>(C);
        dst[idx] = src[ni * chw + ci * hw + j];
    } else {
        const uint64_t ci = pos / hw;
        const uint64_t j  = pos % hw;
        dst[idx] = src[ni * chw + j * static_cast<uint64_t>(C) + ci];
    }
}

// ============================================================================
// 29. NCHW Channel Concatenation BF16 (`cat_channels_nchw_bf16`)
//     a[N, C_a, HW] | b[N, C_b, HW] -> out[N, C_a + C_b, HW]
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void cat_channels_nchw_bf16(
    const uint16_t* a,
    const uint16_t* b,
    uint16_t* out,
    uint32_t N,
    uint32_t C_a,
    uint32_t C_b,
    uint32_t HW
) {
    const uint64_t c_tot = static_cast<uint64_t>(C_a) + static_cast<uint64_t>(C_b);
    if (N == 0u || c_tot == 0ull || HW == 0u) return;
    const uint64_t chw = c_tot * static_cast<uint64_t>(HW);
    const uint64_t total = static_cast<uint64_t>(N) * chw;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total) return;

    const uint64_t ni  = idx / chw;
    const uint64_t pos = idx % chw;
    const uint64_t ci  = pos / static_cast<uint64_t>(HW);
    const uint64_t hi  = pos % static_cast<uint64_t>(HW);
    if (ci < static_cast<uint64_t>(C_a)) {
        out[idx] = a[(ni * static_cast<uint64_t>(C_a) + ci) * static_cast<uint64_t>(HW) + hi];
    } else {
        out[idx] = b[(ni * static_cast<uint64_t>(C_b) + (ci - static_cast<uint64_t>(C_a)))
                     * static_cast<uint64_t>(HW) + hi];
    }
}
