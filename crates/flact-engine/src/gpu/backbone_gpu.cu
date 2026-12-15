#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>

// ============================================================================
// FLACT RTX 4060 (SM 8.9, 8 GB VRAM) Always-Active Backbone Kernels
// Target Model: GLM-5.3-Flash (Glm5Next)
//   - 4-stream mHC (HC_MULT = 4, Sinkhorn-20, HC_DIM = 16384, HC_EPS = 1e-6)
//   - Fused warp-reduced RMSNorm (N = 4096, 1536, 512, 128) & LayerNorm(128)
//   - KDA Linear Attention (64 heads x 128 dim, conv1d k=4 + SiLU, L2 norm,
//     channel-wise decay >= -5.0, gated o_norm) with:
//       * Fast B=1 single-launch decode (1 block/head, 128 threads/block)
//       * Exact B<=4 zero-clone WY speculative verify + conditional commit
//   - Matrix-Absorbed NoPE Sparse MLA Decode (64 heads x 256 dim, latent 512,
//     online FlashDecoding softmax, FP32 / BF16 / Zero-LUT Q4 + Lightning Indexer)
//   - Zero-LUT 3-PRMT Q4 GEMV (B=1..4) & Fused SwiGLU Shared Expert (clamp +-10)
//   - Exact Top-8 No-Aux-Loss Sigmoid Router (routed_scaling_factor = 2.5)
// ============================================================================

static constexpr int HC_MULT = 4;
static constexpr int HIDDEN = 4096;
static constexpr int HC_DIM = HC_MULT * HIDDEN; // 16384

static constexpr int KDA_HEADS = 64;
static constexpr int KDA_HEAD_DIM = 128;
static constexpr int KDA_PROJ = KDA_HEADS * KDA_HEAD_DIM; // 8192
static constexpr int KDA_CONV_K = 4;
static constexpr float KDA_GATE_LOWER_BOUND = -5.0f;
static constexpr float KDA_L2_EPS = 1e-6f;
static constexpr float KDA_SCALE = 0.08838834764831845f; // 1 / sqrt(128)

static constexpr int MLA_Q_LORA = 1536;
static constexpr int MLA_KV_LORA = 512;
static constexpr int MLA_HEADS = 64;
static constexpr int MLA_HEAD_DIM = 256;
static constexpr int MLA_IDX_HEADS = 32;
static constexpr int MLA_IDX_DIM = 128;
static constexpr float MLA_SCALE = 0.0625f; // 1 / sqrt(256)

static constexpr int MAX_BATCH = 8;
static constexpr float SWIGLU_LIMIT = 10.0f;
static constexpr int ROUTER_TOPK = 8;
static constexpr float NEG_MAX_F = -3.402823466e+38f;
static constexpr float INV_SQRT_4096 = 0.015625f; // exact 1 / 64 = 1 / sqrt(4096)

// Exact 16-level Lloyd-Max Q4 int8 levels (matching flact_core::q4 & tier4_gpu.cu):
//   {-27,-21,-17,-14} = 0xF2EFEBE5
//   {-11, -8, -5, -2} = 0xFEFBF8F5
//   { +2, +5, +8,+11} = 0x0B080502
//   {+14,+17,+21,+27} = 0x1B15110E
static constexpr uint32_t Q4_0 = 0xF2EFEBE5u;
static constexpr uint32_t Q4_1 = 0xFEFBF8F5u;
static constexpr uint32_t Q4_2 = 0x0B080502u;
static constexpr uint32_t Q4_3 = 0x1B15110Eu;

static constexpr int Q4_ACT_NONE = 0;
static constexpr int Q4_ACT_SILU_CLAMPED = 1;
static constexpr int Q4_ACT_MUL_GATE = 2;
static constexpr int Q4_ACT_ADD = 3;

struct MhcCoeffsC {
    float h_pre[4];
    float h_post[4];
    float h_res[4][4];
};

__device__ __forceinline__ float2 bf16x2_u32_to_f2(uint32_t bits) {
    return make_float2(
        __uint_as_float(bits << 16),
        __uint_as_float(bits & 0xFFFF0000u)
    );
}

__device__ __forceinline__ float f16_u16_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint16_t f32_to_f16_u16(float x) {
    const __half h = __float2half_rn(x);
    return *reinterpret_cast<const uint16_t*>(&h);
}

static constexpr float F16_MAX_FINITE = 65504.0f;

__device__ __forceinline__ uint16_t f32_to_f16_clamped_u16(float x) {
    const float xc = fminf(fmaxf(x, -F16_MAX_FINITE), F16_MAX_FINITE);
    return f32_to_f16_u16(xc);
}

__device__ __forceinline__ int pack_f4_to_i8x4(float4 v, float sc) {
    const uint32_t b0 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.x * sc, -127.0f), 127.0f));
    const uint32_t b1 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.y * sc, -127.0f), 127.0f));
    const uint32_t b2 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.z * sc, -127.0f), 127.0f));
    const uint32_t b3 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.w * sc, -127.0f), 127.0f));
    return (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// Order-preserving IEEE-754 float32 -> uint32_t mapping (-0.0f canonicalized to +0.0f, NaN -> 0u).
__device__ __forceinline__ uint32_t f32_to_ordered_u32(float x) {
    if (isnan(x)) return 0u;
    uint32_t u = __float_as_uint(x);
    if (u == 0x80000000u) u = 0u;
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// Exact 4-step binary decision tree matching flact_core::q4::encode_row_q4 MIDS[15]:
//   {-24.0, -19.0, -15.5, -12.5, -9.5, -6.5, -3.5, 0.0, 3.5, 6.5, 9.5, 12.5, 15.5, 19.0, 24.0}
__device__ __forceinline__ uint32_t quant_lloyd_q4_code(float z) {
    if (z > 0.0f) {
        if (z > 12.5f) {
            if (z > 19.0f) return (z > 24.0f) ? 15u : 14u;
            return (z > 15.5f) ? 13u : 12u;
        } else {
            if (z > 6.5f) return (z > 9.5f) ? 11u : 10u;
            return (z > 3.5f) ? 9u : 8u;
        }
    } else {
        if (z > -12.5f) {
            if (z > -6.5f) return (z > -3.5f) ? 7u : 6u;
            return (z > -9.5f) ? 5u : 4u;
        } else {
            if (z > -19.0f) return (z > -15.5f) ? 3u : 2u;
            return (z > -24.0f) ? 1u : 0u;
        }
    }
}

// ============================================================================
// Device Math & Warp Primitives
// ============================================================================

__device__ __forceinline__ float sigmoid_f(float x) {
    return __fdiv_rn(1.0f, 1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f(float x) {
    return __fdiv_rn(x, 1.0f + expf(-x));
}

__device__ __forceinline__ float silu_clamped_f(float x) {
    float g = fminf(x, SWIGLU_LIMIT);
    return __fdiv_rn(g, 1.0f + expf(-g));
}

__device__ __forceinline__ float softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ int warp_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// +128 unsigned-biased Q4 levels (`signed_byte ^ 0x80`) for zero-I2F exact float unpack:
//   `__uint_as_float(0x4B000000u | u8) - 8388736.0f == (float)signed_level` (0 ULP exact)
static constexpr uint32_t Q4U_0 = Q4_0 ^ 0x80808080u;
static constexpr uint32_t Q4U_1 = Q4_1 ^ 0x80808080u;
static constexpr uint32_t Q4U_2 = Q4_2 ^ 0x80808080u;
static constexpr uint32_t Q4U_3 = Q4_3 ^ 0x80808080u;
static constexpr uint32_t F32_MAGIC_U8 = 0x4B000000u; // 2^23 = 8388608.0f
static constexpr float    F32_BIAS_U8  = 8388736.0f;  // 2^23 + 128.0f

__device__ __forceinline__ int unpack_q4_lo(uint32_t w) {
    const uint32_t s7 = w & 0x7777u;
    const int lo8 = (int)__byte_perm(Q4_0, Q4_1, s7);
    const int hi8 = (int)__byte_perm(Q4_2, Q4_3, s7);
    return (int)__byte_perm(lo8, hi8, 0x3210u | ((w >> 1) & 0x4444u));
}

__device__ __forceinline__ int unpack_q4_hi(uint32_t w) {
    const uint32_t wh = w >> 16;
    const uint32_t s7 = wh & 0x7777u;
    const int lo8 = (int)__byte_perm(Q4_0, Q4_1, s7);
    const int hi8 = (int)__byte_perm(Q4_2, Q4_3, s7);
    return (int)__byte_perm(lo8, hi8, 0x3210u | ((w >> 17) & 0x4444u));
}

__device__ __forceinline__ int unpack_q4(uint32_t sel) {
    return unpack_q4_lo(sel);
}

__device__ __forceinline__ uint32_t unpack_q4_u8_lo(uint32_t w) {
    const uint32_t s7 = w & 0x7777u;
    const uint32_t lo8 = __byte_perm(Q4U_0, Q4U_1, s7);
    const uint32_t hi8 = __byte_perm(Q4U_2, Q4U_3, s7);
    return __byte_perm(lo8, hi8, 0x3210u | ((w >> 1) & 0x4444u));
}

__device__ __forceinline__ uint32_t unpack_q4_u8_hi(uint32_t w) {
    const uint32_t wh = w >> 16;
    const uint32_t s7 = wh & 0x7777u;
    const uint32_t lo8 = __byte_perm(Q4U_0, Q4U_1, s7);
    const uint32_t hi8 = __byte_perm(Q4U_2, Q4U_3, s7);
    return __byte_perm(lo8, hi8, 0x3210u | ((w >> 17) & 0x4444u));
}

__device__ __forceinline__ float block128_sum_f32(float v, float s_red[4]) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    v = warp_sum_f32(v);
    if (lane == 0) s_red[wid] = v;
    __syncthreads();
    float total = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
    __syncthreads();
    return total;
}

__device__ __forceinline__ double block128_sum_f64(double v, double s_red[4]) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    v = warp_sum_f64(v);
    if (lane == 0) s_red[wid] = v;
    __syncthreads();
    double total = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
    __syncthreads();
    return total;
}

// ============================================================================
// 1. mHC Coeffs + Sinkhorn-20 + Pre-Mix (2-Stage Full-24-SM Split-K, B = 1..=8)
//    Stage 1: grid=(3, 32) = 96 blocks x 256 thr (exact 4 blocks/SM on RTX 4060!)
//             Reads fn_w[24, 16384] ONCE across all B tokens with zero-conflict
//             swizzled SMEM, storing 832 deterministic partials/tok into d_h_in.
//    Stage 2: grid=B x 256 thr: reduces 32 splits -> Sinkhorn-20 -> L2-hot pre-mix
//             overwriting d_h_in[B, 4096]. Zero external scratch, zero atomics!
// ============================================================================

template <int B>
__global__ void __launch_bounds__(256, (B <= 4) ? 4 : 3) mhc_gemv_f32_split_kernel(
    const float* __restrict__ x_all,
    const float* __restrict__ fn_w,
    float* __restrict__ h_in_all
) {
    // 512 floats/split = 128 float4s = 4 x 32 float4s (0 bank conflicts!)
    __shared__ float4 s_x[B][4][32];
    __shared__ double s_ss[B][4];

    const int row_grp = (int)blockIdx.x; // 0..2 (8 rows per block -> 24 rows total)
    const int k_split = (int)blockIdx.y; // 0..31 (512 cols per split -> 16384 cols)
    const int tid = (int)threadIdx.x;    // 0..255
    const int wid = tid >> 5;            // 0..7
    const int lane = tid & 31;           // 0..31
    const int r = row_grp * 8 + wid;     // 0..23
    const int k_off_f4 = k_split * 128;

    if (wid < 4) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float4 v = reinterpret_cast<const float4*>(x_all + (size_t)t * HC_DIM)[k_off_f4 + tid];
            s_x[t][wid][lane] = v;
            if (row_grp == 0) {
                const float ss = __fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.y, v.y, v.x * v.x)));
                const double sw = warp_sum_f64((double)ss);
                if (lane == 0) s_ss[t][wid] = sw;
            }
        }
    }
    __syncthreads();

    const float4* w_v4 = reinterpret_cast<const float4*>(fn_w + (size_t)r * HC_DIM) + k_off_f4;
    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    #pragma unroll
    for (int k = 0; k < 4; k += 2) {
        const float4 w0 = w_v4[k * 32 + lane];
        const float4 w1 = w_v4[(k + 1) * 32 + lane];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float4 x0 = s_x[t][k][lane];
            const float4 x1 = s_x[t][k + 1][lane];
            acc[t] = __fmaf_rn(w0.x, x0.x, acc[t]);
            acc[t] = __fmaf_rn(w0.y, x0.y, acc[t]);
            acc[t] = __fmaf_rn(w0.z, x0.z, acc[t]);
            acc[t] = __fmaf_rn(w0.w, x0.w, acc[t]);
            acc[t] = __fmaf_rn(w1.x, x1.x, acc[t]);
            acc[t] = __fmaf_rn(w1.y, x1.y, acc[t]);
            acc[t] = __fmaf_rn(w1.z, x1.z, acc[t]);
            acc[t] = __fmaf_rn(w1.w, x1.w, acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const float d = warp_sum_f32(acc[t]);
        if (lane == 0) {
            h_in_all[(size_t)t * HIDDEN + r * 32 + k_split] = d;
        }
    }
    if (row_grp == 0 && tid < B) {
        const double tot = (s_ss[tid][0] + s_ss[tid][1]) + (s_ss[tid][2] + s_ss[tid][3]);
        uint32_t* u_dst = reinterpret_cast<uint32_t*>(h_in_all + (size_t)tid * HIDDEN);
        u_dst[768 + k_split] = (uint32_t)__double2loint(tot);
        u_dst[800 + k_split] = (uint32_t)__double2hiint(tot);
    }
}

template <int B>
__global__ void __launch_bounds__(256, (B <= 4) ? 4 : 3) mhc_gemv_bf16_split_kernel(
    const float* __restrict__ x_all,
    const uint16_t* __restrict__ fn_w_bf16,
    float* __restrict__ h_in_all
) {
    // Swizzled float4 SMEM: 0 bank conflicts on BOTH cooperative store and BF16 dot read!
    __shared__ float4 s_x[B][4][32];
    __shared__ double s_ss[B][4];

    const int row_grp = (int)blockIdx.x; // 0..2
    const int k_split = (int)blockIdx.y; // 0..31
    const int tid = (int)threadIdx.x;    // 0..255
    const int wid = tid >> 5;            // 0..7
    const int lane = tid & 31;           // 0..31
    const int r = row_grp * 8 + wid;     // 0..23
    const int k_off_f4 = k_split * 128;

    if (wid < 4) {
        const int k_hi = tid >> 6;
        const int lo = (tid >> 1) & 31;
        const int p = tid & 1;
        const int slot = lo ^ (p << 2);
        const int row_s = k_hi * 2 + p;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float4 v = reinterpret_cast<const float4*>(x_all + (size_t)t * HC_DIM)[k_off_f4 + tid];
            s_x[t][row_s][slot] = v;
            if (row_grp == 0) {
                const float ss = __fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.y, v.y, v.x * v.x)));
                const double sw = warp_sum_f64((double)ss);
                if (lane == 0) s_ss[t][wid] = sw;
            }
        }
    }
    __syncthreads();

    // 512 BF16 weights = 64 uint4 -> 2 coalesced 128-bit loads/lane issued together for 2x MLP
    const uint4* w_u4 = reinterpret_cast<const uint4*>(
        fn_w_bf16 + (size_t)r * HC_DIM + (size_t)k_split * 512
    );
    const uint4 raw0 = w_u4[lane];
    const uint4 raw1 = w_u4[lane + 32];
    const uint4 raws[2] = {raw0, raw1};
    const int lane_x4 = lane ^ 4;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const float2 f0 = bf16x2_u32_to_f2(raws[k].x);
        const float2 f1 = bf16x2_u32_to_f2(raws[k].y);
        const float2 f2 = bf16x2_u32_to_f2(raws[k].z);
        const float2 f3 = bf16x2_u32_to_f2(raws[k].w);
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float4 x0 = s_x[t][k * 2 + 0][lane];
            const float4 x1 = s_x[t][k * 2 + 1][lane_x4];
            acc[t] = __fmaf_rn(f0.x, x0.x, acc[t]);
            acc[t] = __fmaf_rn(f0.y, x0.y, acc[t]);
            acc[t] = __fmaf_rn(f1.x, x0.z, acc[t]);
            acc[t] = __fmaf_rn(f1.y, x0.w, acc[t]);
            acc[t] = __fmaf_rn(f2.x, x1.x, acc[t]);
            acc[t] = __fmaf_rn(f2.y, x1.y, acc[t]);
            acc[t] = __fmaf_rn(f3.x, x1.z, acc[t]);
            acc[t] = __fmaf_rn(f3.y, x1.w, acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const float d = warp_sum_f32(acc[t]);
        if (lane == 0) {
            h_in_all[(size_t)t * HIDDEN + r * 32 + k_split] = d;
        }
    }
    if (row_grp == 0 && tid < B) {
        const double tot = (s_ss[tid][0] + s_ss[tid][1]) + (s_ss[tid][2] + s_ss[tid][3]);
        uint32_t* u_dst = reinterpret_cast<uint32_t*>(h_in_all + (size_t)tid * HIDDEN);
        u_dst[768 + k_split] = (uint32_t)__double2loint(tot);
        u_dst[800 + k_split] = (uint32_t)__double2hiint(tot);
    }
}

__global__ void __launch_bounds__(256, 4) mhc_sinkhorn_and_premix_from_partials_kernel(
    const float* __restrict__ x_all,
    const float* __restrict__ base,
    const float* __restrict__ scale,
    float eps,
    int sinkhorn_iters,
    float* __restrict__ h_in_all,
    MhcCoeffsC* __restrict__ coeffs_out_all
) {
    __shared__ float s_raw[24];
    __shared__ double s_ss_tot;
    __shared__ MhcCoeffsC s_coeffs;

    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x; // 0..255 (8 warps)
    const int wid = tid >> 5;         // 0..7
    const int lane = tid & 31;        // 0..31

    float* base_b = h_in_all + (size_t)b * HIDDEN;

    // Reduce all 24 rows (32 splits/row) in parallel across 8 warps (3 rows/warp)
    #pragma unroll
    for (int rr = 0; rr < 3; ++rr) {
        const int r = wid + rr * 8;
        const float d = warp_sum_f32(base_b[r * 32 + lane]);
        if (lane == 0) s_raw[r] = d;
    }
    if (wid == 0) {
        const uint32_t* u_b = reinterpret_cast<const uint32_t*>(base_b);
        const double d_ss = __hiloint2double((int)u_b[800 + lane], (int)u_b[768 + lane]);
        const double tot = warp_sum_f64(d_ss);
        if (lane == 0) s_ss_tot = tot;
    }
    __syncthreads();

    // Thread 0 computes exact Glm5NextTextHyperConnection H_pre, H_post, and Sinkhorn-20 H_res
    if (tid == 0) {
        const float inv_rms = (float)(1.0 / sqrt(s_ss_tot / (double)HC_DIM + (double)eps));
        const float a_pre = scale[0];
        const float a_post = scale[1];
        const float a_res = scale[2];

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float raw_pre = s_raw[i] * inv_rms;
            const float raw_post = s_raw[4 + i] * inv_rms;
            s_coeffs.h_pre[i] = sigmoid_f(__fmaf_rn(a_pre, raw_pre, base[i])) + eps;
            s_coeffs.h_post[i] = 2.0f * sigmoid_f(__fmaf_rn(a_post, raw_post, base[4 + i]));
        }

        float m[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float lg0 = __fmaf_rn(a_res, s_raw[8 + r * 4 + 0] * inv_rms, base[8 + r * 4 + 0]);
            const float lg1 = __fmaf_rn(a_res, s_raw[8 + r * 4 + 1] * inv_rms, base[8 + r * 4 + 1]);
            const float lg2 = __fmaf_rn(a_res, s_raw[8 + r * 4 + 2] * inv_rms, base[8 + r * 4 + 2]);
            const float lg3 = __fmaf_rn(a_res, s_raw[8 + r * 4 + 3] * inv_rms, base[8 + r * 4 + 3]);
            const float rmax = fmaxf(fmaxf(lg0, lg1), fmaxf(lg2, lg3));
            const float e0 = expf(lg0 - rmax);
            const float e1 = expf(lg1 - rmax);
            const float e2 = expf(lg2 - rmax);
            const float e3 = expf(lg3 - rmax);
            const float rinv = __fdiv_rn(1.0f, e0 + e1 + e2 + e3);
            m[r][0] = e0 * rinv + eps;
            m[r][1] = e1 * rinv + eps;
            m[r][2] = e2 * rinv + eps;
            m[r][3] = e3 * rinv + eps;
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float s = m[0][c] + m[1][c] + m[2][c] + m[3][c] + eps;
            const float inv = __fdiv_rn(1.0f, s);
            #pragma unroll
            for (int r = 0; r < 4; ++r) m[r][c] *= inv;
        }
        for (int it = 0; it < sinkhorn_iters - 1; ++it) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float s = m[r][0] + m[r][1] + m[r][2] + m[r][3] + eps;
                const float inv = __fdiv_rn(1.0f, s);
                #pragma unroll
                for (int c = 0; c < 4; ++c) m[r][c] *= inv;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float s = m[0][c] + m[1][c] + m[2][c] + m[3][c] + eps;
                const float inv = __fdiv_rn(1.0f, s);
                #pragma unroll
                for (int r = 0; r < 4; ++r) m[r][c] *= inv;
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                s_coeffs.h_res[r][c] = m[r][c];
            }
        }
        coeffs_out_all[b] = s_coeffs;
    }
    __syncthreads();

    // L2-hot pre-mix: 256 threads x 4 float4s = exact 1024 float4s = 4096 floats
    const float p0 = s_coeffs.h_pre[0];
    const float p1 = s_coeffs.h_pre[1];
    const float p2 = s_coeffs.h_pre[2];
    const float p3 = s_coeffs.h_pre[3];
    const float4* x_b_v4 = reinterpret_cast<const float4*>(x_all + (size_t)b * HC_DIM);
    float4* h_in_v4 = reinterpret_cast<float4*>(base_b);

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = tid + k * 256;
        const float4 x0 = x_b_v4[0 * (HIDDEN / 4) + i];
        const float4 x1 = x_b_v4[1 * (HIDDEN / 4) + i];
        const float4 x2 = x_b_v4[2 * (HIDDEN / 4) + i];
        const float4 x3 = x_b_v4[3 * (HIDDEN / 4) + i];
        float4 o;
        o.x = __fmaf_rn(p3, x3.x, __fmaf_rn(p2, x2.x, __fmaf_rn(p1, x1.x, p0 * x0.x)));
        o.y = __fmaf_rn(p3, x3.y, __fmaf_rn(p2, x2.y, __fmaf_rn(p1, x1.y, p0 * x0.y)));
        o.z = __fmaf_rn(p3, x3.z, __fmaf_rn(p2, x2.z, __fmaf_rn(p1, x1.z, p0 * x0.z)));
        o.w = __fmaf_rn(p3, x3.w, __fmaf_rn(p2, x2.w, __fmaf_rn(p1, x1.w, p0 * x0.w)));
        h_in_v4[i] = o;
    }
}

// Fused Stage 2: partials reduction + Sinkhorn-20 + register-resident pre-mix
//                + RMSNorm(4096) + symmetric per-token int8 quantization.
// Eliminates the global memory write/read round-trip of `h_in[batch, 4096]` and
// removes one full kernel launch per mHC+RMSNorm pair (90 launches/target forward).
// Bit-exact equivalent to `mhc_sinkhorn_and_premix_from_partials_kernel` followed
// by `rmsnorm_quant_i8_fixed_v4_kernel<HIDDEN, 256>`.
__global__ void __launch_bounds__(256, 4) mhc_sinkhorn_premix_rmsnorm_quant_i8_from_partials_kernel(
    const float* __restrict__ x_all,
    const float* __restrict__ base,
    const float* __restrict__ scale,
    float hc_eps,
    int sinkhorn_iters,
    const float* partials_all,       // [batch, 4096] scratch from Stage 1 (only [0..831]/tok read)
    MhcCoeffsC* __restrict__ coeffs_out_all,
    const float* __restrict__ norm_w,
    float rms_eps,
    float* norm_out_all,             // nullable [batch, 4096] (may safely alias partials_all)
    int* __restrict__ x_i8_all,      // [batch, 1024] packed i8x4
    float* __restrict__ x_inv_sc_all // [batch]
) {
    __shared__ float s_raw[24];
    __shared__ double s_ss_tot;
    __shared__ MhcCoeffsC s_coeffs;
    __shared__ double s_w[8];
    __shared__ float s_wmax[8];
    __shared__ float s_inv;
    __shared__ float s_sc;

    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x; // 0..255 (8 warps)
    const int wid = tid >> 5;         // 0..7
    const int lane = tid & 31;        // 0..31

    const float* base_b = partials_all + (size_t)b * HIDDEN;

    // 1. Reduce all 24 rows (32 splits/row) + double-precision ss_tot from Stage 1 partials
    #pragma unroll
    for (int rr = 0; rr < 3; ++rr) {
        const int r = wid + rr * 8;
        const float d = warp_sum_f32(base_b[r * 32 + lane]);
        if (lane == 0) s_raw[r] = d;
    }
    if (wid == 0) {
        const uint32_t* u_b = reinterpret_cast<const uint32_t*>(base_b);
        const double d_ss = __hiloint2double((int)u_b[800 + lane], (int)u_b[768 + lane]);
        const double tot = warp_sum_f64(d_ss);
        if (lane == 0) s_ss_tot = tot;
    }
    __syncthreads();

    // 2. Thread 0 computes exact Glm5NextTextHyperConnection H_pre, H_post, and Sinkhorn-20 H_res
    if (tid == 0) {
        const float inv_rms = (float)(1.0 / sqrt(s_ss_tot / (double)HC_DIM + (double)hc_eps));
        const float a_pre = scale[0];
        const float a_post = scale[1];
        const float a_res = scale[2];

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float raw_pre = s_raw[i] * inv_rms;
            const float raw_post = s_raw[4 + i] * inv_rms;
            s_coeffs.h_pre[i] = sigmoid_f(__fmaf_rn(a_pre, raw_pre, base[i])) + hc_eps;
            s_coeffs.h_post[i] = 2.0f * sigmoid_f(__fmaf_rn(a_post, raw_post, base[4 + i]));
        }

        float m[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float lg0 = __fmaf_rn(a_res, s_raw[8 + r * 4 + 0] * inv_rms, base[8 + r * 4 + 0]);
            const float lg1 = __fmaf_rn(a_res, s_raw[8 + r * 4 + 1] * inv_rms, base[8 + r * 4 + 1]);
            const float lg2 = __fmaf_rn(a_res, s_raw[8 + r * 4 + 2] * inv_rms, base[8 + r * 4 + 2]);
            const float lg3 = __fmaf_rn(a_res, s_raw[8 + r * 4 + 3] * inv_rms, base[8 + r * 4 + 3]);
            const float rmax = fmaxf(fmaxf(lg0, lg1), fmaxf(lg2, lg3));
            const float e0 = expf(lg0 - rmax);
            const float e1 = expf(lg1 - rmax);
            const float e2 = expf(lg2 - rmax);
            const float e3 = expf(lg3 - rmax);
            const float rinv = __fdiv_rn(1.0f, e0 + e1 + e2 + e3);
            m[r][0] = e0 * rinv + hc_eps;
            m[r][1] = e1 * rinv + hc_eps;
            m[r][2] = e2 * rinv + hc_eps;
            m[r][3] = e3 * rinv + hc_eps;
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float s = m[0][c] + m[1][c] + m[2][c] + m[3][c] + hc_eps;
            const float inv = __fdiv_rn(1.0f, s);
            #pragma unroll
            for (int r = 0; r < 4; ++r) m[r][c] *= inv;
        }
        for (int it = 0; it < sinkhorn_iters - 1; ++it) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float s = m[r][0] + m[r][1] + m[r][2] + m[r][3] + hc_eps;
                const float inv = __fdiv_rn(1.0f, s);
                #pragma unroll
                for (int c = 0; c < 4; ++c) m[r][c] *= inv;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float s = m[0][c] + m[1][c] + m[2][c] + m[3][c] + hc_eps;
                const float inv = __fdiv_rn(1.0f, s);
                #pragma unroll
                for (int r = 0; r < 4; ++r) m[r][c] *= inv;
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                s_coeffs.h_res[r][c] = m[r][c];
            }
        }
        coeffs_out_all[b] = s_coeffs;
    }
    __syncthreads();

    // 3. Register-resident pre-mix (16 floats/thread = 4 float4s) + sum-of-squares for RMSNorm
    const float p0 = s_coeffs.h_pre[0];
    const float p1 = s_coeffs.h_pre[1];
    const float p2 = s_coeffs.h_pre[2];
    const float p3 = s_coeffs.h_pre[3];
    const float4* x_b_v4 = reinterpret_cast<const float4*>(x_all + (size_t)b * HC_DIM);

    float4 hv[4];
    float ss_f = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = tid + k * 256;
        const float4 x0 = x_b_v4[0 * (HIDDEN / 4) + i];
        const float4 x1 = x_b_v4[1 * (HIDDEN / 4) + i];
        const float4 x2 = x_b_v4[2 * (HIDDEN / 4) + i];
        const float4 x3 = x_b_v4[3 * (HIDDEN / 4) + i];
        float4 o;
        o.x = __fmaf_rn(p3, x3.x, __fmaf_rn(p2, x2.x, __fmaf_rn(p1, x1.x, p0 * x0.x)));
        o.y = __fmaf_rn(p3, x3.y, __fmaf_rn(p2, x2.y, __fmaf_rn(p1, x1.y, p0 * x0.y)));
        o.z = __fmaf_rn(p3, x3.z, __fmaf_rn(p2, x2.z, __fmaf_rn(p1, x1.z, p0 * x0.z)));
        o.w = __fmaf_rn(p3, x3.w, __fmaf_rn(p2, x2.w, __fmaf_rn(p1, x1.w, p0 * x0.w)));
        hv[k] = o;
        ss_f = __fmaf_rn(o.x, o.x, ss_f);
        ss_f = __fmaf_rn(o.y, o.y, ss_f);
        ss_f = __fmaf_rn(o.z, o.z, ss_f);
        ss_f = __fmaf_rn(o.w, o.w, ss_f);
    }

    // 4. Block-wide double-precision RMSNorm inv_rms
    const double ss = warp_sum_f64((double)ss_f);
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        s_inv = (float)(1.0 / sqrt(tot / (double)HIDDEN + (double)rms_eps));
    }
    __syncthreads();
    const float inv = s_inv;

    // 5. Apply RMSNorm weight, optionally store FP32 norm_out, and compute per-thread absmax
    const float4* w4 = reinterpret_cast<const float4*>(norm_w);
    float4* o4 = (norm_out_all != nullptr)
        ? reinterpret_cast<float4*>(norm_out_all + (size_t)b * HIDDEN)
        : nullptr;
    float lm = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * 256;
        const float4 wv = w4[idx];
        float4 y;
        y.x = hv[k].x * inv * wv.x;
        y.y = hv[k].y * inv * wv.y;
        y.z = hv[k].z * inv * wv.z;
        y.w = hv[k].w * inv * wv.w;
        hv[k] = y;
        if (o4 != nullptr) o4[idx] = y;
        lm = fmaxf(lm, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
    }

    // 6. Block-wide absmax -> symmetric per-token int8 quantization
    lm = warp_max_f32(lm);
    if (lane == 0) s_wmax[wid] = lm;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
        m = fmaxf(m, 1e-12f);
        x_inv_sc_all[b] = m / 127.0f;
        s_sc = 127.0f / m;
    }
    __syncthreads();
    const float sc = s_sc;

    int* q_out = x_i8_all + (size_t)b * (HIDDEN / 4);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * 256;
        q_out[idx] = pack_f4_to_i8x4(hv[k], sc);
    }
}

// ============================================================================
// 2. Fused mHC Post-Mix: x_next = H_res @ x + H_post^T @ h_out across [4, 4096]
//    32 threads/block x (32, batch) -> fills all 24 SMs even at batch=1!
// ============================================================================

__global__ void __launch_bounds__(32, 16) mhc_postmix_kernel(
    const MhcCoeffsC* __restrict__ coeffs_all,
    const float* x_all,
    const float* __restrict__ h_out_all,
    float* x_next_all
) {
    const int d4 = (int)blockIdx.x * 32 + (int)threadIdx.x; // 0..1023
    if (d4 >= HIDDEN / 4) return;
    const int b = (int)blockIdx.y;

    const MhcCoeffsC c = coeffs_all[b];
    const float4* x_v4 = reinterpret_cast<const float4*>(x_all + (size_t)b * HC_DIM);
    const float4* ho_v4 = reinterpret_cast<const float4*>(h_out_all + (size_t)b * HIDDEN);
    float4* xn_v4 = reinterpret_cast<float4*>(x_next_all + (size_t)b * HC_DIM);

    // Load all 4 streams before any store so in-place (x_next == x) is 100% safe!
    const float4 x0 = x_v4[0 * (HIDDEN / 4) + d4];
    const float4 x1 = x_v4[1 * (HIDDEN / 4) + d4];
    const float4 x2 = x_v4[2 * (HIDDEN / 4) + d4];
    const float4 x3 = x_v4[3 * (HIDDEN / 4) + d4];
    const float4 ho = ho_v4[d4];

    // Official Glm5NextTextDecoderLayer: comb.transpose(-1, -2) @ residual + post * h_out
    #pragma unroll
    for (int r = 0; r < HC_MULT; ++r) {
        const float r0 = c.h_res[0][r];
        const float r1 = c.h_res[1][r];
        const float r2 = c.h_res[2][r];
        const float r3 = c.h_res[3][r];
        const float hp = c.h_post[r];
        float4 y;
        y.x = __fmaf_rn(hp, ho.x, __fmaf_rn(r3, x3.x, __fmaf_rn(r2, x2.x, __fmaf_rn(r1, x1.x, r0 * x0.x))));
        y.y = __fmaf_rn(hp, ho.y, __fmaf_rn(r3, x3.y, __fmaf_rn(r2, x2.y, __fmaf_rn(r1, x1.y, r0 * x0.y))));
        y.z = __fmaf_rn(hp, ho.z, __fmaf_rn(r3, x3.z, __fmaf_rn(r2, x2.z, __fmaf_rn(r1, x1.z, r0 * x0.z))));
        y.w = __fmaf_rn(hp, ho.w, __fmaf_rn(r3, x3.w, __fmaf_rn(r2, x2.w, __fmaf_rn(r1, x1.w, r0 * x0.w))));
        xn_v4[r * (HIDDEN / 4) + d4] = y;
    }
}

// ============================================================================
// 3. Fused Warp-Reduced RMSNorm (N = 4096, 1536, 512, 128 + general) & LN-128
// ============================================================================

template <int FIXED_N, int THREADS>
__global__ void rmsnorm_fixed_v4_kernel(
    const float* x_all,
    const float* __restrict__ weight,
    float eps,
    float* out_all
) {
    static_assert(FIXED_N % 4 == 0, "FIXED_N must be divisible by 4");
    constexpr int N4 = FIXED_N / 4;
    constexpr int ITERS = (N4 + THREADS - 1) / THREADS;
    constexpr int WARPS = THREADS / 32;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(x_all + (size_t)b * FIXED_N);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    float4* o4 = reinterpret_cast<float4*>(out_all + (size_t)b * FIXED_N);

    float4 xv[ITERS];
    float ss_f = 0.0f;
    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        const int idx = tid + i * THREADS;
        if (idx < N4) {
            float4 v = x4[idx];
            xv[i] = v;
            ss_f = __fmaf_rn(v.x, v.x, ss_f);
            ss_f = __fmaf_rn(v.y, v.y, ss_f);
            ss_f = __fmaf_rn(v.z, v.z, ss_f);
            ss_f = __fmaf_rn(v.w, v.w, ss_f);
        }
    }

    double ss = warp_sum_f64((double)ss_f);
    float inv = 0.0f;
    if constexpr (WARPS == 1) {
        // Pure single-warp reduction, zero __syncthreads()!
        double tot = __shfl_sync(0xFFFFFFFFu, ss, 0);
        inv = (float)(1.0 / sqrt(tot / (double)FIXED_N + (double)eps));
    } else {
        __shared__ double s_w[WARPS];
        __shared__ float s_inv;
        const int wid = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) s_w[wid] = ss;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) tot += s_w[w];
            s_inv = (float)(1.0 / sqrt(tot / (double)FIXED_N + (double)eps));
        }
        __syncthreads();
        inv = s_inv;
    }

    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        const int idx = tid + i * THREADS;
        if (idx < N4) {
            float4 wv = w4[idx];
            float4 y;
            y.x = xv[i].x * inv * wv.x;
            y.y = xv[i].y * inv * wv.y;
            y.z = xv[i].z * inv * wv.z;
            y.w = xv[i].w * inv * wv.w;
            o4[idx] = y;
        }
    }
}

__global__ void rmsnorm_general_kernel(
    const float* x_all,
    const float* __restrict__ weight,
    int N,
    float eps,
    float* out_all
) {
    __shared__ double s_w[8];
    __shared__ float s_inv;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* xb = x_all + (size_t)b * N;
    float* ob = out_all + (size_t)b * N;

    double ss = 0.0;
    for (int i = tid; i < N; i += 256) {
        double v = (double)xb[i];
        ss += v * v;
    }
    ss = warp_sum_f64(ss);
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        s_inv = (float)(1.0 / sqrt(tot / (double)N + (double)eps));
    }
    __syncthreads();
    const float inv = s_inv;
    for (int i = tid; i < N; i += 256) {
        ob[i] = xb[i] * inv * weight[i];
    }
}

// Fused single-pass RMSNorm + symmetric int8 activation quantization (saves 1 launch + 1 pass)
template <int FIXED_N, int THREADS>
__global__ void __launch_bounds__(THREADS, 4) rmsnorm_quant_i8_fixed_v4_kernel(
    const float* x_all,
    const float* __restrict__ weight,
    float eps,
    float* norm_out_all, // nullable (may alias x_all)
    int* __restrict__ x_i8_all,
    float* __restrict__ x_inv_sc_all
) {
    static_assert(FIXED_N % 4 == 0, "FIXED_N must be divisible by 4");
    constexpr int N4 = FIXED_N / 4;
    constexpr int ITERS = (N4 + THREADS - 1) / THREADS;
    constexpr int WARPS = THREADS / 32;

    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(x_all + (size_t)b * FIXED_N);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    float4* o4 = (norm_out_all != nullptr)
        ? reinterpret_cast<float4*>(norm_out_all + (size_t)b * FIXED_N)
        : nullptr;
    int* q_out = x_i8_all + (size_t)b * N4;

    float4 xv[ITERS];
    float ss_f = 0.0f;
    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        const int idx = tid + i * THREADS;
        if (idx < N4) {
            const float4 v = x4[idx];
            xv[i] = v;
            ss_f = __fmaf_rn(v.x, v.x, ss_f);
            ss_f = __fmaf_rn(v.y, v.y, ss_f);
            ss_f = __fmaf_rn(v.z, v.z, ss_f);
            ss_f = __fmaf_rn(v.w, v.w, ss_f);
        }
    }

    double ss = warp_sum_f64((double)ss_f);
    float inv = 0.0f;
    if constexpr (WARPS == 1) {
        const double tot = __shfl_sync(0xFFFFFFFFu, ss, 0);
        inv = (float)(1.0 / sqrt(tot / (double)FIXED_N + (double)eps));
    } else {
        __shared__ double s_w[WARPS];
        __shared__ float s_inv;
        const int wid = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) s_w[wid] = ss;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) tot += s_w[w];
            s_inv = (float)(1.0 / sqrt(tot / (double)FIXED_N + (double)eps));
        }
        __syncthreads();
        inv = s_inv;
    }

    float lm = 0.0f;
    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        const int idx = tid + i * THREADS;
        if (idx < N4) {
            const float4 wv = w4[idx];
            float4 y;
            y.x = xv[i].x * inv * wv.x;
            y.y = xv[i].y * inv * wv.y;
            y.z = xv[i].z * inv * wv.z;
            y.w = xv[i].w * inv * wv.w;
            xv[i] = y;
            if (o4 != nullptr) o4[idx] = y;
            lm = fmaxf(lm, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
        }
    }

    lm = warp_max_f32(lm);
    float sc = 0.0f;
    if constexpr (WARPS == 1) {
        float m = __shfl_sync(0xFFFFFFFFu, lm, 0);
        m = fmaxf(m, 1e-12f);
        if (tid == 0) x_inv_sc_all[b] = m / 127.0f;
        sc = 127.0f / m;
    } else {
        __shared__ float s_wmax[WARPS];
        __shared__ float s_sc;
        const int wid = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) s_wmax[wid] = lm;
        __syncthreads();
        if (tid == 0) {
            float m = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) m = fmaxf(m, s_wmax[w]);
            m = fmaxf(m, 1e-12f);
            x_inv_sc_all[b] = m / 127.0f;
            s_sc = 127.0f / m;
        }
        __syncthreads();
        sc = s_sc;
    }

    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        const int idx = tid + i * THREADS;
        if (idx < N4) {
            q_out[idx] = pack_f4_to_i8x4(xv[i], sc);
        }
    }
}

__global__ void rmsnorm_quant_i8_general_kernel(
    const float* x_all,
    const float* __restrict__ weight,
    int N,
    float eps,
    float* norm_out_all,
    int* __restrict__ x_i8_all,
    float* __restrict__ x_inv_sc_all
) {
    __shared__ double s_w[8];
    __shared__ float s_wmax[8];
    __shared__ float s_inv;
    __shared__ float s_sc;

    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int N4 = N >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x_all + (size_t)b * N);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    float4* o4 = (norm_out_all != nullptr)
        ? reinterpret_cast<float4*>(norm_out_all + (size_t)b * N)
        : nullptr;

    double ss = 0.0;
    for (int i = tid; i < N4; i += 256) {
        const float4 v = x4[i];
        ss += (double)v.x * (double)v.x + (double)v.y * (double)v.y
            + (double)v.z * (double)v.z + (double)v.w * (double)v.w;
    }
    ss = warp_sum_f64(ss);
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        s_inv = (float)(1.0 / sqrt(tot / (double)N + (double)eps));
    }
    __syncthreads();

    const float inv = s_inv;
    float lm = 0.0f;
    for (int i = tid; i < N4; i += 256) {
        const float4 v = x4[i];
        const float4 wv = w4[i];
        float4 y;
        y.x = v.x * inv * wv.x;
        y.y = v.y * inv * wv.y;
        y.z = v.z * inv * wv.z;
        y.w = v.w * inv * wv.w;
        if (o4 != nullptr) o4[i] = y;
        lm = fmaxf(lm, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
    }
    lm = warp_max_f32(lm);
    if (lane == 0) s_wmax[wid] = lm;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
        m = fmaxf(m, 1e-12f);
        x_inv_sc_all[b] = m / 127.0f;
        s_sc = 127.0f / m;
    }
    __syncthreads();

    const float sc = s_sc;
    int* q_out = x_i8_all + (size_t)b * N4;
    if (o4 != nullptr) {
        for (int i = tid; i < N4; i += 256) {
            q_out[i] = pack_f4_to_i8x4(o4[i], sc);
        }
    } else {
        for (int i = tid; i < N4; i += 256) {
            const float4 v = x4[i];
            const float4 wv = w4[i];
            float4 y;
            y.x = v.x * inv * wv.x;
            y.y = v.y * inv * wv.y;
            y.z = v.z * inv * wv.z;
            y.w = v.w * inv * wv.w;
            q_out[i] = pack_f4_to_i8x4(y, sc);
        }
    }
}

// Single-warp LayerNorm(128) for MLA Lightning Indexer `k_norm`
__global__ void layernorm_128_kernel(
    const float* x_all,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float eps,
    float* out_all
) {
    const int b = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    const float4* x4 = reinterpret_cast<const float4*>(x_all + (size_t)b * 128);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    const float4* b4 = reinterpret_cast<const float4*>(bias);
    float4* o4 = reinterpret_cast<float4*>(out_all + (size_t)b * 128);

    const float4 v = x4[lane];
    double s1 = (double)v.x + (double)v.y + (double)v.z + (double)v.w;
    s1 = warp_sum_f64(s1);
    const float mean = (float)(__shfl_sync(0xFFFFFFFFu, s1, 0) / 128.0);

    double d0 = (double)(v.x - mean);
    double d1 = (double)(v.y - mean);
    double d2 = (double)(v.z - mean);
    double d3 = (double)(v.w - mean);
    double s2 = warp_sum_f64(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
    const float var = (float)(__shfl_sync(0xFFFFFFFFu, s2, 0) / 128.0);
    const float inv = __fdiv_rn(1.0f, sqrtf(var + eps));

    const float4 wv = w4[lane];
    const float4 bv = b4[lane];
    float4 y;
    y.x = __fmaf_rn((v.x - mean) * inv, wv.x, bv.x);
    y.y = __fmaf_rn((v.y - mean) * inv, wv.y, bv.y);
    y.z = __fmaf_rn((v.z - mean) * inv, wv.z, bv.z);
    y.w = __fmaf_rn((v.w - mean) * inv, wv.w, bv.w);
    o4[lane] = y;
}

// ============================================================================
// 4. KDA Linear Attention: Fast B=1 Decode + Exact B<=4 Zero-Clone WY Verify
//    64 blocks = 1 block/head, 128 threads/block (thread c owns column c of S)
// ============================================================================

__global__ void __launch_bounds__(128, 8) kda_step_b1_kernel(
    const float* __restrict__ raw_q,
    const float* __restrict__ raw_k,
    const float* __restrict__ raw_v,
    const float* __restrict__ f_full,
    const float* __restrict__ beta_raw,
    const float* __restrict__ g_in,
    const float* __restrict__ q_conv1d,
    const float* __restrict__ k_conv1d,
    const float* __restrict__ v_conv1d,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm,
    float rms_eps,
    float* __restrict__ s_state,
    float* __restrict__ q_hist,
    float* __restrict__ k_hist,
    float* __restrict__ v_hist,
    float* __restrict__ y_gated_out
) {
    // 2.1 KB SMEM -> leaves >98 KB L1 cache per SM for S[h] (64 KB)!
    __shared__ float s_k[KDA_HEAD_DIM];
    __shared__ float s_alpha[KDA_HEAD_DIM];
    __shared__ float s_kg[KDA_HEAD_DIM];
    __shared__ float s_qg[KDA_HEAD_DIM];
    __shared__ double s_red_d[4];
    __shared__ float s_red_f[4];

    const int h = blockIdx.x;
    const int c = threadIdx.x; // 0..127
    const int wid = c >> 5;
    const int lane = c & 31;
    const int idx = h * KDA_HEAD_DIM + c;

    // 1. Causal depthwise conv1d (k=4) + SiLU + shift ring history for q, k, v
    float q_val;
    {
        float h0 = q_hist[0 * KDA_PROJ + idx];
        float h1 = q_hist[1 * KDA_PROJ + idx];
        float h2 = q_hist[2 * KDA_PROJ + idx];
        float r0 = raw_q[idx];
        float4 wc = reinterpret_cast<const float4*>(q_conv1d)[idx];
        q_val = silu_f(__fmaf_rn(r0, wc.w, __fmaf_rn(h2, wc.z, __fmaf_rn(h1, wc.y, h0 * wc.x))));
        q_hist[0 * KDA_PROJ + idx] = h1;
        q_hist[1 * KDA_PROJ + idx] = h2;
        q_hist[2 * KDA_PROJ + idx] = r0;
    }
    float k_val;
    {
        float h0 = k_hist[0 * KDA_PROJ + idx];
        float h1 = k_hist[1 * KDA_PROJ + idx];
        float h2 = k_hist[2 * KDA_PROJ + idx];
        float r0 = raw_k[idx];
        float4 wc = reinterpret_cast<const float4*>(k_conv1d)[idx];
        k_val = silu_f(__fmaf_rn(r0, wc.w, __fmaf_rn(h2, wc.z, __fmaf_rn(h1, wc.y, h0 * wc.x))));
        k_hist[0 * KDA_PROJ + idx] = h1;
        k_hist[1 * KDA_PROJ + idx] = h2;
        k_hist[2 * KDA_PROJ + idx] = r0;
    }
    float v_val;
    {
        float h0 = v_hist[0 * KDA_PROJ + idx];
        float h1 = v_hist[1 * KDA_PROJ + idx];
        float h2 = v_hist[2 * KDA_PROJ + idx];
        float r0 = raw_v[idx];
        float4 wc = reinterpret_cast<const float4*>(v_conv1d)[idx];
        v_val = silu_f(__fmaf_rn(r0, wc.w, __fmaf_rn(h2, wc.z, __fmaf_rn(h1, wc.y, h0 * wc.x))));
        v_hist[0 * KDA_PROJ + idx] = h1;
        v_hist[1 * KDA_PROJ + idx] = h2;
        v_hist[2 * KDA_PROJ + idx] = r0;
    }

    // 2. Per-head L2 norm on q and k (exact: 1 / (sqrt(s2) + 1e-6))
    double q_s2 = block128_sum_f64((double)q_val * (double)q_val, s_red_d);
    double k_s2 = block128_sum_f64((double)k_val * (double)k_val, s_red_d);
    float q_inv = (float)(1.0 / (sqrt(q_s2) + (double)KDA_L2_EPS));
    float k_inv = (float)(1.0 / (sqrt(k_s2) + (double)KDA_L2_EPS));
    const float q_sc = (q_val * q_inv) * KDA_SCALE;
    const float k_nm = k_val * k_inv;

    // 3. Official Glm5NextTextForgetGate (safe_gate_lower_bound = -5.0):
    //    log_alpha = -5.0 * sigmoid(exp(A_log[h]) * (f + dt_bias))
    float a_scale = expf(a_log[h]);
    float log_a = KDA_GATE_LOWER_BOUND * sigmoid_f(a_scale * (f_full[idx] + dt_bias[idx]));
    const float alpha = expf(log_a);
    const float beta = sigmoid_f(beta_raw[h]);

    s_k[c] = k_nm;
    s_alpha[c] = alpha;
    s_kg[c] = k_nm * alpha;
    s_qg[c] = q_sc * alpha;
    const float qk_ws = warp_sum_f32(q_sc * k_nm);
    if (lane == 0) s_red_f[wid] = qk_ws;
    __syncthreads();

    // 4. Recurrent delta-rule step on S[h][128][128] (100% coalesced across c = 0..127!)
    //    Aligned bit-for-bit with `kda_wy_b_kernel<1>` algebraic FMA order:
    //    v_old  = sum_r (k[r] * alpha[r]) * S[r, c]
    //    y_base = sum_r (q_scaled[r] * alpha[r]) * S[r, c]
    //    y_c    = fma(dot(q_scaled, k), delta_c, y_base)
    float* s_mat = s_state + (size_t)h * KDA_HEAD_DIM * KDA_HEAD_DIM;
    float v_old = 0.0f;
    float y_base = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < KDA_HEAD_DIM; ++r) {
        const float s_rc = s_mat[r * KDA_HEAD_DIM + c];
        v_old = __fmaf_rn(s_kg[r], s_rc, v_old);
        y_base = __fmaf_rn(s_qg[r], s_rc, y_base);
    }

    const float delta_c = beta * (v_val - v_old);
    const float dot_qk = (s_red_f[0] + s_red_f[1]) + (s_red_f[2] + s_red_f[3]);
    const float y_c = __fmaf_rn(dot_qk, delta_c, y_base);

    // Pass 2: S_new = S * alpha + k * delta^T (hits L1!), single write!
    #pragma unroll 4
    for (int r = 0; r < KDA_HEAD_DIM; ++r) {
        float s_dec = s_mat[r * KDA_HEAD_DIM + c] * s_alpha[r];
        float s_new = __fmaf_rn(s_k[r], delta_c, s_dec);
        s_mat[r * KDA_HEAD_DIM + c] = s_new;
    }

    // 5. Fused Gated o_norm: RMSNorm(128) * sigmoid(g)
    double y_ss = block128_sum_f64((double)y_c * (double)y_c, s_red_d);
    float inv_rms = (float)(1.0 / sqrt(y_ss / (double)KDA_HEAD_DIM + (double)rms_eps));
    y_gated_out[idx] = (y_c * inv_rms * o_norm[c]) * sigmoid_f(g_in[idx]);
}

template <int B>
__global__ void __launch_bounds__(128, (B <= 4) ? 6 : 4) kda_wy_b_kernel(
    const float* __restrict__ raw_q,
    const float* __restrict__ raw_k,
    const float* __restrict__ raw_v,
    const float* __restrict__ f_full,
    const float* __restrict__ beta_raw,
    const float* __restrict__ g_in,
    const float* __restrict__ q_conv1d,
    const float* __restrict__ k_conv1d,
    const float* __restrict__ v_conv1d,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm,
    float rms_eps,
    int accept_count,           // <0: verify only + save WY scratch; 0..=B: commit immediately
    float* __restrict__ s_state,
    float* __restrict__ q_hist,
    float* __restrict__ k_hist,
    float* __restrict__ v_hist,
    float* __restrict__ wy_k_out,
    float* __restrict__ wy_cum_g_out,
    float* __restrict__ wy_deltas_out,
    float* __restrict__ y_gated_out
) {
    // ~10.9 KB SMEM at B=4 (~21.7 KB at B=8) -> leaves >78 KB L1 cache per SM for S[h] (64 KB)
    __shared__ float s_qg[B][KDA_HEAD_DIM];       // (q_t * scale) * G_t
    __shared__ float s_k[B][KDA_HEAD_DIM];        // L2-normalized k_t (kept unmodified for WY export)
    __shared__ float s_kg[B][KDA_HEAD_DIM];       // k_t * G_t (reused as commit scale in Step 5b)
    __shared__ float s_cum_g[B][KDA_HEAD_DIM];    // G_t = prod_{i=0..t} alpha_i
    __shared__ float s_k_over_g[B][KDA_HEAD_DIM]; // k_j / max(G_j, 1e-30)
    __shared__ float s_beta[B];
    __shared__ double s_red_qk[2 * B][4];
    __shared__ float s_red_k[B][4];
    __shared__ float s_red_q[B][4];
    __shared__ double s_red_y[4];

    const int h = (int)blockIdx.x;
    const int c = (int)threadIdx.x; // 0..127
    const int wid = c >> 5;         // 0..3
    const int lane = c & 31;        // 0..31
    const int idx = h * KDA_HEAD_DIM + c;

    // 1. Causal conv1d (k=4) + SiLU through shadow history line[3 + B] for q, k, v
    //    Batch ALL 2*B L2-norm warp reductions into ONE __syncthreads()!
    float q_act[B];
    {
        float line[(KDA_CONV_K - 1) + B];
        line[0] = q_hist[0 * KDA_PROJ + idx];
        line[1] = q_hist[1 * KDA_PROJ + idx];
        line[2] = q_hist[2 * KDA_PROJ + idx];
        #pragma unroll
        for (int t = 0; t < B; ++t) line[3 + t] = raw_q[t * KDA_PROJ + idx];
        const float4 wc = reinterpret_cast<const float4*>(q_conv1d)[idx];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = __fmaf_rn(line[t + 3], wc.w,
                              __fmaf_rn(line[t + 2], wc.z,
                              __fmaf_rn(line[t + 1], wc.y, line[t] * wc.x)));
            const float qv = silu_f(val);
            q_act[t] = qv;
            const double wsum = warp_sum_f64((double)qv * (double)qv);
            if (lane == 0) s_red_qk[t][wid] = wsum;
        }
        if (accept_count > 0) {
            q_hist[0 * KDA_PROJ + idx] = line[accept_count + 0];
            q_hist[1 * KDA_PROJ + idx] = line[accept_count + 1];
            q_hist[2 * KDA_PROJ + idx] = line[accept_count + 2];
        }
    }
    float k_act[B];
    {
        float line[(KDA_CONV_K - 1) + B];
        line[0] = k_hist[0 * KDA_PROJ + idx];
        line[1] = k_hist[1 * KDA_PROJ + idx];
        line[2] = k_hist[2 * KDA_PROJ + idx];
        #pragma unroll
        for (int t = 0; t < B; ++t) line[3 + t] = raw_k[t * KDA_PROJ + idx];
        const float4 wc = reinterpret_cast<const float4*>(k_conv1d)[idx];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = __fmaf_rn(line[t + 3], wc.w,
                              __fmaf_rn(line[t + 2], wc.z,
                              __fmaf_rn(line[t + 1], wc.y, line[t] * wc.x)));
            const float kv = silu_f(val);
            k_act[t] = kv;
            const double wsum = warp_sum_f64((double)kv * (double)kv);
            if (lane == 0) s_red_qk[B + t][wid] = wsum;
        }
        if (accept_count > 0) {
            k_hist[0 * KDA_PROJ + idx] = line[accept_count + 0];
            k_hist[1 * KDA_PROJ + idx] = line[accept_count + 1];
            k_hist[2 * KDA_PROJ + idx] = line[accept_count + 2];
        }
    }
    float v_act[B];
    {
        float line[(KDA_CONV_K - 1) + B];
        line[0] = v_hist[0 * KDA_PROJ + idx];
        line[1] = v_hist[1 * KDA_PROJ + idx];
        line[2] = v_hist[2 * KDA_PROJ + idx];
        #pragma unroll
        for (int t = 0; t < B; ++t) line[3 + t] = raw_v[t * KDA_PROJ + idx];
        const float4 wc = reinterpret_cast<const float4*>(v_conv1d)[idx];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = __fmaf_rn(line[t + 3], wc.w,
                              __fmaf_rn(line[t + 2], wc.z,
                              __fmaf_rn(line[t + 1], wc.y, line[t] * wc.x)));
            v_act[t] = silu_f(val);
        }
        if (accept_count > 0) {
            v_hist[0 * KDA_PROJ + idx] = line[accept_count + 0];
            v_hist[1 * KDA_PROJ + idx] = line[accept_count + 1];
            v_hist[2 * KDA_PROJ + idx] = line[accept_count + 2];
        }
    }
    __syncthreads();

    // 2. Finalize L2 norms + cumulative decay G_t + precomputed q*G, k*G, k/G + per-head beta_t
    float q_scaled_reg[B];
    {
        const float a_scale = expf(a_log[h]);
        const float dtb = dt_bias[idx];
        float cg = 1.0f;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const double qs2 = (s_red_qk[t][0] + s_red_qk[t][1]) + (s_red_qk[t][2] + s_red_qk[t][3]);
            const double ks2 = (s_red_qk[B + t][0] + s_red_qk[B + t][1]) + (s_red_qk[B + t][2] + s_red_qk[B + t][3]);
            const float q_inv = (float)(1.0 / (sqrt(qs2) + (double)KDA_L2_EPS));
            const float k_inv = (float)(1.0 / (sqrt(ks2) + (double)KDA_L2_EPS));
            const float q_sc = (q_act[t] * q_inv) * KDA_SCALE;
            const float k_nm = k_act[t] * k_inv;

            const float log_a = KDA_GATE_LOWER_BOUND * sigmoid_f(a_scale * (f_full[t * KDA_PROJ + idx] + dtb));
            cg *= expf(log_a);

            q_scaled_reg[t] = q_sc;
            s_k[t][c] = k_nm;
            s_cum_g[t][c] = cg;
            s_qg[t][c] = q_sc * cg;
            s_kg[t][c] = k_nm * cg;
            s_k_over_g[t][c] = __fdiv_rn(k_nm, fmaxf(cg, 1e-30f));
        }
        if (c < B) {
            s_beta[c] = sigmoid_f(beta_raw[c * KDA_HEADS + h]);
        }
    }
    __syncthreads();

    // 3. SINGLE read-only streaming pass over immutable S_base for ALL B tokens
    //    Uses precomputed s_kg[t][r] = k_t[r] * G_t[r] and s_qg[t][r] = q_t[r] * scale * G_t[r]
    float* s_mat = s_state + (size_t)h * KDA_HEAD_DIM * KDA_HEAD_DIM;
    float v_base[B];
    float y_base[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        v_base[t] = 0.0f;
        y_base[t] = 0.0f;
    }

    #pragma unroll 4
    for (int r = 0; r < KDA_HEAD_DIM; ++r) {
        const float s_rc = s_mat[r * KDA_HEAD_DIM + c];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            v_base[t] = __fmaf_rn(s_kg[t][r], s_rc, v_base[t]);
            y_base[t] = __fmaf_rn(s_qg[t][r], s_rc, y_base[t]);
        }
    }

    // 4. Exact rank-B WY low-rank evaluation + batched warp reductions + gated o_norm
    //    Cuts __syncthreads() from 40 -> 11 at B=4 (144 -> 23 at B=8) and eliminates inner divisions!
    float my_d[B];
    const float o_nw = o_norm[c];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const float kgt_c = s_kg[t][c];
        const float qgt_c = s_qg[t][c];

        // v_old[c] = v_base[t][c] + sum_{j < t} ((k_t * G_t / G_j) . k_j) * delta_j[c]
        float v_old = v_base[t];
        if (t > 0) {
            #pragma unroll
            for (int j = 0; j < t; ++j) {
                const float ws = warp_sum_f32(kgt_c * s_k_over_g[j][c]);
                if (lane == 0) s_red_k[j][wid] = ws;
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < t; ++j) {
                const float dot_k = (s_red_k[j][0] + s_red_k[j][1]) + (s_red_k[j][2] + s_red_k[j][3]);
                v_old = __fmaf_rn(dot_k, my_d[j], v_old);
            }
        }

        my_d[t] = s_beta[t] * (v_act[t] - v_old);

        // y_t[c] = y_base[t][c] + sum_{j <= t} ((q_t * scale * G_t / G_j) . k_j) * delta_j[c]
        #pragma unroll
        for (int j = 0; j < t; ++j) {
            const float ws = warp_sum_f32(qgt_c * s_k_over_g[j][c]);
            if (lane == 0) s_red_q[j][wid] = ws;
        }
        {
            const float ws_self = warp_sum_f32(q_scaled_reg[t] * s_k[t][c]);
            if (lane == 0) s_red_q[t][wid] = ws_self;
        }
        __syncthreads();

        float y_c = y_base[t];
        #pragma unroll
        for (int j = 0; j <= t; ++j) {
            const float dot_q = (s_red_q[j][0] + s_red_q[j][1]) + (s_red_q[j][2] + s_red_q[j][3]);
            y_c = __fmaf_rn(dot_q, my_d[j], y_c);
        }

        // Gated o_norm
        const double y_ws = warp_sum_f64((double)y_c * (double)y_c);
        if (lane == 0) s_red_y[wid] = y_ws;
        __syncthreads();
        const double y_ss = (s_red_y[0] + s_red_y[1]) + (s_red_y[2] + s_red_y[3]);
        const float inv_rms = (float)(1.0 / sqrt(y_ss / (double)KDA_HEAD_DIM + (double)rms_eps));
        y_gated_out[t * KDA_PROJ + idx] = (y_c * inv_rms * o_nw) * sigmoid_f(g_in[t * KDA_PROJ + idx]);
    }

    // 5a. Deferred commit mode (accept_count < 0): export tiny rank-B WY scratch, leave S untouched!
    if (accept_count < 0) {
        if (wy_k_out && wy_cum_g_out && wy_deltas_out) {
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                wy_k_out[t * KDA_PROJ + idx] = s_k[t][c];
                wy_cum_g_out[t * KDA_PROJ + idx] = s_cum_g[t][c];
                wy_deltas_out[t * KDA_PROJ + idx] = my_d[t];
            }
        }
        return;
    }

    // 5b. Immediate conditional commit (accept_count in 1..=B; 0 = zero-cost rollback!)
    //     Precompute commit scales (gl_c * k_j / G_j) ONCE per column -> 0 divisions in r loop!
    if (accept_count > 0) {
        const int last = accept_count - 1;
        const float gl_c = s_cum_g[last][c];
        for (int j = 0; j < accept_count; ++j) {
            s_kg[j][c] = (j == last) ? s_k[j][c] : (gl_c * s_k_over_g[j][c]);
        }
        __syncthreads();

        #pragma unroll 4
        for (int r = 0; r < KDA_HEAD_DIM; ++r) {
            const float gl_r = s_cum_g[last][r];
            float s_val = s_mat[r * KDA_HEAD_DIM + c] * gl_r;
            for (int j = 0; j < accept_count; ++j) {
                s_val = __fmaf_rn(s_kg[j][r], my_d[j], s_val);
            }
            s_mat[r * KDA_HEAD_DIM + c] = s_val;
        }
    }
}

template <int ACC>
__global__ void __launch_bounds__(128, (ACC <= 4) ? 6 : 4) kda_wy_commit_kernel(
    const float* __restrict__ raw_q,
    const float* __restrict__ raw_k,
    const float* __restrict__ raw_v,
    const float* __restrict__ wy_k,
    const float* __restrict__ wy_cum_g,
    const float* __restrict__ wy_deltas,
    float* __restrict__ s_state,
    float* __restrict__ q_hist,
    float* __restrict__ k_hist,
    float* __restrict__ v_hist
) {
    __shared__ float s_scale[ACC][KDA_HEAD_DIM];
    __shared__ float s_gl[KDA_HEAD_DIM];

    const int h = (int)blockIdx.x;
    const int c = (int)threadIdx.x;
    const int idx = h * KDA_HEAD_DIM + c;

    // 1. Shift conv1d histories by ACC steps
    {
        float lq[(KDA_CONV_K - 1) + ACC];
        lq[0] = q_hist[0 * KDA_PROJ + idx];
        lq[1] = q_hist[1 * KDA_PROJ + idx];
        lq[2] = q_hist[2 * KDA_PROJ + idx];
        #pragma unroll
        for (int t = 0; t < ACC; ++t) lq[3 + t] = raw_q[t * KDA_PROJ + idx];
        q_hist[0 * KDA_PROJ + idx] = lq[ACC + 0];
        q_hist[1 * KDA_PROJ + idx] = lq[ACC + 1];
        q_hist[2 * KDA_PROJ + idx] = lq[ACC + 2];
    }
    {
        float lk[(KDA_CONV_K - 1) + ACC];
        lk[0] = k_hist[0 * KDA_PROJ + idx];
        lk[1] = k_hist[1 * KDA_PROJ + idx];
        lk[2] = k_hist[2 * KDA_PROJ + idx];
        #pragma unroll
        for (int t = 0; t < ACC; ++t) lk[3 + t] = raw_k[t * KDA_PROJ + idx];
        k_hist[0 * KDA_PROJ + idx] = lk[ACC + 0];
        k_hist[1 * KDA_PROJ + idx] = lk[ACC + 1];
        k_hist[2 * KDA_PROJ + idx] = lk[ACC + 2];
    }
    {
        float lv[(KDA_CONV_K - 1) + ACC];
        lv[0] = v_hist[0 * KDA_PROJ + idx];
        lv[1] = v_hist[1 * KDA_PROJ + idx];
        lv[2] = v_hist[2 * KDA_PROJ + idx];
        #pragma unroll
        for (int t = 0; t < ACC; ++t) lv[3 + t] = raw_v[t * KDA_PROJ + idx];
        v_hist[0 * KDA_PROJ + idx] = lv[ACC + 0];
        v_hist[1 * KDA_PROJ + idx] = lv[ACC + 1];
        v_hist[2 * KDA_PROJ + idx] = lv[ACC + 2];
    }

    // 2. Load accepted WY rank-ACC factors & precompute decay-scaled keys ONCE per thread
    //    (cuts __fdiv_rn count by 128x vs computing inside the r=0..127 loop!)
    const float gl_c = wy_cum_g[(ACC - 1) * KDA_PROJ + idx];
    s_gl[c] = gl_c;
    float my_d[ACC];
    #pragma unroll
    for (int j = 0; j < ACC; ++j) {
        const float kj = wy_k[j * KDA_PROJ + idx];
        if (j == ACC - 1) {
            s_scale[j][c] = kj;
        } else {
            const float gj = wy_cum_g[j * KDA_PROJ + idx];
            s_scale[j][c] = __fdiv_rn(gl_c, fmaxf(gj, 1e-30f)) * kj;
        }
        my_d[j] = wy_deltas[j * KDA_PROJ + idx];
    }
    __syncthreads();

    float* s_mat = s_state + (size_t)h * KDA_HEAD_DIM * KDA_HEAD_DIM;
    #pragma unroll 4
    for (int r = 0; r < KDA_HEAD_DIM; ++r) {
        float s_val = s_mat[r * KDA_HEAD_DIM + c] * s_gl[r];
        #pragma unroll
        for (int j = 0; j < ACC; ++j) {
            s_val = __fmaf_rn(s_scale[j][r], my_d[j], s_val);
        }
        s_mat[r * KDA_HEAD_DIM + c] = s_val;
    }
}

// ============================================================================
// 4b. KDA Linear Attention with FP16 (`__half` / `uint16_t`) `s_state` Storage
//     - Halves KDA recurrent state VRAM (`2 MiB/layer` vs `4 MiB/layer`, -68 MiB
//       across 34 KDA layers) and halves DRAM state bandwidth (`256 B/row`).
//     - ALL internal dot products, WY low-rank math, decay & state updates run
//       in exact FP32 (`__half2float` on load, finite clamp [-65504, 65504] +
//       `__float2half_rn` / `__float22half2_rn` on store).
//     - `kda_step_b1_f16_kernel` matches `kda_wy_b_f16_kernel<1>` FMA order!
// ============================================================================

__global__ void __launch_bounds__(128, 8) kda_step_b1_f16_kernel(
    const float* __restrict__ raw_q,
    const float* __restrict__ raw_k,
    const float* __restrict__ raw_v,
    const float* __restrict__ f_full,
    const float* __restrict__ beta_raw,
    const float* __restrict__ g_in,
    const float* __restrict__ q_conv1d,
    const float* __restrict__ k_conv1d,
    const float* __restrict__ v_conv1d,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm,
    float rms_eps,
    uint16_t* __restrict__ s_state_f16,
    float* __restrict__ q_hist,
    float* __restrict__ k_hist,
    float* __restrict__ v_hist,
    float* __restrict__ y_gated_out
) {
    // 2.6 KB SMEM -> leaves >98 KB L1 cache per SM for FP16 S[h] (32 KB)!
    __shared__ float s_k[KDA_HEAD_DIM];
    __shared__ float s_alpha[KDA_HEAD_DIM];
    __shared__ float s_kg[KDA_HEAD_DIM];
    __shared__ float s_qg[KDA_HEAD_DIM];
    __shared__ float s_delta[KDA_HEAD_DIM];
    __shared__ double s_red_d[4];
    __shared__ float s_red_f[4];

    const int h = (int)blockIdx.x;
    const int c = (int)threadIdx.x; // 0..127
    const int wid = c >> 5;
    const int lane = c & 31;
    const int idx = h * KDA_HEAD_DIM + c;

    // 1. Causal depthwise conv1d (k=4) + SiLU + shift ring history for q, k, v
    float q_val;
    {
        float h0 = q_hist[0 * KDA_PROJ + idx];
        float h1 = q_hist[1 * KDA_PROJ + idx];
        float h2 = q_hist[2 * KDA_PROJ + idx];
        float r0 = raw_q[idx];
        float4 wc = reinterpret_cast<const float4*>(q_conv1d)[idx];
        q_val = silu_f(__fmaf_rn(r0, wc.w, __fmaf_rn(h2, wc.z, __fmaf_rn(h1, wc.y, h0 * wc.x))));
        q_hist[0 * KDA_PROJ + idx] = h1;
        q_hist[1 * KDA_PROJ + idx] = h2;
        q_hist[2 * KDA_PROJ + idx] = r0;
    }
    float k_val;
    {
        float h0 = k_hist[0 * KDA_PROJ + idx];
        float h1 = k_hist[1 * KDA_PROJ + idx];
        float h2 = k_hist[2 * KDA_PROJ + idx];
        float r0 = raw_k[idx];
        float4 wc = reinterpret_cast<const float4*>(k_conv1d)[idx];
        k_val = silu_f(__fmaf_rn(r0, wc.w, __fmaf_rn(h2, wc.z, __fmaf_rn(h1, wc.y, h0 * wc.x))));
        k_hist[0 * KDA_PROJ + idx] = h1;
        k_hist[1 * KDA_PROJ + idx] = h2;
        k_hist[2 * KDA_PROJ + idx] = r0;
    }
    float v_val;
    {
        float h0 = v_hist[0 * KDA_PROJ + idx];
        float h1 = v_hist[1 * KDA_PROJ + idx];
        float h2 = v_hist[2 * KDA_PROJ + idx];
        float r0 = raw_v[idx];
        float4 wc = reinterpret_cast<const float4*>(v_conv1d)[idx];
        v_val = silu_f(__fmaf_rn(r0, wc.w, __fmaf_rn(h2, wc.z, __fmaf_rn(h1, wc.y, h0 * wc.x))));
        v_hist[0 * KDA_PROJ + idx] = h1;
        v_hist[1 * KDA_PROJ + idx] = h2;
        v_hist[2 * KDA_PROJ + idx] = r0;
    }

    // 2. Per-head L2 norm on q and k (exact: 1 / (sqrt(s2) + 1e-6))
    double q_s2 = block128_sum_f64((double)q_val * (double)q_val, s_red_d);
    double k_s2 = block128_sum_f64((double)k_val * (double)k_val, s_red_d);
    float q_inv = (float)(1.0 / (sqrt(q_s2) + (double)KDA_L2_EPS));
    float k_inv = (float)(1.0 / (sqrt(k_s2) + (double)KDA_L2_EPS));
    const float q_sc = (q_val * q_inv) * KDA_SCALE;
    const float k_nm = k_val * k_inv;

    // 3. Official Glm5NextTextForgetGate (safe_gate_lower_bound = -5.0)
    float a_scale = expf(a_log[h]);
    float log_a = KDA_GATE_LOWER_BOUND * sigmoid_f(a_scale * (f_full[idx] + dt_bias[idx]));
    const float alpha = expf(log_a);
    const float beta = sigmoid_f(beta_raw[h]);

    s_k[c] = k_nm;
    s_alpha[c] = alpha;
    s_kg[c] = k_nm * alpha;
    s_qg[c] = q_sc * alpha;
    const float qk_ws = warp_sum_f32(q_sc * k_nm);
    if (lane == 0) s_red_f[wid] = qk_ws;
    __syncthreads();

    // 4. Pass 1: Read FP16 S[h][128][128] (256 B/row = 2 coalesced cache lines) -> exact FP32 dot!
    //    Aligned bit-for-bit with `kda_wy_b_f16_kernel<1>` algebraic FMA order.
    uint16_t* s_mat = s_state_f16 + (size_t)h * KDA_HEAD_DIM * KDA_HEAD_DIM;
    float v_old = 0.0f;
    float y_base = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < KDA_HEAD_DIM; ++r) {
        const float s_rc = f16_u16_to_f32(s_mat[r * KDA_HEAD_DIM + c]);
        v_old = __fmaf_rn(s_kg[r], s_rc, v_old);
        y_base = __fmaf_rn(s_qg[r], s_rc, y_base);
    }

    const float delta_c = beta * (v_val - v_old);
    const float dot_qk = (s_red_f[0] + s_red_f[1]) + (s_red_f[2] + s_red_f[3]);
    const float y_c = __fmaf_rn(dot_qk, delta_c, y_base);

    // Pass 2: S_new = clamp(S * alpha + k * delta^T, +-65504) -> FP16 (hits L1!), vectorized __half2!
    s_delta[c] = delta_c;
    __syncthreads();

    if ((((uintptr_t)s_mat) & 3u) == 0u) {
        const int row_half = c >> 6; // 0: rows 0..63, 1: rows 64..127
        const int col2 = c & 63;     // 0..63 -> cols (2*col2, 2*col2+1)
        const float d0 = s_delta[col2 * 2 + 0];
        const float d1 = s_delta[col2 * 2 + 1];
        __half2* s_mat_h2 = reinterpret_cast<__half2*>(s_mat);
        const int r_start = row_half * 64;
        const int r_end = r_start + 64;
        #pragma unroll 4
        for (int r = r_start; r < r_end; ++r) {
            const float2 sv = __half22float2(s_mat_h2[r * (KDA_HEAD_DIM / 2) + col2]);
            const float ar = s_alpha[r];
            const float kr = s_k[r];
            const float s0 = __fmaf_rn(kr, d0, sv.x * ar);
            const float s1 = __fmaf_rn(kr, d1, sv.y * ar);
            const float c0 = fminf(fmaxf(s0, -F16_MAX_FINITE), F16_MAX_FINITE);
            const float c1 = fminf(fmaxf(s1, -F16_MAX_FINITE), F16_MAX_FINITE);
            s_mat_h2[r * (KDA_HEAD_DIM / 2) + col2] = __float22half2_rn(make_float2(c0, c1));
        }
    } else {
        #pragma unroll 4
        for (int r = 0; r < KDA_HEAD_DIM; ++r) {
            const float s_dec = f16_u16_to_f32(s_mat[r * KDA_HEAD_DIM + c]) * s_alpha[r];
            const float s_new = __fmaf_rn(s_k[r], delta_c, s_dec);
            s_mat[r * KDA_HEAD_DIM + c] = f32_to_f16_clamped_u16(s_new);
        }
    }

    // 5. Fused Gated o_norm: RMSNorm(128) * sigmoid(g)
    double y_ss = block128_sum_f64((double)y_c * (double)y_c, s_red_d);
    float inv_rms = (float)(1.0 / sqrt(y_ss / (double)KDA_HEAD_DIM + (double)rms_eps));
    y_gated_out[idx] = (y_c * inv_rms * o_norm[c]) * sigmoid_f(g_in[idx]);
}

template <int B>
__global__ void __launch_bounds__(128, (B <= 4) ? 6 : 4) kda_wy_b_f16_kernel(
    const float* __restrict__ raw_q,
    const float* __restrict__ raw_k,
    const float* __restrict__ raw_v,
    const float* __restrict__ f_full,
    const float* __restrict__ beta_raw,
    const float* __restrict__ g_in,
    const float* __restrict__ q_conv1d,
    const float* __restrict__ k_conv1d,
    const float* __restrict__ v_conv1d,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm,
    float rms_eps,
    int accept_count,           // <0: verify only + save WY scratch; 0..=B: commit immediately
    uint16_t* __restrict__ s_state_f16,
    float* __restrict__ q_hist,
    float* __restrict__ k_hist,
    float* __restrict__ v_hist,
    float* __restrict__ wy_k_out,
    float* __restrict__ wy_cum_g_out,
    float* __restrict__ wy_deltas_out,
    float* __restrict__ y_gated_out
) {
    // ~10.9 KB SMEM at B=4 (~21.7 KB at B=8) -> leaves >78 KB L1 cache per SM for FP16 S[h] (32 KB)
    __shared__ float s_qg[B][KDA_HEAD_DIM];       // (q_t * scale) * G_t (reused for deltas in Step 5b)
    __shared__ float s_k[B][KDA_HEAD_DIM];        // L2-normalized k_t (kept unmodified for WY export)
    __shared__ float s_kg[B][KDA_HEAD_DIM];       // k_t * G_t (reused as commit scale in Step 5b)
    __shared__ float s_cum_g[B][KDA_HEAD_DIM];    // G_t = prod_{i=0..t} alpha_i
    __shared__ float s_k_over_g[B][KDA_HEAD_DIM]; // k_j / max(G_j, 1e-30)
    __shared__ float s_beta[B];
    __shared__ double s_red_qk[2 * B][4];
    __shared__ float s_red_k[B][4];
    __shared__ float s_red_q[B][4];
    __shared__ double s_red_y[4];

    const int h = (int)blockIdx.x;
    const int c = (int)threadIdx.x; // 0..127
    const int wid = c >> 5;         // 0..3
    const int lane = c & 31;        // 0..31
    const int idx = h * KDA_HEAD_DIM + c;

    // 1. Causal conv1d (k=4) + SiLU through shadow history line[3 + B] for q, k, v
    float q_act[B];
    {
        float line[(KDA_CONV_K - 1) + B];
        line[0] = q_hist[0 * KDA_PROJ + idx];
        line[1] = q_hist[1 * KDA_PROJ + idx];
        line[2] = q_hist[2 * KDA_PROJ + idx];
        #pragma unroll
        for (int t = 0; t < B; ++t) line[3 + t] = raw_q[t * KDA_PROJ + idx];
        const float4 wc = reinterpret_cast<const float4*>(q_conv1d)[idx];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = __fmaf_rn(line[t + 3], wc.w,
                              __fmaf_rn(line[t + 2], wc.z,
                              __fmaf_rn(line[t + 1], wc.y, line[t] * wc.x)));
            const float qv = silu_f(val);
            q_act[t] = qv;
            const double wsum = warp_sum_f64((double)qv * (double)qv);
            if (lane == 0) s_red_qk[t][wid] = wsum;
        }
        if (accept_count > 0) {
            q_hist[0 * KDA_PROJ + idx] = line[accept_count + 0];
            q_hist[1 * KDA_PROJ + idx] = line[accept_count + 1];
            q_hist[2 * KDA_PROJ + idx] = line[accept_count + 2];
        }
    }
    float k_act[B];
    {
        float line[(KDA_CONV_K - 1) + B];
        line[0] = k_hist[0 * KDA_PROJ + idx];
        line[1] = k_hist[1 * KDA_PROJ + idx];
        line[2] = k_hist[2 * KDA_PROJ + idx];
        #pragma unroll
        for (int t = 0; t < B; ++t) line[3 + t] = raw_k[t * KDA_PROJ + idx];
        const float4 wc = reinterpret_cast<const float4*>(k_conv1d)[idx];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = __fmaf_rn(line[t + 3], wc.w,
                              __fmaf_rn(line[t + 2], wc.z,
                              __fmaf_rn(line[t + 1], wc.y, line[t] * wc.x)));
            const float kv = silu_f(val);
            k_act[t] = kv;
            const double wsum = warp_sum_f64((double)kv * (double)kv);
            if (lane == 0) s_red_qk[B + t][wid] = wsum;
        }
        if (accept_count > 0) {
            k_hist[0 * KDA_PROJ + idx] = line[accept_count + 0];
            k_hist[1 * KDA_PROJ + idx] = line[accept_count + 1];
            k_hist[2 * KDA_PROJ + idx] = line[accept_count + 2];
        }
    }
    float v_act[B];
    {
        float line[(KDA_CONV_K - 1) + B];
        line[0] = v_hist[0 * KDA_PROJ + idx];
        line[1] = v_hist[1 * KDA_PROJ + idx];
        line[2] = v_hist[2 * KDA_PROJ + idx];
        #pragma unroll
        for (int t = 0; t < B; ++t) line[3 + t] = raw_v[t * KDA_PROJ + idx];
        const float4 wc = reinterpret_cast<const float4*>(v_conv1d)[idx];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = __fmaf_rn(line[t + 3], wc.w,
                              __fmaf_rn(line[t + 2], wc.z,
                              __fmaf_rn(line[t + 1], wc.y, line[t] * wc.x)));
            v_act[t] = silu_f(val);
        }
        if (accept_count > 0) {
            v_hist[0 * KDA_PROJ + idx] = line[accept_count + 0];
            v_hist[1 * KDA_PROJ + idx] = line[accept_count + 1];
            v_hist[2 * KDA_PROJ + idx] = line[accept_count + 2];
        }
    }
    __syncthreads();

    // 2. Finalize L2 norms + cumulative decay G_t + precomputed q*G, k*G, k/G + per-head beta_t
    float q_scaled_reg[B];
    {
        const float a_scale = expf(a_log[h]);
        const float dtb = dt_bias[idx];
        float cg = 1.0f;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const double qs2 = (s_red_qk[t][0] + s_red_qk[t][1]) + (s_red_qk[t][2] + s_red_qk[t][3]);
            const double ks2 = (s_red_qk[B + t][0] + s_red_qk[B + t][1]) + (s_red_qk[B + t][2] + s_red_qk[B + t][3]);
            const float q_inv = (float)(1.0 / (sqrt(qs2) + (double)KDA_L2_EPS));
            const float k_inv = (float)(1.0 / (sqrt(ks2) + (double)KDA_L2_EPS));
            const float q_sc = (q_act[t] * q_inv) * KDA_SCALE;
            const float k_nm = k_act[t] * k_inv;

            const float log_a = KDA_GATE_LOWER_BOUND * sigmoid_f(a_scale * (f_full[t * KDA_PROJ + idx] + dtb));
            cg *= expf(log_a);

            q_scaled_reg[t] = q_sc;
            s_k[t][c] = k_nm;
            s_cum_g[t][c] = cg;
            s_qg[t][c] = q_sc * cg;
            s_kg[t][c] = k_nm * cg;
            s_k_over_g[t][c] = __fdiv_rn(k_nm, fmaxf(cg, 1e-30f));
        }
        if (c < B) {
            s_beta[c] = sigmoid_f(beta_raw[c * KDA_HEADS + h]);
        }
    }
    __syncthreads();

    // 3. SINGLE read-only streaming pass over immutable FP16 S_base for ALL B tokens
    //    (exact FP32 accumulation, 256 B/row = half the DRAM traffic of FP32!)
    uint16_t* s_mat = s_state_f16 + (size_t)h * KDA_HEAD_DIM * KDA_HEAD_DIM;
    float v_base[B];
    float y_base[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        v_base[t] = 0.0f;
        y_base[t] = 0.0f;
    }

    #pragma unroll 4
    for (int r = 0; r < KDA_HEAD_DIM; ++r) {
        const float s_rc = f16_u16_to_f32(s_mat[r * KDA_HEAD_DIM + c]);
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            v_base[t] = __fmaf_rn(s_kg[t][r], s_rc, v_base[t]);
            y_base[t] = __fmaf_rn(s_qg[t][r], s_rc, y_base[t]);
        }
    }

    // 4. Exact FP32 rank-B WY low-rank evaluation + batched warp reductions + gated o_norm
    float my_d[B];
    const float o_nw = o_norm[c];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const float kgt_c = s_kg[t][c];
        const float qgt_c = s_qg[t][c];

        float v_old = v_base[t];
        if (t > 0) {
            #pragma unroll
            for (int j = 0; j < t; ++j) {
                const float ws = warp_sum_f32(kgt_c * s_k_over_g[j][c]);
                if (lane == 0) s_red_k[j][wid] = ws;
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < t; ++j) {
                const float dot_k = (s_red_k[j][0] + s_red_k[j][1]) + (s_red_k[j][2] + s_red_k[j][3]);
                v_old = __fmaf_rn(dot_k, my_d[j], v_old);
            }
        }

        my_d[t] = s_beta[t] * (v_act[t] - v_old);

        #pragma unroll
        for (int j = 0; j < t; ++j) {
            const float ws = warp_sum_f32(qgt_c * s_k_over_g[j][c]);
            if (lane == 0) s_red_q[j][wid] = ws;
        }
        {
            const float ws_self = warp_sum_f32(q_scaled_reg[t] * s_k[t][c]);
            if (lane == 0) s_red_q[t][wid] = ws_self;
        }
        __syncthreads();

        float y_c = y_base[t];
        #pragma unroll
        for (int j = 0; j <= t; ++j) {
            const float dot_q = (s_red_q[j][0] + s_red_q[j][1]) + (s_red_q[j][2] + s_red_q[j][3]);
            y_c = __fmaf_rn(dot_q, my_d[j], y_c);
        }

        const double y_ws = warp_sum_f64((double)y_c * (double)y_c);
        if (lane == 0) s_red_y[wid] = y_ws;
        __syncthreads();
        const double y_ss = (s_red_y[0] + s_red_y[1]) + (s_red_y[2] + s_red_y[3]);
        const float inv_rms = (float)(1.0 / sqrt(y_ss / (double)KDA_HEAD_DIM + (double)rms_eps));
        y_gated_out[t * KDA_PROJ + idx] = (y_c * inv_rms * o_nw) * sigmoid_f(g_in[t * KDA_PROJ + idx]);
    }

    // 5a. Deferred commit mode (accept_count < 0): export FP32 rank-B WY scratch, leave S untouched!
    if (accept_count < 0) {
        if (wy_k_out && wy_cum_g_out && wy_deltas_out) {
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                wy_k_out[t * KDA_PROJ + idx] = s_k[t][c];
                wy_cum_g_out[t * KDA_PROJ + idx] = s_cum_g[t][c];
                wy_deltas_out[t * KDA_PROJ + idx] = my_d[t];
            }
        }
        return;
    }

    // 5b. Immediate conditional commit (accept_count in 1..=B; 0 = zero-cost rollback!)
    if (accept_count > 0) {
        const int last = accept_count - 1;
        const float gl_c = s_cum_g[last][c];
        #pragma unroll
        for (int j = 0; j < B; ++j) {
            if (j < accept_count) {
                s_kg[j][c] = (j == last) ? s_k[j][c] : (gl_c * s_k_over_g[j][c]);
                s_qg[j][c] = my_d[j]; // reuse dead s_qg SMEM for vectorized __half2 commit
            }
        }
        __syncthreads();

        if ((((uintptr_t)s_mat) & 3u) == 0u) {
            const int row_half = c >> 6;
            const int col2 = c & 63;
            float d0[B];
            float d1[B];
            #pragma unroll
            for (int j = 0; j < B; ++j) {
                if (j < accept_count) {
                    d0[j] = s_qg[j][col2 * 2 + 0];
                    d1[j] = s_qg[j][col2 * 2 + 1];
                } else {
                    d0[j] = 0.0f;
                    d1[j] = 0.0f;
                }
            }
            __half2* s_mat_h2 = reinterpret_cast<__half2*>(s_mat);
            const int r_start = row_half * 64;
            const int r_end = r_start + 64;
            #pragma unroll 4
            for (int r = r_start; r < r_end; ++r) {
                const float2 sv = __half22float2(s_mat_h2[r * (KDA_HEAD_DIM / 2) + col2]);
                const float gl_r = s_cum_g[last][r];
                float v0 = sv.x * gl_r;
                float v1 = sv.y * gl_r;
                #pragma unroll
                for (int j = 0; j < B; ++j) {
                    if (j < accept_count) {
                        const float sc_jr = s_kg[j][r];
                        v0 = __fmaf_rn(sc_jr, d0[j], v0);
                        v1 = __fmaf_rn(sc_jr, d1[j], v1);
                    }
                }
                const float c0 = fminf(fmaxf(v0, -F16_MAX_FINITE), F16_MAX_FINITE);
                const float c1 = fminf(fmaxf(v1, -F16_MAX_FINITE), F16_MAX_FINITE);
                s_mat_h2[r * (KDA_HEAD_DIM / 2) + col2] = __float22half2_rn(make_float2(c0, c1));
            }
        } else {
            #pragma unroll 4
            for (int r = 0; r < KDA_HEAD_DIM; ++r) {
                const float gl_r = s_cum_g[last][r];
                float s_val = f16_u16_to_f32(s_mat[r * KDA_HEAD_DIM + c]) * gl_r;
                #pragma unroll
                for (int j = 0; j < B; ++j) {
                    if (j < accept_count) {
                        s_val = __fmaf_rn(s_kg[j][r], my_d[j], s_val);
                    }
                }
                s_mat[r * KDA_HEAD_DIM + c] = f32_to_f16_clamped_u16(s_val);
            }
        }
    }
}

template <int ACC>
__global__ void __launch_bounds__(128, (ACC <= 4) ? 6 : 4) kda_wy_commit_f16_kernel(
    const float* __restrict__ raw_q,
    const float* __restrict__ raw_k,
    const float* __restrict__ raw_v,
    const float* __restrict__ wy_k,
    const float* __restrict__ wy_cum_g,
    const float* __restrict__ wy_deltas,
    uint16_t* __restrict__ s_state_f16,
    float* __restrict__ q_hist,
    float* __restrict__ k_hist,
    float* __restrict__ v_hist
) {
    __shared__ float s_scale[ACC][KDA_HEAD_DIM];
    __shared__ float s_deltas[ACC][KDA_HEAD_DIM];
    __shared__ float s_gl[KDA_HEAD_DIM];

    const int h = (int)blockIdx.x;
    const int c = (int)threadIdx.x;
    const int idx = h * KDA_HEAD_DIM + c;

    // 1. Shift conv1d histories by ACC steps
    {
        float lq[(KDA_CONV_K - 1) + ACC];
        lq[0] = q_hist[0 * KDA_PROJ + idx];
        lq[1] = q_hist[1 * KDA_PROJ + idx];
        lq[2] = q_hist[2 * KDA_PROJ + idx];
        #pragma unroll
        for (int t = 0; t < ACC; ++t) lq[3 + t] = raw_q[t * KDA_PROJ + idx];
        q_hist[0 * KDA_PROJ + idx] = lq[ACC + 0];
        q_hist[1 * KDA_PROJ + idx] = lq[ACC + 1];
        q_hist[2 * KDA_PROJ + idx] = lq[ACC + 2];
    }
    {
        float lk[(KDA_CONV_K - 1) + ACC];
        lk[0] = k_hist[0 * KDA_PROJ + idx];
        lk[1] = k_hist[1 * KDA_PROJ + idx];
        lk[2] = k_hist[2 * KDA_PROJ + idx];
        #pragma unroll
        for (int t = 0; t < ACC; ++t) lk[3 + t] = raw_k[t * KDA_PROJ + idx];
        k_hist[0 * KDA_PROJ + idx] = lk[ACC + 0];
        k_hist[1 * KDA_PROJ + idx] = lk[ACC + 1];
        k_hist[2 * KDA_PROJ + idx] = lk[ACC + 2];
    }
    {
        float lv[(KDA_CONV_K - 1) + ACC];
        lv[0] = v_hist[0 * KDA_PROJ + idx];
        lv[1] = v_hist[1 * KDA_PROJ + idx];
        lv[2] = v_hist[2 * KDA_PROJ + idx];
        #pragma unroll
        for (int t = 0; t < ACC; ++t) lv[3 + t] = raw_v[t * KDA_PROJ + idx];
        v_hist[0 * KDA_PROJ + idx] = lv[ACC + 0];
        v_hist[1 * KDA_PROJ + idx] = lv[ACC + 1];
        v_hist[2 * KDA_PROJ + idx] = lv[ACC + 2];
    }

    // 2. Load accepted WY rank-ACC factors & precompute decay-scaled keys ONCE per thread
    const float gl_c = wy_cum_g[(ACC - 1) * KDA_PROJ + idx];
    s_gl[c] = gl_c;
    #pragma unroll
    for (int j = 0; j < ACC; ++j) {
        const float kj = wy_k[j * KDA_PROJ + idx];
        if (j == ACC - 1) {
            s_scale[j][c] = kj;
        } else {
            const float gj = wy_cum_g[j * KDA_PROJ + idx];
            s_scale[j][c] = __fdiv_rn(gl_c, fmaxf(gj, 1e-30f)) * kj;
        }
        s_deltas[j][c] = wy_deltas[j * KDA_PROJ + idx];
    }
    __syncthreads();

    uint16_t* s_mat = s_state_f16 + (size_t)h * KDA_HEAD_DIM * KDA_HEAD_DIM;
    if ((((uintptr_t)s_mat) & 3u) == 0u) {
        const int row_half = c >> 6;
        const int col2 = c & 63;
        float d0[ACC];
        float d1[ACC];
        #pragma unroll
        for (int j = 0; j < ACC; ++j) {
            d0[j] = s_deltas[j][col2 * 2 + 0];
            d1[j] = s_deltas[j][col2 * 2 + 1];
        }
        __half2* s_mat_h2 = reinterpret_cast<__half2*>(s_mat);
        const int r_start = row_half * 64;
        const int r_end = r_start + 64;
        #pragma unroll 4
        for (int r = r_start; r < r_end; ++r) {
            const float2 sv = __half22float2(s_mat_h2[r * (KDA_HEAD_DIM / 2) + col2]);
            const float gl_r = s_gl[r];
            float v0 = sv.x * gl_r;
            float v1 = sv.y * gl_r;
            #pragma unroll
            for (int j = 0; j < ACC; ++j) {
                const float sc_jr = s_scale[j][r];
                v0 = __fmaf_rn(sc_jr, d0[j], v0);
                v1 = __fmaf_rn(sc_jr, d1[j], v1);
            }
            const float c0 = fminf(fmaxf(v0, -F16_MAX_FINITE), F16_MAX_FINITE);
            const float c1 = fminf(fmaxf(v1, -F16_MAX_FINITE), F16_MAX_FINITE);
            s_mat_h2[r * (KDA_HEAD_DIM / 2) + col2] = __float22half2_rn(make_float2(c0, c1));
        }
    } else {
        float my_d[ACC];
        #pragma unroll
        for (int j = 0; j < ACC; ++j) {
            my_d[j] = s_deltas[j][c];
        }
        #pragma unroll 4
        for (int r = 0; r < KDA_HEAD_DIM; ++r) {
            float s_val = f16_u16_to_f32(s_mat[r * KDA_HEAD_DIM + c]) * s_gl[r];
            #pragma unroll
            for (int j = 0; j < ACC; ++j) {
                s_val = __fmaf_rn(s_scale[j][r], my_d[j], s_val);
            }
            s_mat[r * KDA_HEAD_DIM + c] = f32_to_f16_clamped_u16(s_val);
        }
    }
}

// ============================================================================
// 5. Matrix-Absorbed NoPE Sparse MLA Decode (64 blocks/token, 256 threads/blk)
//    Stage 1: q_lat[512] = (q[h] * 1/16)^T @ W_uk[h]
//    Stage 2: Online FlashDecoding softmax over c_kv[active_pos, 512] -> o_lat
//    Stage 3: o[h] = W_uv[h] @ o_lat[512]
// ============================================================================

template <bool IS_BF16>
__global__ void __launch_bounds__(256, 2) mla_absorbed_decode_kernel(
    const float* __restrict__ q_full,
    const void* __restrict__ kv_b_proj_raw,
    const void* __restrict__ c_kv_raw,
    const int* __restrict__ active_pos,
    int seq_len,
    int n_active,
    int batch,
    float* __restrict__ o_full
) {
    // SMEM: s_q (1 KB) + s_lat (2 KB) + s_warp_o[8][512] (16 KB) + 64 B = ~19.1 KB
    __shared__ float s_q[MLA_HEAD_DIM];
    __shared__ float s_lat[MLA_KV_LORA];
    __shared__ float s_warp_o[8][MLA_KV_LORA];
    __shared__ float s_warp_m[8];
    __shared__ float s_warp_l[8];

    const int h = blockIdx.x; // 0..63
    const int b = blockIdx.y; // 0..batch-1
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;    // 0..7
    const int lane = tid & 31;

    const float* qh = q_full + ((size_t)b * MLA_HEADS + h) * MLA_HEAD_DIM;
    s_q[tid] = qh[tid] * MLA_SCALE;
    __syncthreads();

    // Stage 1: Absorb W_uk[h] (256 x 512) into qh -> s_lat[512]
    const size_t w_uk_elems = (size_t)(h * 2 * MLA_HEAD_DIM) * MLA_KV_LORA;
    const size_t w_uv_elems = (size_t)(h * 2 * MLA_HEAD_DIM + MLA_HEAD_DIM) * MLA_KV_LORA;

    float ql0 = 0.0f;
    float ql1 = 0.0f;
    if constexpr (!IS_BF16) {
        const float2* w_uk2 = reinterpret_cast<const float2*>(
            static_cast<const float*>(kv_b_proj_raw) + w_uk_elems
        );
        #pragma unroll 4
        for (int d = 0; d < MLA_HEAD_DIM; ++d) {
            float qd = s_q[d];
            float2 wv = w_uk2[d * (MLA_KV_LORA / 2) + tid];
            ql0 = __fmaf_rn(qd, wv.x, ql0);
            ql1 = __fmaf_rn(qd, wv.y, ql1);
        }
    } else {
        const uint32_t* w_uk2 = reinterpret_cast<const uint32_t*>(
            static_cast<const uint16_t*>(kv_b_proj_raw) + w_uk_elems
        );
        #pragma unroll 4
        for (int d = 0; d < MLA_HEAD_DIM; ++d) {
            float qd = s_q[d];
            float2 wv = bf16x2_u32_to_f2(w_uk2[d * (MLA_KV_LORA / 2) + tid]);
            ql0 = __fmaf_rn(qd, wv.x, ql0);
            ql1 = __fmaf_rn(qd, wv.y, ql1);
        }
    }
    s_lat[2 * tid + 0] = ql0;
    s_lat[2 * tid + 1] = ql1;
    __syncthreads();

    // Stage 2: 8 warps split active KV positions with exact Online Softmax!
    // Preload this lane's 4 float4s (= 16 floats) of q_lat into registers.
    const float4* q_lat4 = reinterpret_cast<const float4*>(s_lat);
    float4 ql_reg[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        ql_reg[k] = q_lat4[lane + k * 32];
    }

    const int n_pos = (active_pos != nullptr)
        ? n_active
        : (seq_len - (batch - 1 - b));
    const int* pos_b = (active_pos != nullptr) ? (active_pos + (size_t)b * n_active) : nullptr;

    float m_w = NEG_MAX_F;
    float l_w = 0.0f;
    float o_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = 0.0f;

    for (int pi = wid; pi < n_pos; pi += 8) {
        const int t = (pos_b != nullptr) ? pos_b[pi] : pi;
        if (t < 0 || t >= seq_len) continue;

        float4 cv[4];
        if constexpr (!IS_BF16) {
            const float4* c4 = reinterpret_cast<const float4*>(
                static_cast<const float*>(c_kv_raw) + (size_t)t * MLA_KV_LORA
            );
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                cv[k] = c4[lane + k * 32];
            }
        } else {
            const uint2* c4 = reinterpret_cast<const uint2*>(
                static_cast<const uint16_t*>(c_kv_raw) + (size_t)t * MLA_KV_LORA
            );
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint2 raw = c4[lane + k * 32];
                float2 f0 = bf16x2_u32_to_f2(raw.x);
                float2 f1 = bf16x2_u32_to_f2(raw.y);
                cv[k] = make_float4(f0.x, f0.y, f1.x, f1.y);
            }
        }

        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            dot = __fmaf_rn(ql_reg[k].x, cv[k].x, dot);
            dot = __fmaf_rn(ql_reg[k].y, cv[k].y, dot);
            dot = __fmaf_rn(ql_reg[k].z, cv[k].z, dot);
            dot = __fmaf_rn(ql_reg[k].w, cv[k].w, dot);
        }
        const float score = warp_allreduce_sum_f32(dot);

        const float m_new = (l_w > 0.0f) ? fmaxf(m_w, score) : score;
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l_w = __fmaf_rn(l_w, alpha, p);
        m_w = m_new;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            o_acc[k * 4 + 0] = __fmaf_rn(o_acc[k * 4 + 0], alpha, p * cv[k].x);
            o_acc[k * 4 + 1] = __fmaf_rn(o_acc[k * 4 + 1], alpha, p * cv[k].y);
            o_acc[k * 4 + 2] = __fmaf_rn(o_acc[k * 4 + 2], alpha, p * cv[k].z);
            o_acc[k * 4 + 3] = __fmaf_rn(o_acc[k * 4 + 3], alpha, p * cv[k].w);
        }
    }

    // Store per-warp online softmax state into SMEM and merge across 8 warps
    if (lane == 0) {
        s_warp_m[wid] = m_w;
        s_warp_l[wid] = l_w;
    }
    float4* wo4 = reinterpret_cast<float4*>(s_warp_o[wid]);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        wo4[lane + k * 32] = make_float4(
            o_acc[k * 4 + 0], o_acc[k * 4 + 1], o_acc[k * 4 + 2], o_acc[k * 4 + 3]
        );
    }
    __syncthreads();

    float m_glob = NEG_MAX_F;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_warp_l[w] > 0.0f) {
            m_glob = fmaxf(m_glob, s_warp_m[w]);
        }
    }
    float l_glob = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_warp_l[w] > 0.0f) {
            l_glob += s_warp_l[w] * expf(s_warp_m[w] - m_glob);
        }
    }
    const float inv_l = __fdiv_rn(1.0f, fmaxf(l_glob, 1e-30f));

    // Reuse s_lat[512] to hold final merged o_lat[512]
    {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_warp_l[w] > 0.0f) {
                float sw = expf(s_warp_m[w] - m_glob) * inv_l;
                acc0 = __fmaf_rn(sw, s_warp_o[w][tid], acc0);
                acc1 = __fmaf_rn(sw, s_warp_o[w][tid + 256], acc1);
            }
        }
        s_lat[tid] = acc0;
        s_lat[tid + 256] = acc1;
    }
    __syncthreads();

    // Stage 3: Project o_lat[512] via W_uv[h] (256 x 512) -> o_full[b, h, 0..255]
    const float4* o_lat4 = reinterpret_cast<const float4*>(s_lat);
    float4 ol_reg[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        ol_reg[k] = o_lat4[lane + k * 32];
    }

    float* oh = o_full + ((size_t)b * MLA_HEADS + h) * MLA_HEAD_DIM;
    for (int d = wid; d < MLA_HEAD_DIM; d += 8) {
        float dot = 0.0f;
        if constexpr (!IS_BF16) {
            const float4* row4 = reinterpret_cast<const float4*>(
                static_cast<const float*>(kv_b_proj_raw) + w_uv_elems + (size_t)d * MLA_KV_LORA
            );
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float4 wv = row4[lane + k * 32];
                dot = __fmaf_rn(wv.x, ol_reg[k].x, dot);
                dot = __fmaf_rn(wv.y, ol_reg[k].y, dot);
                dot = __fmaf_rn(wv.z, ol_reg[k].z, dot);
                dot = __fmaf_rn(wv.w, ol_reg[k].w, dot);
            }
        } else {
            const uint2* row4 = reinterpret_cast<const uint2*>(
                static_cast<const uint16_t*>(kv_b_proj_raw) + w_uv_elems + (size_t)d * MLA_KV_LORA
            );
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint2 raw = row4[lane + k * 32];
                float2 f0 = bf16x2_u32_to_f2(raw.x);
                float2 f1 = bf16x2_u32_to_f2(raw.y);
                dot = __fmaf_rn(f0.x, ol_reg[k].x, dot);
                dot = __fmaf_rn(f0.y, ol_reg[k].y, dot);
                dot = __fmaf_rn(f1.x, ol_reg[k].z, dot);
                dot = __fmaf_rn(f1.y, ol_reg[k].w, dot);
            }
        }
        dot = warp_sum_f32(dot);
        if (lane == 0) {
            oh[d] = dot;
        }
    }
}

// Zero-LUT 3-PRMT Q4 Matrix-Absorbed MLA Decode (8 MiB kv_b_proj per layer!)
__global__ void __launch_bounds__(256, 2) mla_absorbed_decode_q4_kernel(
    const float* __restrict__ q_full,
    const uint8_t* __restrict__ kv_b_q4,
    const float* __restrict__ kv_b_scales,
    const float* __restrict__ c_kv,
    const int* __restrict__ active_pos,
    int seq_len,
    int n_active,
    int batch,
    float* __restrict__ o_full
) {
    __shared__ float s_q[MLA_HEAD_DIM];
    __shared__ float s_lat[MLA_KV_LORA];
    __shared__ float s_warp_o[8][MLA_KV_LORA];
    __shared__ float s_warp_m[8];
    __shared__ float s_warp_l[8];
    __shared__ int s_olat_i8[MLA_KV_LORA / 4];
    __shared__ float s_olat_inv_sc;
    __shared__ float s_wmax[8];

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int w_uk_row0 = h * 2 * MLA_HEAD_DIM;
    const int w_uv_row0 = w_uk_row0 + MLA_HEAD_DIM;

    // Pre-fold MLA_SCALE and per-row Q4 scale into s_q[d]!
    const float* qh = q_full + ((size_t)b * MLA_HEADS + h) * MLA_HEAD_DIM;
    s_q[tid] = qh[tid] * MLA_SCALE * kv_b_scales[w_uk_row0 + tid];
    __syncthreads();

    // Stage 1: Absorb Q4 W_uk[h] (256 rows x 256 B = 128 u16/row)
    // Split 256 threads into 2 halves of 128 threads over d=[0..127] & [128..255]
    const int half_id = tid >> 7;  // 0 or 1
    const int col4 = tid & 127;    // 0..127 -> 4 latent dims [col4*4 .. col4*4+3]
    const uint16_t* w_uk_u16 = reinterpret_cast<const uint16_t*>(
        kv_b_q4 + (size_t)w_uk_row0 * (MLA_KV_LORA / 2)
    );

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const int d_start = half_id * 128;
    const int d_end = d_start + 128;
    #pragma unroll 4
    for (int d = d_start; d < d_end; ++d) {
        const float qd = s_q[d];
        const uint32_t sel = (uint32_t)w_uk_u16[d * 128 + col4];
        const int q4 = unpack_q4(sel);
        a0 = __fmaf_rn(qd, (float)(int8_t)(q4 & 0xFF), a0);
        a1 = __fmaf_rn(qd, (float)(int8_t)((q4 >> 8) & 0xFF), a1);
        a2 = __fmaf_rn(qd, (float)(int8_t)((q4 >> 16) & 0xFF), a2);
        a3 = __fmaf_rn(qd, (float)(int8_t)((q4 >> 24) & 0xFF), a3);
    }
    if (half_id == 1) {
        s_warp_o[0][col4 * 4 + 0] = a0;
        s_warp_o[0][col4 * 4 + 1] = a1;
        s_warp_o[0][col4 * 4 + 2] = a2;
        s_warp_o[0][col4 * 4 + 3] = a3;
    }
    __syncthreads();
    if (half_id == 0) {
        s_lat[col4 * 4 + 0] = a0 + s_warp_o[0][col4 * 4 + 0];
        s_lat[col4 * 4 + 1] = a1 + s_warp_o[0][col4 * 4 + 1];
        s_lat[col4 * 4 + 2] = a2 + s_warp_o[0][col4 * 4 + 2];
        s_lat[col4 * 4 + 3] = a3 + s_warp_o[0][col4 * 4 + 3];
    }
    __syncthreads();

    // Stage 2: Online FlashDecoding Softmax over c_kv[active_pos, 512]
    const float4* q_lat4 = reinterpret_cast<const float4*>(s_lat);
    float4 ql_reg[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        ql_reg[k] = q_lat4[lane + k * 32];
    }

    const int n_pos = (active_pos != nullptr)
        ? n_active
        : (seq_len - (batch - 1 - b));
    const int* pos_b = (active_pos != nullptr) ? (active_pos + (size_t)b * n_active) : nullptr;

    float m_w = NEG_MAX_F;
    float l_w = 0.0f;
    float o_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = 0.0f;

    for (int pi = wid; pi < n_pos; pi += 8) {
        const int t = (pos_b != nullptr) ? pos_b[pi] : pi;
        if (t < 0 || t >= seq_len) continue;
        const float4* c4 = reinterpret_cast<const float4*>(c_kv + (size_t)t * MLA_KV_LORA);
        float4 cv[4];
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            cv[k] = c4[lane + k * 32];
            dot = __fmaf_rn(ql_reg[k].x, cv[k].x, dot);
            dot = __fmaf_rn(ql_reg[k].y, cv[k].y, dot);
            dot = __fmaf_rn(ql_reg[k].z, cv[k].z, dot);
            dot = __fmaf_rn(ql_reg[k].w, cv[k].w, dot);
        }
        const float score = warp_allreduce_sum_f32(dot);
        const float m_new = (l_w > 0.0f) ? fmaxf(m_w, score) : score;
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l_w = __fmaf_rn(l_w, alpha, p);
        m_w = m_new;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            o_acc[k * 4 + 0] = __fmaf_rn(o_acc[k * 4 + 0], alpha, p * cv[k].x);
            o_acc[k * 4 + 1] = __fmaf_rn(o_acc[k * 4 + 1], alpha, p * cv[k].y);
            o_acc[k * 4 + 2] = __fmaf_rn(o_acc[k * 4 + 2], alpha, p * cv[k].z);
            o_acc[k * 4 + 3] = __fmaf_rn(o_acc[k * 4 + 3], alpha, p * cv[k].w);
        }
    }

    if (lane == 0) {
        s_warp_m[wid] = m_w;
        s_warp_l[wid] = l_w;
    }
    float4* wo4 = reinterpret_cast<float4*>(s_warp_o[wid]);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        wo4[lane + k * 32] = make_float4(
            o_acc[k * 4 + 0], o_acc[k * 4 + 1], o_acc[k * 4 + 2], o_acc[k * 4 + 3]
        );
    }
    __syncthreads();

    float m_glob = NEG_MAX_F;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_warp_l[w] > 0.0f) m_glob = fmaxf(m_glob, s_warp_m[w]);
    }
    float l_glob = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_warp_l[w] > 0.0f) l_glob += s_warp_l[w] * expf(s_warp_m[w] - m_glob);
    }
    const float inv_l = __fdiv_rn(1.0f, fmaxf(l_glob, 1e-30f));

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_warp_l[w] > 0.0f) {
            float sw = expf(s_warp_m[w] - m_glob) * inv_l;
            acc0 = __fmaf_rn(sw, s_warp_o[w][tid], acc0);
            acc1 = __fmaf_rn(sw, s_warp_o[w][tid + 256], acc1);
        }
    }
    s_lat[tid] = acc0;
    s_lat[tid + 256] = acc1;

    // Quantize o_lat[512] -> s_olat_i8[128] in SMEM for __dp4a with Q4 W_uv!
    float lm = fmaxf(fabsf(acc0), fabsf(acc1));
    lm = warp_max_f32(lm);
    if (lane == 0) s_wmax[wid] = lm;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
        m = fmaxf(m, 1e-12f);
        s_olat_inv_sc = m / 127.0f;
        s_wmax[0] = 127.0f / m;
    }
    __syncthreads();
    if (tid < 128) {
        float sc = s_wmax[0];
        float4 v = reinterpret_cast<const float4*>(s_lat)[tid];
        uint32_t b0 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.x * sc, -127.0f), 127.0f));
        uint32_t b1 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.y * sc, -127.0f), 127.0f));
        uint32_t b2 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.z * sc, -127.0f), 127.0f));
        uint32_t b3 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.w * sc, -127.0f), 127.0f));
        s_olat_i8[tid] = (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    __syncthreads();

    // Stage 3: Project o_lat via Q4 W_uv[h] (256 rows x 64 u32 = 2 u32/lane)
    // Hoist s_olat_i8 into 4 registers ONCE (zero SMEM traffic inside the 32-row loop!)
    const uint32_t* w_uv_u32 = reinterpret_cast<const uint32_t*>(
        kv_b_q4 + (size_t)w_uv_row0 * (MLA_KV_LORA / 2)
    );
    const float* uv_scales = kv_b_scales + w_uv_row0;
    const float o_inv_sc = s_olat_inv_sc;
    const int2 x0 = reinterpret_cast<const int2*>(s_olat_i8)[lane];
    const int2 x1 = reinterpret_cast<const int2*>(s_olat_i8)[lane + 32];
    float* oh = o_full + ((size_t)b * MLA_HEADS + h) * MLA_HEAD_DIM;

    #pragma unroll 4
    for (int d = wid; d < MLA_HEAD_DIM; d += 8) {
        const uint32_t* row = w_uv_u32 + (size_t)d * 64;
        const uint32_t w0 = row[lane];
        const uint32_t w1 = row[lane + 32];
        int acc = 0;
        acc = __dp4a(unpack_q4_lo(w0), x0.x, acc);
        acc = __dp4a(unpack_q4_hi(w0), x0.y, acc);
        acc = __dp4a(unpack_q4_lo(w1), x1.x, acc);
        acc = __dp4a(unpack_q4_hi(w1), x1.y, acc);
        int tot = warp_sum_i32(acc);
        if (lane == 0) {
            oh[d] = (float)tot * (uv_scales[d] * o_inv_sc);
        }
    }
}

// Zero-LUT 3-PRMT Q4LloydGroup (g=256, 2 FP16 scales per 512-dim latent row) MLA Decode
__global__ void __launch_bounds__(256, 2) mla_absorbed_decode_q4g256_kernel(
    const float* __restrict__ q_full,
    const uint8_t* __restrict__ kv_b_q4,
    const uint16_t* __restrict__ kv_b_scales_f16, // [32768, 2] FP16 scales
    const float* __restrict__ c_kv,
    const int* __restrict__ active_pos,
    int seq_len,
    int n_active,
    int batch,
    float* __restrict__ o_full
) {
    __shared__ float s_q0[MLA_HEAD_DIM];
    __shared__ float s_q1[MLA_HEAD_DIM];
    __shared__ float s_lat[MLA_KV_LORA];
    __shared__ float s_warp_o[8][MLA_KV_LORA];
    __shared__ float s_warp_m[8];
    __shared__ float s_warp_l[8];
    __shared__ int s_olat_i8[MLA_KV_LORA / 4];
    __shared__ float s_olat_inv_sc;
    __shared__ float s_wmax[8];

    const int h = (int)blockIdx.x;
    const int b = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int w_uk_row0 = h * 2 * MLA_HEAD_DIM;
    const int w_uv_row0 = w_uk_row0 + MLA_HEAD_DIM;

    // Pre-fold MLA_SCALE and the two per-row group-256 FP16 scales into s_q0 / s_q1
    const float* qh = q_full + ((size_t)b * MLA_HEADS + h) * MLA_HEAD_DIM;
    const float q_scaled = qh[tid] * MLA_SCALE;
    const uint16_t* uk_sc = kv_b_scales_f16 + (size_t)(w_uk_row0 + tid) * 2;
    s_q0[tid] = q_scaled * f16_u16_to_f32(uk_sc[0]);
    s_q1[tid] = q_scaled * f16_u16_to_f32(uk_sc[1]);
    __syncthreads();

    // Stage 1: Absorb Q4g256 W_uk[h] (256 rows x 256 B = 32 uint2/row)
    // 8 warps split d in 32-row chunks; each lane loads 1 uint2 (8 B = 16 weights, LDG.E.64!)
    // and unpacks via zero-I2F magic-float (4x wider load + 4x faster float unpack!).
    const float* s_q_grp = (lane < 16) ? s_q0 : s_q1;
    const uint2* w_uk_u2 = reinterpret_cast<const uint2*>(
        kv_b_q4 + (size_t)w_uk_row0 * (MLA_KV_LORA / 2)
    );

    float a[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) a[i] = 0.0f;

    const int d_start = wid * 32;
    const int d_end = d_start + 32;
    #pragma unroll 4
    for (int d = d_start; d < d_end; ++d) {
        const float qd = s_q_grp[d];
        const uint2 raw = w_uk_u2[d * 32 + lane];
        const uint32_t u0 = unpack_q4_u8_lo(raw.x);
        const uint32_t u1 = unpack_q4_u8_hi(raw.x);
        const uint32_t u2 = unpack_q4_u8_lo(raw.y);
        const uint32_t u3 = unpack_q4_u8_hi(raw.y);

        a[ 0] = __fmaf_rn(qd, __uint_as_float(__byte_perm(u0, F32_MAGIC_U8, 0x7650u)) - F32_BIAS_U8, a[ 0]);
        a[ 1] = __fmaf_rn(qd, __uint_as_float(__byte_perm(u0, F32_MAGIC_U8, 0x7651u)) - F32_BIAS_U8, a[ 1]);
        a[ 2] = __fmaf_rn(qd, __uint_as_float(__byte_perm(u0, F32_MAGIC_U8, 0x7652u)) - F32_BIAS_U8, a[ 2]);
        a[ 3] = __fmaf_rn(qd, __uint_as_float(__byte_perm(u0, F32_MAGIC_U8, 0x7653u)) - F32_BIAS_U8, a[ 3]);
        a[ 4] = __fmaf_rn(qd, __uint_as_float(__byte_perm(u1, F32_MAGIC_U8, 0x7650u)) - F32_BIAS_U8, a[ 4]);
        a[ 5] = __fmaf_rn(qd, __uint_as_float(__byte_perm(u1, F32_MAGIC_U8, 0x7651u)) - F32_BIAS_U8, a[ 5]);
        a[ 6] = __fmaf_rn(qd, __uint_as_float(__byte_perm(u1, F32_MAGIC_U8, 0x7652u)) - F32_BIAS_U8, a[ 6]);
        a[ 7] = __fmaf_rn(qd, __uint_as_float(__byte_perm(u1, F32_MAGIC_U8, 0x7653u)) - F32_BIAS_U8, a[ 7]);
        a[ 8] = __fmaf_rn(qd, __uint_as_float(__byte_perm(u2, F32_MAGIC_U8, 0x7650u)) - F32_BIAS_U8, a[ 8]);
        a[ 9] = __fmaf_rn(qd, __uint_as_float(__byte_perm(u2, F32_MAGIC_U8, 0x7651u)) - F32_BIAS_U8, a[ 9]);
        a[10] = __fmaf_rn(qd, __uint_as_float(__byte_perm(u2, F32_MAGIC_U8, 0x7652u)) - F32_BIAS_U8, a[10]);
        a[11] = __fmaf_rn(qd, __uint_as_float(__byte_perm(u2, F32_MAGIC_U8, 0x7653u)) - F32_BIAS_U8, a[11]);
        a[12] = __fmaf_rn(qd, __uint_as_float(__byte_perm(u3, F32_MAGIC_U8, 0x7650u)) - F32_BIAS_U8, a[12]);
        a[13] = __fmaf_rn(qd, __uint_as_float(__byte_perm(u3, F32_MAGIC_U8, 0x7651u)) - F32_BIAS_U8, a[13]);
        a[14] = __fmaf_rn(qd, __uint_as_float(__byte_perm(u3, F32_MAGIC_U8, 0x7652u)) - F32_BIAS_U8, a[14]);
        a[15] = __fmaf_rn(qd, __uint_as_float(__byte_perm(u3, F32_MAGIC_U8, 0x7653u)) - F32_BIAS_U8, a[15]);
    }
    {
        float4* wo4 = reinterpret_cast<float4*>(s_warp_o[wid]);
        wo4[lane * 4 + 0] = make_float4(a[ 0], a[ 1], a[ 2], a[ 3]);
        wo4[lane * 4 + 1] = make_float4(a[ 4], a[ 5], a[ 6], a[ 7]);
        wo4[lane * 4 + 2] = make_float4(a[ 8], a[ 9], a[10], a[11]);
        wo4[lane * 4 + 3] = make_float4(a[12], a[13], a[14], a[15]);
    }
    __syncthreads();
    {
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sum0 += s_warp_o[w][tid];
            sum1 += s_warp_o[w][tid + 256];
        }
        s_lat[tid] = sum0;
        s_lat[tid + 256] = sum1;
    }
    __syncthreads();

    // Stage 2: Online FlashDecoding Softmax over c_kv[active_pos, 512]
    const float4* q_lat4 = reinterpret_cast<const float4*>(s_lat);
    float4 ql_reg[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        ql_reg[k] = q_lat4[lane + k * 32];
    }

    const int n_pos = (active_pos != nullptr)
        ? n_active
        : (seq_len - (batch - 1 - b));
    const int* pos_b = (active_pos != nullptr) ? (active_pos + (size_t)b * n_active) : nullptr;

    float m_w = NEG_MAX_F;
    float l_w = 0.0f;
    float o_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = 0.0f;

    for (int pi = wid; pi < n_pos; pi += 8) {
        const int t = (pos_b != nullptr) ? pos_b[pi] : pi;
        if (t < 0 || t >= seq_len) continue;
        const float4* c4 = reinterpret_cast<const float4*>(c_kv + (size_t)t * MLA_KV_LORA);
        float4 cv[4];
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            cv[k] = c4[lane + k * 32];
            dot = __fmaf_rn(ql_reg[k].x, cv[k].x, dot);
            dot = __fmaf_rn(ql_reg[k].y, cv[k].y, dot);
            dot = __fmaf_rn(ql_reg[k].z, cv[k].z, dot);
            dot = __fmaf_rn(ql_reg[k].w, cv[k].w, dot);
        }
        const float score = warp_allreduce_sum_f32(dot);
        const float m_new = (l_w > 0.0f) ? fmaxf(m_w, score) : score;
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l_w = __fmaf_rn(l_w, alpha, p);
        m_w = m_new;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            o_acc[k * 4 + 0] = __fmaf_rn(o_acc[k * 4 + 0], alpha, p * cv[k].x);
            o_acc[k * 4 + 1] = __fmaf_rn(o_acc[k * 4 + 1], alpha, p * cv[k].y);
            o_acc[k * 4 + 2] = __fmaf_rn(o_acc[k * 4 + 2], alpha, p * cv[k].z);
            o_acc[k * 4 + 3] = __fmaf_rn(o_acc[k * 4 + 3], alpha, p * cv[k].w);
        }
    }

    if (lane == 0) {
        s_warp_m[wid] = m_w;
        s_warp_l[wid] = l_w;
    }
    float4* wo4 = reinterpret_cast<float4*>(s_warp_o[wid]);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        wo4[lane + k * 32] = make_float4(
            o_acc[k * 4 + 0], o_acc[k * 4 + 1], o_acc[k * 4 + 2], o_acc[k * 4 + 3]
        );
    }
    __syncthreads();

    float m_glob = NEG_MAX_F;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_warp_l[w] > 0.0f) m_glob = fmaxf(m_glob, s_warp_m[w]);
    }
    float l_glob = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_warp_l[w] > 0.0f) l_glob += s_warp_l[w] * expf(s_warp_m[w] - m_glob);
    }
    const float inv_l = __fdiv_rn(1.0f, fmaxf(l_glob, 1e-30f));

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_warp_l[w] > 0.0f) {
            float sw = expf(s_warp_m[w] - m_glob) * inv_l;
            acc0 = __fmaf_rn(sw, s_warp_o[w][tid], acc0);
            acc1 = __fmaf_rn(sw, s_warp_o[w][tid + 256], acc1);
        }
    }
    s_lat[tid] = acc0;
    s_lat[tid + 256] = acc1;

    // Quantize o_lat[512] -> s_olat_i8[128] in SMEM for __dp4a with Q4g256 W_uv
    float lm = fmaxf(fabsf(acc0), fabsf(acc1));
    lm = warp_max_f32(lm);
    if (lane == 0) s_wmax[wid] = lm;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
        m = fmaxf(m, 1e-12f);
        s_olat_inv_sc = m / 127.0f;
        s_wmax[0] = 127.0f / m;
    }
    __syncthreads();
    if (tid < 128) {
        float sc = s_wmax[0];
        float4 v = reinterpret_cast<const float4*>(s_lat)[tid];
        s_olat_i8[tid] = pack_f4_to_i8x4(v, sc);
    }
    __syncthreads();

    // Stage 3: Project o_lat via Q4g256 W_uv[h]
    // Hoist s_olat_i8 into 4 registers ONCE (zero SMEM traffic inside the 32-row loop!)
    const uint32_t* w_uv_u32 = reinterpret_cast<const uint32_t*>(
        kv_b_q4 + (size_t)w_uv_row0 * (MLA_KV_LORA / 2)
    );
    const uint16_t* uv_scales_f16 = kv_b_scales_f16 + (size_t)w_uv_row0 * 2;
    const float o_inv_sc = s_olat_inv_sc;
    const int2 x0 = reinterpret_cast<const int2*>(s_olat_i8)[lane];
    const int2 x1 = reinterpret_cast<const int2*>(s_olat_i8)[lane + 32];
    float* oh = o_full + ((size_t)b * MLA_HEADS + h) * MLA_HEAD_DIM;

    #pragma unroll 4
    for (int d = wid; d < MLA_HEAD_DIM; d += 8) {
        const uint32_t* row = w_uv_u32 + (size_t)d * 64;
        const uint32_t w0 = row[lane];
        const uint32_t w1 = row[lane + 32];
        int acc_g0 = 0;
        acc_g0 = __dp4a(unpack_q4_lo(w0), x0.x, acc_g0);
        acc_g0 = __dp4a(unpack_q4_hi(w0), x0.y, acc_g0);
        int acc_g1 = 0;
        acc_g1 = __dp4a(unpack_q4_lo(w1), x1.x, acc_g1);
        acc_g1 = __dp4a(unpack_q4_hi(w1), x1.y, acc_g1);
        const int tot0 = warp_sum_i32(acc_g0);
        const int tot1 = warp_sum_i32(acc_g1);
        if (lane == 0) {
            const float sc0 = f16_u16_to_f32(uv_scales_f16[d * 2 + 0]);
            const float sc1 = f16_u16_to_f32(uv_scales_f16[d * 2 + 1]);
            oh[d] = __fmaf_rn((float)tot1, sc1, (float)tot0 * sc0) * o_inv_sc;
        }
    }
}

// Shared SMEM overlay for B-shared MLA decode: `q0/q1` are only live during Stage 1's W_uk loop,
// while `lat` is only written after Stage 1's barrier and consumed in Stage 2 (exact same B * 2 KiB!).
// Total static SMEM per block: B=2 -> 21.1 KiB, B=3 -> 23.6 KiB, B=4 -> 26.1 KiB (<= 32 KiB -> 2 blks/SM!).
template <int B>
union MlaQOrLatUnion {
    struct {
        float q0[B][MLA_HEAD_DIM];
        float q1[B][MLA_HEAD_DIM];
    } q;
    float lat[B][MLA_KV_LORA];
};

// B-Shared Zero-LUT 3-PRMT Q4LloydGroup (g=256) MLA Decode (`grid = MLA_HEADS = 64`, `B in 1..=4`):
// Streams each head's `W_uk[h]` (64 KiB) and `W_uv[h]` (64 KiB) ONCE across all `B` tokens
// (eliminating +89.4 MiB redundant VRAM reads at B=2 and +268 MiB at B=4 across 11 MLA layers)
// while preserving 100% bit-exact IEEE-754 FP32 accumulation & __dp4a order vs B=1!
template <int B>
__global__ void __launch_bounds__(256, 2) mla_absorbed_decode_q4g256_bshared_kernel(
    const float* __restrict__ q_full,
    const uint8_t* __restrict__ kv_b_q4,
    const uint16_t* __restrict__ kv_b_scales_f16, // [32768, 2] FP16 scales
    const float* __restrict__ c_kv,
    const int* __restrict__ active_pos,
    int seq_len,
    int n_active,
    int total_batch,
    int b_off,
    float* __restrict__ o_full
) {
    __shared__ MlaQOrLatUnion<B> s_ql;               // B * 2048 B (<= 8 KiB)
    __shared__ float s_warp_o[8][MLA_KV_LORA];       // 16384 B (16 KiB)
    __shared__ float s_warp_m[8];                    // 32 B
    __shared__ float s_warp_l[8];                    // 32 B
    __shared__ int   s_olat_i8[B][MLA_KV_LORA / 4];  // B * 512 B (<= 2 KiB)
    __shared__ float s_olat_inv_sc[B];               // B * 4 B (<= 16 B)
    __shared__ float s_wmax[8];                      // 32 B

    const int h = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int w_uk_row0 = h * 2 * MLA_HEAD_DIM;
    const int w_uv_row0 = w_uk_row0 + MLA_HEAD_DIM;

    // Pre-fold MLA_SCALE and the two per-row group-256 FP16 scales into s_ql.q.q0 / q1
    // (loads uk_sc[0..1] ONCE across all B tokens; exact same float mul order as B=1).
    const uint16_t* uk_sc = kv_b_scales_f16 + (size_t)(w_uk_row0 + tid) * 2;
    const float uk_s0 = f16_u16_to_f32(uk_sc[0]);
    const float uk_s1 = f16_u16_to_f32(uk_sc[1]);
    #pragma unroll
    for (int bi = 0; bi < B; ++bi) {
        const float* qh = q_full + ((size_t)(b_off + bi) * MLA_HEADS + h) * MLA_HEAD_DIM;
        const float q_scaled = qh[tid] * MLA_SCALE;
        s_ql.q.q0[bi][tid] = q_scaled * uk_s0;
        s_ql.q.q1[bi][tid] = q_scaled * uk_s1;
    }
    __syncthreads();

    // Stage 1: Absorb Q4g256 W_uk[h] ONCE across all B tokens (256 rows x 256 B = 32 uint2/row)
    const bool use_q0 = (lane < 16);
    const uint2* w_uk_u2 = reinterpret_cast<const uint2*>(
        kv_b_q4 + (size_t)w_uk_row0 * (MLA_KV_LORA / 2)
    );

    float a[B][16];
    #pragma unroll
    for (int bi = 0; bi < B; ++bi) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) a[bi][i] = 0.0f;
    }

    const int d_start = wid * 32;
    const int d_end = d_start + 32;
    #pragma unroll 2
    for (int d = d_start; d < d_end; ++d) {
        float qd[B];
        #pragma unroll
        for (int bi = 0; bi < B; ++bi) {
            qd[bi] = use_q0 ? s_ql.q.q0[bi][d] : s_ql.q.q1[bi][d];
        }
        const uint2 raw = w_uk_u2[d * 32 + lane];
        const uint32_t u0 = unpack_q4_u8_lo(raw.x);
        const uint32_t u1 = unpack_q4_u8_hi(raw.x);
        const uint32_t u2 = unpack_q4_u8_lo(raw.y);
        const uint32_t u3 = unpack_q4_u8_hi(raw.y);

        {
            const float w0 = __uint_as_float(__byte_perm(u0, F32_MAGIC_U8, 0x7650u)) - F32_BIAS_U8;
            const float w1 = __uint_as_float(__byte_perm(u0, F32_MAGIC_U8, 0x7651u)) - F32_BIAS_U8;
            const float w2 = __uint_as_float(__byte_perm(u0, F32_MAGIC_U8, 0x7652u)) - F32_BIAS_U8;
            const float w3 = __uint_as_float(__byte_perm(u0, F32_MAGIC_U8, 0x7653u)) - F32_BIAS_U8;
            #pragma unroll
            for (int bi = 0; bi < B; ++bi) {
                a[bi][ 0] = __fmaf_rn(qd[bi], w0, a[bi][ 0]);
                a[bi][ 1] = __fmaf_rn(qd[bi], w1, a[bi][ 1]);
                a[bi][ 2] = __fmaf_rn(qd[bi], w2, a[bi][ 2]);
                a[bi][ 3] = __fmaf_rn(qd[bi], w3, a[bi][ 3]);
            }
        }
        {
            const float w4 = __uint_as_float(__byte_perm(u1, F32_MAGIC_U8, 0x7650u)) - F32_BIAS_U8;
            const float w5 = __uint_as_float(__byte_perm(u1, F32_MAGIC_U8, 0x7651u)) - F32_BIAS_U8;
            const float w6 = __uint_as_float(__byte_perm(u1, F32_MAGIC_U8, 0x7652u)) - F32_BIAS_U8;
            const float w7 = __uint_as_float(__byte_perm(u1, F32_MAGIC_U8, 0x7653u)) - F32_BIAS_U8;
            #pragma unroll
            for (int bi = 0; bi < B; ++bi) {
                a[bi][ 4] = __fmaf_rn(qd[bi], w4, a[bi][ 4]);
                a[bi][ 5] = __fmaf_rn(qd[bi], w5, a[bi][ 5]);
                a[bi][ 6] = __fmaf_rn(qd[bi], w6, a[bi][ 6]);
                a[bi][ 7] = __fmaf_rn(qd[bi], w7, a[bi][ 7]);
            }
        }
        {
            const float w8  = __uint_as_float(__byte_perm(u2, F32_MAGIC_U8, 0x7650u)) - F32_BIAS_U8;
            const float w9  = __uint_as_float(__byte_perm(u2, F32_MAGIC_U8, 0x7651u)) - F32_BIAS_U8;
            const float w10 = __uint_as_float(__byte_perm(u2, F32_MAGIC_U8, 0x7652u)) - F32_BIAS_U8;
            const float w11 = __uint_as_float(__byte_perm(u2, F32_MAGIC_U8, 0x7653u)) - F32_BIAS_U8;
            #pragma unroll
            for (int bi = 0; bi < B; ++bi) {
                a[bi][ 8] = __fmaf_rn(qd[bi], w8,  a[bi][ 8]);
                a[bi][ 9] = __fmaf_rn(qd[bi], w9,  a[bi][ 9]);
                a[bi][10] = __fmaf_rn(qd[bi], w10, a[bi][10]);
                a[bi][11] = __fmaf_rn(qd[bi], w11, a[bi][11]);
            }
        }
        {
            const float w12 = __uint_as_float(__byte_perm(u3, F32_MAGIC_U8, 0x7650u)) - F32_BIAS_U8;
            const float w13 = __uint_as_float(__byte_perm(u3, F32_MAGIC_U8, 0x7651u)) - F32_BIAS_U8;
            const float w14 = __uint_as_float(__byte_perm(u3, F32_MAGIC_U8, 0x7652u)) - F32_BIAS_U8;
            const float w15 = __uint_as_float(__byte_perm(u3, F32_MAGIC_U8, 0x7653u)) - F32_BIAS_U8;
            #pragma unroll
            for (int bi = 0; bi < B; ++bi) {
                a[bi][12] = __fmaf_rn(qd[bi], w12, a[bi][12]);
                a[bi][13] = __fmaf_rn(qd[bi], w13, a[bi][13]);
                a[bi][14] = __fmaf_rn(qd[bi], w14, a[bi][14]);
                a[bi][15] = __fmaf_rn(qd[bi], w15, a[bi][15]);
            }
        }
    }

    // Reduce 8 warps per token bi via single shared s_warp_o[8][512] -> s_ql.lat[bi][512].
    // The first __syncthreads() guarantees all warps finished reading s_ql.q before s_ql.lat is written.
    #pragma unroll
    for (int bi = 0; bi < B; ++bi) {
        {
            float4* wo4 = reinterpret_cast<float4*>(s_warp_o[wid]);
            wo4[lane * 4 + 0] = make_float4(a[bi][ 0], a[bi][ 1], a[bi][ 2], a[bi][ 3]);
            wo4[lane * 4 + 1] = make_float4(a[bi][ 4], a[bi][ 5], a[bi][ 6], a[bi][ 7]);
            wo4[lane * 4 + 2] = make_float4(a[bi][ 8], a[bi][ 9], a[bi][10], a[bi][11]);
            wo4[lane * 4 + 3] = make_float4(a[bi][12], a[bi][13], a[bi][14], a[bi][15]);
        }
        __syncthreads();
        {
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                sum0 += s_warp_o[w][tid];
                sum1 += s_warp_o[w][tid + 256];
            }
            s_ql.lat[bi][tid] = sum0;
            s_ql.lat[bi][tid + 256] = sum1;
        }
        __syncthreads();
    }

    // Stage 2: Online FlashDecoding Softmax over c_kv[active_pos, 512] for each token bi in 0..B
    #pragma unroll 1
    for (int bi = 0; bi < B; ++bi) {
        const int b_glob = b_off + bi;
        const float4* q_lat4 = reinterpret_cast<const float4*>(s_ql.lat[bi]);
        float4 ql_reg[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            ql_reg[k] = q_lat4[lane + k * 32];
        }

        const int n_pos = (active_pos != nullptr)
            ? n_active
            : (seq_len - (total_batch - 1 - b_glob));
        const int* pos_b = (active_pos != nullptr) ? (active_pos + (size_t)b_glob * n_active) : nullptr;

        float m_w = NEG_MAX_F;
        float l_w = 0.0f;
        float o_acc[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) o_acc[i] = 0.0f;

        for (int pi = wid; pi < n_pos; pi += 8) {
            const int t = (pos_b != nullptr) ? pos_b[pi] : pi;
            if (t < 0 || t >= seq_len) continue;
            const float4* c4 = reinterpret_cast<const float4*>(c_kv + (size_t)t * MLA_KV_LORA);
            float4 cv[4];
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                cv[k] = c4[lane + k * 32];
                dot = __fmaf_rn(ql_reg[k].x, cv[k].x, dot);
                dot = __fmaf_rn(ql_reg[k].y, cv[k].y, dot);
                dot = __fmaf_rn(ql_reg[k].z, cv[k].z, dot);
                dot = __fmaf_rn(ql_reg[k].w, cv[k].w, dot);
            }
            const float score = warp_allreduce_sum_f32(dot);
            const float m_new = (l_w > 0.0f) ? fmaxf(m_w, score) : score;
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float p = expf(score - m_new);
            l_w = __fmaf_rn(l_w, alpha, p);
            m_w = m_new;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                o_acc[k * 4 + 0] = __fmaf_rn(o_acc[k * 4 + 0], alpha, p * cv[k].x);
                o_acc[k * 4 + 1] = __fmaf_rn(o_acc[k * 4 + 1], alpha, p * cv[k].y);
                o_acc[k * 4 + 2] = __fmaf_rn(o_acc[k * 4 + 2], alpha, p * cv[k].z);
                o_acc[k * 4 + 3] = __fmaf_rn(o_acc[k * 4 + 3], alpha, p * cv[k].w);
            }
        }

        if (lane == 0) {
            s_warp_m[wid] = m_w;
            s_warp_l[wid] = l_w;
        }
        float4* wo4 = reinterpret_cast<float4*>(s_warp_o[wid]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            wo4[lane + k * 32] = make_float4(
                o_acc[k * 4 + 0], o_acc[k * 4 + 1], o_acc[k * 4 + 2], o_acc[k * 4 + 3]
            );
        }
        __syncthreads();

        float m_glob = NEG_MAX_F;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_warp_l[w] > 0.0f) m_glob = fmaxf(m_glob, s_warp_m[w]);
        }
        float l_glob = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_warp_l[w] > 0.0f) l_glob += s_warp_l[w] * expf(s_warp_m[w] - m_glob);
        }
        const float inv_l = __fdiv_rn(1.0f, fmaxf(l_glob, 1e-30f));

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_warp_l[w] > 0.0f) {
                float sw = expf(s_warp_m[w] - m_glob) * inv_l;
                acc0 = __fmaf_rn(sw, s_warp_o[w][tid], acc0);
                acc1 = __fmaf_rn(sw, s_warp_o[w][tid + 256], acc1);
            }
        }
        s_ql.lat[bi][tid] = acc0;
        s_ql.lat[bi][tid + 256] = acc1;

        // Quantize o_lat[512] -> s_olat_i8[bi][128] in SMEM for __dp4a with Q4g256 W_uv
        float lm = fmaxf(fabsf(acc0), fabsf(acc1));
        lm = warp_max_f32(lm);
        if (lane == 0) s_wmax[wid] = lm;
        __syncthreads();
        if (tid == 0) {
            float m = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
            m = fmaxf(m, 1e-12f);
            s_olat_inv_sc[bi] = m / 127.0f;
            s_wmax[0] = 127.0f / m;
        }
        __syncthreads();
        if (tid < 128) {
            float sc = s_wmax[0];
            float4 v = reinterpret_cast<const float4*>(s_ql.lat[bi])[tid];
            s_olat_i8[bi][tid] = pack_f4_to_i8x4(v, sc);
        }
        __syncthreads();
    }

    // Stage 3: Project o_lat[0..B-1] via Q4g256 W_uv[h], loading each W_uv weight word ONCE!
    const uint32_t* w_uv_u32 = reinterpret_cast<const uint32_t*>(
        kv_b_q4 + (size_t)w_uv_row0 * (MLA_KV_LORA / 2)
    );
    const uint16_t* uv_scales_f16 = kv_b_scales_f16 + (size_t)w_uv_row0 * 2;
    float o_inv_sc[B];
    int2 x0[B];
    int2 x1[B];
    #pragma unroll
    for (int bi = 0; bi < B; ++bi) {
        o_inv_sc[bi] = s_olat_inv_sc[bi];
        x0[bi] = reinterpret_cast<const int2*>(s_olat_i8[bi])[lane];
        x1[bi] = reinterpret_cast<const int2*>(s_olat_i8[bi])[lane + 32];
    }

    #pragma unroll 4
    for (int d = wid; d < MLA_HEAD_DIM; d += 8) {
        const uint32_t* row = w_uv_u32 + (size_t)d * 64;
        const uint32_t w0 = row[lane];
        const uint32_t w1 = row[lane + 32];
        const int uw0_lo = unpack_q4_lo(w0);
        const int uw0_hi = unpack_q4_hi(w0);
        const int uw1_lo = unpack_q4_lo(w1);
        const int uw1_hi = unpack_q4_hi(w1);

        int tot0[B];
        int tot1[B];
        #pragma unroll
        for (int bi = 0; bi < B; ++bi) {
            int acc_g0 = 0;
            acc_g0 = __dp4a(uw0_lo, x0[bi].x, acc_g0);
            acc_g0 = __dp4a(uw0_hi, x0[bi].y, acc_g0);
            int acc_g1 = 0;
            acc_g1 = __dp4a(uw1_lo, x1[bi].x, acc_g1);
            acc_g1 = __dp4a(uw1_hi, x1[bi].y, acc_g1);
            tot0[bi] = warp_sum_i32(acc_g0);
            tot1[bi] = warp_sum_i32(acc_g1);
        }
        if (lane == 0) {
            const float sc0 = f16_u16_to_f32(uv_scales_f16[d * 2 + 0]);
            const float sc1 = f16_u16_to_f32(uv_scales_f16[d * 2 + 1]);
            #pragma unroll
            for (int bi = 0; bi < B; ++bi) {
                float* oh = o_full + ((size_t)(b_off + bi) * MLA_HEADS + h) * MLA_HEAD_DIM;
                oh[d] = __fmaf_rn((float)tot1[bi], sc1, (float)tot0[bi] * sc0) * o_inv_sc[bi];
            }
        }
    }
}

// Lightning Indexer ReLU-weighted scoring: scores[b, t] = sum_{h=0..31} iw[b,h] * ReLU(iq[b,h] . idx_k[t])
__global__ void __launch_bounds__(256, 3) mla_indexer_scores_kernel(
    const float* __restrict__ iq,       // [batch, 32, 128]
    const float* __restrict__ iw,       // [batch, 32]
    const float* __restrict__ idx_k,    // [seq_len, 128]
    int seq_len,
    float* __restrict__ scores_out      // [batch, seq_len]
) {
    __shared__ float s_iq[MLA_IDX_HEADS][MLA_IDX_DIM]; // 16 KB
    __shared__ float s_iw[MLA_IDX_HEADS];              // 128 B

    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float4* iq4 = reinterpret_cast<const float4*>(iq + (size_t)b * MLA_IDX_HEADS * MLA_IDX_DIM);
    float4* siq4 = reinterpret_cast<float4*>(&s_iq[0][0]);
    for (int i = tid; i < (MLA_IDX_HEADS * MLA_IDX_DIM) / 4; i += 256) {
        siq4[i] = iq4[i];
    }
    if (tid < MLA_IDX_HEADS) {
        s_iw[tid] = iw[(size_t)b * MLA_IDX_HEADS + tid];
    }
    __syncthreads();

    const int t = blockIdx.x * 8 + wid;
    if (t >= seq_len) return;

    const float4 kt = reinterpret_cast<const float4*>(idx_k + (size_t)t * MLA_IDX_DIM)[lane];
    float total_s = 0.0f;
    #pragma unroll 4
    for (int h = 0; h < MLA_IDX_HEADS; ++h) {
        const float4 qh = reinterpret_cast<const float4*>(s_iq[h])[lane];
        float dot = __fmaf_rn(qh.w, kt.w, __fmaf_rn(qh.z, kt.z, __fmaf_rn(qh.y, kt.y, qh.x * kt.x)));
        dot = warp_sum_f32(dot);
        if (lane == 0 && dot > 0.0f) {
            total_s = __fmaf_rn(s_iw[h], dot, total_s);
        }
    }
    if (lane == 0) {
        scores_out[(size_t)b * seq_len + t] = total_s;
    }
}

// ============================================================================
// 6. Generic Activation Quantization + Zero-LUT 3-PRMT Q4 GEMV (B=1..4)
//    + Fused Q4 Shared Expert (SwiGLU with +-10 clamp)
// ============================================================================

template <int FIXED_K, int THREADS>
__global__ void __launch_bounds__(THREADS, (THREADS >= 1024) ? 1 : ((THREADS >= 512) ? 2 : 4)) quant_x_i8_fixed_v4_kernel(
    const float* __restrict__ x,
    int* __restrict__ x_i8,
    float* __restrict__ x_inv_sc
) {
    static_assert(FIXED_K % 4 == 0, "FIXED_K must be divisible by 4");
    constexpr int K4 = FIXED_K / 4;
    constexpr int ITERS = (K4 + THREADS - 1) / THREADS;
    constexpr int WARPS = THREADS / 32;

    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)b * FIXED_K);
    int* out = x_i8 + (size_t)b * K4;

    float4 xv[ITERS];
    float lm = 0.0f;
    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        const int idx = tid + i * THREADS;
        if (idx < K4) {
            const float4 v = x4[idx];
            xv[i] = v;
            lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }

    lm = warp_max_f32(lm);
    float sc = 0.0f;
    if constexpr (WARPS == 1) {
        float m = __shfl_sync(0xFFFFFFFFu, lm, 0);
        m = fmaxf(m, 1e-12f);
        if (tid == 0) x_inv_sc[b] = m / 127.0f;
        sc = 127.0f / m;
    } else {
        __shared__ float s_wmax[WARPS];
        __shared__ float s_sc;
        const int wid = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) s_wmax[wid] = lm;
        __syncthreads();
        if (tid == 0) {
            float m = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) m = fmaxf(m, s_wmax[w]);
            m = fmaxf(m, 1e-12f);
            x_inv_sc[b] = m / 127.0f;
            s_sc = 127.0f / m;
        }
        __syncthreads();
        sc = s_sc;
    }

    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        const int idx = tid + i * THREADS;
        if (idx < K4) {
            out[idx] = pack_f4_to_i8x4(xv[i], sc);
        }
    }
}

__global__ void quant_x_i8_generic_kernel(
    const float* __restrict__ x,
    int K,
    int* __restrict__ x_i8,
    float* __restrict__ x_inv_sc
) {
    __shared__ float s_wmax[8];
    __shared__ float s_sc;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int K4 = K >> 2;

    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)b * K);
    float lm = 0.0f;
    for (int i = tid; i < K4; i += 256) {
        float4 v = x4[i];
        lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    lm = warp_max_f32(lm);
    if (lane == 0) s_wmax[wid] = lm;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
        m = fmaxf(m, 1e-12f);
        x_inv_sc[b] = m / 127.0f;
        s_sc = 127.0f / m;
    }
    __syncthreads();

    const float sc = s_sc;
    int* out = x_i8 + (size_t)b * K4;
    for (int i = tid; i < K4; i += 256) {
        float4 v = x4[i];
        uint32_t b0 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.x * sc, -127.0f), 127.0f));
        uint32_t b1 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.y * sc, -127.0f), 127.0f));
        uint32_t b2 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.z * sc, -127.0f), 127.0f));
        uint32_t b3 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.w * sc, -127.0f), 127.0f));
        out[i] = (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
}

template <int B, int ROWS_PER_WARP, int K_TILE = (B <= 4 ? 4096 : 2048)>
__global__ void __launch_bounds__(256, 3) q4_gemv_b_kernel(
    const uint8_t* __restrict__ w_q4,
    const float* __restrict__ w_scales,
    int M,
    int K,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    float* __restrict__ out,
    int act_mode
) {
    // <= 16 KB SMEM for all B=1..=8 (K_TILE=4096 for B<=4, 2048 for B=5..8), supports K=128..16384+!
    __shared__ int s_x[B][K_TILE / 4];

    const int wid = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int row_base = blockIdx.x * (8 * ROWS_PER_WARP) + wid * ROWS_PER_WARP;
    const size_t row_bytes = (size_t)(K >> 1);
    const size_t x_tok_stride = (size_t)(K >> 2);

    int acc[ROWS_PER_WARP][B];
    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            acc[m][t] = 0;
        }
    }

    const bool k_u4_aligned = ((K & 31) == 0);
    const bool k_u2_aligned = ((K & 15) == 0);

    for (int k_off = 0; k_off < K; k_off += K_TILE) {
        const int k_len = min(K_TILE, K - k_off);
        const int x_off = k_off >> 2;

        // Cooperative load of x_i8 tile into SMEM
        if (k_u2_aligned && ((k_len & 15) == 0)) {
            const int n_u4 = k_len >> 4;
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const uint4* src = reinterpret_cast<const uint4*>(x_i8 + (size_t)t * x_tok_stride + x_off);
                uint4* dst = reinterpret_cast<uint4*>(s_x[t]);
                for (int i = threadIdx.x; i < n_u4; i += 256) {
                    dst[i] = src[i];
                }
            }
        } else {
            const int n_i32 = k_len >> 2;
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const int* src = x_i8 + (size_t)t * x_tok_stride + x_off;
                int* dst = s_x[t];
                for (int i = threadIdx.x; i < n_i32; i += 256) {
                    dst[i] = src[i];
                }
            }
        }
        __syncthreads();

        const size_t tile_byte_off = (size_t)(k_off >> 1);
        const bool use_u4 = k_u4_aligned && ((k_len & 1023) == 0);
        const bool use_u2 = k_u2_aligned && ((k_len & 511) == 0);

        #pragma unroll
        for (int m = 0; m < ROWS_PER_WARP; ++m) {
            const int row = row_base + m;
            if (row >= M) break;
            const uint8_t* row_ptr = w_q4 + (size_t)row * row_bytes + tile_byte_off;

            if (use_u4) {
                // Fast vectorized uint4 path: K = 2048, 4096, 8192, 16384
                const int n_iter = k_len >> 10; // 1024 weights = 32 uint4s per iter
                const uint4* row_v4 = reinterpret_cast<const uint4*>(row_ptr);
                for (int k = 0; k < n_iter; ++k) {
                    const int v4_idx = lane + k * 32;
                    const uint4 chunk = row_v4[v4_idx];
                    const uint32_t ws[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const uint32_t w = ws[u];
                        const int q0 = unpack_q4(w & 0xFFFFu);
                        const int q1 = unpack_q4(w >> 16);
                        const int xoff = v4_idx * 8 + u * 2;
                        #pragma unroll
                        for (int t = 0; t < B; ++t) {
                            const int* xp = &s_x[t][xoff];
                            acc[m][t] = __dp4a(q0, xp[0], acc[m][t]);
                            acc[m][t] = __dp4a(q1, xp[1], acc[m][t]);
                        }
                    }
                }
            } else if (use_u2) {
                // Coalesced uint2 path: K = 512, 1536
                const int n_iter = k_len >> 9; // 512 weights = 32 uint2s per iter
                const uint2* row_v2 = reinterpret_cast<const uint2*>(row_ptr);
                for (int k = 0; k < n_iter; ++k) {
                    const int v2_idx = lane + k * 32;
                    const uint2 chunk = row_v2[v2_idx];
                    const uint32_t ws[2] = {chunk.x, chunk.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const uint32_t w = ws[u];
                        const int q0 = unpack_q4(w & 0xFFFFu);
                        const int q1 = unpack_q4(w >> 16);
                        const int xoff = v2_idx * 4 + u * 2;
                        #pragma unroll
                        for (int t = 0; t < B; ++t) {
                            const int* xp = &s_x[t][xoff];
                            acc[m][t] = __dp4a(q0, xp[0], acc[m][t]);
                            acc[m][t] = __dp4a(q1, xp[1], acc[m][t]);
                        }
                    }
                }
            } else {
                // General uint32 path: K = 128 or any multiple of 8
                const int n_u32 = k_len >> 3;
                const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(row_ptr);
                for (int u = lane; u < n_u32; u += 32) {
                    const uint32_t w = row_u32[u];
                    const int q0 = unpack_q4(w & 0xFFFFu);
                    const int q1 = unpack_q4(w >> 16);
                    const int xoff = u * 2;
                    #pragma unroll
                    for (int t = 0; t < B; ++t) {
                        const int* xp = &s_x[t][xoff];
                        acc[m][t] = __dp4a(q0, xp[0], acc[m][t]);
                        acc[m][t] = __dp4a(q1, xp[1], acc[m][t]);
                    }
                }
            }
        }

        if (k_off + K_TILE < K) {
            __syncthreads();
        }
    }

    // Warp reduction + epilogue
    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        const int row = row_base + m;
        if (row >= M) break;
        const float sc = w_scales[row];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = (float)warp_sum_i32(acc[m][t]) * (sc * x_inv_sc[t]);
            if (lane == 0) {
                float* dst = &out[(size_t)t * M + row];
                if (act_mode == Q4_ACT_NONE) {
                    *dst = val;
                } else if (act_mode == Q4_ACT_SILU_CLAMPED) {
                    *dst = silu_clamped_f(val);
                } else if (act_mode == Q4_ACT_MUL_GATE) {
                    *dst *= fminf(fmaxf(val, -SWIGLU_LIMIT), SWIGLU_LIMIT);
                } else {
                    *dst += val;
                }
            }
        }
    }
}

// Fused Q4 Shared Expert Gate+Up (reads x_i8 ONCE into SMEM, outputs silu_clamped(gate) * up!)
template <int B, int ROWS_PER_WARP = (B <= 4 ? 4 : 2), int K_TILE = (B <= 4 ? 4096 : 2048)>
__global__ void __launch_bounds__(256, 3) q4_shared_gate_up_4096_kernel(
    const uint8_t* __restrict__ gate_q4,
    const float* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_q4,
    const float* __restrict__ up_scales,
    int inter_dim,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    float* __restrict__ hid_out
) {
    static constexpr int TILES = HIDDEN / K_TILE;
    static constexpr int TILE_I32 = K_TILE / 4;
    static constexpr int TILE_U4 = K_TILE / 16;
    static constexpr int TILE_W_BYTES = K_TILE / 2;
    static constexpr int K_ITERS = K_TILE / 1024;

    __shared__ int s_x[B][TILE_I32];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = blockIdx.x * (8 * ROWS_PER_WARP) + wid * ROWS_PER_WARP;

    int acc_g[ROWS_PER_WARP][B];
    int acc_u[ROWS_PER_WARP][B];
    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            acc_g[m][t] = 0;
            acc_u[m][t] = 0;
        }
    }

    #pragma unroll
    for (int tile = 0; tile < TILES; ++tile) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const uint4* src = reinterpret_cast<const uint4*>(
                x_i8 + (size_t)t * (HIDDEN / 4) + (size_t)tile * TILE_I32
            );
            uint4* dst = reinterpret_cast<uint4*>(s_x[t]);
            for (int i = threadIdx.x; i < TILE_U4; i += 256) {
                dst[i] = src[i];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int m = 0; m < ROWS_PER_WARP; ++m) {
            const int row = row_base + m;
            if (row >= inter_dim) break;
            const uint4* g_v4 = reinterpret_cast<const uint4*>(
                gate_q4 + (size_t)row * 2048 + (size_t)tile * TILE_W_BYTES
            );
            const uint4* u_v4 = reinterpret_cast<const uint4*>(
                up_q4 + (size_t)row * 2048 + (size_t)tile * TILE_W_BYTES
            );

            #pragma unroll
            for (int k = 0; k < K_ITERS; ++k) {
                const int v4_idx = lane + k * 32;
                const uint4 cg = g_v4[v4_idx];
                const uint4 cu = u_v4[v4_idx];
                const uint32_t wg[4] = {cg.x, cg.y, cg.z, cg.w};
                const uint32_t wu[4] = {cu.x, cu.y, cu.z, cu.w};
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int g0 = unpack_q4(wg[u] & 0xFFFFu);
                    const int g1 = unpack_q4(wg[u] >> 16);
                    const int u0 = unpack_q4(wu[u] & 0xFFFFu);
                    const int u1 = unpack_q4(wu[u] >> 16);
                    const int xoff = v4_idx * 8 + u * 2;
                    #pragma unroll
                    for (int t = 0; t < B; ++t) {
                        const int x0 = s_x[t][xoff + 0];
                        const int x1 = s_x[t][xoff + 1];
                        acc_g[m][t] = __dp4a(g0, x0, acc_g[m][t]);
                        acc_g[m][t] = __dp4a(g1, x1, acc_g[m][t]);
                        acc_u[m][t] = __dp4a(u0, x0, acc_u[m][t]);
                        acc_u[m][t] = __dp4a(u1, x1, acc_u[m][t]);
                    }
                }
            }
        }
        if (tile + 1 < TILES) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        const int row = row_base + m;
        if (row >= inter_dim) break;
        const float g_sc = gate_scales[row];
        const float u_sc = up_scales[row];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float xsc = x_inv_sc[t];
            const float gv = (float)warp_sum_i32(acc_g[m][t]) * (g_sc * xsc);
            const float uv = (float)warp_sum_i32(acc_u[m][t]) * (u_sc * xsc);
            if (lane == 0) {
                const float uv_clamped = fminf(fmaxf(uv, -SWIGLU_LIMIT), SWIGLU_LIMIT);
                hid_out[(size_t)t * inter_dim + row] = silu_clamped_f(gv) * uv_clamped;
            }
        }
    }
}

// ============================================================================
// 6b. Native Q4LloydGroup (g = 128 or 256, IEEE FP16 scales) Kernels (B=1..=8)
//     - Zero-bank-conflict XOR-swizzled LDS.128 SMEM (`int4 s_x[B][SLOTS][32]`)
//     - Warp-coalesced FP16 scale preload + `__shfl_sync` (0 inner scale LDGs!)
//     - 2-row interleaved MLP + 2x SMEM reuse + zero-spill register schedule
//     - Dedicated K=128 (8 lanes/row, 0 idle lanes) & K=1536/512 uint2 paths
//     - Fused multi-output `flact_gpu_q4g256_gemv_multi3_b` (up to 3 matrices)
//     - GPU BF16 -> Q4LloydGroup Exact 2-Iter Lloyd-Max Quantizer
// ============================================================================

__device__ __forceinline__ void q4g_store_epilogue(float* dst, float val, int act_mode) {
    if (act_mode == Q4_ACT_NONE) {
        *dst = val;
    } else if (act_mode == Q4_ACT_SILU_CLAMPED) {
        *dst = silu_clamped_f(val);
    } else if (act_mode == Q4_ACT_MUL_GATE) {
        *dst *= fminf(fmaxf(val, -SWIGLU_LIMIT), SWIGLU_LIMIT);
    } else {
        *dst += val;
    }
}

// Cooperative load of x_i8[B, k_len/4] into XOR-swizzled int4 SMEM:
//   - 0 SMEM bank conflicts on store AND 0 bank conflicts on LDS.128 read!
//   - Requires k_len divisible by 1024 and <= K_TILE_SLOTS * 512.
template <int B, int BLOCK_THREADS, int K_TILE_SLOTS>
__device__ __forceinline__ void q4g_load_sx_swizzled(
    const int* __restrict__ x_i8,
    size_t x_tok_stride,
    int x_off,
    int k_len,
    int4 (&s_x)[B][K_TILE_SLOTS][32]
) {
    const int n_u4 = k_len >> 4;
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const int4* src = reinterpret_cast<const int4*>(
            x_i8 + (size_t)t * x_tok_stride + x_off
        );
        for (int i = (int)threadIdx.x; i < n_u4; i += BLOCK_THREADS) {
            const int v4_idx = i >> 1;
            const int k = v4_idx >> 5;
            const int lo = v4_idx & 31;
            const int p = i & 1;
            s_x[t][k * 2 + p][lo ^ (p << 2)] = src[i];
        }
    }
}

// 2-row interleaved Q4g256 uint4 inner loop (2x DRAM MLP, 2x SMEM reuse, preloaded scales)
template <int B, int K_TILE_SLOTS>
__device__ __forceinline__ void q4g256_accum_pair_u4(
    const uint4* __restrict__ row0_v4,
    const uint16_t* __restrict__ sc0_ptr,
    const uint4* __restrict__ row1_v4,
    const uint16_t* __restrict__ sc1_ptr,
    int n_iter,        // k_len >> 10 (1..K_TILE_SLOTS/2)
    int n_groups_tile, // k_len >> 8  (4..16)
    const int4 (&s_x)[B][K_TILE_SLOTS][32],
    int lane,
    float (&acc0)[B],
    float (&acc1)[B]
) {
    const float my_sc0 = (lane < n_groups_tile) ? f16_u16_to_f32(sc0_ptr[lane]) : 0.0f;
    const float my_sc1 = (lane < n_groups_tile) ? f16_u16_to_f32(sc1_ptr[lane]) : 0.0f;
    const int lane_g = lane >> 3;
    const int lane_x4 = lane ^ 4;

    #pragma unroll
    for (int k = 0; k < K_TILE_SLOTS / 2; ++k) {
        if (k >= n_iter) break;
        const int v4_idx = lane + k * 32;
        const uint4 c0 = row0_v4[v4_idx];
        const uint4 c1 = row1_v4[v4_idx];
        const int sc_lane = (k << 2) | lane_g;
        const float g_sc0 = __shfl_sync(0xFFFFFFFFu, my_sc0, sc_lane);
        const float g_sc1 = __shfl_sync(0xFFFFFFFFu, my_sc1, sc_lane);

        int gd0[B];
        int gd1[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            gd0[t] = 0;
            gd1[t] = 0;
        }

        // First half: c0.x, c0.y & c1.x, c1.y against s_x[t][k*2 + 0][lane]
        {
            const int a0 = unpack_q4_lo(c0.x);
            const int a1 = unpack_q4_hi(c0.x);
            const int a2 = unpack_q4_lo(c0.y);
            const int a3 = unpack_q4_hi(c0.y);
            const int b0 = unpack_q4_lo(c1.x);
            const int b1 = unpack_q4_hi(c1.x);
            const int b2 = unpack_q4_lo(c1.y);
            const int b3 = unpack_q4_hi(c1.y);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const int4 xv = s_x[t][k * 2 + 0][lane];
                gd0[t] = __dp4a(a0, xv.x, gd0[t]);
                gd0[t] = __dp4a(a1, xv.y, gd0[t]);
                gd0[t] = __dp4a(a2, xv.z, gd0[t]);
                gd0[t] = __dp4a(a3, xv.w, gd0[t]);
                gd1[t] = __dp4a(b0, xv.x, gd1[t]);
                gd1[t] = __dp4a(b1, xv.y, gd1[t]);
                gd1[t] = __dp4a(b2, xv.z, gd1[t]);
                gd1[t] = __dp4a(b3, xv.w, gd1[t]);
            }
        }
        // Second half: c0.z, c0.w & c1.z, c1.w against s_x[t][k*2 + 1][lane ^ 4]
        {
            const int a0 = unpack_q4_lo(c0.z);
            const int a1 = unpack_q4_hi(c0.z);
            const int a2 = unpack_q4_lo(c0.w);
            const int a3 = unpack_q4_hi(c0.w);
            const int b0 = unpack_q4_lo(c1.z);
            const int b1 = unpack_q4_hi(c1.z);
            const int b2 = unpack_q4_lo(c1.w);
            const int b3 = unpack_q4_hi(c1.w);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const int4 xv = s_x[t][k * 2 + 1][lane_x4];
                gd0[t] = __dp4a(a0, xv.x, gd0[t]);
                gd0[t] = __dp4a(a1, xv.y, gd0[t]);
                gd0[t] = __dp4a(a2, xv.z, gd0[t]);
                gd0[t] = __dp4a(a3, xv.w, gd0[t]);
                gd1[t] = __dp4a(b0, xv.x, gd1[t]);
                gd1[t] = __dp4a(b1, xv.y, gd1[t]);
                gd1[t] = __dp4a(b2, xv.z, gd1[t]);
                gd1[t] = __dp4a(b3, xv.w, gd1[t]);
            }
        }

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            acc0[t] = __fmaf_rn((float)gd0[t], g_sc0, acc0[t]);
            acc1[t] = __fmaf_rn((float)gd1[t], g_sc1, acc1[t]);
        }
    }
}

// 1-row Q4g256 uint4 inner loop (for small-M grids, odd-M tail, and B=5..8 multi-tile)
template <int B, int K_TILE_SLOTS>
__device__ __forceinline__ void q4g256_accum_one_u4(
    const uint4* __restrict__ row_v4,
    const uint16_t* __restrict__ sc_ptr,
    int n_iter,
    int n_groups_tile,
    const int4 (&s_x)[B][K_TILE_SLOTS][32],
    int lane,
    float (&acc)[B]
) {
    const float my_sc = (lane < n_groups_tile) ? f16_u16_to_f32(sc_ptr[lane]) : 0.0f;
    const int lane_g = lane >> 3;
    const int lane_x4 = lane ^ 4;

    #pragma unroll
    for (int k = 0; k < K_TILE_SLOTS / 2; ++k) {
        if (k >= n_iter) break;
        const int v4_idx = lane + k * 32;
        const uint4 c = row_v4[v4_idx];
        const float g_sc = __shfl_sync(0xFFFFFFFFu, my_sc, (k << 2) | lane_g);

        int gd[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) gd[t] = 0;

        {
            const int a0 = unpack_q4_lo(c.x);
            const int a1 = unpack_q4_hi(c.x);
            const int a2 = unpack_q4_lo(c.y);
            const int a3 = unpack_q4_hi(c.y);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const int4 xv = s_x[t][k * 2 + 0][lane];
                gd[t] = __dp4a(a0, xv.x, gd[t]);
                gd[t] = __dp4a(a1, xv.y, gd[t]);
                gd[t] = __dp4a(a2, xv.z, gd[t]);
                gd[t] = __dp4a(a3, xv.w, gd[t]);
            }
        }
        {
            const int a0 = unpack_q4_lo(c.z);
            const int a1 = unpack_q4_hi(c.z);
            const int a2 = unpack_q4_lo(c.w);
            const int a3 = unpack_q4_hi(c.w);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const int4 xv = s_x[t][k * 2 + 1][lane_x4];
                gd[t] = __dp4a(a0, xv.x, gd[t]);
                gd[t] = __dp4a(a1, xv.y, gd[t]);
                gd[t] = __dp4a(a2, xv.z, gd[t]);
                gd[t] = __dp4a(a3, xv.w, gd[t]);
            }
        }

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            acc[t] = __fmaf_rn((float)gd[t], g_sc, acc[t]);
        }
    }
}

// 2-row & 1-row Q4g256 uint2 inner loops (K = 512, 1536; contiguous int4 SMEM -> 0 bank conflicts!)
template <int B>
__device__ __forceinline__ void q4g256_accum_pair_u2(
    const uint2* __restrict__ row0_v2,
    const uint16_t* __restrict__ sc0_ptr,
    const uint2* __restrict__ row1_v2,
    const uint16_t* __restrict__ sc1_ptr,
    int n_iter,   // K >> 9 (1..4)
    int n_groups, // K >> 8 (2..8)
    const int4 (&s_x)[B][128],
    int lane,
    float (&acc0)[B],
    float (&acc1)[B]
) {
    const float my_sc0 = (lane < n_groups) ? f16_u16_to_f32(sc0_ptr[lane]) : 0.0f;
    const float my_sc1 = (lane < n_groups) ? f16_u16_to_f32(sc1_ptr[lane]) : 0.0f;
    const int lane_g = lane >> 4;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k >= n_iter) break;
        const int v2_idx = lane + k * 32;
        const uint2 c0 = row0_v2[v2_idx];
        const uint2 c1 = row1_v2[v2_idx];
        const int sc_lane = (k << 1) | lane_g;
        const float g_sc0 = __shfl_sync(0xFFFFFFFFu, my_sc0, sc_lane);
        const float g_sc1 = __shfl_sync(0xFFFFFFFFu, my_sc1, sc_lane);

        const int a0 = unpack_q4_lo(c0.x);
        const int a1 = unpack_q4_hi(c0.x);
        const int a2 = unpack_q4_lo(c0.y);
        const int a3 = unpack_q4_hi(c0.y);
        const int b0 = unpack_q4_lo(c1.x);
        const int b1 = unpack_q4_hi(c1.x);
        const int b2 = unpack_q4_lo(c1.y);
        const int b3 = unpack_q4_hi(c1.y);

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const int4 xv = s_x[t][v2_idx];
            int gd0 = __dp4a(a0, xv.x, 0);
            gd0 = __dp4a(a1, xv.y, gd0);
            gd0 = __dp4a(a2, xv.z, gd0);
            gd0 = __dp4a(a3, xv.w, gd0);
            int gd1 = __dp4a(b0, xv.x, 0);
            gd1 = __dp4a(b1, xv.y, gd1);
            gd1 = __dp4a(b2, xv.z, gd1);
            gd1 = __dp4a(b3, xv.w, gd1);
            acc0[t] = __fmaf_rn((float)gd0, g_sc0, acc0[t]);
            acc1[t] = __fmaf_rn((float)gd1, g_sc1, acc1[t]);
        }
    }
}

template <int B>
__device__ __forceinline__ void q4g256_accum_one_u2(
    const uint2* __restrict__ row_v2,
    const uint16_t* __restrict__ sc_ptr,
    int n_iter,
    int n_groups,
    const int4 (&s_x)[B][128],
    int lane,
    float (&acc)[B]
) {
    const float my_sc = (lane < n_groups) ? f16_u16_to_f32(sc_ptr[lane]) : 0.0f;
    const int lane_g = lane >> 4;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k >= n_iter) break;
        const int v2_idx = lane + k * 32;
        const uint2 c = row_v2[v2_idx];
        const float g_sc = __shfl_sync(0xFFFFFFFFu, my_sc, (k << 1) | lane_g);
        const int a0 = unpack_q4_lo(c.x);
        const int a1 = unpack_q4_hi(c.x);
        const int a2 = unpack_q4_lo(c.y);
        const int a3 = unpack_q4_hi(c.y);

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const int4 xv = s_x[t][v2_idx];
            int gd = __dp4a(a0, xv.x, 0);
            gd = __dp4a(a1, xv.y, gd);
            gd = __dp4a(a2, xv.z, gd);
            gd = __dp4a(a3, xv.w, gd);
            acc[t] = __fmaf_rn((float)gd, g_sc, acc[t]);
        }
    }
}

// Single-tile Q4g256 uint4 GEMV (`K <= K_TILE`, `K % 1024 == 0`: K=2048, 4096 at B<=4; K=2048 at B=5..8)
// Processes pairs sequentially -> only 2*B accumulator regs regardless of rows_per_warp (0 spills!).
template <int B, int WARPS, bool TWO_ROW>
__global__ void __launch_bounds__(WARPS * 32, (WARPS <= 4) ? 4 : 3) q4g256_gemv_u4_single_kernel(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_scales_f16,
    int M,
    int K,
    int rows_per_warp, // 1 if !TWO_ROW; 2 or 4 if TWO_ROW
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    float* __restrict__ out,
    int act_mode
) {
    static constexpr int BLOCK_THREADS = WARPS * 32;
    static constexpr int K_TILE = (B <= 4) ? 4096 : 2048;
    static constexpr int K_TILE_SLOTS = K_TILE / 512;

    __shared__ int4 s_x[B][K_TILE_SLOTS][32]; // <= 16 KB for all B=1..=8

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const size_t row_bytes = (size_t)(K >> 1);
    const size_t x_tok_stride = (size_t)(K >> 2);
    const int n_iter = K >> 10;
    const int n_groups = K >> 8;

    q4g_load_sx_swizzled<B, BLOCK_THREADS, K_TILE_SLOTS>(x_i8, x_tok_stride, 0, K, s_x);
    __syncthreads();

    float xsc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) xsc[t] = x_inv_sc[t];

    if constexpr (!TWO_ROW) {
        (void)rows_per_warp;
        const int row = (int)blockIdx.x * WARPS + wid;
        if (row >= M) return;
        float acc[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) acc[t] = 0.0f;
        const uint4* row_v4 = reinterpret_cast<const uint4*>(w_q4 + (size_t)row * row_bytes);
        const uint16_t* row_sc = w_scales_f16 + (size_t)row * n_groups;
        q4g256_accum_one_u4<B, K_TILE_SLOTS>(row_v4, row_sc, n_iter, n_groups, s_x, lane, acc);
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = warp_sum_f32(acc[t]) * xsc[t];
            if (lane == 0) {
                q4g_store_epilogue(&out[(size_t)t * M + row], val, act_mode);
            }
        }
    } else {
        const int row_base = (int)blockIdx.x * (WARPS * rows_per_warp) + wid * rows_per_warp;
        for (int m = 0; m < rows_per_warp; m += 2) {
            const int r0 = row_base + m;
            if (r0 >= M) break;
            const int r1 = r0 + 1;
            const uint4* row0_v4 = reinterpret_cast<const uint4*>(w_q4 + (size_t)r0 * row_bytes);
            const uint16_t* sc0 = w_scales_f16 + (size_t)r0 * n_groups;
            if (r1 < M) {
                float acc0[B], acc1[B];
                #pragma unroll
                for (int t = 0; t < B; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
                const uint4* row1_v4 = reinterpret_cast<const uint4*>(w_q4 + (size_t)r1 * row_bytes);
                const uint16_t* sc1 = w_scales_f16 + (size_t)r1 * n_groups;
                q4g256_accum_pair_u4<B, K_TILE_SLOTS>(
                    row0_v4, sc0, row1_v4, sc1, n_iter, n_groups, s_x, lane, acc0, acc1
                );
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    const float v0 = warp_sum_f32(acc0[t]) * xsc[t];
                    const float v1 = warp_sum_f32(acc1[t]) * xsc[t];
                    if (lane == 0) {
                        q4g_store_epilogue(&out[(size_t)t * M + r0], v0, act_mode);
                        q4g_store_epilogue(&out[(size_t)t * M + r1], v1, act_mode);
                    }
                }
            } else {
                float acc0[B];
                #pragma unroll
                for (int t = 0; t < B; ++t) acc0[t] = 0.0f;
                q4g256_accum_one_u4<B, K_TILE_SLOTS>(row0_v4, sc0, n_iter, n_groups, s_x, lane, acc0);
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    const float v0 = warp_sum_f32(acc0[t]) * xsc[t];
                    if (lane == 0) {
                        q4g_store_epilogue(&out[(size_t)t * M + r0], v0, act_mode);
                    }
                }
            }
        }
    }
}

// Multi-tile Q4g256 uint4 GEMV (`K > K_TILE`, `K % 1024 == 0`: K=8192, 12288, 16384; or K=4096 at B=5..8)
template <int B, int WARPS, bool TWO_ROW>
__global__ void __launch_bounds__(WARPS * 32, (WARPS <= 4) ? 4 : 3) q4g256_gemv_u4_multi_kernel(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_scales_f16,
    int M,
    int K,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    float* __restrict__ out,
    int act_mode
) {
    static constexpr int BLOCK_THREADS = WARPS * 32;
    static constexpr int K_TILE = (B <= 4) ? 4096 : 2048;
    static constexpr int K_TILE_SLOTS = K_TILE / 512;

    __shared__ int4 s_x[B][K_TILE_SLOTS][32];

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const size_t row_bytes = (size_t)(K >> 1);
    const size_t x_tok_stride = (size_t)(K >> 2);
    const int n_groups = K >> 8;

    const int r0 = TWO_ROW ? ((int)blockIdx.x * (WARPS * 2) + wid * 2) : ((int)blockIdx.x * WARPS + wid);
    const int r1 = r0 + 1;
    const bool valid0 = (r0 < M);
    const bool valid1 = TWO_ROW && (r1 < M);

    float acc0[B];
    float acc1[TWO_ROW ? B : 1];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc0[t] = 0.0f;
    if constexpr (TWO_ROW) {
        #pragma unroll
        for (int t = 0; t < B; ++t) acc1[t] = 0.0f;
    } else {
        (void)valid1;
        (void)acc1;
    }

    for (int k_off = 0; k_off < K; k_off += K_TILE) {
        const int k_len = min(K_TILE, K - k_off);
        const int n_iter = k_len >> 10;
        const int n_groups_tile = k_len >> 8;
        const size_t tile_byte_off = (size_t)(k_off >> 1);
        const int g_tile_base = k_off >> 8;

        q4g_load_sx_swizzled<B, BLOCK_THREADS, K_TILE_SLOTS>(x_i8, x_tok_stride, k_off >> 2, k_len, s_x);
        __syncthreads();

        if constexpr (TWO_ROW) {
            if (valid1) {
                const uint4* row0_v4 = reinterpret_cast<const uint4*>(w_q4 + (size_t)r0 * row_bytes + tile_byte_off);
                const uint4* row1_v4 = reinterpret_cast<const uint4*>(w_q4 + (size_t)r1 * row_bytes + tile_byte_off);
                const uint16_t* sc0 = w_scales_f16 + (size_t)r0 * n_groups + g_tile_base;
                const uint16_t* sc1 = w_scales_f16 + (size_t)r1 * n_groups + g_tile_base;
                q4g256_accum_pair_u4<B, K_TILE_SLOTS>(
                    row0_v4, sc0, row1_v4, sc1, n_iter, n_groups_tile, s_x, lane, acc0, acc1
                );
            } else if (valid0) {
                const uint4* row0_v4 = reinterpret_cast<const uint4*>(w_q4 + (size_t)r0 * row_bytes + tile_byte_off);
                const uint16_t* sc0 = w_scales_f16 + (size_t)r0 * n_groups + g_tile_base;
                q4g256_accum_one_u4<B, K_TILE_SLOTS>(
                    row0_v4, sc0, n_iter, n_groups_tile, s_x, lane, acc0
                );
            }
        } else if (valid0) {
            const uint4* row0_v4 = reinterpret_cast<const uint4*>(w_q4 + (size_t)r0 * row_bytes + tile_byte_off);
            const uint16_t* sc0 = w_scales_f16 + (size_t)r0 * n_groups + g_tile_base;
            q4g256_accum_one_u4<B, K_TILE_SLOTS>(
                row0_v4, sc0, n_iter, n_groups_tile, s_x, lane, acc0
            );
        }

        if (k_off + K_TILE < K) {
            __syncthreads();
        }
    }

    if (valid0) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float xsc = x_inv_sc[t];
            const float v0 = warp_sum_f32(acc0[t]) * xsc;
            if (lane == 0) {
                q4g_store_epilogue(&out[(size_t)t * M + r0], v0, act_mode);
            }
            if constexpr (TWO_ROW) {
                if (valid1) {
                    const float v1 = warp_sum_f32(acc1[t]) * xsc;
                    if (lane == 0) {
                        q4g_store_epilogue(&out[(size_t)t * M + r1], v1, act_mode);
                    }
                }
            }
        }
    }
}

// Single-tile Q4g256 uint2 GEMV (`K <= 2048`, `K % 512 == 0`: K=512, 1536 -> MLA q_b & idx_wq_b)
template <int B, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, (WARPS <= 4) ? 4 : 3) q4g256_gemv_u2_single_kernel(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_scales_f16,
    int M,
    int K,
    int rows_per_warp, // even (2 or 4)
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    float* __restrict__ out,
    int act_mode
) {
    static constexpr int BLOCK_THREADS = WARPS * 32;
    __shared__ int4 s_x[B][128]; // <= 16 KB even at B=8 (contiguous int4 -> 0 bank conflicts!)

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const size_t row_bytes = (size_t)(K >> 1);
    const size_t x_tok_stride = (size_t)(K >> 2);
    const int n_u4 = K >> 4;
    const int n_iter = K >> 9;
    const int n_groups = K >> 8;

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const int4* src = reinterpret_cast<const int4*>(x_i8 + (size_t)t * x_tok_stride);
        for (int i = (int)threadIdx.x; i < n_u4; i += BLOCK_THREADS) {
            s_x[t][i] = src[i];
        }
    }
    __syncthreads();

    float xsc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) xsc[t] = x_inv_sc[t];

    const int row_base = (int)blockIdx.x * (WARPS * rows_per_warp) + wid * rows_per_warp;
    for (int m = 0; m < rows_per_warp; m += 2) {
        const int r0 = row_base + m;
        if (r0 >= M) break;
        const int r1 = r0 + 1;
        const uint2* row0_v2 = reinterpret_cast<const uint2*>(w_q4 + (size_t)r0 * row_bytes);
        const uint16_t* sc0 = w_scales_f16 + (size_t)r0 * n_groups;
        if (r1 < M) {
            float acc0[B], acc1[B];
            #pragma unroll
            for (int t = 0; t < B; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
            const uint2* row1_v2 = reinterpret_cast<const uint2*>(w_q4 + (size_t)r1 * row_bytes);
            const uint16_t* sc1 = w_scales_f16 + (size_t)r1 * n_groups;
            q4g256_accum_pair_u2<B>(row0_v2, sc0, row1_v2, sc1, n_iter, n_groups, s_x, lane, acc0, acc1);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float v0 = warp_sum_f32(acc0[t]) * xsc[t];
                const float v1 = warp_sum_f32(acc1[t]) * xsc[t];
                if (lane == 0) {
                    q4g_store_epilogue(&out[(size_t)t * M + r0], v0, act_mode);
                    q4g_store_epilogue(&out[(size_t)t * M + r1], v1, act_mode);
                }
            }
        } else {
            float acc0[B];
            #pragma unroll
            for (int t = 0; t < B; ++t) acc0[t] = 0.0f;
            q4g256_accum_one_u2<B>(row0_v2, sc0, n_iter, n_groups, s_x, lane, acc0);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float v0 = warp_sum_f32(acc0[t]) * xsc[t];
                if (lane == 0) {
                    q4g_store_epilogue(&out[(size_t)t * M + r0], v0, act_mode);
                }
            }
        }
    }
}

// Dedicated K=128, group_size=128 GEMV (KDA f_b & g_b [8192, 128] x 68 calls/pass!)
// 8 lanes/row = 4 rows/warp = 32 rows/block -> 0 idle lanes, 100% coalesced LDG.E.64, 3-step shuffle!
template <int B>
__global__ void __launch_bounds__(256, 4) q4g128_gemv_k128_kernel(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_scales_f16,
    int M,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    float* __restrict__ out,
    int act_mode
) {
    __shared__ int4 s_x[B][8]; // <= 1 KB total

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int sub_row = lane >> 3;  // 0..3
    const int sub_lane = lane & 7;  // 0..7

    if (tid < B * 8) {
        s_x[tid >> 3][tid & 7] = reinterpret_cast<const int4*>(x_i8)[tid];
    }
    __syncthreads();

    const int row = (int)blockIdx.x * 32 + wid * 4 + sub_row;
    const bool valid = (row < M);
    const uint2 w = valid
        ? reinterpret_cast<const uint2*>(w_q4)[(size_t)row * 8 + sub_lane]
        : make_uint2(0u, 0u);
    const int q0 = unpack_q4_lo(w.x);
    const int q1 = unpack_q4_hi(w.x);
    const int q2 = unpack_q4_lo(w.y);
    const int q3 = unpack_q4_hi(w.y);
    const float g_sc = (valid && sub_lane == 0) ? f16_u16_to_f32(w_scales_f16[row]) : 0.0f;

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const int4 xv = s_x[t][sub_lane];
        int gd = __dp4a(q0, xv.x, 0);
        gd = __dp4a(q1, xv.y, gd);
        gd = __dp4a(q2, xv.z, gd);
        gd = __dp4a(q3, xv.w, gd);
        gd += __shfl_down_sync(0xFFFFFFFFu, gd, 4);
        gd += __shfl_down_sync(0xFFFFFFFFu, gd, 2);
        gd += __shfl_down_sync(0xFFFFFFFFu, gd, 1);
        if (valid && sub_lane == 0) {
            const float val = (float)gd * (g_sc * x_inv_sc[t]);
            q4g_store_epilogue(&out[(size_t)t * M + row], val, act_mode);
        }
    }
}

// Fused FP32-input Q4g128 GEMV for K = 128 (`f_b` & `g_b` [8192, 128] x 68 calls/pass!)
// Quantizes d_x_f32[0..B-1, 0..127] in-register via 1 warp/token directly into SMEM
// (bit-exact with `quant_x_i8_fixed_v4_kernel<128, 32>` + `q4g128_gemv_k128_kernel`,
// eliminating 68 tiny `quant_x_i8` launches and global round-trips of xi8_big/xsc_big!).
template <int B>
__global__ void __launch_bounds__(256, 4) q4g128_gemv_f32in_k128_kernel(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_scales_f16,
    int M,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32
) {
    __shared__ int4 s_x[B][8];      // <= 1 KiB (32 packed i8x4 ints per token)
    __shared__ float s_x_inv_sc[B]; // <= 32 B

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;       // 0..7
    const int lane = tid & 31;      // 0..31
    const int sub_row = lane >> 3;  // 0..3
    const int sub_lane = lane & 7;  // 0..7

    if (wid < B) {
        const float* xb = x_f32 + (size_t)wid * 128;
        float4 v;
        if ((((uintptr_t)xb) & 15u) == 0u) {
            v = reinterpret_cast<const float4*>(xb)[lane];
        } else {
            v = make_float4(
                xb[lane * 4 + 0], xb[lane * 4 + 1], xb[lane * 4 + 2], xb[lane * 4 + 3]
            );
        }
        float lm = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        lm = warp_max_f32(lm);
        float m = __shfl_sync(0xFFFFFFFFu, lm, 0);
        m = fmaxf(m, 1e-12f);
        if (lane == 0) s_x_inv_sc[wid] = m / 127.0f;
        const float sc = 127.0f / m;
        reinterpret_cast<int*>(s_x[wid])[lane] = pack_f4_to_i8x4(v, sc);
    }
    __syncthreads();

    const int row = (int)blockIdx.x * 32 + wid * 4 + sub_row;
    const bool valid = (row < M);
    const uint2 w = valid
        ? reinterpret_cast<const uint2*>(w_q4)[(size_t)row * 8 + sub_lane]
        : make_uint2(0u, 0u);
    const int q0 = unpack_q4_lo(w.x);
    const int q1 = unpack_q4_hi(w.x);
    const int q2 = unpack_q4_lo(w.y);
    const int q3 = unpack_q4_hi(w.y);
    const float g_sc = (valid && sub_lane == 0) ? f16_u16_to_f32(w_scales_f16[row]) : 0.0f;

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const int4 xv = s_x[t][sub_lane];
        int gd = __dp4a(q0, xv.x, 0);
        gd = __dp4a(q1, xv.y, gd);
        gd = __dp4a(q2, xv.z, gd);
        gd = __dp4a(q3, xv.w, gd);
        gd += __shfl_down_sync(0xFFFFFFFFu, gd, 4);
        gd += __shfl_down_sync(0xFFFFFFFFu, gd, 2);
        gd += __shfl_down_sync(0xFFFFFFFFu, gd, 1);
        if (valid && sub_lane == 0) {
            out_f32[(size_t)t * M + row] = (float)gd * (g_sc * s_x_inv_sc[t]);
        }
    }
}

// General fused FP32-input Q4g128 GEMV fallback (any K > 0 divisible by 128)
template <int B, int K_TILE = (B <= 4 ? 4096 : 2048)>
__global__ void __launch_bounds__(256, 3) q4g128_gemv_f32in_general_kernel(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_scales_f16,
    int M,
    int K,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32
) {
    __shared__ int4 s_x_v4[B][K_TILE / 16];
    __shared__ float s_wmax[B][8];
    __shared__ float s_x_inv_sc[B];
    __shared__ float s_x_sc[B];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = (int)blockIdx.x * 8 + wid;
    const int K4 = K >> 2;
    const size_t row_bytes = (size_t)(K >> 1);
    const int n_groups = K >> 7;
    const bool x_aligned16 = ((((uintptr_t)x_f32) & 15u) == 0u);

    // Prologue: per-token absmax across [0..K) in 1 sync
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const float* xb = x_f32 + (size_t)t * K;
        float lm = 0.0f;
        if (x_aligned16) {
            const float4* x4 = reinterpret_cast<const float4*>(xb);
            for (int i = tid; i < K4; i += 256) {
                const float4 v = x4[i];
                lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        } else {
            for (int i = tid; i < K4; i += 256) {
                const float v0 = xb[i * 4 + 0];
                const float v1 = xb[i * 4 + 1];
                const float v2 = xb[i * 4 + 2];
                const float v3 = xb[i * 4 + 3];
                lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            }
        }
        lm = warp_max_f32(lm);
        if (lane == 0) s_wmax[t][wid] = lm;
    }
    __syncthreads();

    if (tid < B) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wmax[tid][w]);
        m = fmaxf(m, 1e-12f);
        s_x_inv_sc[tid] = m / 127.0f;
        s_x_sc[tid] = 127.0f / m;
    }
    __syncthreads();

    float acc_f[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc_f[t] = 0.0f;

    for (int k_off = 0; k_off < K; k_off += K_TILE) {
        const int k_len = min(K_TILE, K - k_off);
        const int k_len4 = k_len >> 2;
        const int g_tile_base = k_off >> 7;

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float sc = s_x_sc[t];
            const float* xb = x_f32 + (size_t)t * K + k_off;
            int* dst = reinterpret_cast<int*>(s_x_v4[t]);
            if (x_aligned16) {
                const float4* x4 = reinterpret_cast<const float4*>(xb);
                for (int i = tid; i < k_len4; i += 256) {
                    dst[i] = pack_f4_to_i8x4(x4[i], sc);
                }
            } else {
                for (int i = tid; i < k_len4; i += 256) {
                    const float4 v = make_float4(
                        xb[i * 4 + 0], xb[i * 4 + 1], xb[i * 4 + 2], xb[i * 4 + 3]
                    );
                    dst[i] = pack_f4_to_i8x4(v, sc);
                }
            }
        }
        __syncthreads();

        if (row < M) {
            const int n_u32 = k_len >> 3;
            const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(
                w_q4 + (size_t)row * row_bytes + (size_t)(k_off >> 1)
            );
            const uint16_t* row_sc = w_scales_f16 + (size_t)row * n_groups + g_tile_base;
            for (int u = lane; u < n_u32; u += 32) {
                const uint32_t w = row_u32[u];
                const float g_sc = f16_u16_to_f32(row_sc[u >> 4]);
                const int q0 = unpack_q4_lo(w);
                const int q1 = unpack_q4_hi(w);
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    const int2 xv = reinterpret_cast<const int2*>(s_x_v4[t])[u];
                    int gd = __dp4a(q0, xv.x, 0);
                    gd = __dp4a(q1, xv.y, gd);
                    acc_f[t] = __fmaf_rn((float)gd, g_sc, acc_f[t]);
                }
            }
        }
        if (k_off + K_TILE < K) {
            __syncthreads();
        }
    }

    if (row < M) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = warp_sum_f32(acc_f[t]) * s_x_inv_sc[t];
            if (lane == 0) {
                out_f32[(size_t)t * M + row] = val;
            }
        }
    }
}

// General fallback Q4LloydGroup GEMV (any K % group_size == 0, group_size = 128 or 256)
template <int B, int K_TILE = (B <= 4 ? 4096 : 2048)>
__global__ void __launch_bounds__(256, 3) q4g_gemv_general_kernel(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_scales_f16,
    int M,
    int K,
    int group_size,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    float* __restrict__ out,
    int act_mode
) {
    __shared__ int s_x[B][K_TILE / 4];

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + wid;
    const size_t row_bytes = (size_t)(K >> 1);
    const size_t x_tok_stride = (size_t)(K >> 2);
    const int g_shift = (group_size == 256) ? 8 : 7;
    const int n_groups = K >> g_shift;
    const int g_u1_shift = g_shift - 3;

    float acc_f[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc_f[t] = 0.0f;

    for (int k_off = 0; k_off < K; k_off += K_TILE) {
        const int k_len = min(K_TILE, K - k_off);
        const int n_u4 = k_len >> 4;
        const int x_off = k_off >> 2;
        const int g_tile_base = k_off >> g_shift;

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const uint4* src = reinterpret_cast<const uint4*>(x_i8 + (size_t)t * x_tok_stride + x_off);
            uint4* dst = reinterpret_cast<uint4*>(s_x[t]);
            for (int i = (int)threadIdx.x; i < n_u4; i += 256) {
                dst[i] = src[i];
            }
        }
        __syncthreads();

        if (row < M) {
            const int n_u32 = k_len >> 3;
            const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(
                w_q4 + (size_t)row * row_bytes + (size_t)(k_off >> 1)
            );
            const uint16_t* row_sc = w_scales_f16 + (size_t)row * n_groups + g_tile_base;
            for (int u = lane; u < n_u32; u += 32) {
                const uint32_t w = row_u32[u];
                const float g_sc = f16_u16_to_f32(row_sc[u >> g_u1_shift]);
                const int q0 = unpack_q4_lo(w);
                const int q1 = unpack_q4_hi(w);
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    const int2 xv = reinterpret_cast<const int2*>(s_x[t])[u];
                    int gd = __dp4a(q0, xv.x, 0);
                    gd = __dp4a(q1, xv.y, gd);
                    acc_f[t] = __fmaf_rn((float)gd, g_sc, acc_f[t]);
                }
            }
        }
        if (k_off + K_TILE < K) {
            __syncthreads();
        }
    }

    if (row < M) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = warp_sum_f32(acc_f[t]) * x_inv_sc[t];
            if (lane == 0) {
                q4g_store_epilogue(&out[(size_t)t * M + row], val, act_mode);
            }
        }
    }
}

// ============================================================================
// 6c. Fused Multi-Output Q4LloydGroup GEMV (`flact_gpu_q4g256_gemv_multi3_b`)
//     Computes up to 3 matrices sharing a single quantized input `(d_x_i8, d_x_sc)`
//     in ONE launch (e.g. KDA [q,k,v], KDA [f_a,g_a,b_proj], MLA [q_a,kv_a,idx_wk]).
// ============================================================================

__device__ __forceinline__ bool resolve_multi3_row(
    int r,
    const uint8_t* w0, const uint16_t* s0, int rows0, float* out0,
    const uint8_t* w1, const uint16_t* s1, int rows1, float* out1,
    const uint8_t* w2, const uint16_t* s2, int rows2, float* out2,
    const uint8_t*& w_base, const uint16_t*& s_base, float*& out_base,
    int& local_row, int& mat_rows
) {
    if (r < rows0) {
        w_base = w0; s_base = s0; out_base = out0; local_row = r; mat_rows = rows0;
        return true;
    }
    r -= rows0;
    if (r < rows1) {
        w_base = w1; s_base = s1; out_base = out1; local_row = r; mat_rows = rows1;
        return true;
    }
    r -= rows1;
    if (r < rows2) {
        w_base = w2; s_base = s2; out_base = out2; local_row = r; mat_rows = rows2;
        return true;
    }
    return false;
}

template <int B, int WARPS, bool TWO_ROW>
__global__ void __launch_bounds__(WARPS * 32, (WARPS <= 4) ? 4 : 3) q4g256_gemv_multi3_u4_single_kernel(
    const uint8_t* __restrict__ w0, const uint16_t* __restrict__ s0, int rows0, float* __restrict__ out0,
    const uint8_t* __restrict__ w1, const uint16_t* __restrict__ s1, int rows1, float* __restrict__ out1,
    const uint8_t* __restrict__ w2, const uint16_t* __restrict__ s2, int rows2, float* __restrict__ out2,
    int K,
    int rows_per_warp,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc
) {
    static constexpr int BLOCK_THREADS = WARPS * 32;
    static constexpr int K_TILE = (B <= 4) ? 4096 : 2048;
    static constexpr int K_TILE_SLOTS = K_TILE / 512;

    __shared__ int4 s_x[B][K_TILE_SLOTS][32];

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int total_rows = rows0 + rows1 + rows2;
    const size_t row_bytes = (size_t)(K >> 1);
    const size_t x_tok_stride = (size_t)(K >> 2);
    const int n_iter = K >> 10;
    const int n_groups = K >> 8;

    q4g_load_sx_swizzled<B, BLOCK_THREADS, K_TILE_SLOTS>(x_i8, x_tok_stride, 0, K, s_x);
    __syncthreads();

    float xsc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) xsc[t] = x_inv_sc[t];

    if constexpr (!TWO_ROW) {
        (void)rows_per_warp;
        (void)total_rows;
        const int r = (int)blockIdx.x * WARPS + wid;
        const uint8_t* wb = nullptr; const uint16_t* sb = nullptr; float* ob = nullptr;
        int lr = 0, mr = 0;
        if (!resolve_multi3_row(r, w0, s0, rows0, out0, w1, s1, rows1, out1, w2, s2, rows2, out2,
                                wb, sb, ob, lr, mr)) {
            return;
        }
        float acc[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) acc[t] = 0.0f;
        const uint4* row_v4 = reinterpret_cast<const uint4*>(wb + (size_t)lr * row_bytes);
        const uint16_t* row_sc = sb + (size_t)lr * n_groups;
        q4g256_accum_one_u4<B, K_TILE_SLOTS>(row_v4, row_sc, n_iter, n_groups, s_x, lane, acc);
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = warp_sum_f32(acc[t]) * xsc[t];
            if (lane == 0) ob[(size_t)t * mr + lr] = val;
        }
    } else {
        const int row_base = (int)blockIdx.x * (WARPS * rows_per_warp) + wid * rows_per_warp;
        for (int m = 0; m < rows_per_warp; m += 2) {
            const int r0 = row_base + m;
            if (r0 >= total_rows) break;
            const int r1 = r0 + 1;
            const uint8_t* wa = nullptr; const uint16_t* sa = nullptr; float* oa = nullptr;
            int la = 0, ma = 0;
            resolve_multi3_row(r0, w0, s0, rows0, out0, w1, s1, rows1, out1, w2, s2, rows2, out2,
                               wa, sa, oa, la, ma);
            const uint4* row0_v4 = reinterpret_cast<const uint4*>(wa + (size_t)la * row_bytes);
            const uint16_t* sc0 = sa + (size_t)la * n_groups;

            const uint8_t* wb = nullptr; const uint16_t* sb = nullptr; float* ob = nullptr;
            int lb = 0, mb = 0;
            if (resolve_multi3_row(r1, w0, s0, rows0, out0, w1, s1, rows1, out1, w2, s2, rows2, out2,
                                   wb, sb, ob, lb, mb)) {
                float acc0[B], acc1[B];
                #pragma unroll
                for (int t = 0; t < B; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
                const uint4* row1_v4 = reinterpret_cast<const uint4*>(wb + (size_t)lb * row_bytes);
                const uint16_t* sc1 = sb + (size_t)lb * n_groups;
                q4g256_accum_pair_u4<B, K_TILE_SLOTS>(
                    row0_v4, sc0, row1_v4, sc1, n_iter, n_groups, s_x, lane, acc0, acc1
                );
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    const float v0 = warp_sum_f32(acc0[t]) * xsc[t];
                    const float v1 = warp_sum_f32(acc1[t]) * xsc[t];
                    if (lane == 0) {
                        oa[(size_t)t * ma + la] = v0;
                        ob[(size_t)t * mb + lb] = v1;
                    }
                }
            } else {
                float acc0[B];
                #pragma unroll
                for (int t = 0; t < B; ++t) acc0[t] = 0.0f;
                q4g256_accum_one_u4<B, K_TILE_SLOTS>(row0_v4, sc0, n_iter, n_groups, s_x, lane, acc0);
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    const float v0 = warp_sum_f32(acc0[t]) * xsc[t];
                    if (lane == 0) oa[(size_t)t * ma + la] = v0;
                }
            }
        }
    }
}

template <int B, int WARPS, bool TWO_ROW>
__global__ void __launch_bounds__(WARPS * 32, (WARPS <= 4) ? 4 : 3) q4g256_gemv_multi3_u4_multi_kernel(
    const uint8_t* __restrict__ w0, const uint16_t* __restrict__ s0, int rows0, float* __restrict__ out0,
    const uint8_t* __restrict__ w1, const uint16_t* __restrict__ s1, int rows1, float* __restrict__ out1,
    const uint8_t* __restrict__ w2, const uint16_t* __restrict__ s2, int rows2, float* __restrict__ out2,
    int K,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc
) {
    static constexpr int BLOCK_THREADS = WARPS * 32;
    static constexpr int K_TILE = (B <= 4) ? 4096 : 2048;
    static constexpr int K_TILE_SLOTS = K_TILE / 512;

    __shared__ int4 s_x[B][K_TILE_SLOTS][32];

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const size_t row_bytes = (size_t)(K >> 1);
    const size_t x_tok_stride = (size_t)(K >> 2);
    const int n_groups = K >> 8;

    const int r0 = TWO_ROW ? ((int)blockIdx.x * (WARPS * 2) + wid * 2) : ((int)blockIdx.x * WARPS + wid);
    const int r1 = r0 + 1;

    const uint8_t* wa = nullptr; const uint16_t* sa = nullptr; float* oa = nullptr;
    int la = 0, ma = 0;
    const bool valid0 = resolve_multi3_row(
        r0, w0, s0, rows0, out0, w1, s1, rows1, out1, w2, s2, rows2, out2, wa, sa, oa, la, ma
    );

    const uint8_t* wb = nullptr; const uint16_t* sb = nullptr; float* ob = nullptr;
    int lb = 0, mb = 0;
    const bool valid1 = TWO_ROW && resolve_multi3_row(
        r1, w0, s0, rows0, out0, w1, s1, rows1, out1, w2, s2, rows2, out2, wb, sb, ob, lb, mb
    );

    float acc0[B];
    float acc1[TWO_ROW ? B : 1];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc0[t] = 0.0f;
    if constexpr (TWO_ROW) {
        #pragma unroll
        for (int t = 0; t < B; ++t) acc1[t] = 0.0f;
    } else {
        (void)valid1;
        (void)acc1;
        (void)wb;
        (void)sb;
        (void)ob;
        (void)lb;
        (void)mb;
    }

    for (int k_off = 0; k_off < K; k_off += K_TILE) {
        const int k_len = min(K_TILE, K - k_off);
        const int n_iter = k_len >> 10;
        const int n_groups_tile = k_len >> 8;
        const size_t tile_byte_off = (size_t)(k_off >> 1);
        const int g_tile_base = k_off >> 8;

        q4g_load_sx_swizzled<B, BLOCK_THREADS, K_TILE_SLOTS>(x_i8, x_tok_stride, k_off >> 2, k_len, s_x);
        __syncthreads();

        if constexpr (TWO_ROW) {
            if (valid1) {
                const uint4* row0_v4 = reinterpret_cast<const uint4*>(wa + (size_t)la * row_bytes + tile_byte_off);
                const uint4* row1_v4 = reinterpret_cast<const uint4*>(wb + (size_t)lb * row_bytes + tile_byte_off);
                const uint16_t* sc0 = sa + (size_t)la * n_groups + g_tile_base;
                const uint16_t* sc1 = sb + (size_t)lb * n_groups + g_tile_base;
                q4g256_accum_pair_u4<B, K_TILE_SLOTS>(
                    row0_v4, sc0, row1_v4, sc1, n_iter, n_groups_tile, s_x, lane, acc0, acc1
                );
            } else if (valid0) {
                const uint4* row0_v4 = reinterpret_cast<const uint4*>(wa + (size_t)la * row_bytes + tile_byte_off);
                const uint16_t* sc0 = sa + (size_t)la * n_groups + g_tile_base;
                q4g256_accum_one_u4<B, K_TILE_SLOTS>(
                    row0_v4, sc0, n_iter, n_groups_tile, s_x, lane, acc0
                );
            }
        } else if (valid0) {
            const uint4* row0_v4 = reinterpret_cast<const uint4*>(wa + (size_t)la * row_bytes + tile_byte_off);
            const uint16_t* sc0 = sa + (size_t)la * n_groups + g_tile_base;
            q4g256_accum_one_u4<B, K_TILE_SLOTS>(
                row0_v4, sc0, n_iter, n_groups_tile, s_x, lane, acc0
            );
        }

        if (k_off + K_TILE < K) {
            __syncthreads();
        }
    }

    if (valid0) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float xsc = x_inv_sc[t];
            const float v0 = warp_sum_f32(acc0[t]) * xsc;
            if (lane == 0) oa[(size_t)t * ma + la] = v0;
            if constexpr (TWO_ROW) {
                if (valid1) {
                    const float v1 = warp_sum_f32(acc1[t]) * xsc;
                    if (lane == 0) ob[(size_t)t * mb + lb] = v1;
                }
            }
        }
    }
}

template <int B, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, (WARPS <= 4) ? 4 : 3) q4g256_gemv_multi3_u2_single_kernel(
    const uint8_t* __restrict__ w0, const uint16_t* __restrict__ s0, int rows0, float* __restrict__ out0,
    const uint8_t* __restrict__ w1, const uint16_t* __restrict__ s1, int rows1, float* __restrict__ out1,
    const uint8_t* __restrict__ w2, const uint16_t* __restrict__ s2, int rows2, float* __restrict__ out2,
    int K,
    int rows_per_warp,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc
) {
    static constexpr int BLOCK_THREADS = WARPS * 32;
    __shared__ int4 s_x[B][128];

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int total_rows = rows0 + rows1 + rows2;
    const size_t row_bytes = (size_t)(K >> 1);
    const size_t x_tok_stride = (size_t)(K >> 2);
    const int n_u4 = K >> 4;
    const int n_iter = K >> 9;
    const int n_groups = K >> 8;

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const int4* src = reinterpret_cast<const int4*>(x_i8 + (size_t)t * x_tok_stride);
        for (int i = (int)threadIdx.x; i < n_u4; i += BLOCK_THREADS) {
            s_x[t][i] = src[i];
        }
    }
    __syncthreads();

    float xsc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) xsc[t] = x_inv_sc[t];

    const int row_base = (int)blockIdx.x * (WARPS * rows_per_warp) + wid * rows_per_warp;
    for (int m = 0; m < rows_per_warp; m += 2) {
        const int r0 = row_base + m;
        if (r0 >= total_rows) break;
        const int r1 = r0 + 1;
        const uint8_t* wa = nullptr; const uint16_t* sa = nullptr; float* oa = nullptr;
        int la = 0, ma = 0;
        resolve_multi3_row(r0, w0, s0, rows0, out0, w1, s1, rows1, out1, w2, s2, rows2, out2,
                           wa, sa, oa, la, ma);
        const uint2* row0_v2 = reinterpret_cast<const uint2*>(wa + (size_t)la * row_bytes);
        const uint16_t* sc0 = sa + (size_t)la * n_groups;

        const uint8_t* wb = nullptr; const uint16_t* sb = nullptr; float* ob = nullptr;
        int lb = 0, mb = 0;
        if (resolve_multi3_row(r1, w0, s0, rows0, out0, w1, s1, rows1, out1, w2, s2, rows2, out2,
                               wb, sb, ob, lb, mb)) {
            float acc0[B], acc1[B];
            #pragma unroll
            for (int t = 0; t < B; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
            const uint2* row1_v2 = reinterpret_cast<const uint2*>(wb + (size_t)lb * row_bytes);
            const uint16_t* sc1 = sb + (size_t)lb * n_groups;
            q4g256_accum_pair_u2<B>(row0_v2, sc0, row1_v2, sc1, n_iter, n_groups, s_x, lane, acc0, acc1);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float v0 = warp_sum_f32(acc0[t]) * xsc[t];
                const float v1 = warp_sum_f32(acc1[t]) * xsc[t];
                if (lane == 0) {
                    oa[(size_t)t * ma + la] = v0;
                    ob[(size_t)t * mb + lb] = v1;
                }
            }
        } else {
            float acc0[B];
            #pragma unroll
            for (int t = 0; t < B; ++t) acc0[t] = 0.0f;
            q4g256_accum_one_u2<B>(row0_v2, sc0, n_iter, n_groups, s_x, lane, acc0);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float v0 = warp_sum_f32(acc0[t]) * xsc[t];
                if (lane == 0) oa[(size_t)t * ma + la] = v0;
            }
        }
    }
}

// Fused Q4LloydGroup(g=256) Shared/Dense Gate+Up (hidden=4096, inter_dim=2048 or 12288)
// Single-tile (B=1..4): processes 1 (gate, up) row pair at a time -> only 2*B acc regs (0 spills!),
// zero-bank-conflict swizzled LDS.128 SMEM, and preloaded warp-shuffle FP16 scales!
template <int B>
__global__ void __launch_bounds__(256, 3) q4g256_shared_gate_up_4096_single_kernel(
    const uint8_t* __restrict__ gate_q4,
    const uint16_t* __restrict__ gate_sc_f16, // [inter_dim, 16]
    const uint8_t* __restrict__ up_q4,
    const uint16_t* __restrict__ up_sc_f16,   // [inter_dim, 16]
    int inter_dim,
    int rows_per_warp, // 2 for inter_dim <= 4096 (128 blks), 4 for inter_dim > 4096 (384 blks)
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    float* __restrict__ hid_out
) {
    static constexpr int K_TILE_SLOTS = HIDDEN / 512; // 8
    __shared__ int4 s_x[B][K_TILE_SLOTS][32];         // <= 16 KB for B=1..4

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row_base = (int)blockIdx.x * (8 * rows_per_warp) + wid * rows_per_warp;

    q4g_load_sx_swizzled<B, 256, K_TILE_SLOTS>(x_i8, HIDDEN / 4, 0, HIDDEN, s_x);
    __syncthreads();

    float xsc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) xsc[t] = x_inv_sc[t];

    for (int m = 0; m < rows_per_warp; ++m) {
        const int row = row_base + m;
        if (row >= inter_dim) break;
        const uint4* g_v4 = reinterpret_cast<const uint4*>(gate_q4 + (size_t)row * 2048);
        const uint4* u_v4 = reinterpret_cast<const uint4*>(up_q4 + (size_t)row * 2048);
        const uint16_t* g_sc = gate_sc_f16 + (size_t)row * 16;
        const uint16_t* u_sc = up_sc_f16 + (size_t)row * 16;

        float acc_g[B], acc_u[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

        q4g256_accum_pair_u4<B, K_TILE_SLOTS>(
            g_v4, g_sc, u_v4, u_sc, 4, 16, s_x, lane, acc_g, acc_u
        );

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float gv = warp_sum_f32(acc_g[t]) * xsc[t];
            const float uv = warp_sum_f32(acc_u[t]) * xsc[t];
            if (lane == 0) {
                const float uv_clamped = fminf(fmaxf(uv, -SWIGLU_LIMIT), SWIGLU_LIMIT);
                hid_out[(size_t)t * inter_dim + row] = silu_clamped_f(gv) * uv_clamped;
            }
        }
    }
}

// Multi-tile (B=5..8, K_TILE=2048, 1 row/warp -> 16 acc regs max, 0 spills!)
template <int B>
__global__ void __launch_bounds__(256, 3) q4g256_shared_gate_up_4096_multi_kernel(
    const uint8_t* __restrict__ gate_q4,
    const uint16_t* __restrict__ gate_sc_f16,
    const uint8_t* __restrict__ up_q4,
    const uint16_t* __restrict__ up_sc_f16,
    int inter_dim,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    float* __restrict__ hid_out
) {
    static constexpr int K_TILE = 2048;
    static constexpr int K_TILE_SLOTS = K_TILE / 512; // 4
    __shared__ int4 s_x[B][K_TILE_SLOTS][32];         // <= 16 KB for B=5..8

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + wid;

    float acc_g[B], acc_u[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        q4g_load_sx_swizzled<B, 256, K_TILE_SLOTS>(
            x_i8, HIDDEN / 4, tile * (K_TILE / 4), K_TILE, s_x
        );
        __syncthreads();

        if (row < inter_dim) {
            const uint4* g_v4 = reinterpret_cast<const uint4*>(
                gate_q4 + (size_t)row * 2048 + (size_t)tile * 1024
            );
            const uint4* u_v4 = reinterpret_cast<const uint4*>(
                up_q4 + (size_t)row * 2048 + (size_t)tile * 1024
            );
            const uint16_t* g_sc = gate_sc_f16 + (size_t)row * 16 + tile * 8;
            const uint16_t* u_sc = up_sc_f16 + (size_t)row * 16 + tile * 8;
            q4g256_accum_pair_u4<B, K_TILE_SLOTS>(
                g_v4, g_sc, u_v4, u_sc, 2, 8, s_x, lane, acc_g, acc_u
            );
        }
        if (tile == 0) __syncthreads();
    }

    if (row < inter_dim) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float xsc = x_inv_sc[t];
            const float gv = warp_sum_f32(acc_g[t]) * xsc;
            const float uv = warp_sum_f32(acc_u[t]) * xsc;
            if (lane == 0) {
                const float uv_clamped = fminf(fmaxf(uv, -SWIGLU_LIMIT), SWIGLU_LIMIT);
                hid_out[(size_t)t * inter_dim + row] = silu_clamped_f(gv) * uv_clamped;
            }
        }
    }
}

// GPU BF16 -> Q4LloydGroup (G = 128 or 256) Exact 2-Iter Lloyd-Max Quantizer
// 1 warp per (row, group), 8 warps/block -> quantizes 680 MiB BF16 in < 10 ms!
template <int G>
__global__ void __launch_bounds__(256, 4) quantize_bf16_to_q4g_kernel(
    const uint16_t* __restrict__ d_bf16,
    size_t total_groups,
    uint8_t* __restrict__ d_q4_out,
    uint16_t* __restrict__ d_scales_f16_out
) {
    static_assert(G == 128 || G == 256, "G must be 128 or 256");
    constexpr int ELEMS = G / 32; // 8 for G=256, 4 for G=128

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t g_idx = (size_t)blockIdx.x * 8u + (size_t)wid;
    if (g_idx >= total_groups) return;

    float w[ELEMS];
    if constexpr (G == 256) {
        const uint4 raw = reinterpret_cast<const uint4*>(d_bf16 + g_idx * 256u)[lane];
        const float2 f0 = bf16x2_u32_to_f2(raw.x);
        const float2 f1 = bf16x2_u32_to_f2(raw.y);
        const float2 f2 = bf16x2_u32_to_f2(raw.z);
        const float2 f3 = bf16x2_u32_to_f2(raw.w);
        w[0] = f0.x; w[1] = f0.y; w[2] = f1.x; w[3] = f1.y;
        w[4] = f2.x; w[5] = f2.y; w[6] = f3.x; w[7] = f3.y;
    } else {
        const uint2 raw = reinterpret_cast<const uint2*>(d_bf16 + g_idx * 128u)[lane];
        const float2 f0 = bf16x2_u32_to_f2(raw.x);
        const float2 f1 = bf16x2_u32_to_f2(raw.y);
        w[0] = f0.x; w[1] = f0.y; w[2] = f1.x; w[3] = f1.y;
    }

    float s2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        s2 = __fmaf_rn(w[i], w[i], s2);
    }
    s2 = warp_allreduce_sum_f32(s2);
    const float rms = sqrtf(s2 * (1.0f / (float)G));

    if (rms < 1e-12f) {
        if constexpr (G == 256) {
            reinterpret_cast<uint32_t*>(d_q4_out + g_idx * 128u)[lane] = 0u;
        } else {
            reinterpret_cast<uint16_t*>(d_q4_out + g_idx * 64u)[lane] = 0u;
        }
        if (lane == 0) {
            d_scales_f16_out[g_idx] = f32_to_f16_u16(0.0f);
        }
        return;
    }

    // Exact initial alpha matching flact_core::q4::encode_row_q4: rms / (27.0 / 2.7326)
    float alpha = rms * (2.7326f / 27.0f);
    uint32_t c[ELEMS];

    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const float inv_a = __fdiv_rn(1.0f, fmaxf(alpha, 1e-12f));
        float dot_wq = 0.0f;
        float dot_qq = 0.0f;
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) {
            const uint32_t code = quant_lloyd_q4_code(w[i] * inv_a);
            c[i] = code;
            const float qv = (float)(int8_t)(unpack_q4(code) & 0xFF);
            dot_wq = __fmaf_rn(w[i], qv, dot_wq);
            dot_qq = __fmaf_rn(qv, qv, dot_qq);
        }
        dot_wq = warp_allreduce_sum_f32(dot_wq);
        dot_qq = warp_allreduce_sum_f32(dot_qq);
        if (dot_qq > 1e-12f) {
            alpha = __fdiv_rn(dot_wq, dot_qq);
        }
    }

    // Sequential nibble packing bit-exact with flact_core::q4::encode_row_q4
    if constexpr (G == 256) {
        const uint32_t word =
            (c[0] <<  0) | (c[1] <<  4) | (c[2] <<  8) | (c[3] << 12) |
            (c[4] << 16) | (c[5] << 20) | (c[6] << 24) | (c[7] << 28);
        reinterpret_cast<uint32_t*>(d_q4_out + g_idx * 128u)[lane] = word;
    } else {
        const uint16_t hword = (uint16_t)(
            (c[0] << 0) | (c[1] << 4) | (c[2] << 8) | (c[3] << 12)
        );
        reinterpret_cast<uint16_t*>(d_q4_out + g_idx * 64u)[lane] = hword;
    }
    if (lane == 0) {
        d_scales_f16_out[g_idx] = f32_to_f16_u16(alpha);
    }
}

// ============================================================================
// 6e. Peak-BW BF16-Weight x FP32-Input GEMV (`flact_gpu_bf16_gemv_b`, B = 1..=8)
//     Primary hot path: Layer 45 Native MTP `eh_proj.weight` [4096, 8192] (64 MiB).
//     - Fast path (`K % 256 == 0`, 16B-aligned): 128-bit `uint4` coalesced BF16 loads
//       (8 weights/lane = 256 weights/warp step), XOR-swizzled bank-conflict-free
//       `float4` SMEM (<= 16 KiB for all B=1..=8), `TWO_ROW` (2 rows/warp) for
//       `M > 512 && B <= 4` to halve `s_x` SMEM/L2 traffic & double load MLP.
//     - General path (any `K >= 1`): coalesced `uint4` + `float4` when `K % 8 == 0`
//       and 16B-aligned, exact scalar BF16 fallback otherwise.
// ============================================================================

template <int B, int WARPS, bool TWO_ROW>
__global__ void __launch_bounds__(WARPS * 32, (WARPS <= 4) ? 4 : 3) bf16_gemv_u4_kernel(
    const uint16_t* __restrict__ w_bf16,
    int M,
    int K,
    const float* __restrict__ x,
    float* __restrict__ out
) {
    static constexpr int BLOCK_THREADS = WARPS * 32;
    static constexpr int K_TILE = (B == 1) ? 2048 : ((B <= 4) ? 1024 : 512);
    static constexpr int K_TILE_SLOTS = K_TILE / 128; // 16 for B=1, 8 for B=2..4, 4 for B=5..8
    // Static SMEM: B=1 -> 8 KiB; B=2 -> 8 KiB; B=3 -> 12 KiB; B=4 -> 16 KiB;
    //              B=5 -> 10 KiB; B=6 -> 12 KiB; B=7 -> 14 KiB; B=8 -> 16 KiB.
    __shared__ float4 s_x[B][K_TILE_SLOTS][32];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int lane_x4 = lane ^ 4;

    const int r0 = TWO_ROW ? ((int)blockIdx.x * (WARPS * 2) + wid * 2) : ((int)blockIdx.x * WARPS + wid);
    const int r1 = r0 + 1;
    const bool valid0 = (r0 < M);
    const bool valid1 = TWO_ROW && (r1 < M);

    float acc0[B];
    float acc1[TWO_ROW ? B : 1];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc0[t] = 0.0f;
    if constexpr (TWO_ROW) {
        #pragma unroll
        for (int t = 0; t < B; ++t) acc1[t] = 0.0f;
    } else {
        (void)valid1;
        (void)acc1;
    }

    for (int k_off = 0; k_off < K; k_off += K_TILE) {
        const int k_len = min(K_TILE, K - k_off);
        const int k_len4 = k_len >> 2;
        const int n_iter = k_len >> 8; // k_len / 256 (1..K_TILE_SLOTS/2)

        // Cooperative 128-bit load into XOR-swizzled SMEM (0 bank conflicts on store & load)
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float4* src = reinterpret_cast<const float4*>(x + (size_t)t * K + k_off);
            for (int i = tid; i < k_len4; i += BLOCK_THREADS) {
                const int step = i >> 6;
                const int lo = (i >> 1) & 31;
                const int p = i & 1;
                s_x[t][step * 2 + p][lo ^ (p << 2)] = src[i];
            }
        }
        __syncthreads();

        if constexpr (TWO_ROW) {
            if (valid1) {
                const uint4* row0_u4 = reinterpret_cast<const uint4*>(
                    w_bf16 + (size_t)r0 * K + k_off
                );
                const uint4* row1_u4 = reinterpret_cast<const uint4*>(
                    w_bf16 + (size_t)r1 * K + k_off
                );
                #pragma unroll
                for (int step = 0; step < K_TILE_SLOTS / 2; ++step) {
                    if (step >= n_iter) break;
                    const uint4 raw0 = row0_u4[step * 32 + lane];
                    const uint4 raw1 = row1_u4[step * 32 + lane];
                    const float2 a0 = bf16x2_u32_to_f2(raw0.x);
                    const float2 a1 = bf16x2_u32_to_f2(raw0.y);
                    const float2 a2 = bf16x2_u32_to_f2(raw0.z);
                    const float2 a3 = bf16x2_u32_to_f2(raw0.w);
                    const float2 b0 = bf16x2_u32_to_f2(raw1.x);
                    const float2 b1 = bf16x2_u32_to_f2(raw1.y);
                    const float2 b2 = bf16x2_u32_to_f2(raw1.z);
                    const float2 b3 = bf16x2_u32_to_f2(raw1.w);
                    #pragma unroll
                    for (int t = 0; t < B; ++t) {
                        const float4 x0 = s_x[t][step * 2 + 0][lane];
                        const float4 x1 = s_x[t][step * 2 + 1][lane_x4];
                        acc0[t] = __fmaf_rn(a0.x, x0.x, acc0[t]);
                        acc0[t] = __fmaf_rn(a0.y, x0.y, acc0[t]);
                        acc0[t] = __fmaf_rn(a1.x, x0.z, acc0[t]);
                        acc0[t] = __fmaf_rn(a1.y, x0.w, acc0[t]);
                        acc0[t] = __fmaf_rn(a2.x, x1.x, acc0[t]);
                        acc0[t] = __fmaf_rn(a2.y, x1.y, acc0[t]);
                        acc0[t] = __fmaf_rn(a3.x, x1.z, acc0[t]);
                        acc0[t] = __fmaf_rn(a3.y, x1.w, acc0[t]);
                        acc1[t] = __fmaf_rn(b0.x, x0.x, acc1[t]);
                        acc1[t] = __fmaf_rn(b0.y, x0.y, acc1[t]);
                        acc1[t] = __fmaf_rn(b1.x, x0.z, acc1[t]);
                        acc1[t] = __fmaf_rn(b1.y, x0.w, acc1[t]);
                        acc1[t] = __fmaf_rn(b2.x, x1.x, acc1[t]);
                        acc1[t] = __fmaf_rn(b2.y, x1.y, acc1[t]);
                        acc1[t] = __fmaf_rn(b3.x, x1.z, acc1[t]);
                        acc1[t] = __fmaf_rn(b3.y, x1.w, acc1[t]);
                    }
                }
            } else if (valid0) {
                const uint4* row0_u4 = reinterpret_cast<const uint4*>(
                    w_bf16 + (size_t)r0 * K + k_off
                );
                #pragma unroll
                for (int step = 0; step < K_TILE_SLOTS / 2; ++step) {
                    if (step >= n_iter) break;
                    const uint4 raw0 = row0_u4[step * 32 + lane];
                    const float2 a0 = bf16x2_u32_to_f2(raw0.x);
                    const float2 a1 = bf16x2_u32_to_f2(raw0.y);
                    const float2 a2 = bf16x2_u32_to_f2(raw0.z);
                    const float2 a3 = bf16x2_u32_to_f2(raw0.w);
                    #pragma unroll
                    for (int t = 0; t < B; ++t) {
                        const float4 x0 = s_x[t][step * 2 + 0][lane];
                        const float4 x1 = s_x[t][step * 2 + 1][lane_x4];
                        acc0[t] = __fmaf_rn(a0.x, x0.x, acc0[t]);
                        acc0[t] = __fmaf_rn(a0.y, x0.y, acc0[t]);
                        acc0[t] = __fmaf_rn(a1.x, x0.z, acc0[t]);
                        acc0[t] = __fmaf_rn(a1.y, x0.w, acc0[t]);
                        acc0[t] = __fmaf_rn(a2.x, x1.x, acc0[t]);
                        acc0[t] = __fmaf_rn(a2.y, x1.y, acc0[t]);
                        acc0[t] = __fmaf_rn(a3.x, x1.z, acc0[t]);
                        acc0[t] = __fmaf_rn(a3.y, x1.w, acc0[t]);
                    }
                }
            }
        } else if (valid0) {
            const uint4* row0_u4 = reinterpret_cast<const uint4*>(
                w_bf16 + (size_t)r0 * K + k_off
            );
            #pragma unroll
            for (int step = 0; step < K_TILE_SLOTS / 2; ++step) {
                if (step >= n_iter) break;
                const uint4 raw0 = row0_u4[step * 32 + lane];
                const float2 a0 = bf16x2_u32_to_f2(raw0.x);
                const float2 a1 = bf16x2_u32_to_f2(raw0.y);
                const float2 a2 = bf16x2_u32_to_f2(raw0.z);
                const float2 a3 = bf16x2_u32_to_f2(raw0.w);
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    const float4 x0 = s_x[t][step * 2 + 0][lane];
                    const float4 x1 = s_x[t][step * 2 + 1][lane_x4];
                    acc0[t] = __fmaf_rn(a0.x, x0.x, acc0[t]);
                    acc0[t] = __fmaf_rn(a0.y, x0.y, acc0[t]);
                    acc0[t] = __fmaf_rn(a1.x, x0.z, acc0[t]);
                    acc0[t] = __fmaf_rn(a1.y, x0.w, acc0[t]);
                    acc0[t] = __fmaf_rn(a2.x, x1.x, acc0[t]);
                    acc0[t] = __fmaf_rn(a2.y, x1.y, acc0[t]);
                    acc0[t] = __fmaf_rn(a3.x, x1.z, acc0[t]);
                    acc0[t] = __fmaf_rn(a3.y, x1.w, acc0[t]);
                }
            }
        }

        if (k_off + K_TILE < K) {
            __syncthreads();
        }
    }

    if constexpr (TWO_ROW) {
        if (valid1) {
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float v0 = warp_sum_f32(acc0[t]);
                const float v1 = warp_sum_f32(acc1[t]);
                if (lane == 0) {
                    out[(size_t)t * M + r0] = v0;
                    out[(size_t)t * M + r1] = v1;
                }
            }
        } else if (valid0) {
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float v0 = warp_sum_f32(acc0[t]);
                if (lane == 0) {
                    out[(size_t)t * M + r0] = v0;
                }
            }
        }
    } else if (valid0) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float v0 = warp_sum_f32(acc0[t]);
            if (lane == 0) {
                out[(size_t)t * M + r0] = v0;
            }
        }
    }
}

template <int B>
__global__ void __launch_bounds__(128, (B <= 4) ? 4 : 3) bf16_gemv_general_kernel(
    const uint16_t* __restrict__ w_bf16,
    int M,
    int K,
    const float* __restrict__ x,
    float* __restrict__ out
) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + wid;
    if (row >= M) return;

    const uint16_t* w_row = w_bf16 + (size_t)row * K;
    const bool aligned16 = ((((uintptr_t)w_row | (uintptr_t)x) & 15u) == 0u) && ((K & 7) == 0);

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    if (aligned16) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
        const int n8 = K >> 3;
        for (int c = lane; c < n8; c += 32) {
            const uint4 raw = w_u4[c];
            const float2 f0 = bf16x2_u32_to_f2(raw.x);
            const float2 f1 = bf16x2_u32_to_f2(raw.y);
            const float2 f2 = bf16x2_u32_to_f2(raw.z);
            const float2 f3 = bf16x2_u32_to_f2(raw.w);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float4* x_f4 = reinterpret_cast<const float4*>(x + (size_t)t * K);
                const float4 x0 = x_f4[c * 2 + 0];
                const float4 x1 = x_f4[c * 2 + 1];
                acc[t] = __fmaf_rn(f0.x, x0.x, acc[t]);
                acc[t] = __fmaf_rn(f0.y, x0.y, acc[t]);
                acc[t] = __fmaf_rn(f1.x, x0.z, acc[t]);
                acc[t] = __fmaf_rn(f1.y, x0.w, acc[t]);
                acc[t] = __fmaf_rn(f2.x, x1.x, acc[t]);
                acc[t] = __fmaf_rn(f2.y, x1.y, acc[t]);
                acc[t] = __fmaf_rn(f3.x, x1.z, acc[t]);
                acc[t] = __fmaf_rn(f3.y, x1.w, acc[t]);
            }
        }
    } else {
        for (int c = lane; c < K; c += 32) {
            const float wv = __uint_as_float((uint32_t)w_row[c] << 16);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                acc[t] = __fmaf_rn(wv, x[(size_t)t * K + c], acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const float dot = warp_sum_f32(acc[t]);
        if (lane == 0) {
            out[(size_t)t * M + row] = dot;
        }
    }
}

// ============================================================================
// 7. Exact Top-8 Sigmoid Router (routed_scaling_factor = 2.5)
//    Fast 24-SM path (2 kernels w/ 9 KB scratch) + Zero-scratch 1-block fallback
// ============================================================================

template <int B, int K_TILE = (B <= 4 ? 1024 : 512)>
__global__ void __launch_bounds__(256, 3) router_gemv_scores_kernel(
    const float* __restrict__ router_w,
    const float* __restrict__ router_bias,
    const float* __restrict__ x,
    int num_experts,
    int hidden,
    float* __restrict__ out_scores, // [B, num_experts] = sigmoid(dot) + bias
    float* __restrict__ out_probs   // [B, num_experts] = sigmoid(dot)
) {
    __shared__ float s_x[B][K_TILE]; // <= 16 KB SMEM for all B=1..=8

    const int wid = threadIdx.x >> 5; // 0..7 -> 1 warp per expert row (36 blocks for 288 experts!)
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.x * 8 + wid;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int k_off = 0; k_off < hidden; k_off += K_TILE) {
        const int k_len = min(K_TILE, hidden - k_off);
        const int k_len4 = k_len >> 2;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float4* src = reinterpret_cast<const float4*>(x + (size_t)t * hidden + k_off);
            float4* dst = reinterpret_cast<float4*>(s_x[t]);
            for (int i = threadIdx.x; i < k_len4; i += 256) {
                dst[i] = src[i];
            }
        }
        __syncthreads();

        if (e < num_experts) {
            const float4* row4 = reinterpret_cast<const float4*>(router_w + (size_t)e * hidden + k_off);
            for (int i = lane; i < k_len4; i += 32) {
                const float4 wv = row4[i];
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    const float4 xv = reinterpret_cast<const float4*>(s_x[t])[i];
                    acc[t] = __fmaf_rn(wv.x, xv.x, acc[t]);
                    acc[t] = __fmaf_rn(wv.y, xv.y, acc[t]);
                    acc[t] = __fmaf_rn(wv.z, xv.z, acc[t]);
                    acc[t] = __fmaf_rn(wv.w, xv.w, acc[t]);
                }
            }
        }
        if (k_off + K_TILE < hidden) {
            __syncthreads();
        }
    }

    if (e < num_experts) {
        const float bias = router_bias[e];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float dot = warp_sum_f32(acc[t]);
            if (lane == 0) {
                const float prob = sigmoid_f(dot);
                out_probs[(size_t)t * num_experts + e] = prob;
                out_scores[(size_t)t * num_experts + e] = prob + bias;
            }
        }
    }
}

// Exact Top-8 selector (1 warp per token, deterministic tie-break by smaller expert index)
__global__ void router_select_top8_kernel(
    float* __restrict__ scores_all,        // [batch, num_experts] (scratch)
    const float* __restrict__ probs_all,   // [batch, num_experts]
    int num_experts,
    float routed_scaling_factor,
    int* __restrict__ top8_ids,            // [batch, 8]
    float* __restrict__ top8_weights       // [batch, 8]
) {
    __shared__ float s_sc[1024];
    const int b = blockIdx.x;
    const int lane = threadIdx.x; // 0..31

    float* sc_g = scores_all + (size_t)b * num_experts;
    const float* pr_g = probs_all + (size_t)b * num_experts;

    const bool use_smem = (num_experts <= 1024);
    if (use_smem) {
        for (int e = lane; e < num_experts; e += 32) {
            s_sc[e] = sc_g[e];
        }
        __syncwarp();
    }
    float* sc = use_smem ? s_sc : sc_g;

    int chosen_id[ROUTER_TOPK];
    float chosen_prob[ROUTER_TOPK];

    #pragma unroll
    for (int k = 0; k < ROUTER_TOPK; ++k) {
        float best_v = NEG_MAX_F;
        int best_e = 0;
        for (int e = lane; e < num_experts; e += 32) {
            float v = sc[e];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            int oe = __shfl_down_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0) {
            chosen_id[k] = best_e;
            chosen_prob[k] = pr_g[best_e];
            sc[best_e] = NEG_MAX_F;
        }
        if (!use_smem) {
            __threadfence_block();
        }
        __syncwarp();
    }

    if (lane == 0) {
        float sum_p = 0.0f;
        #pragma unroll
        for (int k = 0; k < ROUTER_TOPK; ++k) {
            sum_p += chosen_prob[k];
        }
        const float inv = __fdiv_rn(routed_scaling_factor, fmaxf(sum_p, 1e-12f));
        int* ids_out = top8_ids + (size_t)b * ROUTER_TOPK;
        float* wts_out = top8_weights + (size_t)b * ROUTER_TOPK;
        #pragma unroll
        for (int k = 0; k < ROUTER_TOPK; ++k) {
            ids_out[k] = chosen_id[k];
            wts_out[k] = chosen_prob[k] * inv;
        }
    }
}

// Exact Top-K selector (1 <= active_k <= ROUTER_TOPK=8, 1 warp per token, deterministic tie-break
// by smaller expert index). Normalizes weights over the top `eff_k` experts to sum to
// `routed_scaling_factor` and writes `(id = 0, wt = 0.0f)` into trailing slots `[eff_k..8)`.
__global__ void router_select_topk_kernel(
    float* __restrict__ scores_all,        // [batch, num_experts] (scratch)
    const float* __restrict__ probs_all,   // [batch, num_experts]
    int num_experts,
    int active_k,                          // clamped to 1..=ROUTER_TOPK
    float routed_scaling_factor,
    int* __restrict__ top8_ids,            // [batch, 8]
    float* __restrict__ top8_weights       // [batch, 8]
) {
    __shared__ float s_sc[1024];
    __shared__ int s_chosen_id[ROUTER_TOPK];
    __shared__ float s_chosen_prob[ROUTER_TOPK];
    const int b = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    const int eff_k = (active_k < 1) ? 1 : (active_k > ROUTER_TOPK ? ROUTER_TOPK : active_k);

    float* sc_g = scores_all + (size_t)b * num_experts;
    const float* pr_g = probs_all + (size_t)b * num_experts;

    const bool use_smem = (num_experts <= 1024);
    if (use_smem) {
        for (int e = lane; e < num_experts; e += 32) {
            s_sc[e] = sc_g[e];
        }
        __syncwarp();
    }
    float* sc = use_smem ? s_sc : sc_g;

    for (int k = 0; k < eff_k; ++k) {
        float best_v = NEG_MAX_F;
        int best_e = 0;
        for (int e = lane; e < num_experts; e += 32) {
            float v = sc[e];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            int oe = __shfl_down_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0) {
            s_chosen_id[k] = best_e;
            s_chosen_prob[k] = pr_g[best_e];
            sc[best_e] = NEG_MAX_F;
        }
        if (!use_smem) {
            __threadfence_block();
        }
        __syncwarp();
    }

    if (lane == 0) {
        float sum_p = 0.0f;
        for (int k = 0; k < eff_k; ++k) {
            sum_p += s_chosen_prob[k];
        }
        const float inv = __fdiv_rn(routed_scaling_factor, fmaxf(sum_p, 1e-12f));
        int* ids_out = top8_ids + (size_t)b * ROUTER_TOPK;
        float* wts_out = top8_weights + (size_t)b * ROUTER_TOPK;
        for (int k = 0; k < eff_k; ++k) {
            ids_out[k] = s_chosen_id[k];
            wts_out[k] = s_chosen_prob[k] * inv;
        }
        for (int k = eff_k; k < ROUTER_TOPK; ++k) {
            ids_out[k] = 0;
            wts_out[k] = 0.0f;
        }
    }
}

// Zero-scratch 1-block-per-token fallback router (supports num_experts <= 1024)
__global__ void __launch_bounds__(512, 2) router_top8_singleblock_kernel(
    const float* __restrict__ router_w,
    const float* __restrict__ router_bias,
    const float* __restrict__ x,
    int num_experts,
    int hidden,
    float routed_scaling_factor,
    int* __restrict__ top8_ids,
    float* __restrict__ top8_weights
) {
    __shared__ float s_x[HIDDEN]; // 16 KB (tiled if hidden > 4096)
    __shared__ float s_sc[1024];  // 4 KB
    __shared__ float s_pr[1024];  // 4 KB

    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..511 (16 warps)
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* xb = x + (size_t)b * hidden;

    if (hidden <= HIDDEN) {
        const int hidden4 = hidden >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xb);
        float4* sx4 = reinterpret_cast<float4*>(s_x);
        for (int i = tid; i < hidden4; i += 512) sx4[i] = x4[i];
        __syncthreads();

        for (int e = wid; e < num_experts; e += 16) {
            const float4* row4 = reinterpret_cast<const float4*>(router_w + (size_t)e * hidden);
            float dot = 0.0f;
            for (int i = lane; i < hidden4; i += 32) {
                float4 wv = row4[i];
                float4 xv = sx4[i];
                dot = __fmaf_rn(wv.x, xv.x, dot);
                dot = __fmaf_rn(wv.y, xv.y, dot);
                dot = __fmaf_rn(wv.z, xv.z, dot);
                dot = __fmaf_rn(wv.w, xv.w, dot);
            }
            dot = warp_sum_f32(dot);
            if (lane == 0) {
                float prob = sigmoid_f(dot);
                s_pr[e] = prob;
                s_sc[e] = prob + router_bias[e];
            }
        }
    } else {
        for (int e = wid; e < num_experts; e += 16) {
            const float4* row4 = reinterpret_cast<const float4*>(router_w + (size_t)e * hidden);
            const float4* x4 = reinterpret_cast<const float4*>(xb);
            float dot = 0.0f;
            for (int i = lane; i < (hidden >> 2); i += 32) {
                float4 wv = row4[i];
                float4 xv = x4[i];
                dot = __fmaf_rn(wv.x, xv.x, dot);
                dot = __fmaf_rn(wv.y, xv.y, dot);
                dot = __fmaf_rn(wv.z, xv.z, dot);
                dot = __fmaf_rn(wv.w, xv.w, dot);
            }
            dot = warp_sum_f32(dot);
            if (lane == 0) {
                float prob = sigmoid_f(dot);
                s_pr[e] = prob;
                s_sc[e] = prob + router_bias[e];
            }
        }
    }
    __syncthreads();

    if (wid == 0) {
        int chosen_id[ROUTER_TOPK];
        float chosen_prob[ROUTER_TOPK];
        #pragma unroll
        for (int k = 0; k < ROUTER_TOPK; ++k) {
            float best_v = NEG_MAX_F;
            int best_e = 0;
            for (int e = lane; e < num_experts; e += 32) {
                float v = s_sc[e];
                if (v > best_v || (v == best_v && e < best_e)) {
                    best_v = v;
                    best_e = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
                int oe = __shfl_down_sync(0xFFFFFFFFu, best_e, off);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            if (lane == 0) {
                chosen_id[k] = best_e;
                chosen_prob[k] = s_pr[best_e];
                s_sc[best_e] = NEG_MAX_F;
            }
            __syncwarp();
        }
        if (lane == 0) {
            float sum_p = 0.0f;
            #pragma unroll
            for (int k = 0; k < ROUTER_TOPK; ++k) sum_p += chosen_prob[k];
            const float inv = __fdiv_rn(routed_scaling_factor, fmaxf(sum_p, 1e-12f));
            int* ids_out = top8_ids + (size_t)b * ROUTER_TOPK;
            float* wts_out = top8_weights + (size_t)b * ROUTER_TOPK;
            #pragma unroll
            for (int k = 0; k < ROUTER_TOPK; ++k) {
                ids_out[k] = chosen_id[k];
                wts_out[k] = chosen_prob[k] * inv;
            }
        }
    }
}

// BF16-weight Router GEMV scores kernel (B = 1..=8, 4 warps/block -> 72 blocks = exact 3x24 SMs for 288 experts!
// Uses zero-bank-conflict XOR-swizzled float4 SMEM + 128-bit uint4 BF16 loads when hidden % 256 == 0.)
template <int B, int K_TILE = (B <= 4 ? 1024 : 512)>
__global__ void __launch_bounds__(128, (B <= 4) ? 4 : 3) router_gemv_scores_bf16_kernel(
    const uint16_t* __restrict__ router_w_bf16,
    const float* __restrict__ router_bias,
    const float* __restrict__ x,
    int num_experts,
    int hidden,
    float* __restrict__ out_scores, // [B, num_experts] = sigmoid(dot) + bias
    float* __restrict__ out_probs   // [B, num_experts] = sigmoid(dot)
) {
    static constexpr int K_TILE_SLOTS = K_TILE / 128; // 8 for B<=4, 4 for B=5..8
    __shared__ float4 s_x[B][K_TILE_SLOTS][32];       // <= 16 KB SMEM for all B=1..=8

    const int tid = (int)threadIdx.x; // 0..127 (4 warps)
    const int wid = tid >> 5;         // 0..3
    const int lane = tid & 31;
    const int e = (int)blockIdx.x * 4 + wid;
    const int lane_x4 = lane ^ 4;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    const bool use_swizzled_u4 = ((hidden & 255) == 0);

    for (int k_off = 0; k_off < hidden; k_off += K_TILE) {
        const int k_len = min(K_TILE, hidden - k_off);
        const int k_len4 = k_len >> 2;

        if (use_swizzled_u4) {
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float4* src = reinterpret_cast<const float4*>(x + (size_t)t * hidden + k_off);
                for (int i = tid; i < k_len4; i += 128) {
                    const int k = i >> 6;
                    const int lo = (i >> 1) & 31;
                    const int p = i & 1;
                    s_x[t][k * 2 + p][lo ^ (p << 2)] = src[i];
                }
            }
            __syncthreads();

            if (e < num_experts) {
                const int n_iter = k_len >> 8; // 1..4
                const uint4* row_u4 = reinterpret_cast<const uint4*>(
                    router_w_bf16 + (size_t)e * hidden + k_off
                );
                #pragma unroll
                for (int k = 0; k < K_TILE_SLOTS / 2; ++k) {
                    if (k >= n_iter) break;
                    const uint4 raw = row_u4[k * 32 + lane];
                    const float2 f0 = bf16x2_u32_to_f2(raw.x);
                    const float2 f1 = bf16x2_u32_to_f2(raw.y);
                    const float2 f2 = bf16x2_u32_to_f2(raw.z);
                    const float2 f3 = bf16x2_u32_to_f2(raw.w);
                    #pragma unroll
                    for (int t = 0; t < B; ++t) {
                        const float4 x0 = s_x[t][k * 2 + 0][lane];
                        const float4 x1 = s_x[t][k * 2 + 1][lane_x4];
                        acc[t] = __fmaf_rn(f0.x, x0.x, acc[t]);
                        acc[t] = __fmaf_rn(f0.y, x0.y, acc[t]);
                        acc[t] = __fmaf_rn(f1.x, x0.z, acc[t]);
                        acc[t] = __fmaf_rn(f1.y, x0.w, acc[t]);
                        acc[t] = __fmaf_rn(f2.x, x1.x, acc[t]);
                        acc[t] = __fmaf_rn(f2.y, x1.y, acc[t]);
                        acc[t] = __fmaf_rn(f3.x, x1.z, acc[t]);
                        acc[t] = __fmaf_rn(f3.y, x1.w, acc[t]);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float4* src = reinterpret_cast<const float4*>(x + (size_t)t * hidden + k_off);
                float4* dst = &s_x[t][0][0];
                for (int i = tid; i < k_len4; i += 128) {
                    dst[i] = src[i];
                }
            }
            __syncthreads();

            if (e < num_experts) {
                const uint2* row_u2 = reinterpret_cast<const uint2*>(
                    router_w_bf16 + (size_t)e * hidden + k_off
                );
                for (int i = lane; i < k_len4; i += 32) {
                    const uint2 raw = row_u2[i];
                    const float2 f0 = bf16x2_u32_to_f2(raw.x);
                    const float2 f1 = bf16x2_u32_to_f2(raw.y);
                    #pragma unroll
                    for (int t = 0; t < B; ++t) {
                        const float4 xv = (&s_x[t][0][0])[i];
                        acc[t] = __fmaf_rn(f0.x, xv.x, acc[t]);
                        acc[t] = __fmaf_rn(f0.y, xv.y, acc[t]);
                        acc[t] = __fmaf_rn(f1.x, xv.z, acc[t]);
                        acc[t] = __fmaf_rn(f1.y, xv.w, acc[t]);
                    }
                }
            }
        }
        if (k_off + K_TILE < hidden) {
            __syncthreads();
        }
    }

    if (e < num_experts) {
        const float bias = router_bias[e];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float dot = warp_sum_f32(acc[t]);
            if (lane == 0) {
                const float prob = sigmoid_f(dot);
                out_probs[(size_t)t * num_experts + e] = prob;
                out_scores[(size_t)t * num_experts + e] = prob + bias;
            }
        }
    }
}

// Zero-scratch 1-block-per-token BF16 fallback router (supports num_experts <= 1024)
__global__ void __launch_bounds__(512, 2) router_top8_singleblock_bf16_kernel(
    const uint16_t* __restrict__ router_w_bf16,
    const float* __restrict__ router_bias,
    const float* __restrict__ x,
    int num_experts,
    int hidden,
    float routed_scaling_factor,
    int* __restrict__ top8_ids,
    float* __restrict__ top8_weights
) {
    __shared__ float s_x[HIDDEN];
    __shared__ float s_sc[1024];
    __shared__ float s_pr[1024];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* xb = x + (size_t)b * hidden;

    if (hidden <= HIDDEN) {
        const int hidden4 = hidden >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xb);
        float4* sx4 = reinterpret_cast<float4*>(s_x);
        for (int i = tid; i < hidden4; i += 512) sx4[i] = x4[i];
        __syncthreads();

        for (int e = wid; e < num_experts; e += 16) {
            const uint2* row2 = reinterpret_cast<const uint2*>(router_w_bf16 + (size_t)e * hidden);
            float dot = 0.0f;
            for (int i = lane; i < hidden4; i += 32) {
                const uint2 raw = row2[i];
                const float2 f0 = bf16x2_u32_to_f2(raw.x);
                const float2 f1 = bf16x2_u32_to_f2(raw.y);
                const float4 xv = sx4[i];
                dot = __fmaf_rn(f0.x, xv.x, dot);
                dot = __fmaf_rn(f0.y, xv.y, dot);
                dot = __fmaf_rn(f1.x, xv.z, dot);
                dot = __fmaf_rn(f1.y, xv.w, dot);
            }
            dot = warp_sum_f32(dot);
            if (lane == 0) {
                float prob = sigmoid_f(dot);
                s_pr[e] = prob;
                s_sc[e] = prob + router_bias[e];
            }
        }
    } else {
        const int hidden4 = hidden >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xb);
        for (int e = wid; e < num_experts; e += 16) {
            const uint2* row2 = reinterpret_cast<const uint2*>(router_w_bf16 + (size_t)e * hidden);
            float dot = 0.0f;
            for (int i = lane; i < hidden4; i += 32) {
                const uint2 raw = row2[i];
                const float2 f0 = bf16x2_u32_to_f2(raw.x);
                const float2 f1 = bf16x2_u32_to_f2(raw.y);
                const float4 xv = x4[i];
                dot = __fmaf_rn(f0.x, xv.x, dot);
                dot = __fmaf_rn(f0.y, xv.y, dot);
                dot = __fmaf_rn(f1.x, xv.z, dot);
                dot = __fmaf_rn(f1.y, xv.w, dot);
            }
            dot = warp_sum_f32(dot);
            if (lane == 0) {
                float prob = sigmoid_f(dot);
                s_pr[e] = prob;
                s_sc[e] = prob + router_bias[e];
            }
        }
    }
    __syncthreads();

    if (wid == 0) {
        int chosen_id[ROUTER_TOPK];
        float chosen_prob[ROUTER_TOPK];
        #pragma unroll
        for (int k = 0; k < ROUTER_TOPK; ++k) {
            float best_v = NEG_MAX_F;
            int best_e = 0;
            for (int e = lane; e < num_experts; e += 32) {
                float v = s_sc[e];
                if (v > best_v || (v == best_v && e < best_e)) {
                    best_v = v;
                    best_e = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
                int oe = __shfl_down_sync(0xFFFFFFFFu, best_e, off);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            if (lane == 0) {
                chosen_id[k] = best_e;
                chosen_prob[k] = s_pr[best_e];
                s_sc[best_e] = NEG_MAX_F;
            }
            __syncwarp();
        }
        if (lane == 0) {
            float sum_p = 0.0f;
            #pragma unroll
            for (int k = 0; k < ROUTER_TOPK; ++k) sum_p += chosen_prob[k];
            const float inv = __fdiv_rn(routed_scaling_factor, fmaxf(sum_p, 1e-12f));
            int* ids_out = top8_ids + (size_t)b * ROUTER_TOPK;
            float* wts_out = top8_weights + (size_t)b * ROUTER_TOPK;
            #pragma unroll
            for (int k = 0; k < ROUTER_TOPK; ++k) {
                ids_out[k] = chosen_id[k];
                wts_out[k] = chosen_prob[k] * inv;
            }
        }
    }
}

// ============================================================================
// 7b. Q8_0 Per-Row Symmetric Int8 Quantizer & `__dp4a` Top-8 Router
//     - Halves router VRAM (`1.125 MiB` vs `2.25 MiB` BF16 -> frees 47.25 MiB
//       across 42 MoE layers!) and runs directly on pre-quantized `d_x_i8` via
//       `__dp4a` + coalesced 128-bit `int4` loads (`2x` less BW, `4x` INT8 ops).
//     - Reuses exact `router_select_top8_kernel` (sigmoid + bias + Top-8 + norm).
// ============================================================================

// Single-pass register-cached BF16 -> Q8_0 per-row quantizer for cols == 4096 (16B-aligned BF16, 8B-aligned Q8)
__global__ void __launch_bounds__(256, 4) quantize_bf16_to_q8_rows_4096_kernel(
    const uint16_t* __restrict__ d_w_bf16,
    int8_t* __restrict__ d_q8_out,
    float* __restrict__ d_scales_out
) {
    __shared__ float s_wmax[8];
    __shared__ float s_sc;

    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x; // 0..255 (2 uint4 = 16 BF16s per thread -> 4096 cols)
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const uint4* row_u4 = reinterpret_cast<const uint4*>(d_w_bf16 + (size_t)r * HIDDEN);
    int2* out_i2 = reinterpret_cast<int2*>(d_q8_out + (size_t)r * HIDDEN);

    const uint4 raw0 = row_u4[tid];
    const uint4 raw1 = row_u4[tid + 256];

    const float2 a0 = bf16x2_u32_to_f2(raw0.x);
    const float2 a1 = bf16x2_u32_to_f2(raw0.y);
    const float2 a2 = bf16x2_u32_to_f2(raw0.z);
    const float2 a3 = bf16x2_u32_to_f2(raw0.w);
    const float4 v0 = make_float4(a0.x, a0.y, a1.x, a1.y);
    const float4 v1 = make_float4(a2.x, a2.y, a3.x, a3.y);

    const float2 b0 = bf16x2_u32_to_f2(raw1.x);
    const float2 b1 = bf16x2_u32_to_f2(raw1.y);
    const float2 b2 = bf16x2_u32_to_f2(raw1.z);
    const float2 b3 = bf16x2_u32_to_f2(raw1.w);
    const float4 v2 = make_float4(b0.x, b0.y, b1.x, b1.y);
    const float4 v3 = make_float4(b2.x, b2.y, b3.x, b3.y);

    float lm = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
    lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
    lm = warp_max_f32(lm);
    if (lane == 0) s_wmax[wid] = lm;
    __syncthreads();

    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
        if (m > 1e-30f) {
            d_scales_out[r] = __fdiv_rn(m, 127.0f);
            s_sc = __fdiv_rn(127.0f, m);
        } else {
            d_scales_out[r] = 0.0f;
            s_sc = 0.0f;
        }
    }
    __syncthreads();

    const float sc = s_sc;
    out_i2[tid]       = make_int2(pack_f4_to_i8x4(v0, sc), pack_f4_to_i8x4(v1, sc));
    out_i2[tid + 256] = make_int2(pack_f4_to_i8x4(v2, sc), pack_f4_to_i8x4(v3, sc));
}

// General BF16 -> Q8_0 per-row symmetric quantizer (any cols > 0 divisible by 4, any alignment)
__global__ void __launch_bounds__(256, 4) quantize_bf16_to_q8_rows_general_kernel(
    const uint16_t* __restrict__ d_w_bf16,
    int cols,
    int8_t* __restrict__ d_q8_out,
    float* __restrict__ d_scales_out
) {
    __shared__ float s_wmax[8];
    __shared__ float s_sc;

    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int cols4 = cols >> 2;

    const uint16_t* row_bf16 = d_w_bf16 + (size_t)r * cols;
    int8_t* row_q8 = d_q8_out + (size_t)r * cols;
    const bool bf16_aligned8 = ((((uintptr_t)row_bf16) & 7u) == 0u);
    const bool q8_aligned4 = ((((uintptr_t)row_q8) & 3u) == 0u);

    float lm = 0.0f;
    if (bf16_aligned8) {
        const uint2* row_u2 = reinterpret_cast<const uint2*>(row_bf16);
        for (int i = tid; i < cols4; i += 256) {
            const uint2 raw = row_u2[i];
            const float2 f0 = bf16x2_u32_to_f2(raw.x);
            const float2 f1 = bf16x2_u32_to_f2(raw.y);
            lm = fmaxf(lm, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
    } else {
        for (int i = tid; i < cols4; i += 256) {
            const float w0 = __uint_as_float((uint32_t)row_bf16[i * 4 + 0] << 16);
            const float w1 = __uint_as_float((uint32_t)row_bf16[i * 4 + 1] << 16);
            const float w2 = __uint_as_float((uint32_t)row_bf16[i * 4 + 2] << 16);
            const float w3 = __uint_as_float((uint32_t)row_bf16[i * 4 + 3] << 16);
            lm = fmaxf(lm, fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3))));
        }
    }
    lm = warp_max_f32(lm);
    if (lane == 0) s_wmax[wid] = lm;
    __syncthreads();

    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
        if (m > 1e-30f) {
            d_scales_out[r] = __fdiv_rn(m, 127.0f);
            s_sc = __fdiv_rn(127.0f, m);
        } else {
            d_scales_out[r] = 0.0f;
            s_sc = 0.0f;
        }
    }
    __syncthreads();

    const float sc = s_sc;
    for (int i = tid; i < cols4; i += 256) {
        float4 v;
        if (bf16_aligned8) {
            const uint2 raw = reinterpret_cast<const uint2*>(row_bf16)[i];
            const float2 f0 = bf16x2_u32_to_f2(raw.x);
            const float2 f1 = bf16x2_u32_to_f2(raw.y);
            v = make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
            v = make_float4(
                __uint_as_float((uint32_t)row_bf16[i * 4 + 0] << 16),
                __uint_as_float((uint32_t)row_bf16[i * 4 + 1] << 16),
                __uint_as_float((uint32_t)row_bf16[i * 4 + 2] << 16),
                __uint_as_float((uint32_t)row_bf16[i * 4 + 3] << 16)
            );
        }
        const int packed = pack_f4_to_i8x4(v, sc);
        if (q8_aligned4) {
            reinterpret_cast<int*>(row_q8)[i] = packed;
        } else {
            const uint32_t u = (uint32_t)packed;
            row_q8[i * 4 + 0] = (int8_t)(u & 0xFFu);
            row_q8[i * 4 + 1] = (int8_t)((u >> 8) & 0xFFu);
            row_q8[i * 4 + 2] = (int8_t)((u >> 16) & 0xFFu);
            row_q8[i * 4 + 3] = (int8_t)((u >> 24) & 0xFFu);
        }
    }
}

// Q8_0 Int8 Router GEMV scores kernel (B = 1..=8, 4 warps/block -> 72 blocks = exact 3x24 SMs for 288 experts!
// Uses bank-conflict-free int4 SMEM + 2x-unrolled 128-bit LDG.E.128 + __dp4a directly on pre-quantized x_i8.)
template <int B, int K_TILE = (B <= 4 ? 4096 : 2048)>
__global__ void __launch_bounds__(128, (B <= 4) ? 4 : 3) router_gemv_scores_q8_kernel(
    const int8_t* __restrict__ router_q8,
    const float* __restrict__ router_scales,
    const float* __restrict__ router_bias,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    int num_experts,
    int hidden,
    float* __restrict__ out_scores, // [B, num_experts] = sigmoid(dot) + bias
    float* __restrict__ out_probs   // [B, num_experts] = sigmoid(dot)
) {
    __shared__ int4 s_x[B][K_TILE / 16]; // <= 16 KiB SMEM for all B=1..=8 (single tile at hidden=4096, B<=4!)

    const int tid = (int)threadIdx.x; // 0..127 (4 warps)
    const int wid = tid >> 5;         // 0..3
    const int lane = tid & 31;
    const int e = (int)blockIdx.x * 4 + wid;

    int acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0;

    const size_t x_tok_stride = (size_t)(hidden >> 2);
    const bool x_use_v4 = ((hidden & 15) == 0) && ((((uintptr_t)x_i8) & 15u) == 0u);
    const bool w_use_v4 = ((hidden & 15) == 0) && ((((uintptr_t)router_q8) & 15u) == 0u);

    for (int k_off = 0; k_off < hidden; k_off += K_TILE) {
        const int k_len = min(K_TILE, hidden - k_off);
        const int x_off = k_off >> 2;

        if (x_use_v4) {
            const int n_v4 = k_len >> 4;
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const int4* src = reinterpret_cast<const int4*>(
                    x_i8 + (size_t)t * x_tok_stride + x_off
                );
                for (int i = tid; i < n_v4; i += 128) {
                    s_x[t][i] = src[i];
                }
            }
        } else {
            const int n_i32 = k_len >> 2;
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const int* src = x_i8 + (size_t)t * x_tok_stride + x_off;
                int* dst = reinterpret_cast<int*>(s_x[t]);
                for (int i = tid; i < n_i32; i += 128) {
                    dst[i] = src[i];
                }
            }
        }
        __syncthreads();

        if (e < num_experts) {
            if (w_use_v4) {
                const int n_v4 = k_len >> 4;
                const int4* row_v4 = reinterpret_cast<const int4*>(
                    router_q8 + (size_t)e * hidden + k_off
                );
                int i = lane;
                for (; i + 32 < n_v4; i += 64) {
                    const int4 w0 = row_v4[i];
                    const int4 w1 = row_v4[i + 32];
                    #pragma unroll
                    for (int t = 0; t < B; ++t) {
                        const int4 x0 = s_x[t][i];
                        const int4 x1 = s_x[t][i + 32];
                        acc[t] = __dp4a(w0.x, x0.x, acc[t]);
                        acc[t] = __dp4a(w0.y, x0.y, acc[t]);
                        acc[t] = __dp4a(w0.z, x0.z, acc[t]);
                        acc[t] = __dp4a(w0.w, x0.w, acc[t]);
                        acc[t] = __dp4a(w1.x, x1.x, acc[t]);
                        acc[t] = __dp4a(w1.y, x1.y, acc[t]);
                        acc[t] = __dp4a(w1.z, x1.z, acc[t]);
                        acc[t] = __dp4a(w1.w, x1.w, acc[t]);
                    }
                }
                for (; i < n_v4; i += 32) {
                    const int4 w0 = row_v4[i];
                    #pragma unroll
                    for (int t = 0; t < B; ++t) {
                        const int4 x0 = s_x[t][i];
                        acc[t] = __dp4a(w0.x, x0.x, acc[t]);
                        acc[t] = __dp4a(w0.y, x0.y, acc[t]);
                        acc[t] = __dp4a(w0.z, x0.z, acc[t]);
                        acc[t] = __dp4a(w0.w, x0.w, acc[t]);
                    }
                }
            } else {
                const int n_i32 = k_len >> 2;
                const int8_t* row_i8 = router_q8 + (size_t)e * hidden + k_off;
                const bool w_aligned4 = ((((uintptr_t)row_i8) & 3u) == 0u);
                if (w_aligned4) {
                    const int* row_i32 = reinterpret_cast<const int*>(row_i8);
                    for (int i = lane; i < n_i32; i += 32) {
                        const int w = row_i32[i];
                        #pragma unroll
                        for (int t = 0; t < B; ++t) {
                            acc[t] = __dp4a(w, reinterpret_cast<const int*>(s_x[t])[i], acc[t]);
                        }
                    }
                } else {
                    for (int i = lane; i < n_i32; i += 32) {
                        const uint32_t b0 = (uint8_t)row_i8[i * 4 + 0];
                        const uint32_t b1 = (uint8_t)row_i8[i * 4 + 1];
                        const uint32_t b2 = (uint8_t)row_i8[i * 4 + 2];
                        const uint32_t b3 = (uint8_t)row_i8[i * 4 + 3];
                        const int w = (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                        #pragma unroll
                        for (int t = 0; t < B; ++t) {
                            acc[t] = __dp4a(w, reinterpret_cast<const int*>(s_x[t])[i], acc[t]);
                        }
                    }
                }
            }
        }
        if (k_off + K_TILE < hidden) {
            __syncthreads();
        }
    }

    if (e < num_experts) {
        const float w_sc = router_scales[e];
        const float bias = router_bias[e];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const int tot = warp_sum_i32(acc[t]);
            if (lane == 0) {
                const float dot = ((float)tot * w_sc) * x_inv_sc[t];
                const float prob = sigmoid_f(dot);
                out_probs[(size_t)t * num_experts + e] = prob;
                out_scores[(size_t)t * num_experts + e] = prob + bias;
            }
        }
    }
}

// Zero-scratch 1-block-per-token Q8_0 fallback router (supports num_experts <= 1024, 1 <= active_k <= 8)
__global__ void __launch_bounds__(512, 2) router_topk_singleblock_q8_kernel(
    const int8_t* __restrict__ router_q8,
    const float* __restrict__ router_scales,
    const float* __restrict__ router_bias,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    int num_experts,
    int hidden,
    int active_k,
    float routed_scaling,
    int* __restrict__ top8_ids,
    float* __restrict__ top8_wts
) {
    __shared__ int4 s_x_v4[HIDDEN / 16]; // 4 KiB (natively 16B-aligned)
    __shared__ float s_sc[1024];         // 4 KiB
    __shared__ float s_pr[1024];         // 4 KiB
    __shared__ int s_chosen_id[ROUTER_TOPK];
    __shared__ float s_chosen_prob[ROUTER_TOPK];

    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int hidden4 = hidden >> 2;
    const int* xb = x_i8 + (size_t)b * hidden4;
    const float xsc = x_inv_sc[b];
    const bool w_use_v4 = ((hidden & 15) == 0) && ((((uintptr_t)router_q8) & 15u) == 0u);

    if (hidden <= HIDDEN) {
        int* s_x = reinterpret_cast<int*>(s_x_v4);
        for (int i = tid; i < hidden4; i += 512) s_x[i] = xb[i];
        __syncthreads();

        for (int e = wid; e < num_experts; e += 16) {
            int acc = 0;
            if (w_use_v4) {
                const int n_v4 = hidden >> 4;
                const int4* row_v4 = reinterpret_cast<const int4*>(router_q8 + (size_t)e * hidden);
                for (int i = lane; i < n_v4; i += 32) {
                    const int4 wv = row_v4[i];
                    const int4 xv = s_x_v4[i];
                    acc = __dp4a(wv.x, xv.x, acc);
                    acc = __dp4a(wv.y, xv.y, acc);
                    acc = __dp4a(wv.z, xv.z, acc);
                    acc = __dp4a(wv.w, xv.w, acc);
                }
            } else {
                const int8_t* row_i8 = router_q8 + (size_t)e * hidden;
                const bool w_aligned4 = ((((uintptr_t)row_i8) & 3u) == 0u);
                if (w_aligned4) {
                    const int* row_i32 = reinterpret_cast<const int*>(row_i8);
                    for (int i = lane; i < hidden4; i += 32) {
                        acc = __dp4a(row_i32[i], s_x[i], acc);
                    }
                } else {
                    for (int i = lane; i < hidden4; i += 32) {
                        const uint32_t b0 = (uint8_t)row_i8[i * 4 + 0];
                        const uint32_t b1 = (uint8_t)row_i8[i * 4 + 1];
                        const uint32_t b2 = (uint8_t)row_i8[i * 4 + 2];
                        const uint32_t b3 = (uint8_t)row_i8[i * 4 + 3];
                        const int w = (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                        acc = __dp4a(w, s_x[i], acc);
                    }
                }
            }
            const int tot = warp_sum_i32(acc);
            if (lane == 0) {
                const float dot = ((float)tot * router_scales[e]) * xsc;
                const float prob = sigmoid_f(dot);
                s_pr[e] = prob;
                s_sc[e] = prob + router_bias[e];
            }
        }
    } else {
        const bool both_v4 = w_use_v4 && ((((uintptr_t)xb) & 15u) == 0u);
        for (int e = wid; e < num_experts; e += 16) {
            int acc = 0;
            if (both_v4) {
                const int n_v4 = hidden >> 4;
                const int4* row_v4 = reinterpret_cast<const int4*>(router_q8 + (size_t)e * hidden);
                const int4* x_v4 = reinterpret_cast<const int4*>(xb);
                for (int i = lane; i < n_v4; i += 32) {
                    const int4 wv = row_v4[i];
                    const int4 xv = x_v4[i];
                    acc = __dp4a(wv.x, xv.x, acc);
                    acc = __dp4a(wv.y, xv.y, acc);
                    acc = __dp4a(wv.z, xv.z, acc);
                    acc = __dp4a(wv.w, xv.w, acc);
                }
            } else {
                const int8_t* row_i8 = router_q8 + (size_t)e * hidden;
                const bool w_aligned4 = ((((uintptr_t)row_i8) & 3u) == 0u);
                if (w_aligned4) {
                    const int* row_i32 = reinterpret_cast<const int*>(row_i8);
                    for (int i = lane; i < hidden4; i += 32) {
                        acc = __dp4a(row_i32[i], xb[i], acc);
                    }
                } else {
                    for (int i = lane; i < hidden4; i += 32) {
                        const uint32_t b0 = (uint8_t)row_i8[i * 4 + 0];
                        const uint32_t b1 = (uint8_t)row_i8[i * 4 + 1];
                        const uint32_t b2 = (uint8_t)row_i8[i * 4 + 2];
                        const uint32_t b3 = (uint8_t)row_i8[i * 4 + 3];
                        const int w = (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                        acc = __dp4a(w, xb[i], acc);
                    }
                }
            }
            const int tot = warp_sum_i32(acc);
            if (lane == 0) {
                const float dot = ((float)tot * router_scales[e]) * xsc;
                const float prob = sigmoid_f(dot);
                s_pr[e] = prob;
                s_sc[e] = prob + router_bias[e];
            }
        }
    }
    __syncthreads();

    if (wid == 0) {
        const int eff_k = (active_k < 1) ? 1 : (active_k > ROUTER_TOPK ? ROUTER_TOPK : active_k);
        for (int k = 0; k < eff_k; ++k) {
            float best_v = NEG_MAX_F;
            int best_e = 0;
            for (int e = lane; e < num_experts; e += 32) {
                float v = s_sc[e];
                if (v > best_v || (v == best_v && e < best_e)) {
                    best_v = v;
                    best_e = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
                int oe = __shfl_down_sync(0xFFFFFFFFu, best_e, off);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            if (lane == 0) {
                s_chosen_id[k] = best_e;
                s_chosen_prob[k] = s_pr[best_e];
                s_sc[best_e] = NEG_MAX_F;
            }
            __syncwarp();
        }
        if (lane == 0) {
            float sum_p = 0.0f;
            for (int k = 0; k < eff_k; ++k) sum_p += s_chosen_prob[k];
            const float inv = __fdiv_rn(routed_scaling, fmaxf(sum_p, 1e-12f));
            int* ids_out = top8_ids + (size_t)b * ROUTER_TOPK;
            float* wts_out = top8_wts + (size_t)b * ROUTER_TOPK;
            for (int k = 0; k < eff_k; ++k) {
                ids_out[k] = s_chosen_id[k];
                wts_out[k] = s_chosen_prob[k] * inv;
            }
            for (int k = eff_k; k < ROUTER_TOPK; ++k) {
                ids_out[k] = 0;
                wts_out[k] = 0.0f;
            }
        }
    }
}

// ============================================================================
// 8. Zero-Sync GPU Auxiliary Kernels:
//    - Exact 12-Stage FWHT (H = 4096, 1/64) + Int8 Quant / Inv-WHT + Add
//    - 4-Stream Mean Reduction + RMSNorm(4096)
//    - Vectorized Residual Add (`vec_add_f32`)
//    - Exact Argmax + Softmax Confidence (`argmax_conf_f32`)
//    - Exact 3-Pass Radix Top-K (`k <= 64`, zero scratch, deterministic tie-break)
//    - Race-Free Repetition Penalty (`apply_rep_penalty`, SMEM bitset dedup)
// ============================================================================

__device__ __forceinline__ void wht_128_warp_stage(
    float& v0, float& v1, float& v2, float& v3, int lane
) {
    // Stage 0 (h = 1) & Stage 1 (h = 2) in registers
    const float t0 = v0 + v1;
    const float t1 = v0 - v1;
    const float t2 = v2 + v3;
    const float t3 = v2 - v3;
    v0 = t0 + t2;
    v2 = t0 - t2;
    v1 = t1 + t3;
    v3 = t1 - t3;

    // Stages 2..6 (h = 4, 8, 16, 32, 64) via warp XOR butterfly
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        const float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        const float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        const bool hi = (lane & mask) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
}

__device__ __forceinline__ void wht_32_cross_stage(
    float& w0, float& w1, float& w2, float& w3, int p
) {
    // Stage 7 (h = 128) & Stage 8 (h = 256) in registers
    const float t0 = w0 + w1;
    const float t1 = w0 - w1;
    const float t2 = w2 + w3;
    const float t3 = w2 - w3;
    w0 = t0 + t2;
    w2 = t0 - t2;
    w1 = t1 + t3;
    w3 = t1 - t3;

    // Stage 9 (h = 512, mask = 1), Stage 10 (h = 1024, mask = 2), Stage 11 (h = 2048, mask = 4)
    #pragma unroll
    for (int mask = 1; mask <= 4; mask <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, w0, mask);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, w1, mask);
        const float o2 = __shfl_xor_sync(0xFFFFFFFFu, w2, mask);
        const float o3 = __shfl_xor_sync(0xFFFFFFFFu, w3, mask);
        const bool hi = (p & mask) != 0;
        w0 = hi ? (o0 - w0) : (w0 + o0);
        w1 = hi ? (o1 - w1) : (w1 + o1);
        w2 = hi ? (o2 - w2) : (w2 + o2);
        w3 = hi ? (o3 - w3) : (w3 + o3);
    }

    w0 *= INV_SQRT_4096;
    w1 *= INV_SQRT_4096;
    w2 *= INV_SQRT_4096;
    w3 *= INV_SQRT_4096;
}

// 1024-thread block per token: exact 12-stage FWHT (1/64) + max-abs + packed i8x4 quant.
// Stride 129 -> ((4*p + r)*129 + c) % 32 is a bijection across all 32 banks in Phase 2 (0 conflicts!).
__global__ void __launch_bounds__(1024, 1) wht_quant_4096_kernel(
    const float* __restrict__ d_x,
    const float* __restrict__ d_signs_in,
    int* __restrict__ d_x_i8,
    float* __restrict__ d_x_inv_sc
) {
    __shared__ float s_wht[32][129]; // 16,512 B (zero bank conflicts in Phase 2!)
    __shared__ float s_wmax[32];
    __shared__ float s_sc;

    const int b    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x; // 0..1023 (32 warps)
    const int wid  = tid >> 5;         // 0..31
    const int lane = tid & 31;         // 0..31

    const float4 xv = reinterpret_cast<const float4*>(d_x + (size_t)b * HIDDEN)[tid];
    float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
    if (d_signs_in != nullptr) {
        const float4 sg = reinterpret_cast<const float4*>(d_signs_in)[tid];
        v0 *= sg.x;
        v1 *= sg.y;
        v2 *= sg.z;
        v3 *= sg.w;
    }

    wht_128_warp_stage(v0, v1, v2, v3, lane);

    s_wht[wid][4 * lane + 0] = v0;
    s_wht[wid][4 * lane + 1] = v1;
    s_wht[wid][4 * lane + 2] = v2;
    s_wht[wid][4 * lane + 3] = v3;
    __syncthreads();

    // Bijection: c in 0..127, p in 0..7 (all 8 p for a given c reside in the SAME warp!)
    const int c = tid >> 3;
    const int p = tid & 7;
    float w0 = s_wht[4 * p + 0][c];
    float w1 = s_wht[4 * p + 1][c];
    float w2 = s_wht[4 * p + 2][c];
    float w3 = s_wht[4 * p + 3][c];

    wht_32_cross_stage(w0, w1, w2, w3, p);

    float lm = fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3)));
    lm = warp_max_f32(lm);
    if (lane == 0) s_wmax[wid] = lm;

    s_wht[4 * p + 0][c] = w0;
    s_wht[4 * p + 1][c] = w1;
    s_wht[4 * p + 2][c] = w2;
    s_wht[4 * p + 3][c] = w3;
    __syncthreads();

    if (wid == 0) {
        float m = warp_max_f32(s_wmax[lane]);
        if (lane == 0) {
            m = fmaxf(m, 1e-12f);
            d_x_inv_sc[b] = m / 127.0f;
            s_sc = 127.0f / m;
        }
    }
    __syncthreads();

    const float sc = s_sc;
    float4 qv;
    qv.x = s_wht[wid][4 * lane + 0];
    qv.y = s_wht[wid][4 * lane + 1];
    qv.z = s_wht[wid][4 * lane + 2];
    qv.w = s_wht[wid][4 * lane + 3];
    d_x_i8[(size_t)b * (HIDDEN / 4) + tid] = pack_f4_to_i8x4(qv, sc);
}

struct VramScale8 {
    float s[MAX_BATCH];
};

// 1024-thread block per token: (vram_sc[b] * d_vram_y_rot + d_cpu_y_rot) -> FWHT(4096) * 1/64 * signs_out + sh_out -> d_h_out
__global__ void __launch_bounds__(1024, 1) inv_wht_add_4096_kernel(
    const float* __restrict__ d_vram_y_rot,
    const float* __restrict__ d_cpu_y_rot,
    const float* __restrict__ d_signs_out,
    const float* __restrict__ d_sh_out,
    VramScale8 vram_sc,
    float* __restrict__ d_h_out
) {
    __shared__ float s_wht[32][129];

    const int b    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x; // 0..1023
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const size_t tok_off = (size_t)b * HIDDEN;

    float4 yv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (d_vram_y_rot != nullptr) {
        const float vs = (b < MAX_BATCH) ? vram_sc.s[b] : 1.0f;
        const float4 vr = reinterpret_cast<const float4*>(d_vram_y_rot + tok_off)[tid];
        yv.x = __fmaf_rn(vr.x, vs, yv.x);
        yv.y = __fmaf_rn(vr.y, vs, yv.y);
        yv.z = __fmaf_rn(vr.z, vs, yv.z);
        yv.w = __fmaf_rn(vr.w, vs, yv.w);
    }
    if (d_cpu_y_rot != nullptr) {
        const float4 cr = reinterpret_cast<const float4*>(d_cpu_y_rot + tok_off)[tid];
        yv.x += cr.x; yv.y += cr.y; yv.z += cr.z; yv.w += cr.w;
    }

    float v0 = yv.x, v1 = yv.y, v2 = yv.z, v3 = yv.w;
    wht_128_warp_stage(v0, v1, v2, v3, lane);

    s_wht[wid][4 * lane + 0] = v0;
    s_wht[wid][4 * lane + 1] = v1;
    s_wht[wid][4 * lane + 2] = v2;
    s_wht[wid][4 * lane + 3] = v3;
    __syncthreads();

    const int c = tid >> 3;
    const int p = tid & 7;
    float w0 = s_wht[4 * p + 0][c];
    float w1 = s_wht[4 * p + 1][c];
    float w2 = s_wht[4 * p + 2][c];
    float w3 = s_wht[4 * p + 3][c];

    wht_32_cross_stage(w0, w1, w2, w3, p);

    s_wht[4 * p + 0][c] = w0;
    s_wht[4 * p + 1][c] = w1;
    s_wht[4 * p + 2][c] = w2;
    s_wht[4 * p + 3][c] = w3;
    __syncthreads();

    float4 o;
    o.x = s_wht[wid][4 * lane + 0];
    o.y = s_wht[wid][4 * lane + 1];
    o.z = s_wht[wid][4 * lane + 2];
    o.w = s_wht[wid][4 * lane + 3];

    if (d_signs_out != nullptr) {
        const float4 sg = reinterpret_cast<const float4*>(d_signs_out)[tid];
        o.x *= sg.x; o.y *= sg.y; o.z *= sg.z; o.w *= sg.w;
    }
    if (d_sh_out != nullptr) {
        const float4 sh = reinterpret_cast<const float4*>(d_sh_out + tok_off)[tid];
        o.x += sh.x; o.y += sh.y; o.z += sh.z; o.w += sh.w;
    }
    reinterpret_cast<float4*>(d_h_out + tok_off)[tid] = o;
}

// Fused 4-stream mean reduction (`0.25 * (s0+s1+s2+s3)`) + final RMSNorm(4096)
__global__ void __launch_bounds__(256, 4) reduce_4stream_rmsnorm_kernel(
    const float* __restrict__ d_x4,           // [batch, 16384]
    const float* __restrict__ d_final_norm_w, // [4096]
    float eps,
    float* __restrict__ d_out_normed          // [batch, 4096]
) {
    __shared__ double s_w[8];
    __shared__ float s_inv;

    const int b    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x; // 0..255 (8 warps, 4 float4s/thread = 1024 float4s = 4096 floats)
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float4* x4 = reinterpret_cast<const float4*>(d_x4 + (size_t)b * HC_DIM);
    const float4* w4 = reinterpret_cast<const float4*>(d_final_norm_w);
    float4* o4 = reinterpret_cast<float4*>(d_out_normed + (size_t)b * HIDDEN);

    float4 mv[4];
    float ss_f = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        const float4 s0 = x4[0 * (HIDDEN / 4) + idx];
        const float4 s1 = x4[1 * (HIDDEN / 4) + idx];
        const float4 s2 = x4[2 * (HIDDEN / 4) + idx];
        const float4 s3 = x4[3 * (HIDDEN / 4) + idx];
        float4 m;
        m.x = 0.25f * ((s0.x + s1.x) + (s2.x + s3.x));
        m.y = 0.25f * ((s0.y + s1.y) + (s2.y + s3.y));
        m.z = 0.25f * ((s0.z + s1.z) + (s2.z + s3.z));
        m.w = 0.25f * ((s0.w + s1.w) + (s2.w + s3.w));
        mv[i] = m;
        ss_f = __fmaf_rn(m.x, m.x, ss_f);
        ss_f = __fmaf_rn(m.y, m.y, ss_f);
        ss_f = __fmaf_rn(m.z, m.z, ss_f);
        ss_f = __fmaf_rn(m.w, m.w, ss_f);
    }

    const double ss = warp_sum_f64((double)ss_f);
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        s_inv = (float)(1.0 / sqrt(tot / (double)HIDDEN + (double)eps));
    }
    __syncthreads();

    const float inv = s_inv;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        const float4 wv = w4[idx];
        float4 y;
        y.x = mv[i].x * inv * wv.x;
        y.y = mv[i].y * inv * wv.y;
        y.z = mv[i].z * inv * wv.z;
        y.w = mv[i].w * inv * wv.w;
        o4[idx] = y;
    }
}

// Vectorized float4 / scalar residual addition (safe for in-place aliasing d_out == d_a or d_b)
__global__ void vec_add_f32_v4_kernel(
    const float* d_a,
    const float* d_b,
    int n,
    float* d_out
) {
    const int n4 = n >> 2;
    const int i4 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i4 < n4) {
        const float4 a = reinterpret_cast<const float4*>(d_a)[i4];
        const float4 b = reinterpret_cast<const float4*>(d_b)[i4];
        reinterpret_cast<float4*>(d_out)[i4] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    if (i4 == 0) {
        for (int i = n4 << 2; i < n; ++i) {
            d_out[i] = d_a[i] + d_b[i];
        }
    }
}

__global__ void vec_add_f32_scalar_kernel(
    const float* d_a,
    const float* d_b,
    int n,
    float* d_out
) {
    const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < n) {
        d_out[i] = d_a[i] + d_b[i];
    }
}

__device__ __forceinline__ void argmax_step_f32(
    float& best_v, int& best_i, float v, int idx
) {
    if (v > best_v || (v == best_v && idx < best_i)) {
        best_v = v;
        best_i = idx;
    }
}

// Deterministic argmax + optional exact softmax confidence (`prob = 1 / sum_j exp(logit[j] - max_logit)`)
__global__ void __launch_bounds__(1024, 1) argmax_conf_f32_kernel(
    const float* __restrict__ d_logits, // [batch, vocab_size]
    int vocab_size,
    int* __restrict__ d_out_id,         // [batch]
    float* __restrict__ d_out_prob      // [batch] (nullable)
) {
    __shared__ float s_val[32];
    __shared__ int   s_idx[32];
    __shared__ float s_max;

    const int b    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x; // 0..1023 (32 warps)
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* row = d_logits + (size_t)b * (size_t)vocab_size;
    const bool aligned16 = ((((uintptr_t)row) & 15u) == 0u);
    float best_v = -INFINITY;
    int   best_i = vocab_size;

    if (aligned16) {
        const int n4 = vocab_size >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        #pragma unroll 4
        for (int i4 = tid; i4 < n4; i4 += 1024) {
            const float4 v = row4[i4];
            const int base = i4 << 2;
            argmax_step_f32(best_v, best_i, v.x, base + 0);
            argmax_step_f32(best_v, best_i, v.y, base + 1);
            argmax_step_f32(best_v, best_i, v.z, base + 2);
            argmax_step_f32(best_v, best_i, v.w, base + 3);
        }
        const int tail = (n4 << 2) + tid;
        if (tail < vocab_size) {
            argmax_step_f32(best_v, best_i, row[tail], tail);
        }
    } else {
        #pragma unroll 4
        for (int i = tid; i < vocab_size; i += 1024) {
            argmax_step_f32(best_v, best_i, row[i], i);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        const int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        argmax_step_f32(best_v, best_i, ov, oi);
    }
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        best_v = s_val[lane];
        best_i = s_idx[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            const int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            argmax_step_f32(best_v, best_i, ov, oi);
        }
        if (lane == 0) {
            d_out_id[b] = (best_i < vocab_size) ? best_i : 0;
            s_max = best_v;
        }
    }
    if (d_out_prob == nullptr) return;
    __syncthreads();

    // Pass 2 (hits 32 MB L2 cache -> < 1 us!): compute exact softmax denominator
    const float max_v = s_max;
    float sum_e = 0.0f;
    if (aligned16) {
        const int n4 = vocab_size >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        #pragma unroll 4
        for (int i4 = tid; i4 < n4; i4 += 1024) {
            const float4 v = row4[i4];
            sum_e += expf(v.x - max_v);
            sum_e += expf(v.y - max_v);
            sum_e += expf(v.z - max_v);
            sum_e += expf(v.w - max_v);
        }
        const int tail = (n4 << 2) + tid;
        if (tail < vocab_size) {
            sum_e += expf(row[tail] - max_v);
        }
    } else {
        #pragma unroll 4
        for (int i = tid; i < vocab_size; i += 1024) {
            sum_e += expf(row[i] - max_v);
        }
    }

    sum_e = warp_sum_f32(sum_e);
    if (lane == 0) s_val[wid] = sum_e;
    __syncthreads();

    if (wid == 0) {
        float tot = warp_sum_f32(s_val[lane]);
        if (lane == 0) {
            d_out_prob[b] = __fdiv_rn(1.0f, fmaxf(tot, 1.0f));
        }
    }
}

// Exact 3-pass radix Top-K (k <= 64) over [batch, vocab_size], zero external scratch,
// deterministic descending value order + ascending token-id tie-break.
__global__ void __launch_bounds__(1024, 1) topk_f32_kernel(
    const float* __restrict__ d_logits, // [batch, vocab_size]
    int vocab_size,
    int k,                              // 1..=64
    int* __restrict__ d_out_ids,        // [batch, k]
    float* __restrict__ d_out_vals      // [batch, k]
) {
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_wsum[32];
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int      s_remaining;
    __shared__ int      s_out_cnt;
    __shared__ int      s_ids[64];
    __shared__ float    s_vals[64];
    __shared__ uint32_t s_keys[64];

    const int b    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x; // 0..1023
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const float* row = d_logits + (size_t)b * (size_t)vocab_size;

    if (tid == 0) {
        s_prefix_val  = 0u;
        s_prefix_mask = 0u;
        s_remaining   = k;
        s_out_cnt     = 0;
    }
    __syncthreads();

    const int shifts[3] = {21, 10, 0};
    const int nbins[3]  = {2048, 2048, 1024};

    #pragma unroll
    for (int stage = 0; stage < 3; ++stage) {
        const int shift = shifts[stage];
        const int nb    = nbins[stage];
        const uint32_t bmask = (uint32_t)(nb - 1);
        const uint32_t pval  = s_prefix_val;
        const uint32_t pmask = s_prefix_mask;

        s_hist[tid] = 0u;
        if (nb == 2048) s_hist[tid + 1024] = 0u;
        __syncthreads();

        for (int i = tid; i < vocab_size; i += 1024) {
            const uint32_t key = f32_to_ordered_u32(row[i]);
            if ((key & pmask) == pval) {
                atomicAdd(&s_hist[(key >> shift) & bmask], 1u);
            }
        }
        __syncthreads();

        const int bpw = nb >> 5; // 64 or 32
        const int high_base = nb - 1 - wid * bpw;
        uint32_t wcnt = s_hist[high_base - lane];
        if (bpw == 64) {
            wcnt += s_hist[high_base - 32 - lane];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wcnt += __shfl_down_sync(0xFFFFFFFFu, wcnt, off);
        }
        if (lane == 0) s_wsum[wid] = wcnt;
        __syncthreads();

        if (tid == 0) {
            int rem = s_remaining;
            int acc = 0;
            int tw = 31;
            for (int w = 0; w < 32; ++w) {
                int wc = (int)s_wsum[w];
                if (acc + wc >= rem) {
                    tw = w;
                    break;
                }
                acc += wc;
            }
            const int hi_b = nb - 1 - tw * bpw;
            int cut_bin = 0;
            for (int d = 0; d < bpw; ++d) {
                const int bin = hi_b - d;
                const int c = (int)s_hist[bin];
                if (acc + c >= rem) {
                    cut_bin = bin;
                    break;
                }
                acc += c;
            }
            s_remaining   = rem - acc;
            s_prefix_val  = pval | ((uint32_t)cut_bin << shift);
            s_prefix_mask = pmask | (bmask << shift);
        }
        __syncthreads();
    }

    const uint32_t kth_key = s_prefix_val;

    // Collect strictly greater elements (`key > kth_key`), guaranteed < k
    for (int i = tid; i < vocab_size; i += 1024) {
        const float v = row[i];
        const uint32_t key = f32_to_ordered_u32(v);
        if (key > kth_key) {
            const int pos = atomicAdd(&s_out_cnt, 1);
            if (pos < k) {
                s_ids[pos]  = i;
                s_vals[pos] = v;
                s_keys[pos] = key;
            }
        }
    }
    __syncthreads();

    // Fill remaining slots with `key == kth_key` in strict ascending index order
    for (int base = 0; base < vocab_size; base += 1024) {
        const int cur_cnt = s_out_cnt;
        if (cur_cnt >= k) break;
        const int idx = base + tid;
        const float v = (idx < vocab_size) ? row[idx] : 0.0f;
        const bool eq = (idx < vocab_size) && (f32_to_ordered_u32(v) == kth_key);
        if (__syncthreads_or(eq ? 1 : 0) == 0) {
            continue;
        }
        const uint32_t m = __ballot_sync(0xFFFFFFFFu, eq);
        if (lane == 0) s_wsum[wid] = (uint32_t)__popc(m);
        __syncthreads();

        if (wid == 0) {
            uint32_t wc = s_wsum[lane];
            uint32_t inc = wc;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
                if (lane >= off) inc += n;
            }
            s_wsum[lane] = inc - wc;
            if (lane == 31) {
                int next_cnt = cur_cnt + (int)inc;
                s_out_cnt = (next_cnt > k) ? k : next_cnt;
            }
        }
        __syncthreads();

        if (eq) {
            const int pos = cur_cnt + (int)s_wsum[wid] + __popc(m & ((1u << lane) - 1u));
            if (pos < k) {
                s_ids[pos]  = idx;
                s_vals[pos] = v;
                s_keys[pos] = kth_key;
            }
        }
        __syncthreads();
    }

    // Exact parallel rank sort of k <= 64 elements descending by (key, -id)
    if (tid < k) {
        const uint32_t my_key = s_keys[tid];
        const int my_id = s_ids[tid];
        const float my_val = s_vals[tid];
        int rank = 0;
        for (int j = 0; j < k; ++j) {
            const uint32_t ok = s_keys[j];
            if (ok > my_key || (ok == my_key && s_ids[j] < my_id)) {
                ++rank;
            }
        }
        d_out_ids[(size_t)b * k + rank]  = my_id;
        d_out_vals[(size_t)b * k + rank] = my_val;
    }
}

// Race-free Keskar/HuggingFace repetition penalty (SMEM bitset dedup for vocab_size <= 196,608)
static constexpr int REP_PEN_MAX_BITSET_WORDS = 6144; // 196,608 tokens (24 KB SMEM)

__global__ void __launch_bounds__(256, 2) apply_rep_penalty_bitset_kernel(
    float* __restrict__ d_logits,     // [batch, vocab_size]
    int vocab_size,
    const int* __restrict__ d_seen_ids,
    int n_seen,
    float rep_pen,
    float inv_pen
) {
    __shared__ uint32_t s_seen[REP_PEN_MAX_BITSET_WORDS];

    const int b   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int n_words = (vocab_size + 31) >> 5;

    for (int w = tid; w < n_words; w += 256) {
        s_seen[w] = 0u;
    }
    __syncthreads();

    for (int i = tid; i < n_seen; i += 256) {
        const int tok = d_seen_ids[i];
        if (tok >= 0 && tok < vocab_size) {
            atomicOr(&s_seen[tok >> 5], 1u << (tok & 31));
        }
    }
    __syncthreads();

    float* row = d_logits + (size_t)b * (size_t)vocab_size;
    for (int w = tid; w < n_words; w += 256) {
        uint32_t mask = s_seen[w];
        while (mask != 0u) {
            const int bit = __ffs((int)mask) - 1;
            mask &= (mask - 1u);
            const int tok = (w << 5) + bit;
            const float v = row[tok];
            row[tok] = (v > 0.0f) ? (v * inv_pen) : (v * rep_pen);
        }
    }
}

// Fallback race-free repetition penalty for arbitrary vocab_size > 196,608
__global__ void apply_rep_penalty_general_kernel(
    float* __restrict__ d_logits,
    int vocab_size,
    const int* __restrict__ d_seen_ids,
    int n_seen,
    float rep_pen,
    float inv_pen
) {
    const int b = (int)blockIdx.y;
    const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= n_seen) return;
    const int tok = d_seen_ids[i];
    if (tok < 0 || tok >= vocab_size) return;
    // Only the first occurrence of `tok` modifies `d_logits` -> zero data race, penalized once!
    for (int j = 0; j < i; ++j) {
        if (d_seen_ids[j] == tok) return;
    }
    float* row = d_logits + (size_t)b * (size_t)vocab_size;
    const float v = row[tok];
    row[tok] = (v > 0.0f) ? (v * inv_pen) : (v * rep_pen);
}

// ============================================================================
// C FFI Launch Wrappers (extern "C")
// ============================================================================

static inline cudaStream_t to_stream(void* s) {
    return reinterpret_cast<cudaStream_t>(s);
}

extern "C" {

int flact_gpu_mhc_coeffs_and_premix(
    const float* d_x,
    const float* d_fn_w,
    const float* d_base,
    const float* d_scale,
    int batch,
    float eps,
    int sinkhorn_iters,
    float* d_h_in,
    MhcCoeffsC* d_coeffs_out,
    void* stream
) {
    if (batch < 1 || batch > MAX_BATCH || sinkhorn_iters < 0) return -1;
    if (d_x == nullptr || d_fn_w == nullptr || d_base == nullptr ||
        d_scale == nullptr || d_h_in == nullptr || d_coeffs_out == nullptr) {
        return -1;
    }
    cudaStream_t st = to_stream(stream);
    dim3 grid(3, 32);
    #define LAUNCH_MHC_F32(BVAL) \
        mhc_gemv_f32_split_kernel<BVAL><<<grid, 256, 0, st>>>(d_x, d_fn_w, d_h_in)
    switch (batch) {
        case 1: LAUNCH_MHC_F32(1); break;
        case 2: LAUNCH_MHC_F32(2); break;
        case 3: LAUNCH_MHC_F32(3); break;
        case 4: LAUNCH_MHC_F32(4); break;
        case 5: LAUNCH_MHC_F32(5); break;
        case 6: LAUNCH_MHC_F32(6); break;
        case 7: LAUNCH_MHC_F32(7); break;
        case 8: LAUNCH_MHC_F32(8); break;
        default: return -1;
    }
    #undef LAUNCH_MHC_F32
    mhc_sinkhorn_and_premix_from_partials_kernel<<<batch, 256, 0, st>>>(
        d_x, d_base, d_scale, eps, sinkhorn_iters, d_h_in, d_coeffs_out
    );
    return (int)cudaGetLastError();
}

int flact_gpu_mhc_coeffs_and_premix_bf16(
    const float* d_x,
    const uint16_t* d_fn_w_bf16,
    const float* d_base,
    const float* d_scale,
    int batch,
    float eps,
    int sinkhorn_iters,
    float* d_h_in,
    MhcCoeffsC* d_coeffs_out,
    void* stream
) {
    if (batch < 1 || batch > MAX_BATCH || sinkhorn_iters < 0) return -1;
    if (d_x == nullptr || d_fn_w_bf16 == nullptr || d_base == nullptr ||
        d_scale == nullptr || d_h_in == nullptr || d_coeffs_out == nullptr) {
        return -1;
    }
    cudaStream_t st = to_stream(stream);
    dim3 grid(3, 32);
    #define LAUNCH_MHC_BF16(BVAL) \
        mhc_gemv_bf16_split_kernel<BVAL><<<grid, 256, 0, st>>>(d_x, d_fn_w_bf16, d_h_in)
    switch (batch) {
        case 1: LAUNCH_MHC_BF16(1); break;
        case 2: LAUNCH_MHC_BF16(2); break;
        case 3: LAUNCH_MHC_BF16(3); break;
        case 4: LAUNCH_MHC_BF16(4); break;
        case 5: LAUNCH_MHC_BF16(5); break;
        case 6: LAUNCH_MHC_BF16(6); break;
        case 7: LAUNCH_MHC_BF16(7); break;
        case 8: LAUNCH_MHC_BF16(8); break;
        default: return -1;
    }
    #undef LAUNCH_MHC_BF16
    mhc_sinkhorn_and_premix_from_partials_kernel<<<batch, 256, 0, st>>>(
        d_x, d_base, d_scale, eps, sinkhorn_iters, d_h_in, d_coeffs_out
    );
    return (int)cudaGetLastError();
}

int flact_gpu_mhc_premix_rmsnorm_quant_i8(
    const float* d_x,
    const float* d_fn_w,
    const float* d_base,
    const float* d_scale,
    int batch,
    float hc_eps,
    int sinkhorn_iters,
    float* d_partials_scratch,
    MhcCoeffsC* d_coeffs_out,
    const float* d_norm_w,
    float rms_eps,
    float* d_norm_out,
    int* d_x_i8,
    float* d_x_inv_sc,
    void* stream
) {
    if (batch < 1 || batch > MAX_BATCH || sinkhorn_iters < 0) return -1;
    if (d_x == nullptr || d_fn_w == nullptr || d_base == nullptr || d_scale == nullptr ||
        d_partials_scratch == nullptr || d_coeffs_out == nullptr ||
        d_norm_w == nullptr || d_x_i8 == nullptr || d_x_inv_sc == nullptr) {
        return -1;
    }
    cudaStream_t st = to_stream(stream);
    dim3 grid(3, 32);
    #define LAUNCH_MHC_F32_FUSED(BVAL) \
        mhc_gemv_f32_split_kernel<BVAL><<<grid, 256, 0, st>>>(d_x, d_fn_w, d_partials_scratch)
    switch (batch) {
        case 1: LAUNCH_MHC_F32_FUSED(1); break;
        case 2: LAUNCH_MHC_F32_FUSED(2); break;
        case 3: LAUNCH_MHC_F32_FUSED(3); break;
        case 4: LAUNCH_MHC_F32_FUSED(4); break;
        case 5: LAUNCH_MHC_F32_FUSED(5); break;
        case 6: LAUNCH_MHC_F32_FUSED(6); break;
        case 7: LAUNCH_MHC_F32_FUSED(7); break;
        case 8: LAUNCH_MHC_F32_FUSED(8); break;
        default: return -1;
    }
    #undef LAUNCH_MHC_F32_FUSED
    mhc_sinkhorn_premix_rmsnorm_quant_i8_from_partials_kernel<<<batch, 256, 0, st>>>(
        d_x, d_base, d_scale, hc_eps, sinkhorn_iters,
        d_partials_scratch, d_coeffs_out,
        d_norm_w, rms_eps, d_norm_out, d_x_i8, d_x_inv_sc
    );
    return (int)cudaGetLastError();
}

int flact_gpu_mhc_premix_rmsnorm_quant_i8_bf16(
    const float* d_x,
    const uint16_t* d_fn_w_bf16,
    const float* d_base,
    const float* d_scale,
    int batch,
    float hc_eps,
    int sinkhorn_iters,
    float* d_partials_scratch,
    MhcCoeffsC* d_coeffs_out,
    const float* d_norm_w,
    float rms_eps,
    float* d_norm_out,
    int* d_x_i8,
    float* d_x_inv_sc,
    void* stream
) {
    if (batch < 1 || batch > MAX_BATCH || sinkhorn_iters < 0) return -1;
    if (d_x == nullptr || d_fn_w_bf16 == nullptr || d_base == nullptr || d_scale == nullptr ||
        d_partials_scratch == nullptr || d_coeffs_out == nullptr ||
        d_norm_w == nullptr || d_x_i8 == nullptr || d_x_inv_sc == nullptr) {
        return -1;
    }
    cudaStream_t st = to_stream(stream);
    dim3 grid(3, 32);
    #define LAUNCH_MHC_BF16_FUSED(BVAL) \
        mhc_gemv_bf16_split_kernel<BVAL><<<grid, 256, 0, st>>>(d_x, d_fn_w_bf16, d_partials_scratch)
    switch (batch) {
        case 1: LAUNCH_MHC_BF16_FUSED(1); break;
        case 2: LAUNCH_MHC_BF16_FUSED(2); break;
        case 3: LAUNCH_MHC_BF16_FUSED(3); break;
        case 4: LAUNCH_MHC_BF16_FUSED(4); break;
        case 5: LAUNCH_MHC_BF16_FUSED(5); break;
        case 6: LAUNCH_MHC_BF16_FUSED(6); break;
        case 7: LAUNCH_MHC_BF16_FUSED(7); break;
        case 8: LAUNCH_MHC_BF16_FUSED(8); break;
        default: return -1;
    }
    #undef LAUNCH_MHC_BF16_FUSED
    mhc_sinkhorn_premix_rmsnorm_quant_i8_from_partials_kernel<<<batch, 256, 0, st>>>(
        d_x, d_base, d_scale, hc_eps, sinkhorn_iters,
        d_partials_scratch, d_coeffs_out,
        d_norm_w, rms_eps, d_norm_out, d_x_i8, d_x_inv_sc
    );
    return (int)cudaGetLastError();
}

int flact_gpu_mhc_postmix(
    const MhcCoeffsC* d_coeffs,
    const float* d_x,
    const float* d_h_out,
    int batch,
    float* d_x_next,
    void* stream
) {
    if (batch < 1 || batch > MAX_BATCH) return -1;
    dim3 grid(32, batch); // 32 * 32 = 1024 float4s = 4096 floats (fills all 24 SMs even at B=1!)
    mhc_postmix_kernel<<<grid, 32, 0, to_stream(stream)>>>(
        d_coeffs, d_x, d_h_out, d_x_next
    );
    return (int)cudaGetLastError();
}

int flact_gpu_rmsnorm(
    const float* d_x,
    const float* d_weight,
    int N,
    int batch,
    float eps,
    float* d_out,
    void* stream
) {
    if (N <= 0 || batch < 1) return -1;
    cudaStream_t st = to_stream(stream);
    if (N == HIDDEN) {
        rmsnorm_fixed_v4_kernel<HIDDEN, 256><<<batch, 256, 0, st>>>(d_x, d_weight, eps, d_out);
    } else if (N == MLA_Q_LORA) {
        rmsnorm_fixed_v4_kernel<MLA_Q_LORA, 256><<<batch, 256, 0, st>>>(d_x, d_weight, eps, d_out);
    } else if (N == MLA_KV_LORA) {
        rmsnorm_fixed_v4_kernel<MLA_KV_LORA, 128><<<batch, 128, 0, st>>>(d_x, d_weight, eps, d_out);
    } else if (N == KDA_HEAD_DIM) {
        rmsnorm_fixed_v4_kernel<KDA_HEAD_DIM, 32><<<batch, 32, 0, st>>>(d_x, d_weight, eps, d_out);
    } else {
        rmsnorm_general_kernel<<<batch, 256, 0, st>>>(d_x, d_weight, N, eps, d_out);
    }
    return (int)cudaGetLastError();
}

int flact_gpu_rmsnorm_quant_i8(
    const float* d_x,
    const float* d_weight,
    int N,
    int batch,
    float eps,
    float* d_norm_out,
    int* d_x_i8,
    float* d_x_inv_sc,
    void* stream
) {
    if (d_x == nullptr || d_weight == nullptr || d_x_i8 == nullptr || d_x_inv_sc == nullptr) {
        return -1;
    }
    if (N <= 0 || (N & 3) != 0 || batch < 1) return -1;
    cudaStream_t st = to_stream(stream);
    if (N == HIDDEN) {
        rmsnorm_quant_i8_fixed_v4_kernel<HIDDEN, 256><<<batch, 256, 0, st>>>(
            d_x, d_weight, eps, d_norm_out, d_x_i8, d_x_inv_sc
        );
    } else if (N == MLA_Q_LORA) {
        rmsnorm_quant_i8_fixed_v4_kernel<MLA_Q_LORA, 128><<<batch, 128, 0, st>>>(
            d_x, d_weight, eps, d_norm_out, d_x_i8, d_x_inv_sc
        );
    } else if (N == MLA_KV_LORA) {
        rmsnorm_quant_i8_fixed_v4_kernel<MLA_KV_LORA, 128><<<batch, 128, 0, st>>>(
            d_x, d_weight, eps, d_norm_out, d_x_i8, d_x_inv_sc
        );
    } else if (N == KDA_HEAD_DIM) {
        rmsnorm_quant_i8_fixed_v4_kernel<KDA_HEAD_DIM, 32><<<batch, 32, 0, st>>>(
            d_x, d_weight, eps, d_norm_out, d_x_i8, d_x_inv_sc
        );
    } else {
        rmsnorm_quant_i8_general_kernel<<<batch, 256, 0, st>>>(
            d_x, d_weight, N, eps, d_norm_out, d_x_i8, d_x_inv_sc
        );
    }
    return (int)cudaGetLastError();
}

int flact_gpu_layernorm_128(
    const float* d_x,
    const float* d_weight,
    const float* d_bias,
    int batch,
    float eps,
    float* d_out,
    void* stream
) {
    if (batch < 1) return -1;
    layernorm_128_kernel<<<batch, 32, 0, to_stream(stream)>>>(
        d_x, d_weight, d_bias, eps, d_out
    );
    return (int)cudaGetLastError();
}

int flact_gpu_kda_step_and_wy_b4(
    const float* d_raw_q,
    const float* d_raw_k,
    const float* d_raw_v,
    const float* d_f_full,
    const float* d_beta_raw,
    const float* d_g,
    const float* d_q_conv1d,
    const float* d_k_conv1d,
    const float* d_v_conv1d,
    const float* d_a_log,
    const float* d_dt_bias,
    const float* d_o_norm,
    float rms_eps,
    int batch,
    int accept_count,
    float* d_s_state,
    float* d_q_hist,
    float* d_k_hist,
    float* d_v_hist,
    float* d_wy_k,
    float* d_wy_cum_g,
    float* d_wy_deltas,
    float* d_y_gated_out,
    void* stream
) {
    if (batch < 1 || batch > MAX_BATCH || accept_count > batch) return -1;
    cudaStream_t st = to_stream(stream);
    if (batch == 1 && accept_count == 1) {
        kda_step_b1_kernel<<<KDA_HEADS, KDA_HEAD_DIM, 0, st>>>(
            d_raw_q, d_raw_k, d_raw_v, d_f_full, d_beta_raw, d_g,
            d_q_conv1d, d_k_conv1d, d_v_conv1d, d_a_log, d_dt_bias, d_o_norm,
            rms_eps, d_s_state, d_q_hist, d_k_hist, d_v_hist, d_y_gated_out
        );
        return (int)cudaGetLastError();
    }
    #define LAUNCH_KDA_WY(BVAL) \
        kda_wy_b_kernel<BVAL><<<KDA_HEADS, KDA_HEAD_DIM, 0, st>>>( \
            d_raw_q, d_raw_k, d_raw_v, d_f_full, d_beta_raw, d_g, \
            d_q_conv1d, d_k_conv1d, d_v_conv1d, d_a_log, d_dt_bias, d_o_norm, \
            rms_eps, accept_count, d_s_state, d_q_hist, d_k_hist, d_v_hist, \
            d_wy_k, d_wy_cum_g, d_wy_deltas, d_y_gated_out \
        )
    switch (batch) {
        case 1: LAUNCH_KDA_WY(1); break;
        case 2: LAUNCH_KDA_WY(2); break;
        case 3: LAUNCH_KDA_WY(3); break;
        case 4: LAUNCH_KDA_WY(4); break;
        case 5: LAUNCH_KDA_WY(5); break;
        case 6: LAUNCH_KDA_WY(6); break;
        case 7: LAUNCH_KDA_WY(7); break;
        case 8: LAUNCH_KDA_WY(8); break;
        default: return -1;
    }
    #undef LAUNCH_KDA_WY
    return (int)cudaGetLastError();
}

int flact_gpu_kda_wy_commit(
    const float* d_raw_q,
    const float* d_raw_k,
    const float* d_raw_v,
    const float* d_wy_k,
    const float* d_wy_cum_g,
    const float* d_wy_deltas,
    int accept_count,
    float* d_s_state,
    float* d_q_hist,
    float* d_k_hist,
    float* d_v_hist,
    void* stream
) {
    if (accept_count < 0 || accept_count > MAX_BATCH) return -1;
    if (accept_count == 0) return 0; // O(1) rollback!
    cudaStream_t st = to_stream(stream);
    #define LAUNCH_KDA_COMMIT(AVAL) \
        kda_wy_commit_kernel<AVAL><<<KDA_HEADS, KDA_HEAD_DIM, 0, st>>>( \
            d_raw_q, d_raw_k, d_raw_v, d_wy_k, d_wy_cum_g, d_wy_deltas, \
            d_s_state, d_q_hist, d_k_hist, d_v_hist \
        )
    switch (accept_count) {
        case 1: LAUNCH_KDA_COMMIT(1); break;
        case 2: LAUNCH_KDA_COMMIT(2); break;
        case 3: LAUNCH_KDA_COMMIT(3); break;
        case 4: LAUNCH_KDA_COMMIT(4); break;
        case 5: LAUNCH_KDA_COMMIT(5); break;
        case 6: LAUNCH_KDA_COMMIT(6); break;
        case 7: LAUNCH_KDA_COMMIT(7); break;
        case 8: LAUNCH_KDA_COMMIT(8); break;
        default: return -1;
    }
    #undef LAUNCH_KDA_COMMIT
    return (int)cudaGetLastError();
}

int flact_gpu_kda_step_and_wy_b4_f16(
    const float* d_raw_q,
    const float* d_raw_k,
    const float* d_raw_v,
    const float* d_f_full,
    const float* d_beta_raw,
    const float* d_g,
    const float* d_q_conv1d,
    const float* d_k_conv1d,
    const float* d_v_conv1d,
    const float* d_a_log,
    const float* d_dt_bias,
    const float* d_o_norm,
    float rms_eps,
    int batch,
    int accept_count,
    uint16_t* d_s_state_f16,
    float* d_q_hist,
    float* d_k_hist,
    float* d_v_hist,
    float* d_wy_k,
    float* d_wy_cum_g,
    float* d_wy_deltas,
    float* d_y_gated_out,
    void* stream
) {
    if (batch < 1 || batch > MAX_BATCH || accept_count > batch) return -1;
    if (d_raw_q == nullptr || d_raw_k == nullptr || d_raw_v == nullptr ||
        d_f_full == nullptr || d_beta_raw == nullptr || d_g == nullptr ||
        d_q_conv1d == nullptr || d_k_conv1d == nullptr || d_v_conv1d == nullptr ||
        d_a_log == nullptr || d_dt_bias == nullptr || d_o_norm == nullptr ||
        d_s_state_f16 == nullptr || d_q_hist == nullptr || d_k_hist == nullptr ||
        d_v_hist == nullptr || d_y_gated_out == nullptr) {
        return -1;
    }
    cudaStream_t st = to_stream(stream);
    if (batch == 1 && accept_count == 1) {
        kda_step_b1_f16_kernel<<<KDA_HEADS, KDA_HEAD_DIM, 0, st>>>(
            d_raw_q, d_raw_k, d_raw_v, d_f_full, d_beta_raw, d_g,
            d_q_conv1d, d_k_conv1d, d_v_conv1d, d_a_log, d_dt_bias, d_o_norm,
            rms_eps, d_s_state_f16, d_q_hist, d_k_hist, d_v_hist, d_y_gated_out
        );
        return (int)cudaGetLastError();
    }
    #define LAUNCH_KDA_WY_F16(BVAL) \
        kda_wy_b_f16_kernel<BVAL><<<KDA_HEADS, KDA_HEAD_DIM, 0, st>>>( \
            d_raw_q, d_raw_k, d_raw_v, d_f_full, d_beta_raw, d_g, \
            d_q_conv1d, d_k_conv1d, d_v_conv1d, d_a_log, d_dt_bias, d_o_norm, \
            rms_eps, accept_count, d_s_state_f16, d_q_hist, d_k_hist, d_v_hist, \
            d_wy_k, d_wy_cum_g, d_wy_deltas, d_y_gated_out \
        )
    switch (batch) {
        case 1: LAUNCH_KDA_WY_F16(1); break;
        case 2: LAUNCH_KDA_WY_F16(2); break;
        case 3: LAUNCH_KDA_WY_F16(3); break;
        case 4: LAUNCH_KDA_WY_F16(4); break;
        case 5: LAUNCH_KDA_WY_F16(5); break;
        case 6: LAUNCH_KDA_WY_F16(6); break;
        case 7: LAUNCH_KDA_WY_F16(7); break;
        case 8: LAUNCH_KDA_WY_F16(8); break;
        default: return -1;
    }
    #undef LAUNCH_KDA_WY_F16
    return (int)cudaGetLastError();
}

int flact_gpu_kda_wy_commit_f16(
    const float* d_raw_q,
    const float* d_raw_k,
    const float* d_raw_v,
    const float* d_wy_k,
    const float* d_wy_cum_g,
    const float* d_wy_deltas,
    int accept_count,
    uint16_t* d_s_state_f16,
    float* d_q_hist,
    float* d_k_hist,
    float* d_v_hist,
    void* stream
) {
    if (accept_count < 0 || accept_count > MAX_BATCH) return -1;
    if (accept_count == 0) return 0; // O(1) rollback!
    if (d_raw_q == nullptr || d_raw_k == nullptr || d_raw_v == nullptr ||
        d_wy_k == nullptr || d_wy_cum_g == nullptr || d_wy_deltas == nullptr ||
        d_s_state_f16 == nullptr || d_q_hist == nullptr || d_k_hist == nullptr ||
        d_v_hist == nullptr) {
        return -1;
    }
    cudaStream_t st = to_stream(stream);
    #define LAUNCH_KDA_COMMIT_F16(AVAL) \
        kda_wy_commit_f16_kernel<AVAL><<<KDA_HEADS, KDA_HEAD_DIM, 0, st>>>( \
            d_raw_q, d_raw_k, d_raw_v, d_wy_k, d_wy_cum_g, d_wy_deltas, \
            d_s_state_f16, d_q_hist, d_k_hist, d_v_hist \
        )
    switch (accept_count) {
        case 1: LAUNCH_KDA_COMMIT_F16(1); break;
        case 2: LAUNCH_KDA_COMMIT_F16(2); break;
        case 3: LAUNCH_KDA_COMMIT_F16(3); break;
        case 4: LAUNCH_KDA_COMMIT_F16(4); break;
        case 5: LAUNCH_KDA_COMMIT_F16(5); break;
        case 6: LAUNCH_KDA_COMMIT_F16(6); break;
        case 7: LAUNCH_KDA_COMMIT_F16(7); break;
        case 8: LAUNCH_KDA_COMMIT_F16(8); break;
        default: return -1;
    }
    #undef LAUNCH_KDA_COMMIT_F16
    return (int)cudaGetLastError();
}

int flact_gpu_mla_absorbed_decode(
    const float* d_q_full,
    const float* d_kv_b_proj,
    const float* d_c_kv,
    const int* d_active_pos,
    int seq_len,
    int n_active,
    int batch,
    float* d_o_full,
    void* stream
) {
    if (batch < 1 || batch > MAX_BATCH || seq_len < 1) return -1;
    if (d_active_pos != nullptr && n_active < 0) return -1;
    dim3 grid(MLA_HEADS, batch);
    mla_absorbed_decode_kernel<false><<<grid, 256, 0, to_stream(stream)>>>(
        d_q_full, d_kv_b_proj, d_c_kv, d_active_pos, seq_len, n_active, batch, d_o_full
    );
    return (int)cudaGetLastError();
}

int flact_gpu_mla_absorbed_decode_bf16(
    const float* d_q_full,
    const uint16_t* d_kv_b_bf16,
    const uint16_t* d_c_kv_bf16,
    const int* d_active_pos,
    int seq_len,
    int n_active,
    int batch,
    float* d_o_full,
    void* stream
) {
    if (batch < 1 || batch > MAX_BATCH || seq_len < 1) return -1;
    if (d_active_pos != nullptr && n_active < 0) return -1;
    dim3 grid(MLA_HEADS, batch);
    mla_absorbed_decode_kernel<true><<<grid, 256, 0, to_stream(stream)>>>(
        d_q_full, d_kv_b_bf16, d_c_kv_bf16, d_active_pos, seq_len, n_active, batch, d_o_full
    );
    return (int)cudaGetLastError();
}

int flact_gpu_mla_absorbed_decode_q4(
    const float* d_q_full,
    const uint8_t* d_kv_b_q4,
    const float* d_kv_b_scales,
    const float* d_c_kv,
    const int* d_active_pos,
    int seq_len,
    int n_active,
    int batch,
    float* d_o_full,
    void* stream
) {
    if (batch < 1 || batch > MAX_BATCH || seq_len < 1) return -1;
    if (d_active_pos != nullptr && n_active < 0) return -1;
    dim3 grid(MLA_HEADS, batch);
    mla_absorbed_decode_q4_kernel<<<grid, 256, 0, to_stream(stream)>>>(
        d_q_full, d_kv_b_q4, d_kv_b_scales, d_c_kv, d_active_pos, seq_len, n_active, batch, d_o_full
    );
    return (int)cudaGetLastError();
}

int flact_gpu_mla_absorbed_decode_q4g256(
    const float* d_q_full,
    const uint8_t* d_kv_b_q4,
    const uint16_t* d_kv_b_scales_f16,
    const float* d_c_kv,
    const int* d_active_pos,
    int seq_len,
    int n_active,
    int batch,
    float* d_o_full,
    void* stream
) {
    if (batch < 1 || batch > MAX_BATCH || seq_len < 1) return -1;
    if (d_q_full == nullptr || d_kv_b_q4 == nullptr || d_kv_b_scales_f16 == nullptr ||
        d_c_kv == nullptr || d_o_full == nullptr) {
        return -1;
    }
    if (d_active_pos != nullptr && n_active < 0) return -1;
    cudaStream_t st = to_stream(stream);
    if (batch == 1) {
        dim3 grid(MLA_HEADS, 1);
        mla_absorbed_decode_q4g256_kernel<<<grid, 256, 0, st>>>(
            d_q_full, d_kv_b_q4, d_kv_b_scales_f16, d_c_kv, d_active_pos, seq_len, n_active, batch, d_o_full
        );
        return (int)cudaGetLastError();
    }
    // B-shared dispatch: shares W_uk[h] (64 KiB) + W_uv[h] (64 KiB) ONCE per head across up to 4 tokens!
    for (int b_off = 0; b_off < batch; b_off += 4) {
        const int chunk = (batch - b_off >= 4) ? 4 : (batch - b_off);
        switch (chunk) {
            case 1:
                mla_absorbed_decode_q4g256_bshared_kernel<1><<<MLA_HEADS, 256, 0, st>>>(
                    d_q_full, d_kv_b_q4, d_kv_b_scales_f16, d_c_kv, d_active_pos, seq_len, n_active, batch, b_off, d_o_full
                );
                break;
            case 2:
                mla_absorbed_decode_q4g256_bshared_kernel<2><<<MLA_HEADS, 256, 0, st>>>(
                    d_q_full, d_kv_b_q4, d_kv_b_scales_f16, d_c_kv, d_active_pos, seq_len, n_active, batch, b_off, d_o_full
                );
                break;
            case 3:
                mla_absorbed_decode_q4g256_bshared_kernel<3><<<MLA_HEADS, 256, 0, st>>>(
                    d_q_full, d_kv_b_q4, d_kv_b_scales_f16, d_c_kv, d_active_pos, seq_len, n_active, batch, b_off, d_o_full
                );
                break;
            case 4:
                mla_absorbed_decode_q4g256_bshared_kernel<4><<<MLA_HEADS, 256, 0, st>>>(
                    d_q_full, d_kv_b_q4, d_kv_b_scales_f16, d_c_kv, d_active_pos, seq_len, n_active, batch, b_off, d_o_full
                );
                break;
            default:
                return -1;
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }
    return 0;
}

int flact_gpu_mla_indexer_scores(
    const float* d_iq,
    const float* d_iw,
    const float* d_idx_k,
    int seq_len,
    int batch,
    float* d_scores_out,
    void* stream
) {
    if (batch < 1 || batch > MAX_BATCH || seq_len < 1) return -1;
    dim3 grid((seq_len + 7) / 8, batch);
    mla_indexer_scores_kernel<<<grid, 256, 0, to_stream(stream)>>>(
        d_iq, d_iw, d_idx_k, seq_len, d_scores_out
    );
    return (int)cudaGetLastError();
}

int flact_gpu_quant_x_i8(
    const float* d_x,
    int K,
    int batch,
    int* d_x_i8,
    float* d_x_inv_sc,
    void* stream
) {
    if (d_x == nullptr || d_x_i8 == nullptr || d_x_inv_sc == nullptr) return -1;
    if (K <= 0 || (K & 3) != 0 || batch < 1) return -1;
    cudaStream_t st = to_stream(stream);
    switch (K) {
        case 128:
            quant_x_i8_fixed_v4_kernel<128, 32><<<batch, 32, 0, st>>>(d_x, d_x_i8, d_x_inv_sc);
            break;
        case 512:
            quant_x_i8_fixed_v4_kernel<512, 128><<<batch, 128, 0, st>>>(d_x, d_x_i8, d_x_inv_sc);
            break;
        case 1536:
            quant_x_i8_fixed_v4_kernel<1536, 128><<<batch, 128, 0, st>>>(d_x, d_x_i8, d_x_inv_sc);
            break;
        case 2048:
            quant_x_i8_fixed_v4_kernel<2048, 256><<<batch, 256, 0, st>>>(d_x, d_x_i8, d_x_inv_sc);
            break;
        case 4096:
            quant_x_i8_fixed_v4_kernel<4096, 256><<<batch, 256, 0, st>>>(d_x, d_x_i8, d_x_inv_sc);
            break;
        case 8192:
            quant_x_i8_fixed_v4_kernel<8192, 512><<<batch, 512, 0, st>>>(d_x, d_x_i8, d_x_inv_sc);
            break;
        case 12288:
            quant_x_i8_fixed_v4_kernel<12288, 512><<<batch, 512, 0, st>>>(d_x, d_x_i8, d_x_inv_sc);
            break;
        case 16384:
            quant_x_i8_fixed_v4_kernel<16384, 1024><<<batch, 1024, 0, st>>>(d_x, d_x_i8, d_x_inv_sc);
            break;
        default:
            quant_x_i8_generic_kernel<<<batch, 256, 0, st>>>(d_x, K, d_x_i8, d_x_inv_sc);
            break;
    }
    return (int)cudaGetLastError();
}

int flact_gpu_q4_gemv_b(
    const uint8_t* d_w_q4,
    const float* d_w_scales,
    int M,
    int K,
    int batch,
    const int* d_x_i8,
    const float* d_x_inv_sc,
    float* d_out,
    int act_mode,
    void* stream
) {
    if (M <= 0 || K <= 0 || (K & 7) != 0 || batch < 1 || batch > MAX_BATCH) return -1;
    if (act_mode < Q4_ACT_NONE || act_mode > Q4_ACT_ADD) return -1;

    cudaStream_t st = to_stream(stream);
    if (M <= 256) {
        const int grid = (M + 7) / 8;
        #define LAUNCH_Q4_R1(BVAL) \
            q4_gemv_b_kernel<BVAL, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode)
        switch (batch) {
            case 1: LAUNCH_Q4_R1(1); break;
            case 2: LAUNCH_Q4_R1(2); break;
            case 3: LAUNCH_Q4_R1(3); break;
            case 4: LAUNCH_Q4_R1(4); break;
            case 5: LAUNCH_Q4_R1(5); break;
            case 6: LAUNCH_Q4_R1(6); break;
            case 7: LAUNCH_Q4_R1(7); break;
            case 8: LAUNCH_Q4_R1(8); break;
            default: return -1;
        }
        #undef LAUNCH_Q4_R1
    } else if (batch <= 4) {
        const int grid = (M + 31) / 32;
        #define LAUNCH_Q4_R4(BVAL) \
            q4_gemv_b_kernel<BVAL, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode)
        switch (batch) {
            case 1: LAUNCH_Q4_R4(1); break;
            case 2: LAUNCH_Q4_R4(2); break;
            case 3: LAUNCH_Q4_R4(3); break;
            case 4: LAUNCH_Q4_R4(4); break;
            default: return -1;
        }
        #undef LAUNCH_Q4_R4
    } else {
        const int grid = (M + 15) / 16;
        #define LAUNCH_Q4_R2(BVAL) \
            q4_gemv_b_kernel<BVAL, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode)
        switch (batch) {
            case 5: LAUNCH_Q4_R2(5); break;
            case 6: LAUNCH_Q4_R2(6); break;
            case 7: LAUNCH_Q4_R2(7); break;
            case 8: LAUNCH_Q4_R2(8); break;
            default: return -1;
        }
        #undef LAUNCH_Q4_R2
    }
    return (int)cudaGetLastError();
}

int flact_gpu_q4g256_gemv_b(
    const uint8_t* d_w_q4,
    const uint16_t* d_scales_f16,
    int M,
    int K,
    int group_size,
    int batch,
    const int* d_x_i8,
    const float* d_x_inv_sc,
    float* d_out,
    int act_mode,
    void* stream
) {
    if (d_w_q4 == nullptr || d_scales_f16 == nullptr || d_x_i8 == nullptr ||
        d_x_inv_sc == nullptr || d_out == nullptr) {
        return -1;
    }
    if (group_size != 128 && group_size != 256) return -1;
    if (M <= 0 || K <= 0 || (K % group_size) != 0 || batch < 1 || batch > MAX_BATCH) return -1;
    if (act_mode < Q4_ACT_NONE || act_mode > Q4_ACT_ADD) return -1;

    cudaStream_t st = to_stream(stream);
    const int k_tile = (batch <= 4) ? 4096 : 2048;

    #define DISPATCH_B8(MACRO) \
        switch (batch) { \
            case 1: MACRO(1); break; \
            case 2: MACRO(2); break; \
            case 3: MACRO(3); break; \
            case 4: MACRO(4); break; \
            case 5: MACRO(5); break; \
            case 6: MACRO(6); break; \
            case 7: MACRO(7); break; \
            case 8: MACRO(8); break; \
            default: return -1; \
        }

    if (group_size == 256 && (K & 1023) == 0) {
        if (K <= k_tile) {
            if (M <= 256) {
                const int grid = (M + 1) / 2;
                #define L_U4S_W2(BVAL) \
                    q4g256_gemv_u4_single_kernel<BVAL, 2, false><<<grid, 64, 0, st>>>( \
                        d_w_q4, d_scales_f16, M, K, 1, d_x_i8, d_x_inv_sc, d_out, act_mode)
                DISPATCH_B8(L_U4S_W2);
                #undef L_U4S_W2
            } else if (M <= 512) {
                const int grid = (M + 3) / 4;
                #define L_U4S_W4(BVAL) \
                    q4g256_gemv_u4_single_kernel<BVAL, 4, false><<<grid, 128, 0, st>>>( \
                        d_w_q4, d_scales_f16, M, K, 1, d_x_i8, d_x_inv_sc, d_out, act_mode)
                DISPATCH_B8(L_U4S_W4);
                #undef L_U4S_W4
            } else if (M <= 1024) {
                const int grid = (M + 7) / 8;
                #define L_U4S_W4P(BVAL) \
                    q4g256_gemv_u4_single_kernel<BVAL, 4, true><<<grid, 128, 0, st>>>( \
                        d_w_q4, d_scales_f16, M, K, 2, d_x_i8, d_x_inv_sc, d_out, act_mode)
                DISPATCH_B8(L_U4S_W4P);
                #undef L_U4S_W4P
            } else {
                const int rpw = (M >= 4096) ? 4 : 2;
                const int grid = (M + 8 * rpw - 1) / (8 * rpw);
                #define L_U4S_W8P(BVAL) \
                    q4g256_gemv_u4_single_kernel<BVAL, 8, true><<<grid, 256, 0, st>>>( \
                        d_w_q4, d_scales_f16, M, K, rpw, d_x_i8, d_x_inv_sc, d_out, act_mode)
                DISPATCH_B8(L_U4S_W8P);
                #undef L_U4S_W8P
            }
        } else {
            if (M <= 256) {
                const int grid = (M + 1) / 2;
                #define L_U4M_W2(BVAL) \
                    q4g256_gemv_u4_multi_kernel<BVAL, 2, false><<<grid, 64, 0, st>>>( \
                        d_w_q4, d_scales_f16, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode)
                DISPATCH_B8(L_U4M_W2);
                #undef L_U4M_W2
            } else if (M <= 1024) {
                const int grid = (M + 3) / 4;
                #define L_U4M_W4(BVAL) \
                    q4g256_gemv_u4_multi_kernel<BVAL, 4, false><<<grid, 128, 0, st>>>( \
                        d_w_q4, d_scales_f16, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode)
                DISPATCH_B8(L_U4M_W4);
                #undef L_U4M_W4
            } else if (batch <= 4) {
                const int grid = (M + 15) / 16;
                #define L_U4M_W8P(BVAL) \
                    q4g256_gemv_u4_multi_kernel<BVAL, 8, true><<<grid, 256, 0, st>>>( \
                        d_w_q4, d_scales_f16, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode)
                switch (batch) {
                    case 1: L_U4M_W8P(1); break;
                    case 2: L_U4M_W8P(2); break;
                    case 3: L_U4M_W8P(3); break;
                    case 4: L_U4M_W8P(4); break;
                    default: return -1;
                }
                #undef L_U4M_W8P
            } else {
                const int grid = (M + 7) / 8;
                #define L_U4M_W8(BVAL) \
                    q4g256_gemv_u4_multi_kernel<BVAL, 8, false><<<grid, 256, 0, st>>>( \
                        d_w_q4, d_scales_f16, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode)
                switch (batch) {
                    case 5: L_U4M_W8(5); break;
                    case 6: L_U4M_W8(6); break;
                    case 7: L_U4M_W8(7); break;
                    case 8: L_U4M_W8(8); break;
                    default: return -1;
                }
                #undef L_U4M_W8
            }
        }
    } else if (group_size == 256 && (K & 511) == 0 && K <= 2048) {
        if (M <= 1024) {
            const int grid = (M + 7) / 8;
            #define L_U2_W4(BVAL) \
                q4g256_gemv_u2_single_kernel<BVAL, 4><<<grid, 128, 0, st>>>( \
                    d_w_q4, d_scales_f16, M, K, 2, d_x_i8, d_x_inv_sc, d_out, act_mode)
            DISPATCH_B8(L_U2_W4);
            #undef L_U2_W4
        } else {
            const int rpw = (M >= 4096) ? 4 : 2;
            const int grid = (M + 8 * rpw - 1) / (8 * rpw);
            #define L_U2_W8(BVAL) \
                q4g256_gemv_u2_single_kernel<BVAL, 8><<<grid, 256, 0, st>>>( \
                    d_w_q4, d_scales_f16, M, K, rpw, d_x_i8, d_x_inv_sc, d_out, act_mode)
            DISPATCH_B8(L_U2_W8);
            #undef L_U2_W8
        }
    } else if (group_size == 128 && K == 128) {
        const int grid = (M + 31) / 32;
        #define L_K128(BVAL) \
            q4g128_gemv_k128_kernel<BVAL><<<grid, 256, 0, st>>>( \
                d_w_q4, d_scales_f16, M, d_x_i8, d_x_inv_sc, d_out, act_mode)
        DISPATCH_B8(L_K128);
        #undef L_K128
    } else {
        const int grid = (M + 7) / 8;
        #define L_GEN(BVAL) \
            q4g_gemv_general_kernel<BVAL><<<grid, 256, 0, st>>>( \
                d_w_q4, d_scales_f16, M, K, group_size, d_x_i8, d_x_inv_sc, d_out, act_mode)
        DISPATCH_B8(L_GEN);
        #undef L_GEN
    }
    #undef DISPATCH_B8
    return (int)cudaGetLastError();
}

int flact_gpu_q4g128_gemv_f32in_b(
    const uint8_t* d_w_q4,
    const uint16_t* d_scales_f16,
    int M,
    int K,
    int batch,
    const float* d_x_f32,
    float* d_out_f32,
    void* stream
) {
    if (d_w_q4 == nullptr || d_scales_f16 == nullptr || d_x_f32 == nullptr || d_out_f32 == nullptr) {
        return -1;
    }
    if (M <= 0 || K <= 0 || (K % 128) != 0 || batch < 1 || batch > MAX_BATCH) {
        return -1;
    }
    cudaStream_t st = to_stream(stream);
    if (K == 128) {
        const int grid = (M + 31) / 32;
        #define L_Q4G128_F32_K128(BVAL) \
            q4g128_gemv_f32in_k128_kernel<BVAL><<<grid, 256, 0, st>>>( \
                d_w_q4, d_scales_f16, M, d_x_f32, d_out_f32)
        switch (batch) {
            case 1: L_Q4G128_F32_K128(1); break;
            case 2: L_Q4G128_F32_K128(2); break;
            case 3: L_Q4G128_F32_K128(3); break;
            case 4: L_Q4G128_F32_K128(4); break;
            case 5: L_Q4G128_F32_K128(5); break;
            case 6: L_Q4G128_F32_K128(6); break;
            case 7: L_Q4G128_F32_K128(7); break;
            case 8: L_Q4G128_F32_K128(8); break;
            default: return -1;
        }
        #undef L_Q4G128_F32_K128
    } else {
        const int grid = (M + 7) / 8;
        #define L_Q4G128_F32_GEN(BVAL) \
            q4g128_gemv_f32in_general_kernel<BVAL><<<grid, 256, 0, st>>>( \
                d_w_q4, d_scales_f16, M, K, d_x_f32, d_out_f32)
        switch (batch) {
            case 1: L_Q4G128_F32_GEN(1); break;
            case 2: L_Q4G128_F32_GEN(2); break;
            case 3: L_Q4G128_F32_GEN(3); break;
            case 4: L_Q4G128_F32_GEN(4); break;
            case 5: L_Q4G128_F32_GEN(5); break;
            case 6: L_Q4G128_F32_GEN(6); break;
            case 7: L_Q4G128_F32_GEN(7); break;
            case 8: L_Q4G128_F32_GEN(8); break;
            default: return -1;
        }
        #undef L_Q4G128_F32_GEN
    }
    return (int)cudaGetLastError();
}

int flact_gpu_q4g256_gemv_multi3_b(
    const uint8_t* w0, const uint16_t* s0, int rows0, float* out0,
    const uint8_t* w1, const uint16_t* s1, int rows1, float* out1,
    const uint8_t* w2, const uint16_t* s2, int rows2, float* out2,
    int cols, int group_size, int batch,
    const int* d_x_i8, const float* d_x_sc,
    void* stream
) {
    if (d_x_i8 == nullptr || d_x_sc == nullptr) return -1;
    if (group_size != 128 && group_size != 256) return -1;
    if (cols <= 0 || (cols % group_size) != 0 || batch < 1 || batch > MAX_BATCH) return -1;
    if (rows0 <= 0 || w0 == nullptr || s0 == nullptr || out0 == nullptr) return -1;
    if (rows1 < 0 || (rows1 > 0 && (w1 == nullptr || s1 == nullptr || out1 == nullptr))) return -1;
    if (rows2 < 0 || (rows2 > 0 && (w2 == nullptr || s2 == nullptr || out2 == nullptr))) return -1;

    const int total_rows = rows0 + rows1 + rows2;
    const int k_tile = (batch <= 4) ? 4096 : 2048;
    cudaStream_t st = to_stream(stream);

    #define DISPATCH_M3_B8(MACRO) \
        switch (batch) { \
            case 1: MACRO(1); break; \
            case 2: MACRO(2); break; \
            case 3: MACRO(3); break; \
            case 4: MACRO(4); break; \
            case 5: MACRO(5); break; \
            case 6: MACRO(6); break; \
            case 7: MACRO(7); break; \
            case 8: MACRO(8); break; \
            default: return -1; \
        }

    if (group_size == 256 && (cols & 1023) == 0) {
        if (cols <= k_tile) {
            if (total_rows <= 256) {
                const int grid = (total_rows + 1) / 2;
                #define L_M3S_W2(BVAL) \
                    q4g256_gemv_multi3_u4_single_kernel<BVAL, 2, false><<<grid, 64, 0, st>>>( \
                        w0, s0, rows0, out0, w1, s1, rows1, out1, w2, s2, rows2, out2, \
                        cols, 1, d_x_i8, d_x_sc)
                DISPATCH_M3_B8(L_M3S_W2);
                #undef L_M3S_W2
            } else if (total_rows <= 512) {
                const int grid = (total_rows + 3) / 4;
                #define L_M3S_W4(BVAL) \
                    q4g256_gemv_multi3_u4_single_kernel<BVAL, 4, false><<<grid, 128, 0, st>>>( \
                        w0, s0, rows0, out0, w1, s1, rows1, out1, w2, s2, rows2, out2, \
                        cols, 1, d_x_i8, d_x_sc)
                DISPATCH_M3_B8(L_M3S_W4);
                #undef L_M3S_W4
            } else if (total_rows <= 1024) {
                const int grid = (total_rows + 7) / 8;
                #define L_M3S_W4P(BVAL) \
                    q4g256_gemv_multi3_u4_single_kernel<BVAL, 4, true><<<grid, 128, 0, st>>>( \
                        w0, s0, rows0, out0, w1, s1, rows1, out1, w2, s2, rows2, out2, \
                        cols, 2, d_x_i8, d_x_sc)
                DISPATCH_M3_B8(L_M3S_W4P);
                #undef L_M3S_W4P
            } else {
                const int rpw = (total_rows >= 4096) ? 4 : 2;
                const int grid = (total_rows + 8 * rpw - 1) / (8 * rpw);
                #define L_M3S_W8P(BVAL) \
                    q4g256_gemv_multi3_u4_single_kernel<BVAL, 8, true><<<grid, 256, 0, st>>>( \
                        w0, s0, rows0, out0, w1, s1, rows1, out1, w2, s2, rows2, out2, \
                        cols, rpw, d_x_i8, d_x_sc)
                DISPATCH_M3_B8(L_M3S_W8P);
                #undef L_M3S_W8P
            }
        } else {
            if (total_rows <= 256) {
                const int grid = (total_rows + 1) / 2;
                #define L_M3M_W2(BVAL) \
                    q4g256_gemv_multi3_u4_multi_kernel<BVAL, 2, false><<<grid, 64, 0, st>>>( \
                        w0, s0, rows0, out0, w1, s1, rows1, out1, w2, s2, rows2, out2, \
                        cols, d_x_i8, d_x_sc)
                DISPATCH_M3_B8(L_M3M_W2);
                #undef L_M3M_W2
            } else if (total_rows <= 1024) {
                const int grid = (total_rows + 3) / 4;
                #define L_M3M_W4(BVAL) \
                    q4g256_gemv_multi3_u4_multi_kernel<BVAL, 4, false><<<grid, 128, 0, st>>>( \
                        w0, s0, rows0, out0, w1, s1, rows1, out1, w2, s2, rows2, out2, \
                        cols, d_x_i8, d_x_sc)
                DISPATCH_M3_B8(L_M3M_W4);
                #undef L_M3M_W4
            } else if (batch <= 4) {
                const int grid = (total_rows + 15) / 16;
                #define L_M3M_W8P(BVAL) \
                    q4g256_gemv_multi3_u4_multi_kernel<BVAL, 8, true><<<grid, 256, 0, st>>>( \
                        w0, s0, rows0, out0, w1, s1, rows1, out1, w2, s2, rows2, out2, \
                        cols, d_x_i8, d_x_sc)
                switch (batch) {
                    case 1: L_M3M_W8P(1); break;
                    case 2: L_M3M_W8P(2); break;
                    case 3: L_M3M_W8P(3); break;
                    case 4: L_M3M_W8P(4); break;
                    default: return -1;
                }
                #undef L_M3M_W8P
            } else {
                const int grid = (total_rows + 7) / 8;
                #define L_M3M_W8(BVAL) \
                    q4g256_gemv_multi3_u4_multi_kernel<BVAL, 8, false><<<grid, 256, 0, st>>>( \
                        w0, s0, rows0, out0, w1, s1, rows1, out1, w2, s2, rows2, out2, \
                        cols, d_x_i8, d_x_sc)
                switch (batch) {
                    case 5: L_M3M_W8(5); break;
                    case 6: L_M3M_W8(6); break;
                    case 7: L_M3M_W8(7); break;
                    case 8: L_M3M_W8(8); break;
                    default: return -1;
                }
                #undef L_M3M_W8
            }
        }
        #undef DISPATCH_M3_B8
        return (int)cudaGetLastError();
    } else if (group_size == 256 && (cols & 511) == 0 && cols <= 2048) {
        if (total_rows <= 1024) {
            const int grid = (total_rows + 7) / 8;
            #define L_M3U2_W4(BVAL) \
                q4g256_gemv_multi3_u2_single_kernel<BVAL, 4><<<grid, 128, 0, st>>>( \
                    w0, s0, rows0, out0, w1, s1, rows1, out1, w2, s2, rows2, out2, \
                    cols, 2, d_x_i8, d_x_sc)
            switch (batch) {
                case 1: L_M3U2_W4(1); break;
                case 2: L_M3U2_W4(2); break;
                case 3: L_M3U2_W4(3); break;
                case 4: L_M3U2_W4(4); break;
                case 5: L_M3U2_W4(5); break;
                case 6: L_M3U2_W4(6); break;
                case 7: L_M3U2_W4(7); break;
                case 8: L_M3U2_W4(8); break;
                default: return -1;
            }
            #undef L_M3U2_W4
        } else {
            const int rpw = (total_rows >= 4096) ? 4 : 2;
            const int grid = (total_rows + 8 * rpw - 1) / (8 * rpw);
            #define L_M3U2_W8(BVAL) \
                q4g256_gemv_multi3_u2_single_kernel<BVAL, 8><<<grid, 256, 0, st>>>( \
                    w0, s0, rows0, out0, w1, s1, rows1, out1, w2, s2, rows2, out2, \
                    cols, rpw, d_x_i8, d_x_sc)
            switch (batch) {
                case 1: L_M3U2_W8(1); break;
                case 2: L_M3U2_W8(2); break;
                case 3: L_M3U2_W8(3); break;
                case 4: L_M3U2_W8(4); break;
                case 5: L_M3U2_W8(5); break;
                case 6: L_M3U2_W8(6); break;
                case 7: L_M3U2_W8(7); break;
                case 8: L_M3U2_W8(8); break;
                default: return -1;
            }
            #undef L_M3U2_W8
        }
        return (int)cudaGetLastError();
    }

    int rc = flact_gpu_q4g256_gemv_b(
        w0, s0, rows0, cols, group_size, batch, d_x_i8, d_x_sc, out0, Q4_ACT_NONE, stream
    );
    if (rc != 0) return rc;
    if (rows1 > 0) {
        rc = flact_gpu_q4g256_gemv_b(
            w1, s1, rows1, cols, group_size, batch, d_x_i8, d_x_sc, out1, Q4_ACT_NONE, stream
        );
        if (rc != 0) return rc;
    }
    if (rows2 > 0) {
        rc = flact_gpu_q4g256_gemv_b(
            w2, s2, rows2, cols, group_size, batch, d_x_i8, d_x_sc, out2, Q4_ACT_NONE, stream
        );
        if (rc != 0) return rc;
    }
    return 0;
}

int flact_gpu_shared_expert_q4(
    const uint8_t* d_gate_q4,
    const float* d_gate_scales,
    const uint8_t* d_up_q4,
    const float* d_up_scales,
    const uint8_t* d_down_q4,
    const float* d_down_scales,
    int hidden,
    int inter_dim,
    int batch,
    const int* d_x_i8,
    const float* d_x_inv_sc,
    float* d_hid_f32,
    int* d_hid_i8,
    float* d_hid_inv_sc,
    float* d_out,
    int add_to_out,
    void* stream
) {
    if (hidden <= 0 || inter_dim <= 0 || (hidden & 7) != 0 || (inter_dim & 7) != 0) return -1;
    if (batch < 1 || batch > MAX_BATCH) return -1;
    cudaStream_t st = to_stream(stream);

    if (hidden == HIDDEN) {
        const int grid = (batch <= 4) ? ((inter_dim + 31) / 32) : ((inter_dim + 15) / 16);
        #define LAUNCH_SH_Q4(BVAL) \
            q4_shared_gate_up_4096_kernel<BVAL><<<grid, 256, 0, st>>>( \
                d_gate_q4, d_gate_scales, d_up_q4, d_up_scales, inter_dim, d_x_i8, d_x_inv_sc, d_hid_f32 \
            )
        switch (batch) {
            case 1: LAUNCH_SH_Q4(1); break;
            case 2: LAUNCH_SH_Q4(2); break;
            case 3: LAUNCH_SH_Q4(3); break;
            case 4: LAUNCH_SH_Q4(4); break;
            case 5: LAUNCH_SH_Q4(5); break;
            case 6: LAUNCH_SH_Q4(6); break;
            case 7: LAUNCH_SH_Q4(7); break;
            case 8: LAUNCH_SH_Q4(8); break;
            default: return -1;
        }
        #undef LAUNCH_SH_Q4
    } else {
        int rc = flact_gpu_q4_gemv_b(
            d_gate_q4, d_gate_scales, inter_dim, hidden, batch, d_x_i8, d_x_inv_sc, d_hid_f32, Q4_ACT_SILU_CLAMPED, stream
        );
        if (rc != 0) return rc;
        rc = flact_gpu_q4_gemv_b(
            d_up_q4, d_up_scales, inter_dim, hidden, batch, d_x_i8, d_x_inv_sc, d_hid_f32, Q4_ACT_MUL_GATE, stream
        );
        if (rc != 0) return rc;
    }

    quant_x_i8_generic_kernel<<<batch, 256, 0, st>>>(d_hid_f32, inter_dim, d_hid_i8, d_hid_inv_sc);
    return flact_gpu_q4_gemv_b(
        d_down_q4, d_down_scales, hidden, inter_dim, batch, d_hid_i8, d_hid_inv_sc,
        d_out, add_to_out ? Q4_ACT_ADD : Q4_ACT_NONE, stream
    );
}

int flact_gpu_shared_expert_q4g256(
    const uint8_t* d_gate_q4,
    const uint16_t* d_gate_sc_f16,
    const uint8_t* d_up_q4,
    const uint16_t* d_up_sc_f16,
    const uint8_t* d_down_q4,
    const uint16_t* d_down_sc_f16,
    int hidden,
    int inter_dim,
    int batch,
    const int* d_x_i8,
    const float* d_x_inv_sc,
    float* d_hid_f32,
    int* d_hid_i8,
    float* d_hid_inv_sc,
    float* d_out,
    int add_to_out,
    void* stream
) {
    if (d_gate_q4 == nullptr || d_gate_sc_f16 == nullptr || d_up_q4 == nullptr ||
        d_up_sc_f16 == nullptr || d_down_q4 == nullptr || d_down_sc_f16 == nullptr ||
        d_x_i8 == nullptr || d_x_inv_sc == nullptr || d_hid_f32 == nullptr ||
        d_hid_i8 == nullptr || d_hid_inv_sc == nullptr || d_out == nullptr) {
        return -1;
    }
    if (hidden <= 0 || inter_dim <= 0 || (hidden % 128) != 0 || (inter_dim % 128) != 0) return -1;
    if (batch < 1 || batch > MAX_BATCH) return -1;
    cudaStream_t st = to_stream(stream);

    if (hidden == HIDDEN) {
        if (batch <= 4) {
            const int rpw = (inter_dim <= 4096) ? 2 : 4;
            const int grid = (inter_dim + 8 * rpw - 1) / (8 * rpw);
            #define LAUNCH_SH_Q4GS(BVAL) \
                q4g256_shared_gate_up_4096_single_kernel<BVAL><<<grid, 256, 0, st>>>( \
                    d_gate_q4, d_gate_sc_f16, d_up_q4, d_up_sc_f16, inter_dim, rpw, \
                    d_x_i8, d_x_inv_sc, d_hid_f32 \
                )
            switch (batch) {
                case 1: LAUNCH_SH_Q4GS(1); break;
                case 2: LAUNCH_SH_Q4GS(2); break;
                case 3: LAUNCH_SH_Q4GS(3); break;
                case 4: LAUNCH_SH_Q4GS(4); break;
                default: return -1;
            }
            #undef LAUNCH_SH_Q4GS
        } else {
            const int grid = (inter_dim + 7) / 8;
            #define LAUNCH_SH_Q4GM(BVAL) \
                q4g256_shared_gate_up_4096_multi_kernel<BVAL><<<grid, 256, 0, st>>>( \
                    d_gate_q4, d_gate_sc_f16, d_up_q4, d_up_sc_f16, inter_dim, \
                    d_x_i8, d_x_inv_sc, d_hid_f32 \
                )
            switch (batch) {
                case 5: LAUNCH_SH_Q4GM(5); break;
                case 6: LAUNCH_SH_Q4GM(6); break;
                case 7: LAUNCH_SH_Q4GM(7); break;
                case 8: LAUNCH_SH_Q4GM(8); break;
                default: return -1;
            }
            #undef LAUNCH_SH_Q4GM
        }
    } else {
        const int g_in = ((hidden % 256) == 0) ? 256 : 128;
        int rc = flact_gpu_q4g256_gemv_b(
            d_gate_q4, d_gate_sc_f16, inter_dim, hidden, g_in, batch, d_x_i8, d_x_inv_sc,
            d_hid_f32, Q4_ACT_SILU_CLAMPED, stream
        );
        if (rc != 0) return rc;
        rc = flact_gpu_q4g256_gemv_b(
            d_up_q4, d_up_sc_f16, inter_dim, hidden, g_in, batch, d_x_i8, d_x_inv_sc,
            d_hid_f32, Q4_ACT_MUL_GATE, stream
        );
        if (rc != 0) return rc;
    }

    int qrc = flact_gpu_quant_x_i8(d_hid_f32, inter_dim, batch, d_hid_i8, d_hid_inv_sc, stream);
    if (qrc != 0) return qrc;
    const int g_dn = ((inter_dim % 256) == 0) ? 256 : 128;
    return flact_gpu_q4g256_gemv_b(
        d_down_q4, d_down_sc_f16, hidden, inter_dim, g_dn, batch, d_hid_i8, d_hid_inv_sc,
        d_out, add_to_out ? Q4_ACT_ADD : Q4_ACT_NONE, stream
    );
}

int flact_gpu_quantize_bf16_to_q4g(
    const uint16_t* d_bf16,
    int rows,
    int cols,
    int group_size,
    uint8_t* d_q4_out,
    uint16_t* d_scales_f16_out,
    void* stream
) {
    if (d_bf16 == nullptr || d_q4_out == nullptr || d_scales_f16_out == nullptr) return -1;
    if (group_size != 128 && group_size != 256) return -1;
    if (rows <= 0 || cols <= 0 || (cols % group_size) != 0) return -1;

    const size_t total_groups = (size_t)rows * (size_t)(cols / group_size);
    const unsigned int grid = (unsigned int)((total_groups + 7u) / 8u);
    cudaStream_t st = to_stream(stream);
    if (group_size == 256) {
        quantize_bf16_to_q4g_kernel<256><<<grid, 256, 0, st>>>(
            d_bf16, total_groups, d_q4_out, d_scales_f16_out
        );
    } else {
        quantize_bf16_to_q4g_kernel<128><<<grid, 256, 0, st>>>(
            d_bf16, total_groups, d_q4_out, d_scales_f16_out
        );
    }
    return (int)cudaGetLastError();
}

int flact_gpu_bf16_gemv_b(
    const uint16_t* d_w_bf16,
    int M,
    int K,
    int batch,
    const float* d_x_f32,
    float* d_out_f32,
    void* stream
) {
    if (d_w_bf16 == nullptr || d_x_f32 == nullptr || d_out_f32 == nullptr) return -1;
    if (M <= 0 || K <= 0 || batch < 1 || batch > MAX_BATCH) return -1;

    cudaStream_t st = to_stream(stream);
    const bool fast_u4 = ((K & 255) == 0) &&
        ((((uintptr_t)d_w_bf16 | (uintptr_t)d_x_f32) & 15u) == 0u);

    #define DISPATCH_BF16_B8(MACRO) \
        switch (batch) { \
            case 1: MACRO(1); break; \
            case 2: MACRO(2); break; \
            case 3: MACRO(3); break; \
            case 4: MACRO(4); break; \
            case 5: MACRO(5); break; \
            case 6: MACRO(6); break; \
            case 7: MACRO(7); break; \
            case 8: MACRO(8); break; \
            default: return -1; \
        }

    if (fast_u4) {
        if (M <= 512) {
            const int grid = (M + 3) / 4;
            #define L_BF16_W4(BVAL) \
                bf16_gemv_u4_kernel<BVAL, 4, false><<<grid, 128, 0, st>>>( \
                    d_w_bf16, M, K, d_x_f32, d_out_f32)
            DISPATCH_BF16_B8(L_BF16_W4);
            #undef L_BF16_W4
        } else if (batch <= 4) {
            const int grid = (M + 15) / 16;
            #define L_BF16_W8P(BVAL) \
                bf16_gemv_u4_kernel<BVAL, 8, true><<<grid, 256, 0, st>>>( \
                    d_w_bf16, M, K, d_x_f32, d_out_f32)
            switch (batch) {
                case 1: L_BF16_W8P(1); break;
                case 2: L_BF16_W8P(2); break;
                case 3: L_BF16_W8P(3); break;
                case 4: L_BF16_W8P(4); break;
                default: return -1;
            }
            #undef L_BF16_W8P
        } else {
            const int grid = (M + 7) / 8;
            #define L_BF16_W8(BVAL) \
                bf16_gemv_u4_kernel<BVAL, 8, false><<<grid, 256, 0, st>>>( \
                    d_w_bf16, M, K, d_x_f32, d_out_f32)
            switch (batch) {
                case 5: L_BF16_W8(5); break;
                case 6: L_BF16_W8(6); break;
                case 7: L_BF16_W8(7); break;
                case 8: L_BF16_W8(8); break;
                default: return -1;
            }
            #undef L_BF16_W8
        }
    } else {
        const int grid = (M + 3) / 4;
        #define L_BF16_GEN(BVAL) \
            bf16_gemv_general_kernel<BVAL><<<grid, 128, 0, st>>>( \
                d_w_bf16, M, K, d_x_f32, d_out_f32)
        DISPATCH_BF16_B8(L_BF16_GEN);
        #undef L_BF16_GEN
    }
    #undef DISPATCH_BF16_B8
    return (int)cudaGetLastError();
}

int flact_gpu_router_top8(
    const float* d_router_w,
    const float* d_router_bias,
    const float* d_x,
    int num_experts,
    int hidden,
    int batch,
    float routed_scaling_factor,
    float* d_scratch,
    int* d_top8_ids,
    float* d_top8_weights,
    void* stream
) {
    if (num_experts < ROUTER_TOPK || hidden <= 0 || (hidden & 3) != 0 || batch < 1 || batch > MAX_BATCH) {
        return -1;
    }
    cudaStream_t st = to_stream(stream);

    if (d_scratch != nullptr) {
        float* d_scores = d_scratch;
        float* d_probs = d_scratch + (size_t)batch * num_experts;
        const int grid = (num_experts + 7) / 8;
        #define LAUNCH_RTR_F32(BVAL) \
            router_gemv_scores_kernel<BVAL><<<grid, 256, 0, st>>>( \
                d_router_w, d_router_bias, d_x, num_experts, hidden, d_scores, d_probs \
            )
        switch (batch) {
            case 1: LAUNCH_RTR_F32(1); break;
            case 2: LAUNCH_RTR_F32(2); break;
            case 3: LAUNCH_RTR_F32(3); break;
            case 4: LAUNCH_RTR_F32(4); break;
            case 5: LAUNCH_RTR_F32(5); break;
            case 6: LAUNCH_RTR_F32(6); break;
            case 7: LAUNCH_RTR_F32(7); break;
            case 8: LAUNCH_RTR_F32(8); break;
            default: return -1;
        }
        #undef LAUNCH_RTR_F32
        router_select_top8_kernel<<<batch, 32, 0, st>>>(
            d_scores, d_probs, num_experts, routed_scaling_factor, d_top8_ids, d_top8_weights
        );
    } else {
        if (num_experts > 1024) return -1;
        router_top8_singleblock_kernel<<<batch, 512, 0, st>>>(
            d_router_w, d_router_bias, d_x, num_experts, hidden, routed_scaling_factor,
            d_top8_ids, d_top8_weights
        );
    }
    return (int)cudaGetLastError();
}

int flact_gpu_router_top8_bf16(
    const uint16_t* d_router_w_bf16,
    const float* d_router_bias,
    const float* d_x,
    int num_experts,
    int hidden,
    int batch,
    float scaling_factor,
    float* d_scratch,
    int* d_top8_ids,
    float* d_top8_wts,
    void* stream
) {
    if (d_router_w_bf16 == nullptr || d_router_bias == nullptr || d_x == nullptr ||
        d_top8_ids == nullptr || d_top8_wts == nullptr) {
        return -1;
    }
    if (num_experts < ROUTER_TOPK || hidden <= 0 || (hidden & 3) != 0 || batch < 1 || batch > MAX_BATCH) {
        return -1;
    }
    cudaStream_t st = to_stream(stream);

    if (d_scratch != nullptr) {
        float* d_scores = d_scratch;
        float* d_probs = d_scratch + (size_t)batch * num_experts;
        const int grid = (num_experts + 3) / 4; // 72 blocks = exact 3x24 SMs for 288 experts!
        #define LAUNCH_RTR_BF16(BVAL) \
            router_gemv_scores_bf16_kernel<BVAL><<<grid, 128, 0, st>>>( \
                d_router_w_bf16, d_router_bias, d_x, num_experts, hidden, d_scores, d_probs \
            )
        switch (batch) {
            case 1: LAUNCH_RTR_BF16(1); break;
            case 2: LAUNCH_RTR_BF16(2); break;
            case 3: LAUNCH_RTR_BF16(3); break;
            case 4: LAUNCH_RTR_BF16(4); break;
            case 5: LAUNCH_RTR_BF16(5); break;
            case 6: LAUNCH_RTR_BF16(6); break;
            case 7: LAUNCH_RTR_BF16(7); break;
            case 8: LAUNCH_RTR_BF16(8); break;
            default: return -1;
        }
        #undef LAUNCH_RTR_BF16
        router_select_top8_kernel<<<batch, 32, 0, st>>>(
            d_scores, d_probs, num_experts, scaling_factor, d_top8_ids, d_top8_wts
        );
    } else {
        if (num_experts > 1024) return -1;
        router_top8_singleblock_bf16_kernel<<<batch, 512, 0, st>>>(
            d_router_w_bf16, d_router_bias, d_x, num_experts, hidden, scaling_factor,
            d_top8_ids, d_top8_wts
        );
    }
    return (int)cudaGetLastError();
}

int flact_gpu_quantize_bf16_to_q8_rows(
    const uint16_t* d_w_bf16,
    int rows,
    int cols,
    int8_t* d_q8_out,
    float* d_scales_out,
    void* stream
) {
    if (d_w_bf16 == nullptr || d_q8_out == nullptr || d_scales_out == nullptr) return -1;
    if (rows <= 0 || cols <= 0 || (cols & 3) != 0) return -1;

    cudaStream_t st = to_stream(stream);
    if (cols == HIDDEN &&
        ((((uintptr_t)d_w_bf16) & 15u) == 0u) &&
        ((((uintptr_t)d_q8_out) & 7u) == 0u)) {
        quantize_bf16_to_q8_rows_4096_kernel<<<rows, 256, 0, st>>>(
            d_w_bf16, d_q8_out, d_scales_out
        );
    } else {
        quantize_bf16_to_q8_rows_general_kernel<<<rows, 256, 0, st>>>(
            d_w_bf16, cols, d_q8_out, d_scales_out
        );
    }
    return (int)cudaGetLastError();
}

int flact_gpu_router_topk_q8(
    const int8_t* d_router_q8,
    const float* d_router_scales,
    const float* d_router_bias,
    const int* d_x_i8,
    const float* d_x_inv_sc,
    int num_experts,
    int hidden,
    int batch,
    int active_k,
    float routed_scaling,
    float* d_scores_scratch,
    int* d_top8_ids,
    float* d_top8_wts,
    void* stream
) {
    if (d_router_q8 == nullptr || d_router_scales == nullptr || d_router_bias == nullptr ||
        d_x_i8 == nullptr || d_x_inv_sc == nullptr ||
        d_top8_ids == nullptr || d_top8_wts == nullptr) {
        return -1;
    }
    const int eff_k = (active_k < 1) ? 1 : (active_k > ROUTER_TOPK ? ROUTER_TOPK : active_k);
    if (num_experts < eff_k || hidden <= 0 || (hidden & 3) != 0 || batch < 1 || batch > MAX_BATCH) {
        return -1;
    }
    cudaStream_t st = to_stream(stream);

    if (d_scores_scratch != nullptr) {
        float* d_scores = d_scores_scratch;
        float* d_probs = d_scores_scratch + (size_t)batch * num_experts;
        const int grid = (num_experts + 3) / 4; // 72 blocks = exact 3x24 SMs for 288 experts!
        #define LAUNCH_RTR_Q8(BVAL) \
            router_gemv_scores_q8_kernel<BVAL><<<grid, 128, 0, st>>>( \
                d_router_q8, d_router_scales, d_router_bias, d_x_i8, d_x_inv_sc, \
                num_experts, hidden, d_scores, d_probs \
            )
        switch (batch) {
            case 1: LAUNCH_RTR_Q8(1); break;
            case 2: LAUNCH_RTR_Q8(2); break;
            case 3: LAUNCH_RTR_Q8(3); break;
            case 4: LAUNCH_RTR_Q8(4); break;
            case 5: LAUNCH_RTR_Q8(5); break;
            case 6: LAUNCH_RTR_Q8(6); break;
            case 7: LAUNCH_RTR_Q8(7); break;
            case 8: LAUNCH_RTR_Q8(8); break;
            default: return -1;
        }
        #undef LAUNCH_RTR_Q8
        if (eff_k == ROUTER_TOPK) {
            router_select_top8_kernel<<<batch, 32, 0, st>>>(
                d_scores, d_probs, num_experts, routed_scaling, d_top8_ids, d_top8_wts
            );
        } else {
            router_select_topk_kernel<<<batch, 32, 0, st>>>(
                d_scores, d_probs, num_experts, eff_k, routed_scaling, d_top8_ids, d_top8_wts
            );
        }
    } else {
        if (num_experts > 1024) return -1;
        router_topk_singleblock_q8_kernel<<<batch, 512, 0, st>>>(
            d_router_q8, d_router_scales, d_router_bias, d_x_i8, d_x_inv_sc,
            num_experts, hidden, eff_k, routed_scaling, d_top8_ids, d_top8_wts
        );
    }
    return (int)cudaGetLastError();
}

int flact_gpu_router_top8_q8(
    const int8_t* d_router_q8,
    const float* d_router_scales,
    const float* d_router_bias,
    const int* d_x_i8,
    const float* d_x_inv_sc,
    int num_experts,
    int hidden,
    int batch,
    float routed_scaling,
    float* d_scores_scratch,
    int* d_top8_ids,
    float* d_top8_wts,
    void* stream
) {
    return flact_gpu_router_topk_q8(
        d_router_q8, d_router_scales, d_router_bias, d_x_i8, d_x_inv_sc,
        num_experts, hidden, batch, ROUTER_TOPK, routed_scaling,
        d_scores_scratch, d_top8_ids, d_top8_wts, stream
    );
}

int flact_gpu_wht_quant_4096(
    const float* d_x,
    const float* d_signs_in,
    int batch,
    int* d_x_i8,
    float* d_x_inv_sc,
    void* stream
) {
    if (d_x == nullptr || d_x_i8 == nullptr || d_x_inv_sc == nullptr || batch < 1) return -1;
    wht_quant_4096_kernel<<<batch, 1024, 0, to_stream(stream)>>>(
        d_x, d_signs_in, d_x_i8, d_x_inv_sc
    );
    return (int)cudaGetLastError();
}

int flact_gpu_inv_wht_add_4096_scaled(
    const float* d_vram_y_rot,
    const float* d_cpu_y_rot,
    const float* d_signs_out,
    const float* d_sh_out,
    int batch,
    const float* h_vram_scale,
    float* d_h_out,
    void* stream
) {
    if (d_h_out == nullptr || batch < 1 || batch > MAX_BATCH) return -1;
    VramScale8 vsc;
    #pragma unroll
    for (int i = 0; i < MAX_BATCH; ++i) {
        vsc.s[i] = (h_vram_scale != nullptr && i < batch) ? h_vram_scale[i] : 1.0f;
    }
    inv_wht_add_4096_kernel<<<batch, 1024, 0, to_stream(stream)>>>(
        d_vram_y_rot, d_cpu_y_rot, d_signs_out, d_sh_out, vsc, d_h_out
    );
    return (int)cudaGetLastError();
}

int flact_gpu_inv_wht_add_4096(
    const float* d_vram_y_rot,
    const float* d_cpu_y_rot,
    const float* d_signs_out,
    const float* d_sh_out,
    int batch,
    float* d_h_out,
    void* stream
) {
    return flact_gpu_inv_wht_add_4096_scaled(
        d_vram_y_rot, d_cpu_y_rot, d_signs_out, d_sh_out, batch, nullptr, d_h_out, stream
    );
}

int flact_gpu_reduce_4stream_rmsnorm(
    const float* d_x4,
    const float* d_final_norm_w,
    int batch,
    float eps,
    float* d_out_normed,
    void* stream
) {
    if (d_x4 == nullptr || d_final_norm_w == nullptr || d_out_normed == nullptr || batch < 1) {
        return -1;
    }
    reduce_4stream_rmsnorm_kernel<<<batch, 256, 0, to_stream(stream)>>>(
        d_x4, d_final_norm_w, eps, d_out_normed
    );
    return (int)cudaGetLastError();
}

int flact_gpu_vec_add_f32(
    const float* d_a,
    const float* d_b,
    int n,
    float* d_out,
    void* stream
) {
    if (d_a == nullptr || d_b == nullptr || d_out == nullptr || n < 0) return -1;
    if (n == 0) return 0;
    cudaStream_t st = to_stream(stream);
    const uintptr_t align_mask = ((uintptr_t)d_a | (uintptr_t)d_b | (uintptr_t)d_out) & 15u;
    if (align_mask == 0u && n >= 4) {
        const int n4 = n >> 2;
        const int grid = (n4 + 255) / 256;
        vec_add_f32_v4_kernel<<<grid, 256, 0, st>>>(d_a, d_b, n, d_out);
    } else {
        const int grid = (n + 255) / 256;
        vec_add_f32_scalar_kernel<<<grid, 256, 0, st>>>(d_a, d_b, n, d_out);
    }
    return (int)cudaGetLastError();
}

int flact_gpu_argmax_conf_f32(
    const float* d_logits,
    int vocab_size,
    int batch,
    int* d_out_id,
    float* d_out_prob,
    void* stream
) {
    if (d_logits == nullptr || d_out_id == nullptr || vocab_size <= 0 || batch < 1) return -1;
    argmax_conf_f32_kernel<<<batch, 1024, 0, to_stream(stream)>>>(
        d_logits, vocab_size, d_out_id, d_out_prob
    );
    return (int)cudaGetLastError();
}

int flact_gpu_topk_f32(
    const float* d_logits,
    int vocab_size,
    int batch,
    int k,
    int* d_out_ids,
    float* d_out_vals,
    void* stream
) {
    if (d_logits == nullptr || d_out_ids == nullptr || d_out_vals == nullptr) return -1;
    if (vocab_size <= 0 || batch < 1 || k < 1 || k > 64 || k > vocab_size) return -1;
    topk_f32_kernel<<<batch, 1024, 0, to_stream(stream)>>>(
        d_logits, vocab_size, k, d_out_ids, d_out_vals
    );
    return (int)cudaGetLastError();
}

int flact_gpu_apply_rep_penalty(
    float* d_logits,
    int vocab_size,
    int batch,
    const int* d_seen_ids,
    int n_seen,
    float rep_pen,
    void* stream
) {
    if (d_logits == nullptr || vocab_size <= 0 || batch < 1 || n_seen < 0) return -1;
    if (n_seen == 0 || fabsf(rep_pen - 1.0f) < 1e-6f) return 0;
    if (d_seen_ids == nullptr || rep_pen <= 0.0f) return -1;

    const float inv_pen = 1.0f / rep_pen;
    cudaStream_t st = to_stream(stream);
    if (vocab_size <= REP_PEN_MAX_BITSET_WORDS * 32) {
        apply_rep_penalty_bitset_kernel<<<batch, 256, 0, st>>>(
            d_logits, vocab_size, d_seen_ids, n_seen, rep_pen, inv_pen
        );
    } else {
        dim3 grid((n_seen + 255) / 256, batch);
        apply_rep_penalty_general_kernel<<<grid, 256, 0, st>>>(
            d_logits, vocab_size, d_seen_ids, n_seen, rep_pen, inv_pen
        );
    }
    return (int)cudaGetLastError();
}

} // extern "C"
