#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>

// ============================================================================
// FLACT RTX 4060 (SM 8.9, 24 SMs, 8 GB VRAM, 218.6 GB/s) Live-Inference Ops
// Target Model: Qwen4-35B-A3B (`qwen4exp`: H=2048, HC=4 -> 8192, GDN V=32)
//
// Standalone auxiliary kernels for 100% logit-accurate live inference:
//   1. `qwen4_gpu_embed_init_x4`    : Broadcast `[B, 2048]` -> 4-stream `[B, 8192]`
//   2. `qwen4_gpu_beta_alpha_f32_b` : Exact FP32 DeltaNet `[64, 2048]` -> beta[32], alpha[32]
//   3. `qwen4_gpu_ple_block_b`      : Exact `blk.1` Engram PLE (BF16 key/val, grouped norms,
//                                     signed-sqrt sigmoid gate, dilated k=4/d=3 causal conv1d,
//                                     SiLU, residual add, verify/commit history management)
//      + `qwen4_gpu_ple_scratch_bytes` / `qwen4_gpu_ple_commit_hist`
//   4. `qwen4_gpu_mtp_eh_proj_b`    : Exact Layer 40 MTP `nextn.eh_proj` (global 8192 hnorm,
//                                     2048 enorm, per-stream concat 4096 -> Zero-LUT Q4 GEMV)
//   5. `qwen4_gpu_argmax_f32`       : Deterministic vectorized GPU argmax over `[B, vocab]`
//
// All internal symbols use `qwen4_lo_` / `QWEN4_LO_` prefixes so ZERO symbols
// collide with `qwen4_gpu.cu` or `qwen4_moe_fast.cu` under `+whole-archive`.
// Pure FP32 (`float`, `rsqrtf`, `__fsqrt_rn`, `__fdiv_rn`) — ZERO `double`.
// 100% CUDA-Graph capturable (zero host syncs, zero allocations, zero global state).
// ============================================================================

static constexpr int   QWEN4_LO_HIDDEN        = 2048;
static constexpr int   QWEN4_LO_HC_MULT       = 4;
static constexpr int   QWEN4_LO_HC_DIM        = QWEN4_LO_HC_MULT * QWEN4_LO_HIDDEN; // 8192
static constexpr int   QWEN4_LO_MAX_BATCH     = 4;
static constexpr int   QWEN4_LO_GDN_V_HEADS   = 32;
static constexpr int   QWEN4_LO_PLE_CONV_K    = 4;
static constexpr int   QWEN4_LO_PLE_CONV_DIL  = 3;
static constexpr int   QWEN4_LO_PLE_HIST      = (QWEN4_LO_PLE_CONV_K - 1) * QWEN4_LO_PLE_CONV_DIL; // 9
static constexpr float QWEN4_LO_INV_SQRT_2048 = 0.02209708691207961f; // 1 / sqrt(2048)

// Zero-LUT 16-level Lloyd-Max Q4 int8 levels (bit-exact with qwen4_gpu.cu & flact-core/src/q4.rs):
//   {-27,-21,-17,-14} = 0xF2EFEBE5
//   {-11, -8, -5, -2} = 0xFEFBF8F5
//   { +2, +5, +8,+11} = 0x0B080502
//   {+14,+17,+21,+27} = 0x1B15110E
static constexpr uint32_t QWEN4_LO_Q4_0 = 0xF2EFEBE5u;
static constexpr uint32_t QWEN4_LO_Q4_1 = 0xFEFBF8F5u;
static constexpr uint32_t QWEN4_LO_Q4_2 = 0x0B080502u;
static constexpr uint32_t QWEN4_LO_Q4_3 = 0x1B15110Eu;

// ============================================================================
// Internal Device & Stream Helpers (all `qwen4_lo_` prefixed)
// ============================================================================

static inline cudaStream_t qwen4_lo_to_stream(void* s) {
    return reinterpret_cast<cudaStream_t>(s);
}

__device__ __forceinline__ float2 qwen4_lo_bf16x2_u32_to_f2(uint32_t bits) {
    __nv_bfloat162 v;
    *reinterpret_cast<uint32_t*>(&v) = bits;
    return __bfloat1622float2(v);
}

__device__ __forceinline__ float qwen4_lo_f16_u16_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float qwen4_lo_sigmoid_f(float x) {
    return __fdiv_rn(1.0f, 1.0f + expf(-x));
}

__device__ __forceinline__ float qwen4_lo_silu_f(float x) {
    return __fdiv_rn(x, 1.0f + expf(-x));
}

__device__ __forceinline__ int qwen4_lo_warp_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float qwen4_lo_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float qwen4_lo_warp_allreduce_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float qwen4_lo_warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float qwen4_lo_warp_allreduce_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ int qwen4_lo_unpack_q4(uint32_t sel) {
    const uint32_t s7 = sel & 0x7777u;
    const int lo8 = (int)__byte_perm(QWEN4_LO_Q4_0, QWEN4_LO_Q4_1, s7);
    const int hi8 = (int)__byte_perm(QWEN4_LO_Q4_2, QWEN4_LO_Q4_3, s7);
    return (int)__byte_perm(lo8, hi8, 0x3210u | ((sel & 0x8888u) >> 1));
}

__device__ __forceinline__ int qwen4_lo_pack_f4_to_i8x4(float4 v, float sc) {
    const uint32_t b0 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.x * sc, -127.0f), 127.0f));
    const uint32_t b1 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.y * sc, -127.0f), 127.0f));
    const uint32_t b2 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.z * sc, -127.0f), 127.0f));
    const uint32_t b3 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.w * sc, -127.0f), 127.0f));
    return (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// ============================================================================
// 1. Embed Broadcast: `[batch, 2048]` -> 4-Stream Hyper-Connection `[batch, 8192]`
//    `qwen4exp.cpp` lines 506-510: 4 identical copies per token.
// ============================================================================

__global__ void __launch_bounds__(32, 8) qwen4_lo_embed_init_x4_kernel(
    const float* d_embd, // [batch, 2048]
    float* d_x4          // [batch, 8192]
) {
    const int d4 = (int)blockIdx.x * 32 + (int)threadIdx.x; // 0..511 (512 float4 = 2048 floats)
    const int b  = (int)blockIdx.y;                         // 0..batch-1

    const float4 v = reinterpret_cast<const float4*>(d_embd + (size_t)b * QWEN4_LO_HIDDEN)[d4];
    float4* dst = reinterpret_cast<float4*>(d_x4 + (size_t)b * QWEN4_LO_HC_DIM);
    dst[0 * 512 + d4] = v;
    dst[1 * 512 + d4] = v;
    dst[2 * 512 + d4] = v;
    dst[3 * 512 + d4] = v;
}

// ============================================================================
// 2. DeltaNet `ssm_beta_alpha` Exact FP32 GEMV (`[64, 2048]`)
//    `qwen4exp.cpp` lines 1388-1396: rows 0..31 -> beta_raw, rows 32..63 -> alpha_raw.
//    32 blocks x 64 threads (2 warps/block = 2 rows/block -> all 24 SMs active in 1 wave).
// ============================================================================

template <int B>
__global__ void __launch_bounds__(64, 6) qwen4_lo_beta_alpha_f32_kernel(
    const float* __restrict__ d_w_f32, // [64, 2048] row-major
    const float* __restrict__ d_x,     // [B, 2048]
    float* __restrict__ d_beta_raw,    // [B, 32]
    float* __restrict__ d_alpha_raw    // [B, 32]
) {
    static constexpr int K_TILE = 1024;
    __shared__ alignas(16) float s_x[B][K_TILE]; // 4..16 KB (fits 3+ blocks/SM on SM 8.9)

    const int tid  = (int)threadIdx.x; // 0..63
    const int wid  = tid >> 5;         // 0..1
    const int lane = tid & 31;         // 0..31
    const int row  = (int)blockIdx.x * 2 + wid; // 0..63 exact

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        const int k_off = tile * K_TILE;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float4* src = reinterpret_cast<const float4*>(d_x + (size_t)t * QWEN4_LO_HIDDEN + k_off);
            float4* dst = reinterpret_cast<float4*>(s_x[t]);
            // 256 float4s / 64 threads = 4 coalesced float4 loads/thread
            dst[tid +   0] = src[tid +   0];
            dst[tid +  64] = src[tid +  64];
            dst[tid + 128] = src[tid + 128];
            dst[tid + 192] = src[tid + 192];
        }
        __syncthreads();

        const float4* row4 = reinterpret_cast<const float4*>(
            d_w_f32 + (size_t)row * QWEN4_LO_HIDDEN + k_off
        );
        #pragma unroll 2
        for (int k = 0; k < 8; ++k) {
            const int idx = lane + k * 32; // 0..255 (1024 floats)
            const float4 wv = row4[idx];
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float4 xv = reinterpret_cast<const float4*>(s_x[t])[idx];
                acc[t] = __fmaf_rn(wv.x, xv.x, acc[t]);
                acc[t] = __fmaf_rn(wv.y, xv.y, acc[t]);
                acc[t] = __fmaf_rn(wv.z, xv.z, acc[t]);
                acc[t] = __fmaf_rn(wv.w, xv.w, acc[t]);
            }
        }
        if (tile == 0) __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const float dot = qwen4_lo_warp_sum_f32(acc[t]);
        if (lane == 0) {
            if (row < QWEN4_LO_GDN_V_HEADS) {
                d_beta_raw[(size_t)t * QWEN4_LO_GDN_V_HEADS + row] = dot;
            } else {
                d_alpha_raw[(size_t)t * QWEN4_LO_GDN_V_HEADS + (row - QWEN4_LO_GDN_V_HEADS)] = dot;
            }
        }
    }
}

// ============================================================================
// 3. Exact `blk.1` Engram PLE Block (`qwen4exp.cpp` lines 1738-1823)
//    Stage 1: Fused BF16 GEMV for `ple_key[8192, 2048]` + `ple_val[2048, 2048]`
//    Stage 2: Fused grouped RMSNorm(key, qry) -> per-stream scaled dot ->
//             `sigmoid(sgn(s) * sqrt(max(|s|, 1e-6f)))` -> `gated = val * gate` ->
//             grouped RMSNorm(gated, norm_conv) -> `d_ple_norm_out`
//    Stage 3: Dilated causal depthwise conv1d (`kern=4, dil=3, hist=9`, taps
//             at `t-9, t-6, t-3, t`) -> SiLU -> `d_x4 += gated + silu(conv)` +
//             optional in-place `d_conv_hist` shift
// ============================================================================

// Stage 1: Fused `ple_key` (blocks 0..511 -> 8192 rows) + `ple_val` (blocks 512..639 -> 2048 rows)
// 16 rows/block (8 warps x 2 rows/warp), 128-bit `uint4` BF16 loads (8 BF16/load), `K_TILE=1024`.
template <int B>
__global__ void __launch_bounds__(256, 3) qwen4_lo_ple_kv_bf16_kernel(
    const float* __restrict__ d_ple_emb,        // [B, 2048]
    const uint16_t* __restrict__ d_ple_key_bf16,// [8192, 2048]
    const uint16_t* __restrict__ d_ple_val_bf16,// [2048, 2048]
    float* __restrict__ d_key_out,              // [B, 8192]
    float* __restrict__ d_val_out               // [B, 2048]
) {
    static constexpr int K_TILE = 1024;
    static constexpr int KEY_BLOCKS = QWEN4_LO_HC_DIM / 16; // 512
    __shared__ alignas(16) float s_x[B][K_TILE];            // 4..16 KB

    const int tid  = (int)threadIdx.x; // 0..255
    const int wid  = tid >> 5;         // 0..7
    const int lane = tid & 31;         // 0..31

    const bool is_val = ((int)blockIdx.x >= KEY_BLOCKS);
    const uint16_t* w_base = is_val ? d_ple_val_bf16 : d_ple_key_bf16;
    const int row0 = (is_val ? ((int)blockIdx.x - KEY_BLOCKS) : (int)blockIdx.x) * 16 + wid * 2;

    float acc[2][B];
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        #pragma unroll
        for (int t = 0; t < B; ++t) acc[m][t] = 0.0f;
    }

    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        const int k_off = tile * K_TILE;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float4* src = reinterpret_cast<const float4*>(
                d_ple_emb + (size_t)t * QWEN4_LO_HIDDEN + k_off
            );
            reinterpret_cast<float4*>(s_x[t])[tid] = src[tid]; // 256 float4 = 1024 floats
        }
        __syncthreads();

        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const uint4* row_u4 = reinterpret_cast<const uint4*>(
                w_base + (size_t)(row0 + m) * QWEN4_LO_HIDDEN + k_off
            );
            // 1024 BF16 = 128 uint4 -> 4 uint4/lane
            #pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                const int idx = lane + k * 32; // 0..127
                const uint4 raw = row_u4[idx];
                const float2 f0 = qwen4_lo_bf16x2_u32_to_f2(raw.x);
                const float2 f1 = qwen4_lo_bf16x2_u32_to_f2(raw.y);
                const float2 f2 = qwen4_lo_bf16x2_u32_to_f2(raw.z);
                const float2 f3 = qwen4_lo_bf16x2_u32_to_f2(raw.w);
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    const float4* sx4 = reinterpret_cast<const float4*>(s_x[t]);
                    const float4 x0 = sx4[idx * 2 + 0];
                    const float4 x1 = sx4[idx * 2 + 1];
                    acc[m][t] = __fmaf_rn(f0.x, x0.x, acc[m][t]);
                    acc[m][t] = __fmaf_rn(f0.y, x0.y, acc[m][t]);
                    acc[m][t] = __fmaf_rn(f1.x, x0.z, acc[m][t]);
                    acc[m][t] = __fmaf_rn(f1.y, x0.w, acc[m][t]);
                    acc[m][t] = __fmaf_rn(f2.x, x1.x, acc[m][t]);
                    acc[m][t] = __fmaf_rn(f2.y, x1.y, acc[m][t]);
                    acc[m][t] = __fmaf_rn(f3.x, x1.z, acc[m][t]);
                    acc[m][t] = __fmaf_rn(f3.y, x1.w, acc[m][t]);
                }
            }
        }
        if (tile == 0) __syncthreads();
    }

    float* out_base = is_val ? d_val_out : d_key_out;
    const int out_stride = is_val ? QWEN4_LO_HIDDEN : QWEN4_LO_HC_DIM;
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int row = row0 + m;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float dot = qwen4_lo_warp_sum_f32(acc[m][t]);
            if (lane == 0) {
                out_base[(size_t)t * out_stride + row] = dot;
            }
        }
    }
}

// Stage 2: Fused per-stream (4 x 2048) grouped RMSNorm(key, query) + scaled dot +
// exact sgn-sqrt-sigmoid gate + `gated = value * gate` + grouped RMSNorm(gated, norm_conv).
// Grid: (4, batch), Block: 256 threads (2 float4s/thread = 2048 floats/stream).
__global__ void __launch_bounds__(256, 4) qwen4_lo_ple_gate_norm_kernel(
    const float* __restrict__ d_key,        // [batch, 8192]
    const float* __restrict__ d_value,      // [batch, 2048]
    const float* __restrict__ d_x4,         // [batch, 8192]
    const float* __restrict__ d_norm_key,   // [8192]
    const float* __restrict__ d_norm_query, // [8192]
    const float* __restrict__ d_norm_conv,  // [8192]
    float eps,
    float* __restrict__ d_gated_out,        // [batch, 8192]
    float* __restrict__ d_ple_norm_out      // [batch, 8192]
) {
    // Dedicated reduction buffers per barrier eliminate any WAR SMEM race.
    __shared__ float s_ssk[8];
    __shared__ float s_ssq[8];
    __shared__ float s_dot[8];
    __shared__ float s_ssg[8];

    const int s    = (int)blockIdx.x;  // stream 0..3
    const int b    = (int)blockIdx.y;  // token 0..batch-1
    const int tid  = (int)threadIdx.x; // 0..255
    const int wid  = tid >> 5;         // 0..7
    const int lane = tid & 31;         // 0..31

    const size_t stream_off = (size_t)b * QWEN4_LO_HC_DIM + (size_t)s * QWEN4_LO_HIDDEN;
    const size_t w_off      = (size_t)s * QWEN4_LO_HIDDEN;
    const size_t v_off      = (size_t)b * QWEN4_LO_HIDDEN;

    const float4* k4  = reinterpret_cast<const float4*>(d_key + stream_off);
    const float4* q4  = reinterpret_cast<const float4*>(d_x4 + stream_off);
    const float4* nk4 = reinterpret_cast<const float4*>(d_norm_key + w_off);
    const float4* nq4 = reinterpret_cast<const float4*>(d_norm_query + w_off);
    const float4* nc4 = reinterpret_cast<const float4*>(d_norm_conv + w_off);
    const float4* v4  = reinterpret_cast<const float4*>(d_value + v_off);
    float4* g4        = reinterpret_cast<float4*>(d_gated_out + stream_off);
    float4* no4       = reinterpret_cast<float4*>(d_ple_norm_out + stream_off);

    // 1. Load key & query (d_x4) and compute per-stream RMS denominators
    const float4 k0 = k4[tid];
    const float4 k1 = k4[tid + 256];
    const float4 q0 = q4[tid];
    const float4 q1 = q4[tid + 256];

    float ss_k = 0.0f;
    ss_k = __fmaf_rn(k0.x, k0.x, ss_k);
    ss_k = __fmaf_rn(k0.y, k0.y, ss_k);
    ss_k = __fmaf_rn(k0.z, k0.z, ss_k);
    ss_k = __fmaf_rn(k0.w, k0.w, ss_k);
    ss_k = __fmaf_rn(k1.x, k1.x, ss_k);
    ss_k = __fmaf_rn(k1.y, k1.y, ss_k);
    ss_k = __fmaf_rn(k1.z, k1.z, ss_k);
    ss_k = __fmaf_rn(k1.w, k1.w, ss_k);

    float ss_q = 0.0f;
    ss_q = __fmaf_rn(q0.x, q0.x, ss_q);
    ss_q = __fmaf_rn(q0.y, q0.y, ss_q);
    ss_q = __fmaf_rn(q0.z, q0.z, ss_q);
    ss_q = __fmaf_rn(q0.w, q0.w, ss_q);
    ss_q = __fmaf_rn(q1.x, q1.x, ss_q);
    ss_q = __fmaf_rn(q1.y, q1.y, ss_q);
    ss_q = __fmaf_rn(q1.z, q1.z, ss_q);
    ss_q = __fmaf_rn(q1.w, q1.w, ss_q);

    ss_k = qwen4_lo_warp_sum_f32(ss_k);
    ss_q = qwen4_lo_warp_sum_f32(ss_q);
    if (lane == 0) {
        s_ssk[wid] = ss_k;
        s_ssq[wid] = ss_q;
    }
    __syncthreads();

    const float tot_k = ((s_ssk[0] + s_ssk[1]) + (s_ssk[2] + s_ssk[3])) +
                        ((s_ssk[4] + s_ssk[5]) + (s_ssk[6] + s_ssk[7]));
    const float tot_q = ((s_ssq[0] + s_ssq[1]) + (s_ssq[2] + s_ssq[3])) +
                        ((s_ssq[4] + s_ssq[5]) + (s_ssq[6] + s_ssq[7]));
    const float inv_k = rsqrtf(tot_k * (1.0f / (float)QWEN4_LO_HIDDEN) + eps);
    const float inv_q = rsqrtf(tot_q * (1.0f / (float)QWEN4_LO_HIDDEN) + eps);

    // 2. Grouped RMSNorm(key) . Grouped RMSNorm(query)
    const float4 nk0 = nk4[tid];
    const float4 nq0 = nq4[tid];
    float dot = 0.0f;
    dot = __fmaf_rn((k0.x * inv_k) * nk0.x, (q0.x * inv_q) * nq0.x, dot);
    dot = __fmaf_rn((k0.y * inv_k) * nk0.y, (q0.y * inv_q) * nq0.y, dot);
    dot = __fmaf_rn((k0.z * inv_k) * nk0.z, (q0.z * inv_q) * nq0.z, dot);
    dot = __fmaf_rn((k0.w * inv_k) * nk0.w, (q0.w * inv_q) * nq0.w, dot);

    const float4 nk1 = nk4[tid + 256];
    const float4 nq1 = nq4[tid + 256];
    dot = __fmaf_rn((k1.x * inv_k) * nk1.x, (q1.x * inv_q) * nq1.x, dot);
    dot = __fmaf_rn((k1.y * inv_k) * nk1.y, (q1.y * inv_q) * nq1.y, dot);
    dot = __fmaf_rn((k1.z * inv_k) * nk1.z, (q1.z * inv_q) * nq1.z, dot);
    dot = __fmaf_rn((k1.w * inv_k) * nk1.w, (q1.w * inv_q) * nq1.w, dot);

    dot = qwen4_lo_warp_sum_f32(dot);
    if (lane == 0) s_dot[wid] = dot;
    __syncthreads();

    // 3. Exact sgn-sqrt-sigmoid gate, broadcast value * gate, and RMSNorm(gated)
    const float dot_tot = ((s_dot[0] + s_dot[1]) + (s_dot[2] + s_dot[3])) +
                          ((s_dot[4] + s_dot[5]) + (s_dot[6] + s_dot[7]));
    const float s_val = dot_tot * QWEN4_LO_INV_SQRT_2048;
    const float sgn   = (s_val > 0.0f) ? 1.0f : ((s_val < 0.0f) ? -1.0f : 0.0f);
    const float mag   = __fsqrt_rn(fmaxf(fabsf(s_val), 1e-6f));
    const float gate  = qwen4_lo_sigmoid_f(sgn * mag);

    const float4 v0 = v4[tid];
    const float4 v1 = v4[tid + 256];
    float4 gv0, gv1;
    gv0.x = v0.x * gate;
    gv0.y = v0.y * gate;
    gv0.z = v0.z * gate;
    gv0.w = v0.w * gate;
    gv1.x = v1.x * gate;
    gv1.y = v1.y * gate;
    gv1.z = v1.z * gate;
    gv1.w = v1.w * gate;
    g4[tid]       = gv0;
    g4[tid + 256] = gv1;

    float ss_g = 0.0f;
    ss_g = __fmaf_rn(gv0.x, gv0.x, ss_g);
    ss_g = __fmaf_rn(gv0.y, gv0.y, ss_g);
    ss_g = __fmaf_rn(gv0.z, gv0.z, ss_g);
    ss_g = __fmaf_rn(gv0.w, gv0.w, ss_g);
    ss_g = __fmaf_rn(gv1.x, gv1.x, ss_g);
    ss_g = __fmaf_rn(gv1.y, gv1.y, ss_g);
    ss_g = __fmaf_rn(gv1.z, gv1.z, ss_g);
    ss_g = __fmaf_rn(gv1.w, gv1.w, ss_g);

    ss_g = qwen4_lo_warp_sum_f32(ss_g);
    if (lane == 0) s_ssg[wid] = ss_g;
    __syncthreads();

    const float tot_g = ((s_ssg[0] + s_ssg[1]) + (s_ssg[2] + s_ssg[3])) +
                        ((s_ssg[4] + s_ssg[5]) + (s_ssg[6] + s_ssg[7]));
    const float inv_g = rsqrtf(tot_g * (1.0f / (float)QWEN4_LO_HIDDEN) + eps);

    const float4 nc0 = nc4[tid];
    const float4 nc1 = nc4[tid + 256];
    float4 no0, no1;
    no0.x = (gv0.x * inv_g) * nc0.x;
    no0.y = (gv0.y * inv_g) * nc0.y;
    no0.z = (gv0.z * inv_g) * nc0.z;
    no0.w = (gv0.w * inv_g) * nc0.w;
    no1.x = (gv1.x * inv_g) * nc1.x;
    no1.y = (gv1.y * inv_g) * nc1.y;
    no1.z = (gv1.z * inv_g) * nc1.z;
    no1.w = (gv1.w * inv_g) * nc1.w;
    no4[tid]       = no0;
    no4[tid + 256] = no1;
}

// Stage 3: Dilated depthwise causal conv1d (kern=4, dil=3, hist=9) + SiLU + residual add
// + optional race-free in-place history shift (all `line[]` indices are compile-time constants!).
template <int B>
__global__ void __launch_bounds__(128, 6) qwen4_lo_ple_conv1d_silu_add_kernel(
    const float* __restrict__ d_ple_norm_out, // [B, 8192]
    const float* __restrict__ d_gated,        // [B, 8192]
    const float* __restrict__ d_conv_w,       // [8192, 4] (4 taps contiguous per channel)
    int accept_count,                         // <= 0: immutable hist; 1..=B: immediate shift
    float* __restrict__ d_conv_hist,          // [9, 8192] (slot 0 = t-9, slot 8 = t-1)
    float* __restrict__ d_x4_inout            // [B, 8192] updated in-place
) {
    const int c = (int)blockIdx.x * 128 + (int)threadIdx.x; // 0..8191

    // Virtual timeline P[0..8] = d_conv_hist[0..8, c], P[9..9+B-1] = norm_c[0..B-1, c]
    float line[QWEN4_LO_PLE_HIST + B];
    #pragma unroll
    for (int i = 0; i < QWEN4_LO_PLE_HIST; ++i) {
        line[i] = d_conv_hist[(size_t)i * QWEN4_LO_HC_DIM + c];
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        line[QWEN4_LO_PLE_HIST + t] = d_ple_norm_out[(size_t)t * QWEN4_LO_HC_DIM + c];
    }

    const float4 wc = reinterpret_cast<const float4*>(d_conv_w)[c];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        // Exact qwen4exp.cpp lines 1779 & 1802:
        //   conv[t, c] = sum_{k=0..3} w[c*4 + k] * P[9 + t - (3 - k) * 3]
        //   taps at t-9 (line[t+0]), t-6 (line[t+3]), t-3 (line[t+6]), t (line[t+9])
        const float conv = __fmaf_rn(line[t + 9], wc.w,
                           __fmaf_rn(line[t + 6], wc.z,
                           __fmaf_rn(line[t + 3], wc.y, line[t] * wc.x)));
        const size_t off = (size_t)t * QWEN4_LO_HC_DIM + c;
        d_x4_inout[off] += (d_gated[off] + qwen4_lo_silu_f(conv));
    }

    // Shift history in-place with compile-time constant indices -> 0 register spills!
    if (accept_count == 1) {
        #pragma unroll
        for (int i = 0; i < QWEN4_LO_PLE_HIST; ++i) {
            d_conv_hist[(size_t)i * QWEN4_LO_HC_DIM + c] = line[1 + i];
        }
    } else if constexpr (B >= 2) {
        if (accept_count == 2) {
            #pragma unroll
            for (int i = 0; i < QWEN4_LO_PLE_HIST; ++i) {
                d_conv_hist[(size_t)i * QWEN4_LO_HC_DIM + c] = line[2 + i];
            }
        } else if constexpr (B >= 3) {
            if (accept_count == 3) {
                #pragma unroll
                for (int i = 0; i < QWEN4_LO_PLE_HIST; ++i) {
                    d_conv_hist[(size_t)i * QWEN4_LO_HC_DIM + c] = line[3 + i];
                }
            } else if constexpr (B >= 4) {
                if (accept_count == 4) {
                    #pragma unroll
                    for (int i = 0; i < QWEN4_LO_PLE_HIST; ++i) {
                        d_conv_hist[(size_t)i * QWEN4_LO_HC_DIM + c] = line[4 + i];
                    }
                }
            }
        }
    }
}

// Deferred PLE conv history commit: shifts `d_conv_hist[9, 8192]` left by ACC (1..=4)
// and appends `d_ple_norm_out[0..ACC)`. Reads only the `9 - ACC` surviving slots + `ACC` new slots!
template <int ACC>
__global__ void __launch_bounds__(128, 6) qwen4_lo_ple_commit_hist_kernel(
    const float* __restrict__ d_ple_norm_out, // [>= ACC, 8192]
    float* __restrict__ d_conv_hist           // [9, 8192]
) {
    const int c = (int)blockIdx.x * 128 + (int)threadIdx.x; // 0..8191
    float next_hist[QWEN4_LO_PLE_HIST];
    #pragma unroll
    for (int i = 0; i < QWEN4_LO_PLE_HIST - ACC; ++i) {
        next_hist[i] = d_conv_hist[(size_t)(i + ACC) * QWEN4_LO_HC_DIM + c];
    }
    #pragma unroll
    for (int i = 0; i < ACC; ++i) {
        next_hist[(QWEN4_LO_PLE_HIST - ACC) + i] = d_ple_norm_out[(size_t)i * QWEN4_LO_HC_DIM + c];
    }
    #pragma unroll
    for (int i = 0; i < QWEN4_LO_PLE_HIST; ++i) {
        d_conv_hist[(size_t)i * QWEN4_LO_HC_DIM + c] = next_hist[i];
    }
}

// ============================================================================
// 4. Exact Layer 40 MTP `nextn.eh_proj` (`qwen4exp.cpp` lines 333, 649-661)
//    Stage 1: Fused global 8192 RMSNorm (`d_hnorm`) + 2048 RMSNorm (`d_enorm`) +
//             per-stream concat `[e_norm ; h_norm[s]]` (4096) + symmetric int8 quant!
//             Only 448 B SMEM, 2 barriers, zero FP32 scratch intermediates.
//    Stage 2: Single-pass Zero-LUT Q4 GEMV (`[2048, 4096]` x `[4*B, 4096]` -> `[B, 8192]`),
//             reads 4 MiB Q4 weight matrix ONCE across all `4*B` streams (`<= 16 KB` SMEM).
// ============================================================================

__global__ void __launch_bounds__(512, 2) qwen4_lo_mtp_eh_norm_quant_kernel(
    const float* __restrict__ d_tok_embd, // [batch, 2048]
    const float* __restrict__ d_h_x4,     // [batch, 8192]
    const float* __restrict__ d_enorm,    // [2048]
    const float* __restrict__ d_hnorm,    // [8192]
    float eps,
    int* __restrict__ d_eh_i8,            // [batch * 4, 1024] (4096 int8 per stream)
    float* __restrict__ d_eh_inv_sc       // [batch * 4]
) {
    __shared__ float s_ss_e[16];
    __shared__ float s_ss_h[16];
    __shared__ float s_max_e[16];
    __shared__ float s_max_h[QWEN4_LO_HC_MULT][16];

    const int b    = (int)blockIdx.x;  // 0..batch-1
    const int tid  = (int)threadIdx.x; // 0..511 (16 warps; 512 float4 = 2048 floats!)
    const int wid  = tid >> 5;         // 0..15
    const int lane = tid & 31;         // 0..31

    // 1. Load tok_embd[b] (1 float4/thread) and ALL 4 streams of h_x4[b] (4 float4/thread)
    float4 ev = reinterpret_cast<const float4*>(d_tok_embd + (size_t)b * QWEN4_LO_HIDDEN)[tid];
    float ss_e = __fmaf_rn(ev.x, ev.x, 0.0f);
    ss_e = __fmaf_rn(ev.y, ev.y, ss_e);
    ss_e = __fmaf_rn(ev.z, ev.z, ss_e);
    ss_e = __fmaf_rn(ev.w, ev.w, ss_e);

    const float4* h_base = reinterpret_cast<const float4*>(d_h_x4 + (size_t)b * QWEN4_LO_HC_DIM);
    float4 hv[QWEN4_LO_HC_MULT];
    float ss_h = 0.0f;
    #pragma unroll
    for (int s = 0; s < QWEN4_LO_HC_MULT; ++s) {
        const float4 v = h_base[s * 512 + tid];
        hv[s] = v;
        ss_h = __fmaf_rn(v.x, v.x, ss_h);
        ss_h = __fmaf_rn(v.y, v.y, ss_h);
        ss_h = __fmaf_rn(v.z, v.z, ss_h);
        ss_h = __fmaf_rn(v.w, v.w, ss_h);
    }

    ss_e = qwen4_lo_warp_sum_f32(ss_e);
    ss_h = qwen4_lo_warp_sum_f32(ss_h);
    if (lane == 0) {
        s_ss_e[wid] = ss_e;
        s_ss_h[wid] = ss_h;
    }
    __syncthreads();

    // Global RMS: 2048 for e_norm, FULL 8192 for h_norm (exact qwen4exp.cpp line 333 & 649!)
    const float tot_e = qwen4_lo_warp_allreduce_sum_f32((lane < 16) ? s_ss_e[lane] : 0.0f);
    const float tot_h = qwen4_lo_warp_allreduce_sum_f32((lane < 16) ? s_ss_h[lane] : 0.0f);
    const float inv_e = rsqrtf(tot_e * (1.0f / (float)QWEN4_LO_HIDDEN) + eps);
    const float inv_h = rsqrtf(tot_h * (1.0f / (float)QWEN4_LO_HC_DIM) + eps);

    // 2. Apply enorm & hnorm weights and reduce per-stream max_abs for symmetric int8 quant
    const float4 ew = reinterpret_cast<const float4*>(d_enorm)[tid];
    ev.x = (ev.x * inv_e) * ew.x;
    ev.y = (ev.y * inv_e) * ew.y;
    ev.z = (ev.z * inv_e) * ew.z;
    ev.w = (ev.w * inv_e) * ew.w;
    const float lm_e = qwen4_lo_warp_max_f32(
        fmaxf(fmaxf(fabsf(ev.x), fabsf(ev.y)), fmaxf(fabsf(ev.z), fabsf(ev.w)))
    );
    if (lane == 0) s_max_e[wid] = lm_e;

    const float4* hw_base = reinterpret_cast<const float4*>(d_hnorm);
    #pragma unroll
    for (int s = 0; s < QWEN4_LO_HC_MULT; ++s) {
        const float4 hw = hw_base[s * 512 + tid];
        hv[s].x = (hv[s].x * inv_h) * hw.x;
        hv[s].y = (hv[s].y * inv_h) * hw.y;
        hv[s].z = (hv[s].z * inv_h) * hw.z;
        hv[s].w = (hv[s].w * inv_h) * hw.w;
        const float lm_h = qwen4_lo_warp_max_f32(
            fmaxf(fmaxf(fabsf(hv[s].x), fabsf(hv[s].y)), fmaxf(fabsf(hv[s].z), fabsf(hv[s].w)))
        );
        if (lane == 0) s_max_h[s][wid] = lm_h;
    }
    __syncthreads();

    // 3. Pack concat(e_norm[0..2048], h_norm[s*2048..(s+1)*2048]) to int8 for each stream s
    const float max_e = qwen4_lo_warp_allreduce_max_f32((lane < 16) ? s_max_e[lane] : 0.0f);
    #pragma unroll
    for (int s = 0; s < QWEN4_LO_HC_MULT; ++s) {
        const float max_hs = qwen4_lo_warp_allreduce_max_f32((lane < 16) ? s_max_h[s][lane] : 0.0f);
        const float m = fmaxf(fmaxf(max_e, max_hs), 1e-12f);
        const float sc = 127.0f / m;
        const int vec_idx = b * QWEN4_LO_HC_MULT + s;
        if (tid == 0) {
            d_eh_inv_sc[vec_idx] = m * (1.0f / 127.0f);
        }
        int* dst = d_eh_i8 + (size_t)vec_idx * 1024;
        dst[tid]       = qwen4_lo_pack_f4_to_i8x4(ev,    sc); // [0..2047]
        dst[tid + 512] = qwen4_lo_pack_f4_to_i8x4(hv[s], sc); // [2048..4095]
    }
}

// Stage 2: Single-pass Zero-LUT Q4 GEMV (`[2048, 4096]` x `[4*B, 4096]` -> `[B, 8192]`)
// Grid: 256 blocks (8 warps/block = 8 rows/block -> exact 2048 rows), SMEM <= 16 KB!
template <int B, int K_TILE>
__global__ void __launch_bounds__(256, 3) qwen4_lo_mtp_eh_q4_gemv_kernel(
    const uint8_t* __restrict__ d_eh_q4,    // [2048, 2048] B (4096 Q4 cols)
    const float* __restrict__ d_eh_scales,  // [2048]
    const int* __restrict__ d_eh_i8,        // [4*B, 1024]
    const float* __restrict__ d_eh_inv_sc,  // [4*B]
    float* __restrict__ d_x4_out            // [B, 8192] (= [4*B, 2048])
) {
    static constexpr int V            = QWEN4_LO_HC_MULT * B; // 4, 8, 12, 16
    static constexpr int TILES        = 4096 / K_TILE;        // 1, 2, 4, 4
    static constexpr int TILE_I32     = K_TILE / 4;           // 1024, 512, 256, 256
    static constexpr int TILE_U4      = TILE_I32 / 4;         // 256, 128, 64, 64
    static constexpr int TILE_W_BYTES = K_TILE / 2;           // 2048, 1024, 512, 512
    static constexpr int K_ITERS      = K_TILE / 1024;        // 4, 2, 1, 1
    static constexpr int V_PER_PASS   = 256 / TILE_U4;        // 1, 2, 4, 4
    static constexpr int PASSES       = V / V_PER_PASS;       // 4, 4, 3, 4

    __shared__ alignas(16) int s_x[V][TILE_I32]; // <= 16 KB for all B=1..4

    const int tid  = (int)threadIdx.x; // 0..255
    const int wid  = tid >> 5;         // 0..7
    const int lane = tid & 31;         // 0..31
    const int row  = (int)blockIdx.x * 8 + wid; // 0..2047 exact

    const int v_sub = tid / TILE_U4;
    const int u_sub = tid & (TILE_U4 - 1);

    int acc[V];
    #pragma unroll
    for (int v = 0; v < V; ++v) acc[v] = 0;

    #pragma unroll 1
    for (int tile = 0; tile < TILES; ++tile) {
        #pragma unroll 1
        for (int p = 0; p < PASSES; ++p) {
            const int v = p * V_PER_PASS + v_sub;
            const uint4* src = reinterpret_cast<const uint4*>(
                d_eh_i8 + (size_t)v * 1024 + (size_t)tile * TILE_I32
            );
            reinterpret_cast<uint4*>(s_x[v])[u_sub] = src[u_sub];
        }
        __syncthreads();

        const uint4* row_v4 = reinterpret_cast<const uint4*>(
            d_eh_q4 + (size_t)row * 2048 + (size_t)tile * TILE_W_BYTES
        );
        #pragma unroll 1
        for (int k = 0; k < K_ITERS; ++k) {
            const int v4_idx = lane + k * 32;
            const uint4 c = row_v4[v4_idx];
            const uint32_t ws[4] = {c.x, c.y, c.z, c.w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int q0 = qwen4_lo_unpack_q4(ws[u] & 0xFFFFu);
                const int q1 = qwen4_lo_unpack_q4(ws[u] >> 16);
                const int x2_idx = v4_idx * 4 + u;
                #pragma unroll
                for (int v = 0; v < V; ++v) {
                    const int2 xv = reinterpret_cast<const int2*>(s_x[v])[x2_idx];
                    acc[v] = __dp4a(q0, xv.x, acc[v]);
                    acc[v] = __dp4a(q1, xv.y, acc[v]);
                }
            }
        }
        if (tile + 1 < TILES) __syncthreads();
    }

    const float sc = (lane == 0) ? d_eh_scales[row] : 0.0f;
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        const int dot = qwen4_lo_warp_sum_i32(acc[v]);
        if (lane == 0) {
            d_x4_out[(size_t)v * QWEN4_LO_HIDDEN + row] = (float)dot * (sc * d_eh_inv_sc[v]);
        }
    }
}

// ============================================================================
// 4b. Exact Layer 40 MTP `nextn.eh_proj` (`Q4_G32` weights)
//     Uses existing `batch * 32768 B` scratch (`batch * 20480 <= batch * 32768`).
//     Stage 1: Global 8192 hnorm + 2048 enorm + 8-lane sub-warp per-32-elem quant
//              (128 B SMEM, 1 barrier, ZERO extra SMEM!).
//     Stage 2: Single-pass `Q4_G32` GEMV (`[2048, 4096]` x `[4*B, 4096]` -> `[B, 8192]`,
//              SMEM <= 20 KB across B=1..4).
// ============================================================================

__device__ __forceinline__ void qwen4_lo_quant_f4_subwarp8_g32(
    float4 v,
    int& packed_out,
    float& sc_out,
    int& sum_out
) {
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
    m = fmaxf(m, 1e-12f);

    const float sc = __fdiv_rn(127.0f, m);
    const int q0 = __float2int_rn(fminf(fmaxf(v.x * sc, -127.0f), 127.0f));
    const int q1 = __float2int_rn(fminf(fmaxf(v.y * sc, -127.0f), 127.0f));
    const int q2 = __float2int_rn(fminf(fmaxf(v.z * sc, -127.0f), 127.0f));
    const int q3 = __float2int_rn(fminf(fmaxf(v.w * sc, -127.0f), 127.0f));

    packed_out = (int)(((uint32_t)(uint8_t)(int8_t)q0)
                     | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                     | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                     | ((uint32_t)(uint8_t)(int8_t)q3 << 24));
    sc_out = m * (1.0f / 127.0f);

    int sq = (q0 + q1) + (q2 + q3);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
    sum_out = sq;
}

__global__ void __launch_bounds__(512, 2) qwen4_lo_mtp_eh_norm_quant_g32_kernel(
    const float* __restrict__ d_tok_embd, // [batch, 2048]
    const float* __restrict__ d_h_x4,     // [batch, 8192]
    const float* __restrict__ d_enorm,    // [2048]
    const float* __restrict__ d_hnorm,    // [8192]
    float eps,
    int* __restrict__ d_eh_i8,            // [batch * 4, 1024]
    float* __restrict__ d_eh_g32_sc,      // [batch * 4, 128]
    int* __restrict__ d_eh_g32_sum        // [batch * 4, 128]
) {
    __shared__ float s_ss_e[16];
    __shared__ float s_ss_h[16];

    const int b    = (int)blockIdx.x;  // 0..batch-1
    const int tid  = (int)threadIdx.x; // 0..511 (16 warps; 512 float4 = 2048 floats!)
    const int wid  = tid >> 5;         // 0..15
    const int lane = tid & 31;         // 0..31

    // 1. Load tok_embd[b] (1 float4/thread) and ALL 4 streams of h_x4[b] (4 float4/thread)
    float4 ev = reinterpret_cast<const float4*>(d_tok_embd + (size_t)b * QWEN4_LO_HIDDEN)[tid];
    float ss_e = __fmaf_rn(ev.x, ev.x, 0.0f);
    ss_e = __fmaf_rn(ev.y, ev.y, ss_e);
    ss_e = __fmaf_rn(ev.z, ev.z, ss_e);
    ss_e = __fmaf_rn(ev.w, ev.w, ss_e);

    const float4* h_base = reinterpret_cast<const float4*>(d_h_x4 + (size_t)b * QWEN4_LO_HC_DIM);
    float4 hv[QWEN4_LO_HC_MULT];
    float ss_h = 0.0f;
    #pragma unroll
    for (int s = 0; s < QWEN4_LO_HC_MULT; ++s) {
        const float4 v = h_base[s * 512 + tid];
        hv[s] = v;
        ss_h = __fmaf_rn(v.x, v.x, ss_h);
        ss_h = __fmaf_rn(v.y, v.y, ss_h);
        ss_h = __fmaf_rn(v.z, v.z, ss_h);
        ss_h = __fmaf_rn(v.w, v.w, ss_h);
    }

    ss_e = qwen4_lo_warp_sum_f32(ss_e);
    ss_h = qwen4_lo_warp_sum_f32(ss_h);
    if (lane == 0) {
        s_ss_e[wid] = ss_e;
        s_ss_h[wid] = ss_h;
    }
    __syncthreads();

    // Global RMS: 2048 for e_norm, FULL 8192 for h_norm
    const float tot_e = qwen4_lo_warp_allreduce_sum_f32((lane < 16) ? s_ss_e[lane] : 0.0f);
    const float tot_h = qwen4_lo_warp_allreduce_sum_f32((lane < 16) ? s_ss_h[lane] : 0.0f);
    const float inv_e = rsqrtf(tot_e * (1.0f / (float)QWEN4_LO_HIDDEN) + eps);
    const float inv_h = rsqrtf(tot_h * (1.0f / (float)QWEN4_LO_HC_DIM) + eps);

    // 2. Apply enorm & quantize e_norm[0..2047] into 64 groups ONCE (8 lanes = 32 floats/group!)
    const float4 ew = reinterpret_cast<const float4*>(d_enorm)[tid];
    ev.x = (ev.x * inv_e) * ew.x;
    ev.y = (ev.y * inv_e) * ew.y;
    ev.z = (ev.z * inv_e) * ew.z;
    ev.w = (ev.w * inv_e) * ew.w;

    int e_packed, e_sum;
    float e_sc;
    qwen4_lo_quant_f4_subwarp8_g32(ev, e_packed, e_sc, e_sum);

    const int g = tid >> 3; // 0..63 (wid * 4 + (lane >> 3))
    const bool is_grp_leader = ((lane & 7) == 0);

    // 3. Apply hnorm & quantize h_norm[s][0..2047] into groups 64..127 for each stream s
    const float4* hw_base = reinterpret_cast<const float4*>(d_hnorm);
    #pragma unroll
    for (int s = 0; s < QWEN4_LO_HC_MULT; ++s) {
        const float4 hw = hw_base[s * 512 + tid];
        hv[s].x = (hv[s].x * inv_h) * hw.x;
        hv[s].y = (hv[s].y * inv_h) * hw.y;
        hv[s].z = (hv[s].z * inv_h) * hw.z;
        hv[s].w = (hv[s].w * inv_h) * hw.w;

        int h_packed, h_sum;
        float h_sc;
        qwen4_lo_quant_f4_subwarp8_g32(hv[s], h_packed, h_sc, h_sum);

        const int vec_idx = b * QWEN4_LO_HC_MULT + s;
        int* dst_i8 = d_eh_i8 + (size_t)vec_idx * 1024;
        dst_i8[tid]       = e_packed;
        dst_i8[tid + 512] = h_packed;

        if (is_grp_leader) {
            float* dst_sc = d_eh_g32_sc + (size_t)vec_idx * 128;
            int* dst_sum = d_eh_g32_sum + (size_t)vec_idx * 128;
            dst_sc[g]       = e_sc;
            dst_sum[g]      = e_sum;
            dst_sc[g + 64]  = h_sc;
            dst_sum[g + 64] = h_sum;
        }
    }
}

// Stage 2: Single-pass Q4_G32 GEMV (`[2048, 4096]` x `[4*B, 4096]` -> `[B, 8192]`)
// Grid: 256 blocks (8 warps/block = 8 rows/block -> exact 2048 rows), SMEM <= 20 KB for all B=1..4!
template <int B, int K_TILE>
__global__ void __launch_bounds__(256, 3) qwen4_lo_mtp_eh_q4g32_gemv_kernel(
    const uint8_t* __restrict__ d_eh_q4,          // [2048, 2048] B
    const uint16_t* __restrict__ d_eh_scales_f16, // [2048, 128] uint16
    const int* __restrict__ d_eh_i8,              // [4*B, 1024]
    const float* __restrict__ d_eh_g32_sc,        // [4*B, 128]
    const int* __restrict__ d_eh_g32_sum,         // [4*B, 128]
    float* __restrict__ d_x4_out                  // [B, 8192] (= [4*B, 2048])
) {
    static constexpr int V            = QWEN4_LO_HC_MULT * B; // 4, 8, 12, 16
    static constexpr int TILES        = 4096 / K_TILE;        // 1, 2, 4, 4
    static constexpr int TILE_I32     = K_TILE / 4;           // 1024, 512, 256, 256
    static constexpr int TILE_U4      = TILE_I32 / 4;         // 256, 128, 64, 64
    static constexpr int G_TILE       = K_TILE / 32;          // 128, 64, 32, 32
    static constexpr int TILE_W_BYTES = K_TILE / 2;           // 2048, 1024, 512, 512
    static constexpr int K_ITERS      = G_TILE / 32;          // 4, 2, 1, 1
    static constexpr int V_PER_PASS   = 256 / TILE_U4;        // 1, 2, 4, 4
    static constexpr int PASSES       = V / V_PER_PASS;       // 4, 4, 3, 4
    static constexpr int TOTAL_G      = V * G_TILE;           // 512, 512, 384, 512

    __shared__ alignas(16) int s_x[V][TILE_I32];     // <= 16 KB
    __shared__ alignas(16) float s_xsc[V][G_TILE];   // <= 2 KB
    __shared__ alignas(16) int s_xsum[V][G_TILE];    // <= 2 KB

    const int tid  = (int)threadIdx.x; // 0..255
    const int wid  = tid >> 5;         // 0..7
    const int lane = tid & 31;         // 0..31
    const int row  = (int)blockIdx.x * 8 + wid; // 0..2047 exact

    const int v_sub = tid / TILE_U4;
    const int u_sub = tid & (TILE_U4 - 1);

    float acc[V];
    #pragma unroll
    for (int v = 0; v < V; ++v) acc[v] = 0.0f;

    #pragma unroll 1
    for (int tile = 0; tile < TILES; ++tile) {
        #pragma unroll 1
        for (int p = 0; p < PASSES; ++p) {
            const int v = p * V_PER_PASS + v_sub;
            const uint4* src = reinterpret_cast<const uint4*>(
                d_eh_i8 + (size_t)v * 1024 + (size_t)tile * TILE_I32
            );
            reinterpret_cast<uint4*>(s_x[v])[u_sub] = src[u_sub];
        }
        #pragma unroll
        for (int idx = tid; idx < TOTAL_G; idx += 256) {
            const int v = idx / G_TILE;
            const int g = idx & (G_TILE - 1);
            const size_t src_off = (size_t)v * 128 + (size_t)tile * G_TILE + g;
            s_xsc[v][g] = d_eh_g32_sc[src_off];
            s_xsum[v][g] = d_eh_g32_sum[src_off];
        }
        __syncthreads();

        const uint4* row_v4 = reinterpret_cast<const uint4*>(
            d_eh_q4 + (size_t)row * 2048 + (size_t)tile * TILE_W_BYTES
        );
        const uint16_t* row_sc = d_eh_scales_f16 + (size_t)row * 128 + (size_t)tile * G_TILE;

        #pragma unroll 1
        for (int k = 0; k < K_ITERS; ++k) {
            const int g = lane + k * 32;
            const uint4 c = row_v4[g];
            const float w_sc = qwen4_lo_f16_u16_to_f32(row_sc[g]);
            const int q0 = (int)(c.x & 0x0F0F0F0Fu);
            const int q1 = (int)((c.x >> 4) & 0x0F0F0F0Fu);
            const int q2 = (int)(c.y & 0x0F0F0F0Fu);
            const int q3 = (int)((c.y >> 4) & 0x0F0F0F0Fu);
            const int q4 = (int)(c.z & 0x0F0F0F0Fu);
            const int q5 = (int)((c.z >> 4) & 0x0F0F0F0Fu);
            const int q6 = (int)(c.w & 0x0F0F0F0Fu);
            const int q7 = (int)((c.w >> 4) & 0x0F0F0F0Fu);
            const int x4_idx = g * 2;
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const int4 xa = reinterpret_cast<const int4*>(s_x[v])[x4_idx + 0];
                const int4 xb = reinterpret_cast<const int4*>(s_x[v])[x4_idx + 1];
                int gd = __dp4a(q0, xa.x, 0);
                gd = __dp4a(q1, xa.y, gd);
                gd = __dp4a(q2, xa.z, gd);
                gd = __dp4a(q3, xa.w, gd);
                gd = __dp4a(q4, xb.x, gd);
                gd = __dp4a(q5, xb.y, gd);
                gd = __dp4a(q6, xb.z, gd);
                gd = __dp4a(q7, xb.w, gd);
                gd -= 8 * s_xsum[v][g];
                acc[v] = __fmaf_rn((float)gd, w_sc * s_xsc[v][g], acc[v]);
            }
        }
        if (tile + 1 < TILES) __syncthreads();
    }

    #pragma unroll
    for (int v = 0; v < V; ++v) {
        const float val = qwen4_lo_warp_sum_f32(acc[v]);
        if (lane == 0) {
            d_x4_out[(size_t)v * QWEN4_LO_HIDDEN + row] = val;
        }
    }
}

// ============================================================================
// 5. Fast Deterministic GPU Argmax over `[batch, vocab]` (`B = 1..=4`)
//    Zero global state, 100% multi-stream & CUDA-Graph safe, 16B-aligned float4
//    fast path + arbitrary vocab/alignment fallback, smallest-index tie-breaking.
// ============================================================================

__device__ __forceinline__ void qwen4_lo_argmax_step(
    float& best_v, int& best_i, float v, int idx
) {
    if (v > best_v || (v == best_v && idx < best_i)) {
        best_v = v;
        best_i = idx;
    }
}

__global__ void __launch_bounds__(1024, 1) qwen4_lo_argmax_f32_kernel(
    const float* __restrict__ d_logits, // [batch, vocab]
    int vocab,
    int* __restrict__ d_out_ids         // [batch]
) {
    __shared__ float s_val[32];
    __shared__ int   s_idx[32];

    const int b    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x; // 0..1023 (32 warps)
    const int wid  = tid >> 5;         // 0..31
    const int lane = tid & 31;         // 0..31

    const float* row = d_logits + (size_t)b * (size_t)vocab;
    float best_v = -INFINITY;
    int   best_i = vocab;

    if ((((uintptr_t)row) & 15u) == 0u) {
        const int n4 = vocab >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        #pragma unroll 4
        for (int i4 = tid; i4 < n4; i4 += 1024) {
            const float4 v = row4[i4];
            const int base = i4 << 2;
            qwen4_lo_argmax_step(best_v, best_i, v.x, base + 0);
            qwen4_lo_argmax_step(best_v, best_i, v.y, base + 1);
            qwen4_lo_argmax_step(best_v, best_i, v.z, base + 2);
            qwen4_lo_argmax_step(best_v, best_i, v.w, base + 3);
        }
        const int tail = (n4 << 2) + tid;
        if (tail < vocab) {
            qwen4_lo_argmax_step(best_v, best_i, row[tail], tail);
        }
    } else {
        #pragma unroll 4
        for (int i = tid; i < vocab; i += 1024) {
            qwen4_lo_argmax_step(best_v, best_i, row[i], i);
        }
    }

    // Warp reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        const int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        qwen4_lo_argmax_step(best_v, best_i, ov, oi);
    }
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    // Final 32-warp reduction in warp 0
    if (wid == 0) {
        best_v = s_val[lane];
        best_i = s_idx[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            const int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            qwen4_lo_argmax_step(best_v, best_i, ov, oi);
        }
        if (lane == 0) {
            d_out_ids[b] = (best_i < vocab) ? best_i : 0;
        }
    }
}

// ============================================================================
// C FFI Launch Wrappers (`extern "C"`)
// ============================================================================

extern "C" {

int qwen4_gpu_embed_init_x4(
    const float* d_embd, // [batch, 2048]
    int batch,           // 1..=4
    float* d_x4,         // [batch, 8192]
    void* stream
) {
    if (d_embd == nullptr || d_x4 == nullptr) return -1;
    if (batch < 1 || batch > QWEN4_LO_MAX_BATCH) return -1;

    dim3 grid(QWEN4_LO_HIDDEN / 128, batch); // 16 * B blocks x 32 threads = 512 float4/token
    qwen4_lo_embed_init_x4_kernel<<<grid, 32, 0, qwen4_lo_to_stream(stream)>>>(d_embd, d_x4);
    return (int)cudaGetLastError();
}

int qwen4_gpu_beta_alpha_f32_b(
    const float* d_w_f32,    // [64, 2048] row-major
    const float* d_x,        // [batch, 2048]
    int batch,               // 1..=4
    float* d_beta_raw,       // [batch, 32]
    float* d_alpha_raw,      // [batch, 32]
    void* stream
) {
    if (d_w_f32 == nullptr || d_x == nullptr || d_beta_raw == nullptr || d_alpha_raw == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > QWEN4_LO_MAX_BATCH) return -1;

    cudaStream_t st = qwen4_lo_to_stream(stream);
    constexpr int GRID = 32; // 32 blocks x 2 warps = exact 64 rows across all 24 SMs
    if (batch == 1) {
        qwen4_lo_beta_alpha_f32_kernel<1><<<GRID, 64, 0, st>>>(d_w_f32, d_x, d_beta_raw, d_alpha_raw);
    } else if (batch == 2) {
        qwen4_lo_beta_alpha_f32_kernel<2><<<GRID, 64, 0, st>>>(d_w_f32, d_x, d_beta_raw, d_alpha_raw);
    } else if (batch == 3) {
        qwen4_lo_beta_alpha_f32_kernel<3><<<GRID, 64, 0, st>>>(d_w_f32, d_x, d_beta_raw, d_alpha_raw);
    } else {
        qwen4_lo_beta_alpha_f32_kernel<4><<<GRID, 64, 0, st>>>(d_w_f32, d_x, d_beta_raw, d_alpha_raw);
    }
    return (int)cudaGetLastError();
}

size_t qwen4_gpu_ple_scratch_bytes(void) {
    // Max B=4: key[4, 8192] + gated[4, 8192] + value[4, 2048] + 4096 alignment headroom = 299,008 B
    return (size_t)QWEN4_LO_MAX_BATCH * QWEN4_LO_HC_DIM * sizeof(float) * 2u
         + (size_t)QWEN4_LO_MAX_BATCH * QWEN4_LO_HIDDEN * sizeof(float)
         + 4096u;
}

int qwen4_gpu_ple_block_b(
    const float* d_ple_emb,        // [batch, 2048]
    const uint16_t* d_ple_key_bf16,// [8192, 2048] BF16 row-major
    const uint16_t* d_ple_val_bf16,// [2048, 2048] BF16 row-major
    const float* d_norm_key,       // [8192]
    const float* d_norm_query,     // [8192]
    const float* d_norm_conv,      // [8192]
    const float* d_conv_w,         // [8192, 4]
    int batch,                     // 1..=4
    int accept_count,              // -1 = verify-only, 0 = no-op hist, 1..=batch = immediate commit
    float eps,                     // 1e-6
    float* d_conv_hist,            // [9, 8192]
    void* d_scratch,               // >= qwen4_gpu_ple_scratch_bytes()
    float* d_ple_norm_out,         // [batch, 8192]
    float* d_x4_inout,             // [batch, 8192]
    void* stream
) {
    if (d_ple_emb == nullptr || d_ple_key_bf16 == nullptr || d_ple_val_bf16 == nullptr ||
        d_norm_key == nullptr || d_norm_query == nullptr || d_norm_conv == nullptr ||
        d_conv_w == nullptr || d_conv_hist == nullptr || d_scratch == nullptr ||
        d_ple_norm_out == nullptr || d_x4_inout == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > QWEN4_LO_MAX_BATCH || accept_count > batch) return -1;

    cudaStream_t st = qwen4_lo_to_stream(stream);
    uint8_t* sb = static_cast<uint8_t*>(d_scratch);
    const size_t x4_bytes = (size_t)batch * QWEN4_LO_HC_DIM * sizeof(float);
    float* d_key   = reinterpret_cast<float*>(sb);
    float* d_gated = reinterpret_cast<float*>(sb + x4_bytes);
    float* d_value = reinterpret_cast<float*>(sb + x4_bytes * 2u);

    // Stage 1: Fused BF16 GEMV for key (512 blocks) + value (128 blocks) = 640 blocks
    constexpr int KV_GRID = (QWEN4_LO_HC_DIM + QWEN4_LO_HIDDEN) / 16; // 640
    if (batch == 1) {
        qwen4_lo_ple_kv_bf16_kernel<1><<<KV_GRID, 256, 0, st>>>(d_ple_emb, d_ple_key_bf16, d_ple_val_bf16, d_key, d_value);
    } else if (batch == 2) {
        qwen4_lo_ple_kv_bf16_kernel<2><<<KV_GRID, 256, 0, st>>>(d_ple_emb, d_ple_key_bf16, d_ple_val_bf16, d_key, d_value);
    } else if (batch == 3) {
        qwen4_lo_ple_kv_bf16_kernel<3><<<KV_GRID, 256, 0, st>>>(d_ple_emb, d_ple_key_bf16, d_ple_val_bf16, d_key, d_value);
    } else {
        qwen4_lo_ple_kv_bf16_kernel<4><<<KV_GRID, 256, 0, st>>>(d_ple_emb, d_ple_key_bf16, d_ple_val_bf16, d_key, d_value);
    }

    // Stage 2: Grouped norms + exact signed-sqrt sigmoid gate + gated value + norm_conv
    dim3 gate_grid(QWEN4_LO_HC_MULT, batch);
    qwen4_lo_ple_gate_norm_kernel<<<gate_grid, 256, 0, st>>>(
        d_key, d_value, d_x4_inout, d_norm_key, d_norm_query, d_norm_conv,
        eps, d_gated, d_ple_norm_out
    );

    // Stage 3: Dilated causal depthwise conv1d (k=4, d=3) + SiLU + residual add + optional shift
    constexpr int CONV_GRID = QWEN4_LO_HC_DIM / 128; // 64
    if (batch == 1) {
        qwen4_lo_ple_conv1d_silu_add_kernel<1><<<CONV_GRID, 128, 0, st>>>(
            d_ple_norm_out, d_gated, d_conv_w, accept_count, d_conv_hist, d_x4_inout
        );
    } else if (batch == 2) {
        qwen4_lo_ple_conv1d_silu_add_kernel<2><<<CONV_GRID, 128, 0, st>>>(
            d_ple_norm_out, d_gated, d_conv_w, accept_count, d_conv_hist, d_x4_inout
        );
    } else if (batch == 3) {
        qwen4_lo_ple_conv1d_silu_add_kernel<3><<<CONV_GRID, 128, 0, st>>>(
            d_ple_norm_out, d_gated, d_conv_w, accept_count, d_conv_hist, d_x4_inout
        );
    } else {
        qwen4_lo_ple_conv1d_silu_add_kernel<4><<<CONV_GRID, 128, 0, st>>>(
            d_ple_norm_out, d_gated, d_conv_w, accept_count, d_conv_hist, d_x4_inout
        );
    }
    return (int)cudaGetLastError();
}

int qwen4_gpu_ple_commit_hist(
    const float* d_ple_norm_out,   // [batch, 8192]
    int accept_count,              // 0..=4 (0 = O(1) no-op rollback!)
    float* d_conv_hist,            // [9, 8192]
    void* stream
) {
    if (accept_count < 0 || accept_count > QWEN4_LO_MAX_BATCH) return -1;
    if (accept_count == 0) return 0; // O(1) rollback
    if (d_ple_norm_out == nullptr || d_conv_hist == nullptr) return -1;

    cudaStream_t st = qwen4_lo_to_stream(stream);
    constexpr int CONV_GRID = QWEN4_LO_HC_DIM / 128; // 64
    if (accept_count == 1) {
        qwen4_lo_ple_commit_hist_kernel<1><<<CONV_GRID, 128, 0, st>>>(d_ple_norm_out, d_conv_hist);
    } else if (accept_count == 2) {
        qwen4_lo_ple_commit_hist_kernel<2><<<CONV_GRID, 128, 0, st>>>(d_ple_norm_out, d_conv_hist);
    } else if (accept_count == 3) {
        qwen4_lo_ple_commit_hist_kernel<3><<<CONV_GRID, 128, 0, st>>>(d_ple_norm_out, d_conv_hist);
    } else {
        qwen4_lo_ple_commit_hist_kernel<4><<<CONV_GRID, 128, 0, st>>>(d_ple_norm_out, d_conv_hist);
    }
    return (int)cudaGetLastError();
}

int qwen4_gpu_mtp_eh_proj_b(
    const float* d_tok_embd,       // [batch, 2048]
    const float* d_h_x4,           // [batch, 8192]
    const float* d_enorm,          // [2048]
    const float* d_hnorm,          // [8192]
    const uint8_t* d_eh_q4,        // [2048, 2048] B (2048 rows x 4096 cols Q4)
    const float* d_eh_scales,      // [2048]
    int batch,                     // 1..=4
    float eps,                     // 1e-6
    void* d_scratch,               // >= batch * 16384 * 2 bytes (128 KB max for B=4)
    float* d_x4_out,               // [batch, 8192]
    void* stream
) {
    if (d_tok_embd == nullptr || d_h_x4 == nullptr || d_enorm == nullptr ||
        d_hnorm == nullptr || d_eh_q4 == nullptr || d_eh_scales == nullptr ||
        d_scratch == nullptr || d_x4_out == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > QWEN4_LO_MAX_BATCH) return -1;

    cudaStream_t st = qwen4_lo_to_stream(stream);
    uint8_t* sb = static_cast<uint8_t*>(d_scratch);
    const size_t i8_bytes = (size_t)batch * QWEN4_LO_HC_MULT * 4096u; // batch * 16384 B
    int*   d_eh_i8     = reinterpret_cast<int*>(sb);
    float* d_eh_inv_sc = reinterpret_cast<float*>(sb + i8_bytes);

    // Stage 1: Global 8192 hnorm + 2048 enorm + concat(e_norm, h_norm[s]) + int8 quant
    qwen4_lo_mtp_eh_norm_quant_kernel<<<batch, 512, 0, st>>>(
        d_tok_embd, d_h_x4, d_enorm, d_hnorm, eps, d_eh_i8, d_eh_inv_sc
    );

    // Stage 2: Single-pass Zero-LUT Q4 GEMV [2048, 4096] x [4*batch, 4096] -> [batch, 8192]
    constexpr int EH_GRID = QWEN4_LO_HIDDEN / 8; // 256 blocks x 8 warps = 2048 rows
    if (batch == 1) {
        qwen4_lo_mtp_eh_q4_gemv_kernel<1, 4096><<<EH_GRID, 256, 0, st>>>(
            d_eh_q4, d_eh_scales, d_eh_i8, d_eh_inv_sc, d_x4_out
        );
    } else if (batch == 2) {
        qwen4_lo_mtp_eh_q4_gemv_kernel<2, 2048><<<EH_GRID, 256, 0, st>>>(
            d_eh_q4, d_eh_scales, d_eh_i8, d_eh_inv_sc, d_x4_out
        );
    } else if (batch == 3) {
        qwen4_lo_mtp_eh_q4_gemv_kernel<3, 1024><<<EH_GRID, 256, 0, st>>>(
            d_eh_q4, d_eh_scales, d_eh_i8, d_eh_inv_sc, d_x4_out
        );
    } else {
        qwen4_lo_mtp_eh_q4_gemv_kernel<4, 1024><<<EH_GRID, 256, 0, st>>>(
            d_eh_q4, d_eh_scales, d_eh_i8, d_eh_inv_sc, d_x4_out
        );
    }
    return (int)cudaGetLastError();
}

int qwen4_gpu_mtp_eh_proj_q4g32_b(
    const float* d_tok_embd,          // [batch, 2048]
    const float* d_h_x4,              // [batch, 8192]
    const float* d_enorm,             // [2048]
    const float* d_hnorm,             // [8192]
    const uint8_t* d_eh_q4,           // [2048, 2048] B (2048 rows x 4096 cols Q4_G32)
    const uint16_t* d_eh_scales_f16,  // [2048, 128] uint16
    int batch,                        // 1..=4
    float eps,                        // 1e-6
    void* d_scratch,                  // >= batch * 32768 B (uses batch * 20480 B)
    float* d_x4_out,                  // [batch, 8192]
    void* stream
) {
    if (d_tok_embd == nullptr || d_h_x4 == nullptr || d_enorm == nullptr ||
        d_hnorm == nullptr || d_eh_q4 == nullptr || d_eh_scales_f16 == nullptr ||
        d_scratch == nullptr || d_x4_out == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > QWEN4_LO_MAX_BATCH) return -1;

    cudaStream_t st = qwen4_lo_to_stream(stream);
    uint8_t* sb = static_cast<uint8_t*>(d_scratch);
    const size_t i8_bytes = (size_t)batch * QWEN4_LO_HC_MULT * 4096u; // batch * 16384 B
    const size_t sc_bytes = (size_t)batch * QWEN4_LO_HC_MULT * 512u;  // batch * 2048 B
    int*   d_eh_i8      = reinterpret_cast<int*>(sb);
    float* d_eh_g32_sc  = reinterpret_cast<float*>(sb + i8_bytes);
    int*   d_eh_g32_sum = reinterpret_cast<int*>(sb + i8_bytes + sc_bytes);

    // Stage 1: Global 8192 hnorm + 2048 enorm + concat + per-32-elem group quant
    qwen4_lo_mtp_eh_norm_quant_g32_kernel<<<batch, 512, 0, st>>>(
        d_tok_embd, d_h_x4, d_enorm, d_hnorm, eps, d_eh_i8, d_eh_g32_sc, d_eh_g32_sum
    );

    // Stage 2: Single-pass Q4_G32 GEMV [2048, 4096] x [4*batch, 4096] -> [batch, 8192]
    constexpr int EH_GRID = QWEN4_LO_HIDDEN / 8; // 256 blocks x 8 warps = 2048 rows
    if (batch == 1) {
        qwen4_lo_mtp_eh_q4g32_gemv_kernel<1, 4096><<<EH_GRID, 256, 0, st>>>(
            d_eh_q4, d_eh_scales_f16, d_eh_i8, d_eh_g32_sc, d_eh_g32_sum, d_x4_out
        );
    } else if (batch == 2) {
        qwen4_lo_mtp_eh_q4g32_gemv_kernel<2, 2048><<<EH_GRID, 256, 0, st>>>(
            d_eh_q4, d_eh_scales_f16, d_eh_i8, d_eh_g32_sc, d_eh_g32_sum, d_x4_out
        );
    } else if (batch == 3) {
        qwen4_lo_mtp_eh_q4g32_gemv_kernel<3, 1024><<<EH_GRID, 256, 0, st>>>(
            d_eh_q4, d_eh_scales_f16, d_eh_i8, d_eh_g32_sc, d_eh_g32_sum, d_x4_out
        );
    } else {
        qwen4_lo_mtp_eh_q4g32_gemv_kernel<4, 1024><<<EH_GRID, 256, 0, st>>>(
            d_eh_q4, d_eh_scales_f16, d_eh_i8, d_eh_g32_sc, d_eh_g32_sum, d_x4_out
        );
    }
    return (int)cudaGetLastError();
}

int qwen4_gpu_argmax_f32(
    const float* d_logits, // [batch, vocab]
    int vocab,             // e.g. 248320 or 16384
    int batch,             // 1..=4
    int* d_out_ids,        // [batch]
    void* stream
) {
    if (d_logits == nullptr || d_out_ids == nullptr) return -1;
    if (vocab <= 0 || batch < 1 || batch > QWEN4_LO_MAX_BATCH) return -1;

    qwen4_lo_argmax_f32_kernel<<<batch, 1024, 0, qwen4_lo_to_stream(stream)>>>(
        d_logits, vocab, d_out_ids
    );
    return (int)cudaGetLastError();
}

} // extern "C"
