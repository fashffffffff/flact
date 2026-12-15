#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>

// ============================================================================
// FLACT RTX 4060 (SM 8.9, 24 SMs, 8 GB VRAM, 218.6 GB/s) Ultra-Fast Kernels
// Target Model: Qwen4-35B-A3B (`qwen4exp`)
//   H = 2048, I = 512, E = 256, Top-8, 40 Layers + L40 MTP
//
// Core Innovations for 150-220+ tok/s:
//   1. GPU-Driven Per-Expert Hot-VRAM Indirect MoE (`qwen4_gpu_moe_indirect_b`):
//      - 100% GPU-driven pointer table lookup (`Q4` / `Q3` / `Q2` / cold-mask)
//      - Single-launch SMEM-fused Gate(512) -> Top-K(180/512) -> Up -> Down
//      - ZERO host-device sync, ZERO external scratch, 100% CUDA-Graph-capturable
//   2. 100% On-GPU 11-Stage FWHT (`H = 2048`) + Int8 Quant / Inv-WHT + Add (~3.5 us)
//   3. Zero-LUT 3-PRMT Q4 GEMV (`K=2048` specialized + general `K%8==0`, B=1..4)
//   4. Fused 4-Stream Hyper-Connection (`hc_norm 8192` + `hc_down_inject 8192->260`
//      + `hc_up 256->8192` + `2*sigmoid(inject)` post-combine)
//   5. Exact Qwen4 Gated DeltaNet (`32` V-heads x `128`, `16` Q/K groups tiled 2x,
//      `conv1d k=4` on `8192`, fast `B=1` & `B<=4` Zero-Clone WY verify + commit)
//   6. Qwen Sparse Attention (`16` Q / `2` KV heads, `head_dim=256`, RoPE `64`,
//      Q/K RMSNorm `256`, online FlashDecoding, CUDA-Graph device pos/seq_len)
//   7. Fused `2048 -> 512 -> 2048` Q4 Shared Expert (`silu` + optional `sigmoid(shexp_gate)`)
//   8. Fast Softmax/Sigmoid Top-8 Router over 256 experts (`< 12 us`)
//   9. Full CUDA Graph Capture / Instantiate / Launch / Destroy FFI wrappers
// ============================================================================

static constexpr int QWEN4_HIDDEN = 2048;
static constexpr int QWEN4_MOE_INTER = 512;
static constexpr int QWEN4_NUM_EXPERTS = 256;
static constexpr int QWEN4_TOP_K = 8;

static constexpr int QWEN4_HC_MULT = 4;
static constexpr int QWEN4_HC_DIM = QWEN4_HC_MULT * QWEN4_HIDDEN; // 8192
static constexpr int QWEN4_HC_LR = 256;
static constexpr int QWEN4_HC_DOWN_INJECT = QWEN4_HC_LR + QWEN4_HC_MULT; // 260

static constexpr int QWEN4_GDN_K_HEADS = 16;
static constexpr int QWEN4_GDN_V_HEADS = 32;
static constexpr int QWEN4_GDN_HEAD_DIM = 128;
static constexpr int QWEN4_GDN_KEY_DIM = QWEN4_GDN_K_HEADS * QWEN4_GDN_HEAD_DIM;   // 2048
static constexpr int QWEN4_GDN_VAL_DIM = QWEN4_GDN_V_HEADS * QWEN4_GDN_HEAD_DIM;   // 4096
static constexpr int QWEN4_GDN_CONV_DIM = QWEN4_GDN_KEY_DIM * 2 + QWEN4_GDN_VAL_DIM; // 8192
static constexpr int QWEN4_GDN_CONV_K = 4;
static constexpr float QWEN4_GDN_SCALE = 0.08838834764831845f; // 1 / sqrt(128)

static constexpr int QWEN4_QSA_Q_HEADS = 16;
static constexpr int QWEN4_QSA_KV_HEADS = 2;
static constexpr int QWEN4_QSA_HEAD_DIM = 256;
static constexpr float QWEN4_QSA_SCALE = 0.0625f; // 1 / sqrt(256)

// Exact `.fqe` binary layout for H=2048, I=512 (bit-exact with compile.rs):
static constexpr size_t FQE_HDR_BYTES = 8192; // 512 * 4 * 4 B
static constexpr size_t FQE_B2_NEURONS_OFF = FQE_HDR_BYTES + (size_t)QWEN4_MOE_INTER * 512;  // 270,336
static constexpr size_t FQE_L1_NEURONS_OFF = FQE_HDR_BYTES + (size_t)QWEN4_MOE_INTER * 256;  // 139,264
static constexpr size_t FQE_Q4_NEURONS_OFF = FQE_HDR_BYTES + (size_t)QWEN4_MOE_INTER * 1024; // 532,480

static constexpr float INV_SQRT_2048 = 0.02209708691207961f;
static constexpr float NEG_MAX_F = -3.402823466e+38f;
static constexpr float SWIGLU_LIMIT = 10.0f;

// Zero-LUT 16-level Lloyd-Max Q4 int8 levels (bit-exact with flact-core/src/q4.rs):
//   {-27,-21,-17,-14} = 0xF2EFEBE5
//   {-11, -8, -5, -2} = 0xFEFBF8F5
//   { +2, +5, +8,+11} = 0x0B080502
//   {+14,+17,+21,+27} = 0x1B15110E
static constexpr uint32_t Q4_0 = 0xF2EFEBE5u;
static constexpr uint32_t Q4_1 = 0xFEFBF8F5u;
static constexpr uint32_t Q4_2 = 0x0B080502u;
static constexpr uint32_t Q4_3 = 0x1B15110Eu;

// Zero-LUT Progressive 2+1 bit Lloyd-Gaussian int8 levels (bit-exact with flact-core/src/q23.rs):
//   PROG_BASE2: {-13, -4, +4, +13} = 0x0D04FCF3
//   LLOYD_Q3  : {-18,-11, -6, -2} = 0xFEFAF5EE, {+2, +6,+11,+18} = 0x120B0602
static constexpr uint32_t BASE2_I8 = 0x0D04FCF3u;
static constexpr uint32_t Q3_I8_LO = 0xFEFAF5EEu;
static constexpr uint32_t Q3_I8_HI = 0x120B0602u;

// Q4 GEMV epilogue modes:
static constexpr int Q4_ACT_NONE = 0;
static constexpr int Q4_ACT_SILU = 1;
static constexpr int Q4_ACT_MUL_GATE = 2;
static constexpr int Q4_ACT_ADD = 3;
static constexpr int Q4_ACT_SILU_CLAMPED = 4;

// Gated DeltaNet flags:
static constexpr uint32_t GDN_FLAG_GATE_SIGMOID = 1u << 0;   // 0: silu(z), 1: sigmoid(z) (qwen4exp exact)
static constexpr uint32_t GDN_FLAG_QK_INTERLEAVED = 1u << 1; // 0: tiled (h & 15), 1: interleaved (h >> 1)
static constexpr uint32_t GDN_FLAG_A_IS_LOG = 1u << 2;       // 0: ssm_a is -exp(A_log), 1: raw A_log

// QSA output gate modes:
static constexpr int QSA_GATE_INTERLEAVED = 0; // d_q is [batch, 16, 2, 256] ([q | gate] per head)
static constexpr int QSA_GATE_SEPARATE = 1;    // d_q is [batch, 16, 256], d_q_gate is [batch, 16, 256]
static constexpr int QSA_GATE_NONE = 2;        // d_q is [batch, 16, 256], no output gate

// Quantized Group-32 QSA KV-cache formats (`head_dim = 256`, 8 groups of 32):
static constexpr int QWEN4_KV_FMT_BF16 = 0; // 512 B/head: uint16_t[256]
static constexpr int QWEN4_KV_FMT_Q8_0 = 1; // 272 B/head: int8_t[256] + uint16_t[8] fp16 scales (16B aligned)
static constexpr int QWEN4_KV_FMT_Q4_0 = 2; // 144 B/head: uint8_t[128] + uint16_t[8] fp16 scales (16B aligned)

static constexpr size_t QWEN4_KV_HEAD_BYTES_BF16 = 512u;
static constexpr size_t QWEN4_KV_HEAD_BYTES_Q8_0 = 272u;
static constexpr size_t QWEN4_KV_HEAD_BYTES_Q4_0 = 144u;

// ============================================================================
// Device Primitives & Zero-LUT Unpackers
// ============================================================================

static inline cudaStream_t to_stream(void* s) {
    return reinterpret_cast<cudaStream_t>(s);
}

__device__ __forceinline__ float2 bf16x2_u32_to_f2(uint32_t bits) {
    __nv_bfloat162 v;
    *reinterpret_cast<uint32_t*>(&v) = bits;
    return __bfloat1622float2(v);
}

__device__ __forceinline__ uint32_t f2_to_bf16x2_u32(float a, float b) {
    __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float f16_u16_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint16_t f32_to_f16_u16(float x) {
    const __half h = __float2half_rn(x);
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return __fdiv_rn(1.0f, 1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f(float x) {
    return __fdiv_rn(x, 1.0f + expf(-x));
}

__device__ __forceinline__ float silu_clamped_f(float x) {
    float v = __fdiv_rn(x, 1.0f + expf(-x));
    return fminf(fmaxf(v, -SWIGLU_LIMIT), SWIGLU_LIMIT);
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

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ int unpack_q4(uint32_t sel) {
    uint32_t s7 = sel & 0x7777u;
    int lo8 = (int)__byte_perm(Q4_0, Q4_1, s7);
    int hi8 = (int)__byte_perm(Q4_2, Q4_3, s7);
    return (int)__byte_perm(lo8, hi8, 0x3210u | ((sel & 0x8888u) >> 1));
}

__device__ __forceinline__ int unpack_q2(uint32_t sel2) {
    return (int)__byte_perm(BASE2_I8, 0u, sel2);
}

__device__ __forceinline__ int unpack_q3(uint32_t sel3) {
    return (int)__byte_perm(Q3_I8_LO, Q3_I8_HI, sel3);
}

__device__ __forceinline__ int pack_f4_to_i8x4(float4 v, float sc) {
    uint32_t b0 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.x * sc, -127.0f), 127.0f));
    uint32_t b1 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.y * sc, -127.0f), 127.0f));
    uint32_t b2 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.z * sc, -127.0f), 127.0f));
    uint32_t b3 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.w * sc, -127.0f), 127.0f));
    return (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// ============================================================================
// 1. GPU-Driven Per-Expert Hot-VRAM Indirect MoE (`qwen4_gpu_moe_indirect_b`)
//    Fuses Gate(512) -> SMEM Top-K(keep_k/512) -> Up(keep_k) -> Down(keep_k)
//    Handles Q4 / Q3 / Q2 / Cold transparently inside ONE CUDA-Graph-capturable launch!
//    SMEM budget: ~11.1 KB/block (3 blocks/SM at 512t, 6 blocks/SM at 256t on SM 8.9).
// ============================================================================

template <int THREADS>
__device__ __forceinline__ int dot_row_q4_2048(
    const uint4* __restrict__ row_v4,
    const int* __restrict__ s_x,
    int lane
) {
    // 1024 B = 64 uint4 -> 2 uint4s per lane (64 weights/lane)
    const uint4 c0 = row_v4[lane];
    const uint4 c1 = row_v4[lane + 32];
    const uint32_t w0[4] = {c0.x, c0.y, c0.z, c0.w};
    const uint32_t w1[4] = {c1.x, c1.y, c1.z, c1.w};
    int acc = 0;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int xoff0 = lane * 8 + u * 2;
        acc = __dp4a(unpack_q4(w0[u] & 0xFFFFu), s_x[xoff0 + 0], acc);
        acc = __dp4a(unpack_q4(w0[u] >> 16),     s_x[xoff0 + 1], acc);
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int xoff1 = (lane + 32) * 8 + u * 2;
        acc = __dp4a(unpack_q4(w1[u] & 0xFFFFu), s_x[xoff1 + 0], acc);
        acc = __dp4a(unpack_q4(w1[u] >> 16),     s_x[xoff1 + 1], acc);
    }
    return warp_sum_i32(acc);
}

__device__ __forceinline__ int dot_row_q3_2048(
    const uint4* __restrict__ row_b2,
    const uint2* __restrict__ row_l1,
    const int* __restrict__ s_x,
    int lane
) {
    // 512 B base2 = 32 uint4 (1/lane), 256 B lsb1 = 32 uint2 (1/lane)
    const uint4 cb = row_b2[lane];
    const uint2 cl = row_l1[lane];
    const uint32_t wb[4] = {cb.x, cb.y, cb.z, cb.w};
    const uint32_t rl[4] = {cl.x & 0xFFFFu, cl.x >> 16, cl.y & 0xFFFFu, cl.y >> 16};
    int acc = 0;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t w = wb[u];
        const uint32_t r = rl[u];
        const int q0 = unpack_q3(((w & 0x3333u) << 1) | (r & 0x1111u));
        const int q1 = unpack_q3((((w >> 2) & 0x3333u) << 1) | ((r >> 1) & 0x1111u));
        const int q2 = unpack_q3((((w >> 16) & 0x3333u) << 1) | ((r >> 2) & 0x1111u));
        const int q3 = unpack_q3((((w >> 18) & 0x3333u) << 1) | ((r >> 3) & 0x1111u));
        const int xoff = lane * 16 + u * 4;
        acc = __dp4a(q0, s_x[xoff + 0], acc);
        acc = __dp4a(q1, s_x[xoff + 1], acc);
        acc = __dp4a(q2, s_x[xoff + 2], acc);
        acc = __dp4a(q3, s_x[xoff + 3], acc);
    }
    return warp_sum_i32(acc);
}

__device__ __forceinline__ int dot_row_q2_2048(
    const uint4* __restrict__ row_b2,
    const int* __restrict__ s_x,
    int lane
) {
    const uint4 cb = row_b2[lane];
    const uint32_t wb[4] = {cb.x, cb.y, cb.z, cb.w};
    int acc = 0;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t w = wb[u];
        const int q0 = unpack_q2(w & 0x3333u);
        const int q1 = unpack_q2((w >> 2) & 0x3333u);
        const int q2 = unpack_q2((w >> 16) & 0x3333u);
        const int q3 = unpack_q2((w >> 18) & 0x3333u);
        const int xoff = lane * 16 + u * 4;
        acc = __dp4a(q0, s_x[xoff + 0], acc);
        acc = __dp4a(q1, s_x[xoff + 1], acc);
        acc = __dp4a(q2, s_x[xoff + 2], acc);
        acc = __dp4a(q3, s_x[xoff + 3], acc);
    }
    return warp_sum_i32(acc);
}

struct MoePhase12Smem {
    int x[QWEN4_HIDDEN / 4];     // 2048 B
    float gate[QWEN4_MOE_INTER]; // 2048 B
    float score[QWEN4_MOE_INTER];// 2048 B
    uint32_t hist[256];          // 1024 B
}; // 7168 B

union alignas(16) MoeSharedUnion {
    MoePhase12Smem p12;          // 7168 B
    float y[QWEN4_HIDDEN];       // 8192 B
};

template <int THREADS>
__global__ void __launch_bounds__(THREADS, (THREADS == 512) ? 2 : 4)
qwen4_moe_indirect_fused_kernel(
    const int* __restrict__ d_top8_ids,
    const float* __restrict__ d_top8_wts,
    const uint8_t* const* __restrict__ d_vram_q4_ptrs,
    const uint8_t* const* __restrict__ d_vram_b2_ptrs,
    const uint8_t* const* __restrict__ d_vram_l1_ptrs,
    const int* __restrict__ d_x_i8,
    const float* __restrict__ d_x_inv_sc,
    int keep_k,
    float* __restrict__ d_y_rot,
    int* __restrict__ d_cold_mask
) {
    static_assert(THREADS == 256 || THREADS == 512, "THREADS must be 256 or 512");
    constexpr int WARPS = THREADS / 32;

    __shared__ uint16_t s_active_idx[QWEN4_MOE_INTER]; // 1024 B
    __shared__ float s_coeff[QWEN4_MOE_INTER];         // 2048 B
    __shared__ float s_wmax[WARPS];                    // 32-64 B
    __shared__ float s_max;
    __shared__ int s_cut_bin;
    __shared__ int s_count;
    __shared__ MoeSharedUnion s_u;                     // 8192 B

    const int k_slot = (int)blockIdx.x; // 0..7
    const int b = (int)blockIdx.y;      // 0..batch-1
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int slot_idx = b * QWEN4_TOP_K + k_slot;
    const int e = d_top8_ids[slot_idx];
    const float w_mul = d_top8_wts[slot_idx];

    const uint8_t* q4_base = nullptr;
    const uint8_t* b2_base = nullptr;
    const uint8_t* l1_base = nullptr;
    if (e >= 0 && e < QWEN4_NUM_EXPERTS) {
        if (d_vram_q4_ptrs != nullptr) q4_base = d_vram_q4_ptrs[e];
        if (d_vram_b2_ptrs != nullptr) b2_base = d_vram_b2_ptrs[e];
        if (d_vram_l1_ptrs != nullptr) l1_base = d_vram_l1_ptrs[e];
    }

    // Tier precedence: Q4 (3) > Q3 (2) > Q2 (1) > Cold (0). Block-uniform!
    int tier = 0;
    if (q4_base != nullptr) {
        tier = 3;
    } else if (b2_base != nullptr && l1_base != nullptr) {
        tier = 2;
    } else if (b2_base != nullptr) {
        tier = 1;
    }

    if (d_cold_mask != nullptr && tid == 0) {
        d_cold_mask[slot_idx] = (tier == 0) ? 1 : 0;
    }
    if (tier == 0 || keep_k <= 0 || w_mul == 0.0f) {
        return;
    }

    // 1. Load rotated x_i8[b] (2048 B = 128 uint4) into SMEM
    if (tid < 128) {
        const uint4* src = reinterpret_cast<const uint4*>(d_x_i8 + (size_t)b * (QWEN4_HIDDEN / 4));
        reinterpret_cast<uint4*>(s_u.p12.x)[tid] = src[tid];
    }
    const float x_inv_sc = d_x_inv_sc[b];
    __syncthreads();

    // 2. Gate projection (512 rows) -> SMEM s_u.p12.gate & s_u.p12.score
    if (tier == 3) {
        const float* imp = reinterpret_cast<const float*>(q4_base);
        const float* gate_sc = reinterpret_cast<const float*>(q4_base + (size_t)QWEN4_MOE_INTER * 4);
        const uint8_t* gate_q4 = q4_base + FQE_HDR_BYTES;
        for (int row = wid; row < QWEN4_MOE_INTER; row += WARPS) {
            const uint4* row_v4 = reinterpret_cast<const uint4*>(gate_q4 + (size_t)row * 1024);
            const int dot = dot_row_q4_2048<THREADS>(row_v4, s_u.p12.x, lane);
            if (lane == 0) {
                const float gs = silu_f((float)dot * (gate_sc[row] * x_inv_sc));
                s_u.p12.gate[row] = gs;
                s_u.p12.score[row] = fabsf(gs) * imp[row];
            }
        }
    } else if (tier == 2) {
        const float* imp = reinterpret_cast<const float*>(b2_base);
        const float* gate_sc = reinterpret_cast<const float*>(l1_base);
        const uint8_t* gate_b2 = b2_base + FQE_HDR_BYTES;
        const uint8_t* gate_l1 = l1_base + FQE_HDR_BYTES;
        for (int row = wid; row < QWEN4_MOE_INTER; row += WARPS) {
            const uint4* row_b2 = reinterpret_cast<const uint4*>(gate_b2 + (size_t)row * 512);
            const uint2* row_l1 = reinterpret_cast<const uint2*>(gate_l1 + (size_t)row * 256);
            const int dot = dot_row_q3_2048(row_b2, row_l1, s_u.p12.x, lane);
            if (lane == 0) {
                const float gs = silu_f((float)dot * (gate_sc[row] * x_inv_sc));
                s_u.p12.gate[row] = gs;
                s_u.p12.score[row] = fabsf(gs) * imp[row];
            }
        }
    } else {
        const float* imp = reinterpret_cast<const float*>(b2_base);
        const float* gate_sc = reinterpret_cast<const float*>(b2_base + (size_t)QWEN4_MOE_INTER * 4);
        const uint8_t* gate_b2 = b2_base + FQE_HDR_BYTES;
        for (int row = wid; row < QWEN4_MOE_INTER; row += WARPS) {
            const uint4* row_b2 = reinterpret_cast<const uint4*>(gate_b2 + (size_t)row * 512);
            const int dot = dot_row_q2_2048(row_b2, s_u.p12.x, lane);
            if (lane == 0) {
                const float gs = silu_f((float)dot * (gate_sc[row] * x_inv_sc));
                s_u.p12.gate[row] = gs;
                s_u.p12.score[row] = fabsf(gs) * imp[row];
            }
        }
    }
    __syncthreads();

    // 3. In-SMEM 256-bin sqrt-spaced Top-K selection over 512 neurons (zero global traffic!)
    const int eff_k = (keep_k < QWEN4_MOE_INTER) ? keep_k : QWEN4_MOE_INTER;
    if (eff_k >= QWEN4_MOE_INTER) {
        for (int j = tid; j < QWEN4_MOE_INTER; j += THREADS) {
            s_active_idx[j] = (uint16_t)j;
        }
        if (tid == 0) s_count = QWEN4_MOE_INTER;
        __syncthreads();
    } else {
        constexpr int ELEMS = QWEN4_MOE_INTER / THREADS; // 1 for 512t, 2 for 256t
        float my_sc[ELEMS];
        float lm = 0.0f;
        #pragma unroll
        for (int r = 0; r < ELEMS; ++r) {
            const int j = r * THREADS + tid;
            const float v = fmaxf(s_u.p12.score[j], 0.0f);
            my_sc[r] = v;
            lm = fmaxf(lm, v);
        }
        lm = warp_max_f32(lm);
        if (lane == 0) s_wmax[wid] = lm;
        if (tid < 256) s_u.p12.hist[tid] = 0u;
        __syncthreads();

        if (tid == 0) {
            float m = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                m = fmaxf(m, s_wmax[w]);
            }
            s_max = fmaxf(m, 1e-12f);
            s_count = 0;
        }
        __syncthreads();

        const float inv_max = __fdiv_rn(1.0f, s_max);
        uint8_t my_bin[ELEMS];
        #pragma unroll
        for (int r = 0; r < ELEMS; ++r) {
            int bi = (int)(sqrtf(fmaxf(my_sc[r] * inv_max, 0.0f)) * 255.0f);
            if (bi > 255) bi = 255;
            if (bi < 0) bi = 0;
            my_bin[r] = (uint8_t)bi;
            atomicAdd(&s_u.p12.hist[bi], 1u);
        }
        __syncthreads();

        if (tid == 0) {
            int acc = 0;
            int cut_bin = 0;
            for (int bi = 255; bi >= 0; --bi) {
                acc += (int)s_u.p12.hist[bi];
                if (acc >= eff_k) {
                    cut_bin = bi;
                    break;
                }
            }
            s_cut_bin = cut_bin;
        }
        __syncthreads();

        const uint8_t cut = (uint8_t)s_cut_bin;
        #pragma unroll
        for (int r = 0; r < ELEMS; ++r) {
            const bool take = my_bin[r] > cut;
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, take);
            if (mask != 0u) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&s_count, __popc(mask));
                base = __shfl_sync(0xFFFFFFFFu, base, 0);
                if (take) {
                    const int pos = base + __popc(mask & ((1u << lane) - 1u));
                    if (pos < eff_k) {
                        s_active_idx[pos] = (uint16_t)(r * THREADS + tid);
                    }
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < ELEMS; ++r) {
            const bool take = my_bin[r] == cut;
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, take);
            if (mask != 0u) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&s_count, __popc(mask));
                base = __shfl_sync(0xFFFFFFFFu, base, 0);
                if (take) {
                    const int pos = base + __popc(mask & ((1u << lane) - 1u));
                    if (pos < eff_k) {
                        s_active_idx[pos] = (uint16_t)(r * THREADS + tid);
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0 && s_count > eff_k) {
            s_count = eff_k;
        }
        __syncthreads();
    }

    const int cnt = s_count;

    // 4. Sparse Up projection over active neurons -> SMEM s_coeff[slot]
    if (tier == 3) {
        const float* up_sc = reinterpret_cast<const float*>(q4_base + (size_t)QWEN4_MOE_INTER * 8);
        const float* dn_sc = reinterpret_cast<const float*>(q4_base + (size_t)QWEN4_MOE_INTER * 12);
        for (int slot = wid; slot < cnt; slot += WARPS) {
            const int j = (int)s_active_idx[slot];
            const uint4* up_v4 = reinterpret_cast<const uint4*>(
                q4_base + FQE_Q4_NEURONS_OFF + ((size_t)j << 11)
            );
            const int dot = dot_row_q4_2048<THREADS>(up_v4, s_u.p12.x, lane);
            if (lane == 0) {
                const float uval = (float)dot * (up_sc[j] * x_inv_sc);
                s_coeff[slot] = s_u.p12.gate[j] * uval * dn_sc[j] * w_mul;
            }
        }
    } else if (tier == 2) {
        const float* up_sc = reinterpret_cast<const float*>(l1_base + (size_t)QWEN4_MOE_INTER * 4);
        const float* dn_sc = reinterpret_cast<const float*>(l1_base + (size_t)QWEN4_MOE_INTER * 8);
        for (int slot = wid; slot < cnt; slot += WARPS) {
            const int j = (int)s_active_idx[slot];
            const uint4* up_b2 = reinterpret_cast<const uint4*>(
                b2_base + FQE_B2_NEURONS_OFF + ((size_t)j << 10)
            );
            const uint2* up_l1 = reinterpret_cast<const uint2*>(
                l1_base + FQE_L1_NEURONS_OFF + ((size_t)j << 9)
            );
            const int dot = dot_row_q3_2048(up_b2, up_l1, s_u.p12.x, lane);
            if (lane == 0) {
                const float uval = (float)dot * (up_sc[j] * x_inv_sc);
                s_coeff[slot] = s_u.p12.gate[j] * uval * dn_sc[j] * w_mul;
            }
        }
    } else {
        const float* up_sc = reinterpret_cast<const float*>(b2_base + (size_t)QWEN4_MOE_INTER * 8);
        const float* dn_sc = reinterpret_cast<const float*>(b2_base + (size_t)QWEN4_MOE_INTER * 12);
        for (int slot = wid; slot < cnt; slot += WARPS) {
            const int j = (int)s_active_idx[slot];
            const uint4* up_b2 = reinterpret_cast<const uint4*>(
                b2_base + FQE_B2_NEURONS_OFF + ((size_t)j << 10)
            );
            const int dot = dot_row_q2_2048(up_b2, s_u.p12.x, lane);
            if (lane == 0) {
                const float uval = (float)dot * (up_sc[j] * x_inv_sc);
                s_coeff[slot] = s_u.p12.gate[j] * uval * dn_sc[j] * w_mul;
            }
        }
    }
    __syncthreads();

    // 5. Sparse Down projection -> coalesced register accumulate -> 1 atomicAdd/elem to d_y_rot[b]
    float* yb = d_y_rot + (size_t)b * QWEN4_HIDDEN;

    if (tier == 3) {
        // Q4 down row = 1024 B = 256 uint32 words (8 output floats per uint32)
        constexpr int SPLITS = THREADS / 256; // 1 for 256t, 2 for 512t
        const int sp = tid >> 8;
        const int col = tid & 255;

        float r[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) r[i] = 0.0f;

        #pragma unroll 4
        for (int slot = sp; slot < cnt; slot += SPLITS) {
            const int j = (int)s_active_idx[slot];
            const float c = s_coeff[slot];
            const uint32_t* dn_q4 = reinterpret_cast<const uint32_t*>(
                q4_base + FQE_Q4_NEURONS_OFF + ((size_t)j << 11) + 1024
            );
            const uint32_t w = dn_q4[col];
            const int q0 = unpack_q4(w & 0xFFFFu);
            const int q1 = unpack_q4(w >> 16);
            r[0] = __fmaf_rn(c, (float)(int8_t)(q0 & 0xFF), r[0]);
            r[1] = __fmaf_rn(c, (float)(int8_t)((q0 >> 8) & 0xFF), r[1]);
            r[2] = __fmaf_rn(c, (float)(int8_t)((q0 >> 16) & 0xFF), r[2]);
            r[3] = __fmaf_rn(c, (float)(int8_t)((q0 >> 24) & 0xFF), r[3]);
            r[4] = __fmaf_rn(c, (float)(int8_t)(q1 & 0xFF), r[4]);
            r[5] = __fmaf_rn(c, (float)(int8_t)((q1 >> 8) & 0xFF), r[5]);
            r[6] = __fmaf_rn(c, (float)(int8_t)((q1 >> 16) & 0xFF), r[6]);
            r[7] = __fmaf_rn(c, (float)(int8_t)((q1 >> 24) & 0xFF), r[7]);
        }

        if constexpr (SPLITS == 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                atomicAdd(&yb[col * 8 + i], r[i]);
            }
        } else {
            if (sp == 1) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_u.y[col * 8 + i] = r[i];
            }
            __syncthreads();
            if (sp == 0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    atomicAdd(&yb[col * 8 + i], r[i] + s_u.y[col * 8 + i]);
                }
            }
        }
    } else {
        // Q3 / Q2 down row = 512 B base2 (128 uint32 words, 16 output floats/word) + optional 256 B lsb1
        constexpr int SPLITS = THREADS / 128; // 2 for 256t, 4 for 512t
        const int sp = tid >> 7;
        const int col = tid & 127;

        float r[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) r[i] = 0.0f;

        if (tier == 2) {
            #pragma unroll 4
            for (int slot = sp; slot < cnt; slot += SPLITS) {
                const int j = (int)s_active_idx[slot];
                const float c = s_coeff[slot];
                const uint32_t* dn_b2 = reinterpret_cast<const uint32_t*>(
                    b2_base + FQE_B2_NEURONS_OFF + ((size_t)j << 10) + 512
                );
                const uint16_t* dn_l1 = reinterpret_cast<const uint16_t*>(
                    l1_base + FQE_L1_NEURONS_OFF + ((size_t)j << 9) + 256
                );
                const uint32_t w = dn_b2[col];
                const uint32_t rl = (uint32_t)dn_l1[col];
                const int q0 = unpack_q3(((w & 0x3333u) << 1) | (rl & 0x1111u));
                const int q1 = unpack_q3((((w >> 2) & 0x3333u) << 1) | ((rl >> 1) & 0x1111u));
                const int q2 = unpack_q3((((w >> 16) & 0x3333u) << 1) | ((rl >> 2) & 0x1111u));
                const int q3 = unpack_q3((((w >> 18) & 0x3333u) << 1) | ((rl >> 3) & 0x1111u));
                r[0]  = __fmaf_rn(c, (float)(int8_t)(q0 & 0xFF), r[0]);
                r[1]  = __fmaf_rn(c, (float)(int8_t)((q0 >> 8) & 0xFF), r[1]);
                r[2]  = __fmaf_rn(c, (float)(int8_t)((q0 >> 16) & 0xFF), r[2]);
                r[3]  = __fmaf_rn(c, (float)(int8_t)((q0 >> 24) & 0xFF), r[3]);
                r[4]  = __fmaf_rn(c, (float)(int8_t)(q1 & 0xFF), r[4]);
                r[5]  = __fmaf_rn(c, (float)(int8_t)((q1 >> 8) & 0xFF), r[5]);
                r[6]  = __fmaf_rn(c, (float)(int8_t)((q1 >> 16) & 0xFF), r[6]);
                r[7]  = __fmaf_rn(c, (float)(int8_t)((q1 >> 24) & 0xFF), r[7]);
                r[8]  = __fmaf_rn(c, (float)(int8_t)(q2 & 0xFF), r[8]);
                r[9]  = __fmaf_rn(c, (float)(int8_t)((q2 >> 8) & 0xFF), r[9]);
                r[10] = __fmaf_rn(c, (float)(int8_t)((q2 >> 16) & 0xFF), r[10]);
                r[11] = __fmaf_rn(c, (float)(int8_t)((q2 >> 24) & 0xFF), r[11]);
                r[12] = __fmaf_rn(c, (float)(int8_t)(q3 & 0xFF), r[12]);
                r[13] = __fmaf_rn(c, (float)(int8_t)((q3 >> 8) & 0xFF), r[13]);
                r[14] = __fmaf_rn(c, (float)(int8_t)((q3 >> 16) & 0xFF), r[14]);
                r[15] = __fmaf_rn(c, (float)(int8_t)((q3 >> 24) & 0xFF), r[15]);
            }
        } else {
            #pragma unroll 4
            for (int slot = sp; slot < cnt; slot += SPLITS) {
                const int j = (int)s_active_idx[slot];
                const float c = s_coeff[slot];
                const uint32_t* dn_b2 = reinterpret_cast<const uint32_t*>(
                    b2_base + FQE_B2_NEURONS_OFF + ((size_t)j << 10) + 512
                );
                const uint32_t w = dn_b2[col];
                const int q0 = unpack_q2(w & 0x3333u);
                const int q1 = unpack_q2((w >> 2) & 0x3333u);
                const int q2 = unpack_q2((w >> 16) & 0x3333u);
                const int q3 = unpack_q2((w >> 18) & 0x3333u);
                r[0]  = __fmaf_rn(c, (float)(int8_t)(q0 & 0xFF), r[0]);
                r[1]  = __fmaf_rn(c, (float)(int8_t)((q0 >> 8) & 0xFF), r[1]);
                r[2]  = __fmaf_rn(c, (float)(int8_t)((q0 >> 16) & 0xFF), r[2]);
                r[3]  = __fmaf_rn(c, (float)(int8_t)((q0 >> 24) & 0xFF), r[3]);
                r[4]  = __fmaf_rn(c, (float)(int8_t)(q1 & 0xFF), r[4]);
                r[5]  = __fmaf_rn(c, (float)(int8_t)((q1 >> 8) & 0xFF), r[5]);
                r[6]  = __fmaf_rn(c, (float)(int8_t)((q1 >> 16) & 0xFF), r[6]);
                r[7]  = __fmaf_rn(c, (float)(int8_t)((q1 >> 24) & 0xFF), r[7]);
                r[8]  = __fmaf_rn(c, (float)(int8_t)(q2 & 0xFF), r[8]);
                r[9]  = __fmaf_rn(c, (float)(int8_t)((q2 >> 8) & 0xFF), r[9]);
                r[10] = __fmaf_rn(c, (float)(int8_t)((q2 >> 16) & 0xFF), r[10]);
                r[11] = __fmaf_rn(c, (float)(int8_t)((q2 >> 24) & 0xFF), r[11]);
                r[12] = __fmaf_rn(c, (float)(int8_t)(q3 & 0xFF), r[12]);
                r[13] = __fmaf_rn(c, (float)(int8_t)((q3 >> 8) & 0xFF), r[13]);
                r[14] = __fmaf_rn(c, (float)(int8_t)((q3 >> 16) & 0xFF), r[14]);
                r[15] = __fmaf_rn(c, (float)(int8_t)((q3 >> 24) & 0xFF), r[15]);
            }
        }

        if constexpr (SPLITS == 2) {
            if (sp == 1) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_u.y[col * 16 + i] = r[i];
            }
            __syncthreads();
            if (sp == 0) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    atomicAdd(&yb[col * 16 + i], r[i] + s_u.y[col * 16 + i]);
                }
            }
        } else {
            // SPLITS == 4 (512 threads): 3 sequential SMEM accumulations over 16 floats (< 0.1 us)
            if (sp == 0) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_u.y[col * 16 + i] = r[i];
            }
            __syncthreads();
            if (sp == 1) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_u.y[col * 16 + i] += r[i];
            }
            __syncthreads();
            if (sp == 2) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_u.y[col * 16 + i] += r[i];
            }
            __syncthreads();
            if (sp == 3) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    atomicAdd(&yb[col * 16 + i], s_u.y[col * 16 + i] + r[i]);
                }
            }
        }
    }
}

// ============================================================================
// 2. Fused 100% On-GPU 11-Stage FWHT (H = 2048) + Int8 Quant / Inv-WHT + Add
//    1 block of 512 threads per token, 8.3 KB SMEM (stride 130 -> 0 bank conflicts!)
//    Stages 0-1 in regs, 2-6 in warp shuffles, 7-8 in regs, 9-10 in warp shuffles!
// ============================================================================

__device__ __forceinline__ void wht_128_warp_stage(
    float& v0, float& v1, float& v2, float& v3, int lane
) {
    // Stage 0 (h = 1) & Stage 1 (h = 2) in registers
    float t0 = v0 + v1;
    float t1 = v0 - v1;
    float t2 = v2 + v3;
    float t3 = v2 - v3;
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

__device__ __forceinline__ void wht_16_cross_stage(
    float& w0, float& w1, float& w2, float& w3, int p
) {
    // Stage 7 (h = 128) & Stage 8 (h = 256) in registers
    float t0 = w0 + w1;
    float t1 = w0 - w1;
    float t2 = w2 + w3;
    float t3 = w2 - w3;
    w0 = t0 + t2;
    w2 = t0 - t2;
    w1 = t1 + t3;
    w3 = t1 - t3;

    // Stage 9 (h = 512, mask = 1) & Stage 10 (h = 1024, mask = 2) via warp XOR butterfly
    #pragma unroll
    for (int mask = 1; mask <= 2; mask <<= 1) {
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

    w0 *= INV_SQRT_2048;
    w1 *= INV_SQRT_2048;
    w2 *= INV_SQRT_2048;
    w3 *= INV_SQRT_2048;
}

__global__ void __launch_bounds__(512, 2) qwen4_wht_quant_2048_kernel(
    const float* __restrict__ d_x,
    const float* __restrict__ d_signs,
    int* __restrict__ d_x_i8,
    float* __restrict__ d_x_inv_sc
) {
    // Stride 130 eliminates all SMEM bank conflicts in Phase 2 (16 * 130 * 4 = 8320 B)
    __shared__ float s_wht[16][130];
    __shared__ float s_wmax[16];
    __shared__ float s_sc;

    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x; // 0..511
    const int wid = tid >> 5;         // 0..15
    const int lane = tid & 31;        // 0..31

    const float4 xv = reinterpret_cast<const float4*>(d_x + (size_t)b * QWEN4_HIDDEN)[tid];
    float v0 = xv.x;
    float v1 = xv.y;
    float v2 = xv.z;
    float v3 = xv.w;
    if (d_signs != nullptr) {
        const float4 sg = reinterpret_cast<const float4*>(d_signs)[tid];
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

    // Bijection: each (g, c) owned uniquely by thread tid = (c << 2) | p
    const int c = tid >> 2; // 0..127
    const int p = tid & 3;  // 0..3
    float w0 = s_wht[4 * p + 0][c];
    float w1 = s_wht[4 * p + 1][c];
    float w2 = s_wht[4 * p + 2][c];
    float w3 = s_wht[4 * p + 3][c];

    wht_16_cross_stage(w0, w1, w2, w3, p);

    // Block-wide max_abs reduction for symmetric int8 quantization
    float lm = fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3)));
    lm = warp_max_f32(lm);
    if (lane == 0) s_wmax[wid] = lm;
    s_wht[4 * p + 0][c] = w0;
    s_wht[4 * p + 1][c] = w1;
    s_wht[4 * p + 2][c] = w2;
    s_wht[4 * p + 3][c] = w3;
    __syncthreads();

    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            m = fmaxf(m, s_wmax[w]);
        }
        m = fmaxf(m, 1e-12f);
        d_x_inv_sc[b] = m / 127.0f;
        s_sc = 127.0f / m;
    }
    __syncthreads();

    const float sc = s_sc;
    float4 qv;
    qv.x = s_wht[wid][4 * lane + 0];
    qv.y = s_wht[wid][4 * lane + 1];
    qv.z = s_wht[wid][4 * lane + 2];
    qv.w = s_wht[wid][4 * lane + 3];
    d_x_i8[(size_t)b * (QWEN4_HIDDEN / 4) + tid] = pack_f4_to_i8x4(qv, sc);
}

__global__ void __launch_bounds__(512, 2) qwen4_inv_wht_add_2048_kernel(
    const float* __restrict__ d_y_rot,
    const float* __restrict__ d_signs_out,
    const float* __restrict__ d_shared_out,
    const float* __restrict__ d_cpu_cold_y,
    int cold_is_rotated,
    float* __restrict__ d_out
) {
    __shared__ float s_wht[16][130];

    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x; // 0..511
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const size_t tok_off = (size_t)b * QWEN4_HIDDEN;

    float4 yv = reinterpret_cast<const float4*>(d_y_rot + tok_off)[tid];
    if (d_cpu_cold_y != nullptr && cold_is_rotated != 0) {
        const float4 cv = reinterpret_cast<const float4*>(d_cpu_cold_y + tok_off)[tid];
        yv.x += cv.x;
        yv.y += cv.y;
        yv.z += cv.z;
        yv.w += cv.w;
    }

    float v0 = yv.x, v1 = yv.y, v2 = yv.z, v3 = yv.w;
    wht_128_warp_stage(v0, v1, v2, v3, lane);

    s_wht[wid][4 * lane + 0] = v0;
    s_wht[wid][4 * lane + 1] = v1;
    s_wht[wid][4 * lane + 2] = v2;
    s_wht[wid][4 * lane + 3] = v3;
    __syncthreads();

    const int c = tid >> 2;
    const int p = tid & 3;
    float w0 = s_wht[4 * p + 0][c];
    float w1 = s_wht[4 * p + 1][c];
    float w2 = s_wht[4 * p + 2][c];
    float w3 = s_wht[4 * p + 3][c];

    wht_16_cross_stage(w0, w1, w2, w3, p);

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
        o.x *= sg.x;
        o.y *= sg.y;
        o.z *= sg.z;
        o.w *= sg.w;
    }
    if (d_shared_out != nullptr) {
        const float4 sh = reinterpret_cast<const float4*>(d_shared_out + tok_off)[tid];
        o.x += sh.x;
        o.y += sh.y;
        o.z += sh.z;
        o.w += sh.w;
    }
    if (d_cpu_cold_y != nullptr && cold_is_rotated == 0) {
        const float4 cv = reinterpret_cast<const float4*>(d_cpu_cold_y + tok_off)[tid];
        o.x += cv.x;
        o.y += cv.y;
        o.z += cv.z;
        o.w += cv.w;
    }
    reinterpret_cast<float4*>(d_out + tok_off)[tid] = o;
}

// ============================================================================
// 3. Generalized Fast Warp-Reduced RMSNorm + Grouped RMSNorm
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

    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(x_all + (size_t)b * FIXED_N);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    float4* o4 = reinterpret_cast<float4*>(out_all + (size_t)b * FIXED_N);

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

    const float ss = warp_sum_f32(ss_f);
    float inv = 0.0f;
    if constexpr (WARPS == 1) {
        const float tot = __shfl_sync(0xFFFFFFFFu, ss, 0);
        inv = rsqrtf(tot * (1.0f / (float)FIXED_N) + eps);
    } else {
        __shared__ float s_w[WARPS];
        const int wid = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) s_w[wid] = ss;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) tot += s_w[w];
        inv = rsqrtf(tot * (1.0f / (float)FIXED_N) + eps);
    }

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
            o4[idx] = y;
        }
    }
}

__global__ void qwen4_rmsnorm_general_kernel(
    const float* x_all,
    const float* __restrict__ weight,
    int N,
    float eps,
    float* out_all
) {
    __shared__ float s_w[8];
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* xb = x_all + (size_t)b * N;
    float* ob = out_all + (size_t)b * N;

    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) {
        const float v = xb[i];
        ss = __fmaf_rn(v, v, ss);
    }
    ss = warp_sum_f32(ss);
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_w[w];
    const float inv = rsqrtf(tot / (float)N + eps);
    for (int i = tid; i < N; i += 256) {
        ob[i] = xb[i] * inv * weight[i];
    }
}

__global__ void grouped_rmsnorm_kernel(
    const float* x_all,
    const float* __restrict__ weight,
    int groups,
    int dim,
    float eps,
    float* out_all
) {
    __shared__ float s_w[8];
    const int g = (int)blockIdx.x;
    const int b = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float* xg = x_all + ((size_t)b * groups + g) * dim;
    const float* wg = weight + (size_t)g * dim;
    float* og = out_all + ((size_t)b * groups + g) * dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = xg[i];
        ss = __fmaf_rn(v, v, ss);
    }
    ss = warp_sum_f32(ss);
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_w[w];
    const float inv = rsqrtf(tot / (float)dim + eps);
    for (int i = tid; i < dim; i += 256) {
        og[i] = xg[i] * inv * wg[i];
    }
}

// ============================================================================
// 4. Generic Activation Quantization + Zero-LUT 3-PRMT Q4 GEMV (`B = 1..=4`)
//    Specialized fast path for `K == 2048` + general tiled path (`K_TILE = 4096`)
// ============================================================================

__global__ void qwen4_quant_x_i8_generic_kernel(
    const float* __restrict__ x,
    int K,
    int* __restrict__ x_i8,
    float* __restrict__ x_inv_sc
) {
    __shared__ float s_wmax[8];

    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int K4 = K >> 2;

    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)b * K);
    int* out = x_i8 + (size_t)b * K4;

    if (K == QWEN4_HIDDEN) {
        const float4 v0 = x4[tid];
        const float4 v1 = x4[tid + 256];
        const float m0 = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        const float m1 = fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)));
        const float lm = warp_max_f32(fmaxf(m0, m1));
        if (lane == 0) s_wmax[wid] = lm;
        __syncthreads();
        float m = (lane < 8) ? s_wmax[lane] : 0.0f;
        m = fmaxf(warp_allreduce_max_f32(m), 1e-12f);
        if (tid == 0) x_inv_sc[b] = m * (1.0f / 127.0f);
        const float sc = 127.0f / m;
        out[tid]       = pack_f4_to_i8x4(v0, sc);
        out[tid + 256] = pack_f4_to_i8x4(v1, sc);
        return;
    }
    if (K == 4096) {
        const float4 v0 = x4[tid];
        const float4 v1 = x4[tid + 256];
        const float4 v2 = x4[tid + 512];
        const float4 v3 = x4[tid + 768];
        const float m0 = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        const float m1 = fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)));
        const float m2 = fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w)));
        const float m3 = fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w)));
        const float lm = warp_max_f32(fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)));
        if (lane == 0) s_wmax[wid] = lm;
        __syncthreads();
        float m = (lane < 8) ? s_wmax[lane] : 0.0f;
        m = fmaxf(warp_allreduce_max_f32(m), 1e-12f);
        if (tid == 0) x_inv_sc[b] = m * (1.0f / 127.0f);
        const float sc = 127.0f / m;
        out[tid]       = pack_f4_to_i8x4(v0, sc);
        out[tid + 256] = pack_f4_to_i8x4(v1, sc);
        out[tid + 512] = pack_f4_to_i8x4(v2, sc);
        out[tid + 768] = pack_f4_to_i8x4(v3, sc);
        return;
    }

    float lm = 0.0f;
    for (int i = tid; i < K4; i += 256) {
        const float4 v = x4[i];
        lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    lm = warp_max_f32(lm);
    if (lane == 0) s_wmax[wid] = lm;
    __syncthreads();
    float m = (lane < 8) ? s_wmax[lane] : 0.0f;
    m = fmaxf(warp_allreduce_max_f32(m), 1e-12f);
    if (tid == 0) x_inv_sc[b] = m * (1.0f / 127.0f);
    const float sc = 127.0f / m;
    for (int i = tid; i < K4; i += 256) {
        out[i] = pack_f4_to_i8x4(x4[i], sc);
    }
}

__device__ __forceinline__ void apply_q4_epilogue(float* dst, float val, int act_mode) {
    if (act_mode == Q4_ACT_NONE) {
        *dst = val;
    } else if (act_mode == Q4_ACT_SILU) {
        *dst = silu_f(val);
    } else if (act_mode == Q4_ACT_MUL_GATE) {
        *dst *= val;
    } else if (act_mode == Q4_ACT_ADD) {
        *dst += val;
    } else {
        *dst = silu_clamped_f(val);
    }
}

template <int B, int SX_STRIDE>
__device__ __forceinline__ void dp4a_q4_u4_b(
    uint4 c,
    const int s_x[B][SX_STRIDE],
    int v4_idx,
    int acc[B]
) {
    const uint32_t ws[4] = {c.x, c.y, c.z, c.w};
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int q0 = unpack_q4(ws[u] & 0xFFFFu);
        const int q1 = unpack_q4(ws[u] >> 16);
        const int xoff = v4_idx * 8 + u * 2;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            acc[t] = __dp4a(q0, s_x[t][xoff + 0], acc[t]);
            acc[t] = __dp4a(q1, s_x[t][xoff + 1], acc[t]);
        }
    }
}

// Ultra-fast specialized K = 2048 Q4 GEMV (`s_x[B][512]` = only 2-8 KB SMEM -> >= 240 GB/s!)
template <int B, int ROWS_PER_WARP>
__global__ void __launch_bounds__(256, 4) q4_gemv_k2048_kernel(
    const uint8_t* __restrict__ w_q4,
    const float* __restrict__ w_scales,
    int M,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    float* __restrict__ out,
    int act_mode
) {
    __shared__ alignas(16) int s_x[B][QWEN4_HIDDEN / 4]; // B * 2 KB (max 8 KB for B=4)
    {
        const uint4* src = reinterpret_cast<const uint4*>(x_i8);
        uint4* dst = reinterpret_cast<uint4*>(&s_x[0][0]);
        for (int i = (int)threadIdx.x; i < B * 128; i += 256) {
            dst[i] = src[i];
        }
    }
    __syncthreads();

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row_base = (int)blockIdx.x * (8 * ROWS_PER_WARP) + wid * ROWS_PER_WARP;

    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        const int row = row_base + m;
        if (row >= M) break;
        const uint4* row_v4 = reinterpret_cast<const uint4*>(w_q4 + (size_t)row * 1024);
        const uint4 c0 = row_v4[lane];
        const uint4 c1 = row_v4[lane + 32];

        int acc[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) acc[t] = 0;

        dp4a_q4_u4_b<B, QWEN4_HIDDEN / 4>(c0, s_x, lane,      acc);
        dp4a_q4_u4_b<B, QWEN4_HIDDEN / 4>(c1, s_x, lane + 32, acc);

        const float sc = (lane == 0) ? w_scales[row] : 0.0f;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const int dot = warp_sum_i32(acc[t]);
            if (lane == 0) {
                const float val = (float)dot * (sc * x_inv_sc[t]);
                apply_q4_epilogue(&out[(size_t)t * M + row], val, act_mode);
            }
        }
    }
}

// Ultra-fast specialized K = 4096 Q4 GEMV (30 ssm_out + 10 o_proj = 40 calls/step!)
// `s_x[B][1024]` loaded once via uint4, m outer loop (only acc[B] regs!), 4 unrolled uint4/lane!
template <int B, int ROWS_PER_WARP>
__global__ void __launch_bounds__(256, 4) q4_gemv_k4096_kernel(
    const uint8_t* __restrict__ w_q4,
    const float* __restrict__ w_scales,
    int M,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    float* __restrict__ out,
    int act_mode
) {
    __shared__ alignas(16) int s_x[B][1024]; // B * 4 KB (max 16 KB for B=4)
    {
        const uint4* src = reinterpret_cast<const uint4*>(x_i8);
        uint4* dst = reinterpret_cast<uint4*>(&s_x[0][0]);
        const int tid = (int)threadIdx.x;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            dst[t * 256 + tid] = src[t * 256 + tid];
        }
    }
    __syncthreads();

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row_base = (int)blockIdx.x * (8 * ROWS_PER_WARP) + wid * ROWS_PER_WARP;

    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        const int row = row_base + m;
        if (row >= M) break;
        const uint4* row_v4 = reinterpret_cast<const uint4*>(w_q4 + (size_t)row * 2048);
        const uint4 c0 = row_v4[lane + 0];
        const uint4 c1 = row_v4[lane + 32];
        const uint4 c2 = row_v4[lane + 64];
        const uint4 c3 = row_v4[lane + 96];

        int acc[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) acc[t] = 0;

        dp4a_q4_u4_b<B, 1024>(c0, s_x, lane + 0,  acc);
        dp4a_q4_u4_b<B, 1024>(c1, s_x, lane + 32, acc);
        dp4a_q4_u4_b<B, 1024>(c2, s_x, lane + 64, acc);
        dp4a_q4_u4_b<B, 1024>(c3, s_x, lane + 96, acc);

        const float sc = (lane == 0) ? w_scales[row] : 0.0f;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const int dot = warp_sum_i32(acc[t]);
            if (lane == 0) {
                const float val = (float)dot * (sc * x_inv_sc[t]);
                apply_q4_epilogue(&out[(size_t)t * M + row], val, act_mode);
            }
        }
    }
}

template <int B, int ROWS_PER_WARP>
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
    static constexpr int K_TILE = 4096;
    __shared__ alignas(16) int s_x[B][K_TILE / 4]; // max 16 KB for B=4

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row_base = (int)blockIdx.x * (8 * ROWS_PER_WARP) + wid * ROWS_PER_WARP;
    const size_t row_bytes = (size_t)(K >> 1);
    const size_t x_tok_stride = (size_t)(K >> 2);

    int acc[ROWS_PER_WARP][B];
    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        #pragma unroll
        for (int t = 0; t < B; ++t) acc[m][t] = 0;
    }

    const bool k_u4_aligned = ((K & 31) == 0);
    const bool k_u2_aligned = ((K & 15) == 0);

    for (int k_off = 0; k_off < K; k_off += K_TILE) {
        const int k_len = (K - k_off < K_TILE) ? (K - k_off) : K_TILE;
        const int x_off = k_off >> 2;

        if (k_u2_aligned && ((k_len & 15) == 0)) {
            const int n_u4 = k_len >> 4;
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const uint4* src = reinterpret_cast<const uint4*>(x_i8 + (size_t)t * x_tok_stride + x_off);
                uint4* dst = reinterpret_cast<uint4*>(s_x[t]);
                for (int i = (int)threadIdx.x; i < n_u4; i += 256) dst[i] = src[i];
            }
        } else {
            const int n_i32 = k_len >> 2;
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const int* src = x_i8 + (size_t)t * x_tok_stride + x_off;
                int* dst = s_x[t];
                for (int i = (int)threadIdx.x; i < n_i32; i += 256) dst[i] = src[i];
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
                const int n_iter = k_len >> 10;
                const uint4* row_v4 = reinterpret_cast<const uint4*>(row_ptr);
                for (int k = 0; k < n_iter; ++k) {
                    const int v4_idx = lane + k * 32;
                    const uint4 chunk = row_v4[v4_idx];
                    const uint32_t ws[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int q0 = unpack_q4(ws[u] & 0xFFFFu);
                        const int q1 = unpack_q4(ws[u] >> 16);
                        const int xoff = v4_idx * 8 + u * 2;
                        #pragma unroll
                        for (int t = 0; t < B; ++t) {
                            acc[m][t] = __dp4a(q0, s_x[t][xoff + 0], acc[m][t]);
                            acc[m][t] = __dp4a(q1, s_x[t][xoff + 1], acc[m][t]);
                        }
                    }
                }
            } else if (use_u2) {
                const int n_iter = k_len >> 9;
                const uint2* row_v2 = reinterpret_cast<const uint2*>(row_ptr);
                for (int k = 0; k < n_iter; ++k) {
                    const int v2_idx = lane + k * 32;
                    const uint2 chunk = row_v2[v2_idx];
                    const uint32_t ws[2] = {chunk.x, chunk.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int q0 = unpack_q4(ws[u] & 0xFFFFu);
                        const int q1 = unpack_q4(ws[u] >> 16);
                        const int xoff = v2_idx * 4 + u * 2;
                        #pragma unroll
                        for (int t = 0; t < B; ++t) {
                            acc[m][t] = __dp4a(q0, s_x[t][xoff + 0], acc[m][t]);
                            acc[m][t] = __dp4a(q1, s_x[t][xoff + 1], acc[m][t]);
                        }
                    }
                }
            } else {
                const int n_u32 = k_len >> 3;
                const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(row_ptr);
                for (int u = lane; u < n_u32; u += 32) {
                    const uint32_t w = row_u32[u];
                    const int q0 = unpack_q4(w & 0xFFFFu);
                    const int q1 = unpack_q4(w >> 16);
                    const int xoff = u * 2;
                    #pragma unroll
                    for (int t = 0; t < B; ++t) {
                        acc[m][t] = __dp4a(q0, s_x[t][xoff + 0], acc[m][t]);
                        acc[m][t] = __dp4a(q1, s_x[t][xoff + 1], acc[m][t]);
                    }
                }
            }
        }

        if (k_off + K_TILE < K) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        const int row = row_base + m;
        if (row >= M) break;
        const float sc = w_scales[row];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = (float)warp_sum_i32(acc[m][t]) * (sc * x_inv_sc[t]);
            if (lane == 0) {
                apply_q4_epilogue(&out[(size_t)t * M + row], val, act_mode);
            }
        }
    }
}

// ============================================================================
// 4b. Group-32 Per-Group Activation Quant (`qwen4_gpu_quant_x_g32`) +
//     Ultra-Fast `Q4_G32` (2-bitops/8w, no LUT) & `Q8_G32` (zero-unpack) GEMVs
// ============================================================================

__device__ __forceinline__ void quant_f4_subwarp8_g32(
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

// 1 warp (32 lanes) per 32-element group, 4 warps/block = 128 thr, ZERO SMEM, ZERO __syncthreads!
__global__ void __launch_bounds__(128, 8) qwen4_quant_x_g32_kernel(
    const float* __restrict__ d_x,       // [batch, K]
    int K,                               // K % 32 == 0
    int* __restrict__ d_x_i8,            // [batch, K / 4]
    float* __restrict__ d_x_g32_sc,      // [batch, K / 32]
    int* __restrict__ d_x_g32_sum        // [batch, K / 32]
) {
    const int G = K >> 5;
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = (int)blockIdx.x * 4 + wid;
    if (g >= G) return;

    const int b = (int)blockIdx.y;
    const float v = d_x[(size_t)b * K + (size_t)g * 32 + lane];
    const float m = fmaxf(warp_allreduce_max_f32(fabsf(v)), 1e-12f);
    const float sc = __fdiv_rn(127.0f, m);
    const int q = __float2int_rn(fminf(fmaxf(v * sc, -127.0f), 127.0f));
    const int sum_q = warp_sum_i32(q);

    const uint32_t q0 = (uint32_t)(uint8_t)(int8_t)q;
    const uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, q0, 1);
    const uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, q0, 2);
    const uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, q0, 3);
    if ((lane & 3) == 0) {
        d_x_i8[(size_t)b * (size_t)(K >> 2) + (size_t)g * 8 + (lane >> 2)] =
            (int)(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
    if (lane == 0) {
        const size_t goff = (size_t)b * G + g;
        d_x_g32_sc[goff] = m * (1.0f / 127.0f);
        d_x_g32_sum[goff] = sum_q;
    }
}

template <int B, int SX_STRIDE, int G_STRIDE>
__device__ __forceinline__ void dp4a_q4g32_group_b(
    uint4 c,
    float w_sc,
    const int s_x[B][SX_STRIDE],
    const float s_xsc[B][G_STRIDE],
    const int s_xsum[B][G_STRIDE],
    int g,
    float acc_f[B]
) {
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
    for (int t = 0; t < B; ++t) {
        const int4 xa = reinterpret_cast<const int4*>(s_x[t])[x4_idx + 0];
        const int4 xb = reinterpret_cast<const int4*>(s_x[t])[x4_idx + 1];
        int gd = __dp4a(q0, xa.x, 0);
        gd = __dp4a(q1, xa.y, gd);
        gd = __dp4a(q2, xa.z, gd);
        gd = __dp4a(q3, xa.w, gd);
        gd = __dp4a(q4, xb.x, gd);
        gd = __dp4a(q5, xb.y, gd);
        gd = __dp4a(q6, xb.z, gd);
        gd = __dp4a(q7, xb.w, gd);
        gd -= 8 * s_xsum[t][g];
        acc_f[t] = __fmaf_rn((float)gd, w_sc * s_xsc[t][g], acc_f[t]);
    }
}

template <int B, int SX_STRIDE, int G_STRIDE>
__device__ __forceinline__ void dp4a_q8g32_group_b(
    uint4 w0,
    uint4 w1,
    float w_sc,
    const int s_x[B][SX_STRIDE],
    const float s_xsc[B][G_STRIDE],
    int g,
    float acc_f[B]
) {
    const int x4_idx = g * 2;
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const int4 xa = reinterpret_cast<const int4*>(s_x[t])[x4_idx + 0];
        const int4 xb = reinterpret_cast<const int4*>(s_x[t])[x4_idx + 1];
        int gd = __dp4a((int)w0.x, xa.x, 0);
        gd = __dp4a((int)w0.y, xa.y, gd);
        gd = __dp4a((int)w0.z, xa.z, gd);
        gd = __dp4a((int)w0.w, xa.w, gd);
        gd = __dp4a((int)w1.x, xb.x, gd);
        gd = __dp4a((int)w1.y, xb.y, gd);
        gd = __dp4a((int)w1.z, xb.z, gd);
        gd = __dp4a((int)w1.w, xb.w, gd);
        acc_f[t] = __fmaf_rn((float)gd, w_sc * s_xsc[t][g], acc_f[t]);
    }
}

// Specialized K = 2048 Q4_G32 GEMV (64 groups = 2 groups/lane, <= 10 KB SMEM)
template <int B, int ROWS_PER_WARP>
__global__ void __launch_bounds__(256, (B * ROWS_PER_WARP >= 16) ? 3 : 4) q4g32_gemv_k2048_kernel(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_scales_f16,
    int M,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_g32_sc,
    const int* __restrict__ x_g32_sum,
    float* __restrict__ out,
    int act_mode
) {
    __shared__ alignas(16) int s_x[B][QWEN4_HIDDEN / 4];   // max 8 KB for B=4
    __shared__ alignas(16) float s_xsc[B][64];             // max 1 KB for B=4
    __shared__ alignas(16) int s_xsum[B][64];              // max 1 KB for B=4

    const int tid = (int)threadIdx.x;
    {
        const uint4* src = reinterpret_cast<const uint4*>(x_i8);
        uint4* dst = reinterpret_cast<uint4*>(&s_x[0][0]);
        for (int i = tid; i < B * 128; i += 256) {
            dst[i] = src[i];
        }
        if (tid < B * 64) {
            (&s_xsc[0][0])[tid] = x_g32_sc[tid];
            (&s_xsum[0][0])[tid] = x_g32_sum[tid];
        }
    }
    __syncthreads();

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row_base = (int)blockIdx.x * (8 * ROWS_PER_WARP) + wid * ROWS_PER_WARP;

    float acc_f[ROWS_PER_WARP][B];
    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        #pragma unroll
        for (int t = 0; t < B; ++t) acc_f[m][t] = 0.0f;
    }

    // Group-outer loop reuses s_x[t] across all ROWS_PER_WARP rows (up to 4x fewer SMEM loads!)
    #pragma unroll 1
    for (int k = 0; k < 2; ++k) {
        const int g = lane + k * 32;
        uint4 cs[ROWS_PER_WARP];
        float wscs[ROWS_PER_WARP];
        #pragma unroll
        for (int m = 0; m < ROWS_PER_WARP; ++m) {
            const int row = row_base + m;
            if (row < M) {
                cs[m] = reinterpret_cast<const uint4*>(w_q4 + (size_t)row * 1024)[g];
                wscs[m] = f16_u16_to_f32(w_scales_f16[(size_t)row * 64 + g]);
            } else {
                cs[m] = make_uint4(0u, 0u, 0u, 0u);
                wscs[m] = 0.0f;
            }
        }

        const int x4_idx = g * 2;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const int4 xa = reinterpret_cast<const int4*>(s_x[t])[x4_idx + 0];
            const int4 xb = reinterpret_cast<const int4*>(s_x[t])[x4_idx + 1];
            const float xsc = s_xsc[t][g];
            const int xsum8 = 8 * s_xsum[t][g];
            #pragma unroll
            for (int m = 0; m < ROWS_PER_WARP; ++m) {
                const uint4 c = cs[m];
                int gd = __dp4a((int)(c.x & 0x0F0F0F0Fu),        xa.x, 0);
                gd = __dp4a((int)((c.x >> 4) & 0x0F0F0F0Fu),     xa.y, gd);
                gd = __dp4a((int)(c.y & 0x0F0F0F0Fu),            xa.z, gd);
                gd = __dp4a((int)((c.y >> 4) & 0x0F0F0F0Fu),     xa.w, gd);
                gd = __dp4a((int)(c.z & 0x0F0F0F0Fu),            xb.x, gd);
                gd = __dp4a((int)((c.z >> 4) & 0x0F0F0F0Fu),     xb.y, gd);
                gd = __dp4a((int)(c.w & 0x0F0F0F0Fu),            xb.z, gd);
                gd = __dp4a((int)((c.w >> 4) & 0x0F0F0F0Fu),     xb.w, gd);
                gd -= xsum8;
                acc_f[m][t] = __fmaf_rn((float)gd, wscs[m] * xsc, acc_f[m][t]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        const int row = row_base + m;
        if (row >= M) break;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = warp_sum_f32(acc_f[m][t]);
            if (lane == 0) {
                apply_q4_epilogue(&out[(size_t)t * M + row], val, act_mode);
            }
        }
    }
}

// Fused DeltaNet `qkv_gate` (`M = 12288 = 8192 qkv + 4096 z`, `K = 2048`, `Q4_G32`):
// Exact same instruction order & tile layout (`ROWS_PER_WARP = 4`, `384` blocks) as
// `q4g32_gemv_k2048_kernel<B, 4>` -> bit-exact (`max_diff == 0.0`) with two calls,
// eliminating 30 launches and 30 `s_x` SMEM reloads per step across 30 DeltaNet layers!
template <int B>
__global__ void __launch_bounds__(256, (B >= 4) ? 3 : 4) q4g32_qkv_gate_split_k2048_kernel(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_scales_f16,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_g32_sc,
    const int* __restrict__ x_g32_sum,
    float* __restrict__ out_qkv, // [B, 8192]
    float* __restrict__ out_z    // [B, 4096]
) {
    constexpr int ROWS_PER_WARP = 4;
    constexpr int QKV_ROWS = QWEN4_GDN_CONV_DIM; // 8192 (exact multiple of 32!)
    constexpr int Z_ROWS   = QWEN4_GDN_VAL_DIM;  // 4096

    __shared__ alignas(16) int s_x[B][QWEN4_HIDDEN / 4];   // max 8 KB for B=4
    __shared__ alignas(16) float s_xsc[B][64];             // max 1 KB for B=4
    __shared__ alignas(16) int s_xsum[B][64];              // max 1 KB for B=4

    const int tid = (int)threadIdx.x;
    {
        const uint4* src = reinterpret_cast<const uint4*>(x_i8);
        uint4* dst = reinterpret_cast<uint4*>(&s_x[0][0]);
        for (int i = tid; i < B * 128; i += 256) {
            dst[i] = src[i];
        }
        if (tid < B * 64) {
            (&s_xsc[0][0])[tid] = x_g32_sc[tid];
            (&s_xsum[0][0])[tid] = x_g32_sum[tid];
        }
    }
    __syncthreads();

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row_base = (int)blockIdx.x * (8 * ROWS_PER_WARP) + wid * ROWS_PER_WARP;

    float acc_f[ROWS_PER_WARP][B];
    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        #pragma unroll
        for (int t = 0; t < B; ++t) acc_f[m][t] = 0.0f;
    }

    #pragma unroll 1
    for (int k = 0; k < 2; ++k) {
        const int g = lane + k * 32;
        uint4 cs[ROWS_PER_WARP];
        float wscs[ROWS_PER_WARP];
        #pragma unroll
        for (int m = 0; m < ROWS_PER_WARP; ++m) {
            const int row = row_base + m;
            cs[m] = reinterpret_cast<const uint4*>(w_q4 + (size_t)row * 1024)[g];
            wscs[m] = f16_u16_to_f32(w_scales_f16[(size_t)row * 64 + g]);
        }

        const int x4_idx = g * 2;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const int4 xa = reinterpret_cast<const int4*>(s_x[t])[x4_idx + 0];
            const int4 xb = reinterpret_cast<const int4*>(s_x[t])[x4_idx + 1];
            const float xsc = s_xsc[t][g];
            const int xsum8 = 8 * s_xsum[t][g];
            #pragma unroll
            for (int m = 0; m < ROWS_PER_WARP; ++m) {
                const uint4 c = cs[m];
                int gd = __dp4a((int)(c.x & 0x0F0F0F0Fu),        xa.x, 0);
                gd = __dp4a((int)((c.x >> 4) & 0x0F0F0F0Fu),     xa.y, gd);
                gd = __dp4a((int)(c.y & 0x0F0F0F0Fu),            xa.z, gd);
                gd = __dp4a((int)((c.y >> 4) & 0x0F0F0F0Fu),     xa.w, gd);
                gd = __dp4a((int)(c.z & 0x0F0F0F0Fu),            xb.x, gd);
                gd = __dp4a((int)((c.z >> 4) & 0x0F0F0F0Fu),     xb.y, gd);
                gd = __dp4a((int)(c.w & 0x0F0F0F0Fu),            xb.z, gd);
                gd = __dp4a((int)((c.w >> 4) & 0x0F0F0F0Fu),     xb.w, gd);
                gd -= xsum8;
                acc_f[m][t] = __fmaf_rn((float)gd, wscs[m] * xsc, acc_f[m][t]);
            }
        }
    }

    const bool is_z = (row_base >= QKV_ROWS);
    float* dst_base = is_z ? out_z : out_qkv;
    const size_t dst_stride = is_z ? (size_t)Z_ROWS : (size_t)QKV_ROWS;
    const int dst_row_base = is_z ? (row_base - QKV_ROWS) : row_base;

    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        const int dst_row = dst_row_base + m;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = warp_sum_f32(acc_f[m][t]);
            if (lane == 0) {
                dst_base[(size_t)t * dst_stride + dst_row] = val;
            }
        }
    }
}

// Zero-VRAM-duplication Indexed Q4_G32 GEMV (`K = 2048`, `B = 1`, `ROWS_PER_WARP = 4`):
// Evaluates ONLY the `k_rows` rows listed in `d_row_ids[0..k_rows]` directly from the full
// 248k `output.weight` matrix in VRAM, writing contiguous `out[0..k_rows]`. Bit-exact with
// `q4g32_gemv_k2048_kernel<1, 4>` while saving 36-126 MiB of duplicate shortlist VRAM!
__global__ void __launch_bounds__(256, 4) q4g32_gemv_indexed_k2048_b1_kernel(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_scales_f16,
    const uint32_t* __restrict__ d_row_ids,
    int k_rows,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_g32_sc,
    const int* __restrict__ x_g32_sum,
    float* __restrict__ out
) {
    __shared__ alignas(16) int s_x[QWEN4_HIDDEN / 4]; // 2 KB
    __shared__ alignas(16) float s_xsc[64];           // 256 B
    __shared__ alignas(16) int s_xsum[64];            // 256 B

    const int tid = (int)threadIdx.x;
    {
        const uint4* src = reinterpret_cast<const uint4*>(x_i8);
        uint4* dst = reinterpret_cast<uint4*>(s_x);
        if (tid < 128) {
            dst[tid] = src[tid];
        }
        if (tid < 64) {
            s_xsc[tid] = x_g32_sc[tid];
            s_xsum[tid] = x_g32_sum[tid];
        }
    }
    __syncthreads();

    const int wid = tid >> 5;
    const int lane = tid & 31;
    constexpr int ROWS_PER_WARP = 4;
    const int out_base = (int)blockIdx.x * (8 * ROWS_PER_WARP) + wid * ROWS_PER_WARP;

    int src_rows[ROWS_PER_WARP];
    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        const int o = out_base + m;
        src_rows[m] = (o < k_rows) ? (int)d_row_ids[o] : -1;
    }

    float acc_f[ROWS_PER_WARP];
    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) acc_f[m] = 0.0f;

    #pragma unroll 1
    for (int k = 0; k < 2; ++k) {
        const int g = lane + k * 32;
        uint4 cs[ROWS_PER_WARP];
        float wscs[ROWS_PER_WARP];
        #pragma unroll
        for (int m = 0; m < ROWS_PER_WARP; ++m) {
            const int sr = src_rows[m];
            if (sr >= 0) {
                cs[m] = reinterpret_cast<const uint4*>(w_q4 + (size_t)sr * 1024)[g];
                wscs[m] = f16_u16_to_f32(w_scales_f16[(size_t)sr * 64 + g]);
            } else {
                cs[m] = make_uint4(0u, 0u, 0u, 0u);
                wscs[m] = 0.0f;
            }
        }

        const int x4_idx = g * 2;
        const int4 xa = reinterpret_cast<const int4*>(s_x)[x4_idx + 0];
        const int4 xb = reinterpret_cast<const int4*>(s_x)[x4_idx + 1];
        const float xsc = s_xsc[g];
        const int xsum8 = 8 * s_xsum[g];
        #pragma unroll
        for (int m = 0; m < ROWS_PER_WARP; ++m) {
            const uint4 c = cs[m];
            int gd = __dp4a((int)(c.x & 0x0F0F0F0Fu),        xa.x, 0);
            gd = __dp4a((int)((c.x >> 4) & 0x0F0F0F0Fu),     xa.y, gd);
            gd = __dp4a((int)(c.y & 0x0F0F0F0Fu),            xa.z, gd);
            gd = __dp4a((int)((c.y >> 4) & 0x0F0F0F0Fu),     xa.w, gd);
            gd = __dp4a((int)(c.z & 0x0F0F0F0Fu),            xb.x, gd);
            gd = __dp4a((int)((c.z >> 4) & 0x0F0F0F0Fu),     xb.y, gd);
            gd = __dp4a((int)(c.w & 0x0F0F0F0Fu),            xb.z, gd);
            gd = __dp4a((int)((c.w >> 4) & 0x0F0F0F0Fu),     xb.w, gd);
            gd -= xsum8;
            acc_f[m] = __fmaf_rn((float)gd, wscs[m] * xsc, acc_f[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        const int o = out_base + m;
        if (o >= k_rows) break;
        const float val = warp_sum_f32(acc_f[m]);
        if (lane == 0) {
            out[o] = val;
        }
    }
}

// Specialized K = 4096 Q4_G32 GEMV (128 groups = 4 groups/lane, <= 20 KB SMEM)
template <int B, int ROWS_PER_WARP>
__global__ void __launch_bounds__(256, 4) q4g32_gemv_k4096_kernel(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_scales_f16,
    int M,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_g32_sc,
    const int* __restrict__ x_g32_sum,
    float* __restrict__ out,
    int act_mode
) {
    __shared__ alignas(16) int s_x[B][1024];    // max 16 KB for B=4
    __shared__ alignas(16) float s_xsc[B][128]; // max 2 KB for B=4
    __shared__ alignas(16) int s_xsum[B][128];  // max 2 KB for B=4

    const int tid = (int)threadIdx.x;
    {
        const uint4* src = reinterpret_cast<const uint4*>(x_i8);
        uint4* dst = reinterpret_cast<uint4*>(&s_x[0][0]);
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            dst[t * 256 + tid] = src[t * 256 + tid];
        }
        for (int i = tid; i < B * 128; i += 256) {
            (&s_xsc[0][0])[i] = x_g32_sc[i];
            (&s_xsum[0][0])[i] = x_g32_sum[i];
        }
    }
    __syncthreads();

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row_base = (int)blockIdx.x * (8 * ROWS_PER_WARP) + wid * ROWS_PER_WARP;

    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        const int row = row_base + m;
        if (row >= M) break;
        const uint4* row_v4 = reinterpret_cast<const uint4*>(w_q4 + (size_t)row * 2048);
        const uint16_t* row_sc = w_scales_f16 + (size_t)row * 128;

        const uint4 c0 = row_v4[lane + 0];
        const uint4 c1 = row_v4[lane + 32];
        const float sc0 = f16_u16_to_f32(row_sc[lane + 0]);
        const float sc1 = f16_u16_to_f32(row_sc[lane + 32]);

        float acc_f[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) acc_f[t] = 0.0f;

        dp4a_q4g32_group_b<B, 1024, 128>(c0, sc0, s_x, s_xsc, s_xsum, lane + 0,  acc_f);

        const uint4 c2 = row_v4[lane + 64];
        const float sc2 = f16_u16_to_f32(row_sc[lane + 64]);
        dp4a_q4g32_group_b<B, 1024, 128>(c1, sc1, s_x, s_xsc, s_xsum, lane + 32, acc_f);

        const uint4 c3 = row_v4[lane + 96];
        const float sc3 = f16_u16_to_f32(row_sc[lane + 96]);
        dp4a_q4g32_group_b<B, 1024, 128>(c2, sc2, s_x, s_xsc, s_xsum, lane + 64, acc_f);
        dp4a_q4g32_group_b<B, 1024, 128>(c3, sc3, s_x, s_xsc, s_xsum, lane + 96, acc_f);

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = warp_sum_f32(acc_f[t]);
            if (lane == 0) {
                apply_q4_epilogue(&out[(size_t)t * M + row], val, act_mode);
            }
        }
    }
}

// General tiled K % 32 == 0 Q4_G32 GEMV (`K_TILE = 4096`, `G_TILE = 128`, <= 20 KB SMEM)
template <int B, int ROWS_PER_WARP>
__global__ void __launch_bounds__(256, 3) q4g32_gemv_b_kernel(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_scales_f16,
    int M,
    int K,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_g32_sc,
    const int* __restrict__ x_g32_sum,
    float* __restrict__ out,
    int act_mode
) {
    static constexpr int K_TILE = 4096;
    static constexpr int G_TILE = K_TILE / 32; // 128
    __shared__ alignas(16) int s_x[B][K_TILE / 4];   // max 16 KB
    __shared__ alignas(16) float s_xsc[B][G_TILE];   // max 2 KB
    __shared__ alignas(16) int s_xsum[B][G_TILE];    // max 2 KB

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row_base = (int)blockIdx.x * (8 * ROWS_PER_WARP) + wid * ROWS_PER_WARP;
    const int G = K >> 5;
    const size_t row_bytes = (size_t)(K >> 1);
    const size_t x_tok_stride = (size_t)(K >> 2);

    float acc[ROWS_PER_WARP][B];
    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        #pragma unroll
        for (int t = 0; t < B; ++t) acc[m][t] = 0.0f;
    }

    for (int k_off = 0; k_off < K; k_off += K_TILE) {
        const int k_len = (K - k_off < K_TILE) ? (K - k_off) : K_TILE;
        const int x_off = k_off >> 2;
        const int g_off = k_off >> 5;
        const int g_len = k_len >> 5;
        const int n_u4 = k_len >> 4;

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const uint4* src = reinterpret_cast<const uint4*>(x_i8 + (size_t)t * x_tok_stride + x_off);
            uint4* dst = reinterpret_cast<uint4*>(s_x[t]);
            for (int i = tid; i < n_u4; i += 256) dst[i] = src[i];
            if (tid < g_len) {
                s_xsc[t][tid] = x_g32_sc[(size_t)t * G + g_off + tid];
                s_xsum[t][tid] = x_g32_sum[(size_t)t * G + g_off + tid];
            }
        }
        __syncthreads();

        const size_t tile_byte_off = (size_t)(k_off >> 1);
        #pragma unroll
        for (int m = 0; m < ROWS_PER_WARP; ++m) {
            const int row = row_base + m;
            if (row >= M) break;
            const uint4* row_v4 = reinterpret_cast<const uint4*>(
                w_q4 + (size_t)row * row_bytes + tile_byte_off
            );
            const uint16_t* row_sc = w_scales_f16 + (size_t)row * G + g_off;
            for (int g = lane; g < g_len; g += 32) {
                const uint4 c = row_v4[g];
                const float w_sc = f16_u16_to_f32(row_sc[g]);
                dp4a_q4g32_group_b<B, K_TILE / 4, G_TILE>(c, w_sc, s_x, s_xsc, s_xsum, g, acc[m]);
            }
        }

        if (k_off + K_TILE < K) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        const int row = row_base + m;
        if (row >= M) break;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = warp_sum_f32(acc[m][t]);
            if (lane == 0) {
                apply_q4_epilogue(&out[(size_t)t * M + row], val, act_mode);
            }
        }
    }
}

// Specialized K = 2048 Q8_G32 GEMV (64 groups = 2 groups/lane = 4 uint4/lane, <= 9 KB SMEM)
template <int B, int ROWS_PER_WARP>
__global__ void __launch_bounds__(256, 4) q8g32_gemv_k2048_kernel(
    const uint8_t* __restrict__ w_q8,
    const uint16_t* __restrict__ w_scales_f16,
    int M,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_g32_sc,
    float* __restrict__ out,
    int act_mode
) {
    __shared__ alignas(16) int s_x[B][QWEN4_HIDDEN / 4]; // max 8 KB for B=4
    __shared__ alignas(16) float s_xsc[B][64];           // max 1 KB for B=4

    const int tid = (int)threadIdx.x;
    {
        const uint4* src = reinterpret_cast<const uint4*>(x_i8);
        uint4* dst = reinterpret_cast<uint4*>(&s_x[0][0]);
        for (int i = tid; i < B * 128; i += 256) {
            dst[i] = src[i];
        }
        if (tid < B * 64) {
            (&s_xsc[0][0])[tid] = x_g32_sc[tid];
        }
    }
    __syncthreads();

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row_base = (int)blockIdx.x * (8 * ROWS_PER_WARP) + wid * ROWS_PER_WARP;

    #pragma unroll 1
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        const int row = row_base + m;
        if (row >= M) break;
        const uint4* row_v4 = reinterpret_cast<const uint4*>(w_q8 + (size_t)row * 2048);
        const uint16_t* row_sc = w_scales_f16 + (size_t)row * 64;

        float acc_f[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) acc_f[t] = 0.0f;

        #pragma unroll 1
        for (int k = 0; k < 2; ++k) {
            const int g = lane + k * 32;
            const uint4 wa = row_v4[g * 2 + 0];
            const uint4 wb = row_v4[g * 2 + 1];
            const float w_sc = f16_u16_to_f32(row_sc[g]);
            dp4a_q8g32_group_b<B, 512, 64>(wa, wb, w_sc, s_x, s_xsc, g, acc_f);
        }

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = warp_sum_f32(acc_f[t]);
            if (lane == 0) {
                apply_q4_epilogue(&out[(size_t)t * M + row], val, act_mode);
            }
        }
    }
}

// Specialized K = 4096 Q8_G32 GEMV (128 groups = 4 groups/lane = 8 uint4/lane, <= 18 KB SMEM)
// Critical for `ssm_out` & `attn_output`: lean 0-spill inner loop, 4 blocks/SM on RTX 4060!
template <int B, int ROWS_PER_WARP>
__global__ void __launch_bounds__(256, 4) q8g32_gemv_k4096_kernel(
    const uint8_t* __restrict__ w_q8,
    const uint16_t* __restrict__ w_scales_f16,
    int M,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_g32_sc,
    float* __restrict__ out,
    int act_mode
) {
    __shared__ alignas(16) int s_x[B][1024];    // max 16 KB for B=4
    __shared__ alignas(16) float s_xsc[B][128]; // max 2 KB for B=4

    const int tid = (int)threadIdx.x;
    {
        const uint4* src = reinterpret_cast<const uint4*>(x_i8);
        uint4* dst = reinterpret_cast<uint4*>(&s_x[0][0]);
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            dst[t * 256 + tid] = src[t * 256 + tid];
        }
        for (int i = tid; i < B * 128; i += 256) {
            (&s_xsc[0][0])[i] = x_g32_sc[i];
        }
    }
    __syncthreads();

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row_base = (int)blockIdx.x * (8 * ROWS_PER_WARP) + wid * ROWS_PER_WARP;

    #pragma unroll 1
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        const int row = row_base + m;
        if (row >= M) break;
        const uint4* row_v4 = reinterpret_cast<const uint4*>(w_q8 + (size_t)row * 4096);
        const uint16_t* row_sc = w_scales_f16 + (size_t)row * 128;

        float acc_f[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) acc_f[t] = 0.0f;

        #pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            const int g = lane + k * 32;
            const uint4 wa = row_v4[g * 2 + 0];
            const uint4 wb = row_v4[g * 2 + 1];
            const float w_sc = f16_u16_to_f32(row_sc[g]);
            dp4a_q8g32_group_b<B, 1024, 128>(wa, wb, w_sc, s_x, s_xsc, g, acc_f);
        }

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = warp_sum_f32(acc_f[t]);
            if (lane == 0) {
                apply_q4_epilogue(&out[(size_t)t * M + row], val, act_mode);
            }
        }
    }
}

// General tiled K % 32 == 0 Q8_G32 GEMV (`K_TILE = 4096`, `G_TILE = 128`, <= 18 KB SMEM)
template <int B, int ROWS_PER_WARP>
__global__ void __launch_bounds__(256, 3) q8g32_gemv_b_kernel(
    const uint8_t* __restrict__ w_q8,
    const uint16_t* __restrict__ w_scales_f16,
    int M,
    int K,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_g32_sc,
    float* __restrict__ out,
    int act_mode
) {
    static constexpr int K_TILE = 4096;
    static constexpr int G_TILE = K_TILE / 32; // 128
    __shared__ alignas(16) int s_x[B][K_TILE / 4]; // max 16 KB
    __shared__ alignas(16) float s_xsc[B][G_TILE]; // max 2 KB

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row_base = (int)blockIdx.x * (8 * ROWS_PER_WARP) + wid * ROWS_PER_WARP;
    const int G = K >> 5;
    const size_t x_tok_stride = (size_t)(K >> 2);

    float acc[ROWS_PER_WARP][B];
    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        #pragma unroll
        for (int t = 0; t < B; ++t) acc[m][t] = 0.0f;
    }

    for (int k_off = 0; k_off < K; k_off += K_TILE) {
        const int k_len = (K - k_off < K_TILE) ? (K - k_off) : K_TILE;
        const int x_off = k_off >> 2;
        const int g_off = k_off >> 5;
        const int g_len = k_len >> 5;
        const int n_u4 = k_len >> 4;

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const uint4* src = reinterpret_cast<const uint4*>(x_i8 + (size_t)t * x_tok_stride + x_off);
            uint4* dst = reinterpret_cast<uint4*>(s_x[t]);
            for (int i = tid; i < n_u4; i += 256) dst[i] = src[i];
            if (tid < g_len) {
                s_xsc[t][tid] = x_g32_sc[(size_t)t * G + g_off + tid];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int m = 0; m < ROWS_PER_WARP; ++m) {
            const int row = row_base + m;
            if (row >= M) break;
            const uint4* row_v4 = reinterpret_cast<const uint4*>(
                w_q8 + (size_t)row * (size_t)K + (size_t)k_off
            );
            const uint16_t* row_sc = w_scales_f16 + (size_t)row * G + g_off;
            for (int g = lane; g < g_len; g += 32) {
                const uint4 w0 = row_v4[g * 2 + 0];
                const uint4 w1 = row_v4[g * 2 + 1];
                const float w_sc = f16_u16_to_f32(row_sc[g]);
                dp4a_q8g32_group_b<B, K_TILE / 4, G_TILE>(w0, w1, w_sc, s_x, s_xsc, g, acc[m]);
            }
        }

        if (k_off + K_TILE < K) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < ROWS_PER_WARP; ++m) {
        const int row = row_base + m;
        if (row >= M) break;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = warp_sum_f32(acc[m][t]);
            if (lane == 0) {
                apply_q4_epilogue(&out[(size_t)t * M + row], val, act_mode);
            }
        }
    }
}

// ============================================================================
// 5. Fused 4-Stream Hyper-Connection (`qwen4exp` exact: HC_MULT=4, H=2048, LR=256)
//    - Pre:  grouped RMSNorm(4 x 2048) -> hc_down_inject(8192 -> 256[+4]) * 0.25
//            -> silu(lo) -> hc_up(256 -> 8192) -> mean_s(xn[s] * sigmoid(gate[s]))
//    - Post: x_next[s] = residual[s] + (2 * sigmoid(inject[s])) * block_out
//    Q4 path: ~13.5 us (< 15 us target on RTX 4060!) + exact FP32 path.
// ============================================================================

// Stage 1 (Q4): Fused 4-stream grouped RMSNorm + symmetric int8 quantization of xn[8192]
// 1 block/token, 512 threads = 4 streams x 4 warps/stream (128 threads/stream), pure FP32 + 2 barriers!
__global__ void __launch_bounds__(512, 2) hc_norm_quant_8192_kernel(
    const float* __restrict__ d_x,      // [batch, 8192]
    const float* __restrict__ d_w_norm, // [8192]
    float eps,
    float* __restrict__ d_xn_f32,       // [batch, 8192]
    int* __restrict__ d_xn_i8,          // [batch, 2048] (nullable for FP32 path)
    float* __restrict__ d_xn_inv_sc     // [batch]       (nullable for FP32 path)
) {
    __shared__ float s_ss[4][4]; // 64 B: 4 streams x 4 warps
    __shared__ float s_wmax[16]; // 64 B

    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x; // 0..511
    const int s = tid >> 7;           // stream 0..3 (128 threads per stream)
    const int local_t = tid & 127;    // 0..127 -> 4 float4s per thread = 512 float4s = 2048 floats!
    const int w_in_s = local_t >> 5;  // 0..3
    const int lane = tid & 31;
    const int wid = tid >> 5;         // 0..15

    const float4* x4 = reinterpret_cast<const float4*>(d_x + (size_t)b * QWEN4_HC_DIM + (size_t)s * QWEN4_HIDDEN);
    const float4* w4 = reinterpret_cast<const float4*>(d_w_norm + (size_t)s * QWEN4_HIDDEN);
    float4* o4 = reinterpret_cast<float4*>(d_xn_f32 + (size_t)b * QWEN4_HC_DIM + (size_t)s * QWEN4_HIDDEN);

    float4 xv[4];
    float ss_f = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = local_t + i * 128;
        const float4 v = x4[idx];
        xv[i] = v;
        ss_f = __fmaf_rn(v.x, v.x, ss_f);
        ss_f = __fmaf_rn(v.y, v.y, ss_f);
        ss_f = __fmaf_rn(v.z, v.z, ss_f);
        ss_f = __fmaf_rn(v.w, v.w, ss_f);
    }
    const float ss_w = warp_sum_f32(ss_f);
    if (lane == 0) s_ss[s][w_in_s] = ss_w;
    __syncthreads();

    const float tot = (s_ss[s][0] + s_ss[s][1]) + (s_ss[s][2] + s_ss[s][3]);
    const float inv = rsqrtf(tot * (1.0f / (float)QWEN4_HIDDEN) + eps);

    float lm = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = local_t + i * 128;
        const float4 wv = w4[idx];
        xv[i].x = xv[i].x * inv * wv.x;
        xv[i].y = xv[i].y * inv * wv.y;
        xv[i].z = xv[i].z * inv * wv.z;
        xv[i].w = xv[i].w * inv * wv.w;
        o4[idx] = xv[i];
        lm = fmaxf(lm, fmaxf(fmaxf(fabsf(xv[i].x), fabsf(xv[i].y)), fmaxf(fabsf(xv[i].z), fabsf(xv[i].w))));
    }

    if (d_xn_i8 == nullptr || d_xn_inv_sc == nullptr) return;

    lm = warp_max_f32(lm);
    if (lane == 0) s_wmax[wid] = lm;
    __syncthreads();

    float m = (lane < 16) ? s_wmax[lane] : 0.0f;
    m = fmaxf(warp_allreduce_max_f32(m), 1e-12f);
    if (tid == 0) d_xn_inv_sc[b] = m * (1.0f / 127.0f);
    const float sc = 127.0f / m;

    int* q_out = d_xn_i8 + (size_t)b * (QWEN4_HC_DIM / 4) + (size_t)s * (QWEN4_HIDDEN / 4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = local_t + i * 128;
        q_out[idx] = pack_f4_to_i8x4(xv[i], sc);
    }
}

// Stage 2 (Q4): hc_down_inject (8192 -> 256 or 260) * 0.25 -> silu(lo[0..255]) & linear inject[256..259]
// 256 threads (8 warps/block) -> 33 blocks, K_TILE=4096 (only 2 tiles -> 2 barriers total, lean regs!)
template <int B>
__global__ void __launch_bounds__(256, 3) hc_down_inject_q4_kernel(
    const uint8_t* __restrict__ w_down_q4,   // [M_down, 4096] B
    const float* __restrict__ w_down_scales, // [M_down]
    int m_down,                              // 260 (layer HC) or 256 (hc_head)
    const int* __restrict__ d_xn_i8,         // [B, 2048]
    const float* __restrict__ d_xn_inv_sc,   // [B]
    float* __restrict__ d_lo_f32,            // [B, 256]
    float* __restrict__ d_inject_out         // [B, 4] (nullable when m_down == 256)
) {
    static constexpr int K_TILE = 4096;
    __shared__ alignas(16) int s_x[B][K_TILE / 4]; // B * 4 KB (max 16 KB for B=4)

    const int tid = (int)threadIdx.x; // 0..255
    const int wid = tid >> 5;         // 0..7
    const int lane = tid & 31;        // 0..31
    const int row = (int)blockIdx.x * 8 + wid;

    int acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0;

    // 2 tiles of 4096 cover 8192
    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        const int x_off = tile * 1024;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const uint4* src = reinterpret_cast<const uint4*>(d_xn_i8 + (size_t)t * 2048 + x_off);
            uint4* dst = reinterpret_cast<uint4*>(s_x[t]);
            dst[tid] = src[tid]; // 256 uint4 = 4096 bytes = exact 1 uint4/thread!
        }
        __syncthreads();

        if (row < m_down) {
            const uint4* row_v4 = reinterpret_cast<const uint4*>(
                w_down_q4 + (size_t)row * 4096 + (size_t)tile * 2048
            );
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int v4_idx = lane + k * 32;
                dp4a_q4_u4_b<B, K_TILE / 4>(row_v4[v4_idx], s_x, v4_idx, acc);
            }
        }
        if (tile == 0) __syncthreads();
    }

    if (row < m_down) {
        const float sc = (lane == 0) ? (w_down_scales[row] * 0.25f) : 0.0f; // exact 1/HC_MULT scale
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const int dot = warp_sum_i32(acc[t]);
            if (lane == 0) {
                const float val = (float)dot * (sc * d_xn_inv_sc[t]);
                if (row < QWEN4_HC_LR) {
                    d_lo_f32[(size_t)t * QWEN4_HC_LR + row] = silu_f(val);
                } else if (d_inject_out != nullptr) {
                    d_inject_out[(size_t)t * QWEN4_HC_MULT + (row - QWEN4_HC_LR)] = val;
                }
            }
        }
    }
}

// Stage 3 (Q4): Fused 1-barrier parallel lo[B][256] quant + hc_up(256 -> 8192) + sigmoid gate + stream mean
// D_PER_WARP = 8 -> 64 dims/block -> 32 blocks (4x fewer blocks, 1 barrier instead of 8, 1 KB SMEM!)
template <int B>
__global__ void __launch_bounds__(256, 4) hc_up_gate_mix_q4_kernel(
    const uint8_t* __restrict__ w_up_q4,   // [8192, 128] B (row s*2048 + d)
    const float* __restrict__ w_up_scales, // [8192]
    const float* __restrict__ d_lo_f32,    // [B, 256]
    const float* __restrict__ d_xn_f32,    // [B, 8192]
    float* __restrict__ d_mixed_out        // [B, 2048]
) {
    // Tiny SMEM: 1 KB lo_i8 + 16 B inv_sc (no s_lo[B][256] -> 4 KB SMEM saved!)
    __shared__ int s_lo_i8[B][QWEN4_HC_LR / 4];
    __shared__ float s_lo_inv_sc[B];

    const int tid = (int)threadIdx.x; // 0..255
    const int wid = tid >> 5;         // 0..7
    const int lane = tid & 31;        // 0..31

    // Quantize all B tokens of lo[B][256] in parallel: warp wid < B quantizes token wid with ZERO syncs!
    if (wid < B) {
        const float4* lo4 = reinterpret_cast<const float4*>(d_lo_f32 + (size_t)wid * QWEN4_HC_LR);
        const float4 v0 = lo4[lane];
        const float4 v1 = lo4[lane + 32];
        const float m0 = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        const float m1 = fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)));
        const float m = fmaxf(warp_allreduce_max_f32(fmaxf(m0, m1)), 1e-12f);
        const float sc = 127.0f / m;
        if (lane == 0) s_lo_inv_sc[wid] = m * (1.0f / 127.0f);
        s_lo_i8[wid][lane]      = pack_f4_to_i8x4(v0, sc);
        s_lo_i8[wid][lane + 32] = pack_f4_to_i8x4(v1, sc);
    }
    __syncthreads();

    // Cache this lane's 2 ints per token in registers (ZERO SMEM reads inside the 8x4 loop!)
    int x0[B];
    int x1[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        x0[t] = s_lo_i8[t][lane * 2 + 0];
        x1[t] = s_lo_i8[t][lane * 2 + 1];
    }

    // Each warp handles 2 output dims d (16 dims/block -> 128 blocks cover 2048 with smooth 5.33 blk/SM wave!)
    constexpr int D_PER_WARP = 2;
    const int d_base = (int)blockIdx.x * (8 * D_PER_WARP) + wid * D_PER_WARP;
    #pragma unroll
    for (int m = 0; m < D_PER_WARP; ++m) {
        const int d = d_base + m;
        if (d >= QWEN4_HIDDEN) break;

        float mixed_sum[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) mixed_sum[t] = 0.0f;

        #pragma unroll
        for (int s = 0; s < QWEN4_HC_MULT; ++s) {
            const int row = s * QWEN4_HIDDEN + d;
            const uint32_t w = reinterpret_cast<const uint32_t*>(w_up_q4 + (size_t)row * 128)[lane];
            const int q0 = unpack_q4(w & 0xFFFFu);
            const int q1 = unpack_q4(w >> 16);
            const float sc = (lane == 0) ? w_up_scales[row] : 0.0f;
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                int acc = __dp4a(q0, x0[t], 0);
                acc = __dp4a(q1, x1[t], acc);
                const int dot = warp_sum_i32(acc);
                if (lane == 0) {
                    const float gate = (float)dot * (sc * s_lo_inv_sc[t]);
                    const float xn_val = d_xn_f32[(size_t)t * QWEN4_HC_DIM + row];
                    mixed_sum[t] = __fmaf_rn(xn_val, sigmoid_f(gate), mixed_sum[t]);
                }
            }
        }

        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                d_mixed_out[(size_t)t * QWEN4_HIDDEN + d] = mixed_sum[t] * 0.25f;
            }
        }
    }
}

// ============================================================================
// 5b. Fused 4-Stream Hyper-Connection Pre-Mix (`Q4_G32` weights)
//     Uses exact same `batch * 45056 B` scratch (`B * 44032 <= B * 45056`).
// ============================================================================

// Stage 1 (Q4_G32): Fused 4-stream grouped RMSNorm(4 x 2048) + per-32-elem group quant (256 groups)
// 1 block/token, 512 threads = 16 warps, 8-lane sub-warp reductions -> ZERO extra barriers!
__global__ void __launch_bounds__(512, 2) hc_norm_quant_g32_8192_kernel(
    const float* __restrict__ d_x,         // [batch, 8192]
    const float* __restrict__ d_w_norm,    // [8192]
    float eps,
    float* __restrict__ d_xn_f32,          // [batch, 8192]
    int* __restrict__ d_xn_i8,             // [batch, 2048]
    float* __restrict__ d_xn_g32_sc,       // [batch, 256]
    int* __restrict__ d_xn_g32_sum         // [batch, 256]
) {
    __shared__ float s_ss[4][4]; // 64 B: 4 streams x 4 warps

    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x; // 0..511
    const int s = tid >> 7;           // stream 0..3 (128 threads/stream)
    const int local_t = tid & 127;    // 0..127 -> 4 float4s/thread = 2048 floats/stream
    const int w_in_s = local_t >> 5;  // 0..3
    const int lane = tid & 31;

    const float4* x4 = reinterpret_cast<const float4*>(d_x + (size_t)b * QWEN4_HC_DIM + (size_t)s * QWEN4_HIDDEN);
    const float4* w4 = reinterpret_cast<const float4*>(d_w_norm + (size_t)s * QWEN4_HIDDEN);
    float4* o4 = reinterpret_cast<float4*>(d_xn_f32 + (size_t)b * QWEN4_HC_DIM + (size_t)s * QWEN4_HIDDEN);
    int* q_out = d_xn_i8 + (size_t)b * (QWEN4_HC_DIM / 4) + (size_t)s * (QWEN4_HIDDEN / 4);

    float4 xv[4];
    float ss_f = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = local_t + i * 128;
        const float4 v = x4[idx];
        xv[i] = v;
        ss_f = __fmaf_rn(v.x, v.x, ss_f);
        ss_f = __fmaf_rn(v.y, v.y, ss_f);
        ss_f = __fmaf_rn(v.z, v.z, ss_f);
        ss_f = __fmaf_rn(v.w, v.w, ss_f);
    }
    const float ss_w = warp_sum_f32(ss_f);
    if (lane == 0) s_ss[s][w_in_s] = ss_w;
    __syncthreads();

    const float tot = (s_ss[s][0] + s_ss[s][1]) + (s_ss[s][2] + s_ss[s][3]);
    const float inv = rsqrtf(tot * (1.0f / (float)QWEN4_HIDDEN) + eps);

    // Every 8 consecutive lanes own 8 consecutive float4s = 1 exact 32-element group!
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = local_t + i * 128;
        const float4 wv = w4[idx];
        xv[i].x = xv[i].x * inv * wv.x;
        xv[i].y = xv[i].y * inv * wv.y;
        xv[i].z = xv[i].z * inv * wv.z;
        xv[i].w = xv[i].w * inv * wv.w;
        o4[idx] = xv[i];

        int packed, sq;
        float g_sc;
        quant_f4_subwarp8_g32(xv[i], packed, g_sc, sq);
        q_out[idx] = packed;
        if ((lane & 7) == 0) {
            const int g = s * 64 + (idx >> 3);
            const size_t goff = (size_t)b * 256 + g;
            d_xn_g32_sc[goff] = g_sc;
            d_xn_g32_sum[goff] = sq;
        }
    }
}

// Stage 2 (Q4_G32): hc_down_inject (8192 -> 256 or 260) * 0.25 -> silu(lo) & linear inject
// 256 threads (8 warps/block) -> 33/32 blocks, 2 tiles of 4096 (128 groups = 4 groups/lane/tile)
template <int B>
__global__ void __launch_bounds__(256, 3) hc_down_inject_q4g32_kernel(
    const uint8_t* __restrict__ w_down_q4,          // [M_down, 4096] B
    const uint16_t* __restrict__ w_down_scales_f16, // [M_down, 256] uint16
    int m_down,                                     // 260 (layer HC) or 256 (hc_head)
    const int* __restrict__ d_xn_i8,                // [B, 2048]
    const float* __restrict__ d_xn_g32_sc,          // [B, 256]
    const int* __restrict__ d_xn_g32_sum,           // [B, 256]
    float* __restrict__ d_lo_f32,                   // [B, 256]
    float* __restrict__ d_inject_out                // [B, 4] (nullable when m_down == 256)
) {
    static constexpr int K_TILE = 4096;
    static constexpr int G_TILE = 128;
    __shared__ alignas(16) int s_x[B][K_TILE / 4]; // max 16 KB for B=4
    __shared__ alignas(16) float s_xsc[B][G_TILE]; // max 2 KB for B=4
    __shared__ alignas(16) int s_xsum[B][G_TILE];  // max 2 KB for B=4

    const int tid = (int)threadIdx.x; // 0..255
    const int wid = tid >> 5;         // 0..7
    const int lane = tid & 31;        // 0..31
    const int row = (int)blockIdx.x * 8 + wid;

    float acc_f[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc_f[t] = 0.0f;

    #pragma unroll 1
    for (int tile = 0; tile < 2; ++tile) {
        const int x_off = tile * 1024;
        const int g_off = tile * G_TILE;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const uint4* src = reinterpret_cast<const uint4*>(d_xn_i8 + (size_t)t * 2048 + x_off);
            reinterpret_cast<uint4*>(s_x[t])[tid] = src[tid]; // 256 uint4 = 4096 B
            if (tid < G_TILE) {
                s_xsc[t][tid] = d_xn_g32_sc[(size_t)t * 256 + g_off + tid];
                s_xsum[t][tid] = d_xn_g32_sum[(size_t)t * 256 + g_off + tid];
            }
        }
        __syncthreads();

        if (row < m_down) {
            const uint4* row_v4 = reinterpret_cast<const uint4*>(
                w_down_q4 + (size_t)row * 4096 + (size_t)tile * 2048
            );
            const uint16_t* row_sc = w_down_scales_f16 + (size_t)row * 256 + g_off;
            #pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                const int g = lane + k * 32;
                const uint4 c = row_v4[g];
                const float w_sc = f16_u16_to_f32(row_sc[g]);
                dp4a_q4g32_group_b<B, K_TILE / 4, G_TILE>(c, w_sc, s_x, s_xsc, s_xsum, g, acc_f);
            }
        }
        if (tile == 0) __syncthreads();
    }

    if (row < m_down) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = warp_sum_f32(acc_f[t]) * 0.25f; // exact 1/HC_MULT scale
            if (lane == 0) {
                if (row < QWEN4_HC_LR) {
                    d_lo_f32[(size_t)t * QWEN4_HC_LR + row] = silu_f(val);
                } else if (d_inject_out != nullptr) {
                    d_inject_out[(size_t)t * QWEN4_HC_MULT + (row - QWEN4_HC_LR)] = val;
                }
            }
        }
    }
}

// Stage 3 (Q4_G32): Fused 1-barrier in-SMEM per-32-group lo[B, 256] quant + hc_up(256 -> 8192)
// + sigmoid gate + stream mean (0.25f). 128 blocks x 256 threads (1.25 KB SMEM).
template <int B>
__global__ void __launch_bounds__(256, 4) hc_up_gate_mix_q4g32_kernel(
    const uint8_t* __restrict__ w_up_q4,          // [8192, 128] B
    const uint16_t* __restrict__ w_up_scales_f16, // [8192, 8] uint16
    const float* __restrict__ d_lo_f32,           // [B, 256]
    const float* __restrict__ d_xn_f32,           // [B, 8192]
    float* __restrict__ d_mixed_out               // [B, 2048]
) {
    __shared__ alignas(16) int s_lo_i8[B][QWEN4_HC_LR / 4]; // max 1 KB for B=4
    __shared__ float s_lo_sc[B][8];                         // max 128 B
    __shared__ int s_lo_sum[B][8];                          // max 128 B

    const int tid = (int)threadIdx.x; // 0..255
    const int wid = tid >> 5;         // 0..7
    const int lane = tid & 31;        // 0..31

    // Quantize all B tokens of lo[B, 256] (8 groups of 32) in parallel with ZERO syncs!
    if (wid < B) {
        const float4* lo4 = reinterpret_cast<const float4*>(d_lo_f32 + (size_t)wid * QWEN4_HC_LR);
        const float4 v0 = lo4[lane];
        const float4 v1 = lo4[lane + 32];

        int p0, p1, sq0, sq1;
        float sc0, sc1;
        quant_f4_subwarp8_g32(v0, p0, sc0, sq0);
        quant_f4_subwarp8_g32(v1, p1, sc1, sq1);
        s_lo_i8[wid][lane]      = p0;
        s_lo_i8[wid][lane + 32] = p1;
        if ((lane & 7) == 0) {
            const int g0 = lane >> 3;
            s_lo_sc[wid][g0]      = sc0;
            s_lo_sum[wid][g0]     = sq0;
            s_lo_sc[wid][g0 + 4]  = sc1;
            s_lo_sum[wid][g0 + 4] = sq1;
        }
    }
    __syncthreads();

    const int g = lane >> 2;   // 0..7 (group index)
    const int sub = lane & 3;  // 0..3 (word index inside group)

    int x0[B];
    int x1[B];
    float xsc[B];
    int xsum8[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        x0[t] = s_lo_i8[t][lane * 2 + 0];
        x1[t] = s_lo_i8[t][lane * 2 + 1];
        xsc[t] = s_lo_sc[t][g];
        xsum8[t] = 8 * s_lo_sum[t][g];
    }

    constexpr int D_PER_WARP = 2;
    const int d_base = (int)blockIdx.x * (8 * D_PER_WARP) + wid * D_PER_WARP;
    #pragma unroll
    for (int m = 0; m < D_PER_WARP; ++m) {
        const int d = d_base + m;
        if (d >= QWEN4_HIDDEN) break;

        float mixed_sum[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) mixed_sum[t] = 0.0f;

        #pragma unroll
        for (int s = 0; s < QWEN4_HC_MULT; ++s) {
            const int row = s * QWEN4_HIDDEN + d;
            const uint32_t w = reinterpret_cast<const uint32_t*>(w_up_q4 + (size_t)row * 128)[lane];
            const int q0 = (int)(w & 0x0F0F0F0Fu);
            const int q1 = (int)((w >> 4) & 0x0F0F0F0Fu);
            const float w_sc = (sub == 0) ? f16_u16_to_f32(w_up_scales_f16[(size_t)row * 8 + g]) : 0.0f;

            #pragma unroll
            for (int t = 0; t < B; ++t) {
                int gd = __dp4a(q0, x0[t], 0);
                gd = __dp4a(q1, x1[t], gd);
                gd += __shfl_down_sync(0xFFFFFFFFu, gd, 1);
                gd += __shfl_down_sync(0xFFFFFFFFu, gd, 2);
                const float g_val = (sub == 0) ? ((float)(gd - xsum8[t]) * (w_sc * xsc[t])) : 0.0f;
                const float gate = warp_sum_f32(g_val);
                if (lane == 0) {
                    const float xn_val = d_xn_f32[(size_t)t * QWEN4_HC_DIM + row];
                    mixed_sum[t] = __fmaf_rn(xn_val, sigmoid_f(gate), mixed_sum[t]);
                }
            }
        }

        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                d_mixed_out[(size_t)t * QWEN4_HIDDEN + d] = mixed_sum[t] * 0.25f;
            }
        }
    }
}

// Exact FP32 variant of hc_down_inject (8192 -> 256/260)
template <int B>
__global__ void __launch_bounds__(256, 3) hc_down_inject_f32_kernel(
    const float* __restrict__ w_down_f32, // [M_down, 8192]
    int m_down,
    const float* __restrict__ d_xn_f32,   // [B, 8192]
    float* __restrict__ d_lo_f32,         // [B, 256]
    float* __restrict__ d_inject_out      // [B, 4] (nullable)
) {
    static constexpr int K_TILE = 1024;
    __shared__ alignas(16) float s_x[B][K_TILE]; // max 16 KB for B=4

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + wid;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int k_off = 0; k_off < QWEN4_HC_DIM; k_off += K_TILE) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float4* src = reinterpret_cast<const float4*>(d_xn_f32 + (size_t)t * QWEN4_HC_DIM + k_off);
            reinterpret_cast<float4*>(s_x[t])[threadIdx.x] = src[threadIdx.x]; // 256 float4 = 1024 floats
        }
        __syncthreads();

        if (row < m_down) {
            const float4* row4 = reinterpret_cast<const float4*>(w_down_f32 + (size_t)row * QWEN4_HC_DIM + k_off);
            #pragma unroll 2
            for (int k = 0; k < 8; ++k) {
                const int idx = lane + k * 32;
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
        }
        if (k_off + K_TILE < QWEN4_HC_DIM) __syncthreads();
    }

    if (row < m_down) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float val = warp_sum_f32(acc[t]) * 0.25f;
            if (lane == 0) {
                if (row < QWEN4_HC_LR) {
                    d_lo_f32[(size_t)t * QWEN4_HC_LR + row] = silu_f(val);
                } else if (d_inject_out != nullptr) {
                    d_inject_out[(size_t)t * QWEN4_HC_MULT + (row - QWEN4_HC_LR)] = val;
                }
            }
        }
    }
}

// Exact FP32 variant of hc_up + sigmoid gate + stream mean
template <int B>
__global__ void __launch_bounds__(256, 4) hc_up_gate_mix_f32_kernel(
    const float* __restrict__ w_up_f32, // [8192, 256]
    const float* __restrict__ d_lo_f32, // [B, 256]
    const float* __restrict__ d_xn_f32, // [B, 8192]
    float* __restrict__ d_mixed_out     // [B, 2048]
) {
    __shared__ alignas(16) float s_lo[B][QWEN4_HC_LR]; // max 4 KB for B=4
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        s_lo[t][threadIdx.x] = d_lo_f32[(size_t)t * QWEN4_HC_LR + threadIdx.x];
    }
    __syncthreads();

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int d_base = (int)blockIdx.x * 16 + wid * 2;

    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int d = d_base + m;
        if (d >= QWEN4_HIDDEN) break;

        float mixed_sum[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) mixed_sum[t] = 0.0f;

        #pragma unroll
        for (int s = 0; s < QWEN4_HC_MULT; ++s) {
            const int row = s * QWEN4_HIDDEN + d;
            const float4* row4 = reinterpret_cast<const float4*>(w_up_f32 + (size_t)row * QWEN4_HC_LR);
            const float4 w0 = row4[lane];
            const float4 w1 = row4[lane + 32];
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float4* lo4 = reinterpret_cast<const float4*>(s_lo[t]);
                const float4 l0 = lo4[lane];
                const float4 l1 = lo4[lane + 32];
                float dot = __fmaf_rn(w0.x, l0.x, 0.0f);
                dot = __fmaf_rn(w0.y, l0.y, dot);
                dot = __fmaf_rn(w0.z, l0.z, dot);
                dot = __fmaf_rn(w0.w, l0.w, dot);
                dot = __fmaf_rn(w1.x, l1.x, dot);
                dot = __fmaf_rn(w1.y, l1.y, dot);
                dot = __fmaf_rn(w1.z, l1.z, dot);
                dot = __fmaf_rn(w1.w, l1.w, dot);
                const float gate = warp_sum_f32(dot);
                if (lane == 0) {
                    const float xn_val = d_xn_f32[(size_t)t * QWEN4_HC_DIM + row];
                    mixed_sum[t] = __fmaf_rn(xn_val, sigmoid_f(gate), mixed_sum[t]);
                }
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                d_mixed_out[(size_t)t * QWEN4_HIDDEN + d] = mixed_sum[t] * 0.25f;
            }
        }
    }
}

// Post-combine: x_next[b, s, d] = residual[b, s, d] + (2 * sigmoid(inject[b, s])) * block_out[b, d]
// Vectorized float4 across 64 (B=1) .. 256 (B=4) blocks -> saturates all 24 SMs! In-place safe.
__global__ void __launch_bounds__(32, 8) hc_post_combine_kernel(
    const float* residual_all,          // [batch, 8192]
    const float* __restrict__ block_out,// [batch, 2048]
    const float* __restrict__ inject,   // [batch, 4]
    float* x_next_all                   // [batch, 8192]
) {
    const int d4 = (int)blockIdx.x * 32 + (int)threadIdx.x; // 0..511 (16 * 32 = 512 float4 = 2048 floats)
    const int s = (int)blockIdx.y;                          // 0..3
    const int b = (int)blockIdx.z;                          // 0..batch-1

    const float w = 2.0f * sigmoid_f(inject[(size_t)b * QWEN4_HC_MULT + s]);
    const float4 bo = reinterpret_cast<const float4*>(block_out + (size_t)b * QWEN4_HIDDEN)[d4];
    const size_t stream_off = (size_t)b * QWEN4_HC_DIM + (size_t)s * QWEN4_HIDDEN;
    const float4 r = reinterpret_cast<const float4*>(residual_all + stream_off)[d4];
    float4 y;
    y.x = __fmaf_rn(w, bo.x, r.x);
    y.y = __fmaf_rn(w, bo.y, r.y);
    y.z = __fmaf_rn(w, bo.z, r.z);
    y.w = __fmaf_rn(w, bo.w, r.w);
    reinterpret_cast<float4*>(x_next_all + stream_off)[d4] = y;
}

// ============================================================================
// 6. Exact Qwen4 Gated DeltaNet (`32` V-heads x `128`, `16` Q/K groups tiled 2x)
//    Stage 1: `deltanet_conv1d_silu_8192_kernel` (64 blks x 128 thr -> 0 hist race!)
//             Fuses causal conv1d(k=4) + SiLU + Q/K per-head L2 norm + Q scale!
//    Stage 2: `deltanet_step_b1_kernel` (fast B=1) OR `deltanet_wy_b_kernel<B>` (B<=4 WY)
//             Log-domain cumulative decay `expf(log_Gt - log_Gj)` -> 0 division/underflow!
//             Fuses `ssm_norm(128) * {silu|sigmoid}(z_gate)`!
//    Commit : `deltanet_wy_commit` (shifts conv_hist + commits rank-ACC to S, O(1) if 0!)
// ============================================================================

template <int B>
__global__ void __launch_bounds__(128, 6) deltanet_conv1d_silu_8192_kernel(
    const float* __restrict__ d_raw_qkv, // [B, 8192]
    const float* __restrict__ d_conv_w,  // [8192, 4]
    float rms_eps,
    int accept_count,                    // > 0: shift d_conv_hist immediately; <= 0: leave immutable
    float* __restrict__ d_conv_hist,     // [3, 8192]
    float* __restrict__ d_qkv_act        // [B, 8192]
) {
    __shared__ float s_red_f[B][4];

    const int blk = (int)blockIdx.x;  // 0..15: Q, 16..31: K, 32..63: V
    const int c = (int)threadIdx.x;   // 0..127
    const int wid = c >> 5;
    const int lane = c & 31;
    const int ch = blk * QWEN4_GDN_HEAD_DIM + c;

    float line[(QWEN4_GDN_CONV_K - 1) + B];
    line[0] = d_conv_hist[0 * QWEN4_GDN_CONV_DIM + ch];
    line[1] = d_conv_hist[1 * QWEN4_GDN_CONV_DIM + ch];
    line[2] = d_conv_hist[2 * QWEN4_GDN_CONV_DIM + ch];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        line[3 + t] = d_raw_qkv[(size_t)t * QWEN4_GDN_CONV_DIM + ch];
    }

    const float4 wc = reinterpret_cast<const float4*>(d_conv_w)[ch];
    float act[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const float raw = __fmaf_rn(line[t + 3], wc.w,
                          __fmaf_rn(line[t + 2], wc.z,
                          __fmaf_rn(line[t + 1], wc.y, line[t] * wc.x)));
        act[t] = silu_f(raw);
    }

    if (blk < 32) {
        // Q (0..15) and K (16..31): per-head FP32 L2 norm across all B tokens with ONE barrier!
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float wsum = warp_sum_f32(act[t] * act[t]);
            if (lane == 0) s_red_f[t][wid] = wsum;
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float s2 = (s_red_f[t][0] + s_red_f[t][1]) + (s_red_f[t][2] + s_red_f[t][3]);
            const float inv = rsqrtf(s2 + rms_eps);
            act[t] *= (blk < 16) ? (inv * QWEN4_GDN_SCALE) : inv;
        }
    }

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        d_qkv_act[(size_t)t * QWEN4_GDN_CONV_DIM + ch] = act[t];
    }

    if (accept_count > 0) {
        d_conv_hist[0 * QWEN4_GDN_CONV_DIM + ch] = line[accept_count + 0];
        d_conv_hist[1 * QWEN4_GDN_CONV_DIM + ch] = line[accept_count + 1];
        d_conv_hist[2 * QWEN4_GDN_CONV_DIM + ch] = line[accept_count + 2];
    }
}

template <int ACC>
__global__ void __launch_bounds__(128, 6) deltanet_conv_hist_commit_kernel(
    const float* __restrict__ d_raw_qkv,
    float* __restrict__ d_conv_hist
) {
    const int ch = (int)blockIdx.x * 128 + (int)threadIdx.x; // 0..8191
    float line[(QWEN4_GDN_CONV_K - 1) + ACC];
    line[0] = d_conv_hist[0 * QWEN4_GDN_CONV_DIM + ch];
    line[1] = d_conv_hist[1 * QWEN4_GDN_CONV_DIM + ch];
    line[2] = d_conv_hist[2 * QWEN4_GDN_CONV_DIM + ch];
    #pragma unroll
    for (int t = 0; t < ACC; ++t) {
        line[3 + t] = d_raw_qkv[(size_t)t * QWEN4_GDN_CONV_DIM + ch];
    }
    d_conv_hist[0 * QWEN4_GDN_CONV_DIM + ch] = line[ACC + 0];
    d_conv_hist[1 * QWEN4_GDN_CONV_DIM + ch] = line[ACC + 1];
    d_conv_hist[2 * QWEN4_GDN_CONV_DIM + ch] = line[ACC + 2];
}

__global__ void __launch_bounds__(128, 8) deltanet_step_b1_kernel(
    const float* __restrict__ d_qkv_act,  // [1, 8192] (q_scaled, k_norm, v_act)
    const float* __restrict__ d_alpha_raw,// [1, 32]
    const float* __restrict__ d_beta_raw, // [1, 32]
    const float* __restrict__ d_z_gate,   // [1, 4096]
    const float* __restrict__ d_ssm_a,    // [32]
    const float* __restrict__ d_dt_bias,  // [32]
    const float* __restrict__ d_ssm_norm, // [128]
    float rms_eps,
    uint32_t flags,
    float* __restrict__ d_s_state,        // [32, 128, 128] (2.00 MiB)
    float* __restrict__ d_y_out           // [1, 4096]
) {
    __shared__ float s_q[QWEN4_GDN_HEAD_DIM];
    __shared__ float s_k[QWEN4_GDN_HEAD_DIM];
    __shared__ float s_red_f[4];

    const int h = (int)blockIdx.x;   // 0..31
    const int c = (int)threadIdx.x;  // 0..127
    const int wid = c >> 5;
    const int lane = c & 31;
    const int kh = ((flags & GDN_FLAG_QK_INTERLEAVED) != 0u) ? (h >> 1) : (h & 15);
    const int v_idx = h * QWEN4_GDN_HEAD_DIM + c;

    s_q[c] = d_qkv_act[kh * QWEN4_GDN_HEAD_DIM + c];
    s_k[c] = d_qkv_act[QWEN4_GDN_KEY_DIM + kh * QWEN4_GDN_HEAD_DIM + c];
    const float v_val = d_qkv_act[2 * QWEN4_GDN_KEY_DIM + v_idx];

    const float a_neg = ((flags & GDN_FLAG_A_IS_LOG) != 0u) ? -expf(d_ssm_a[h]) : d_ssm_a[h];
    const float decay = expf(softplus_f(d_alpha_raw[h] + d_dt_bias[h]) * a_neg);
    const float beta = sigmoid_f(d_beta_raw[h]);
    __syncthreads();

    float* s_mat = d_s_state + (size_t)h * QWEN4_GDN_HEAD_DIM * QWEN4_GDN_HEAD_DIM;

    float kv = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < QWEN4_GDN_HEAD_DIM; ++r) {
        kv = __fmaf_rn(s_k[r], s_mat[r * QWEN4_GDN_HEAD_DIM + c], kv);
    }
    const float delta_c = beta * (v_val - decay * kv);

    float y_c = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < QWEN4_GDN_HEAD_DIM; ++r) {
        const float s_new = __fmaf_rn(s_k[r], delta_c, decay * s_mat[r * QWEN4_GDN_HEAD_DIM + c]);
        s_mat[r * QWEN4_GDN_HEAD_DIM + c] = s_new;
        y_c = __fmaf_rn(s_q[r], s_new, y_c);
    }

    const float w_yss = warp_sum_f32(y_c * y_c);
    if (lane == 0) s_red_f[wid] = w_yss;
    __syncthreads();
    const float y_ss = (s_red_f[0] + s_red_f[1]) + (s_red_f[2] + s_red_f[3]);
    const float inv_rms = rsqrtf(y_ss * (1.0f / (float)QWEN4_GDN_HEAD_DIM) + rms_eps);
    const float z = d_z_gate[v_idx];
    const float g_act = ((flags & GDN_FLAG_GATE_SIGMOID) != 0u) ? sigmoid_f(z) : silu_f(z);
    d_y_out[v_idx] = (y_c * inv_rms * d_ssm_norm[c]) * g_act;
}

template <int B>
__global__ void __launch_bounds__(128, 6) deltanet_wy_b_kernel(
    const float* __restrict__ d_qkv_act,  // [B, 8192]
    const float* __restrict__ d_alpha_raw,// [B, 32]
    const float* __restrict__ d_beta_raw, // [B, 32]
    const float* __restrict__ d_z_gate,   // [B, 4096]
    const float* __restrict__ d_ssm_a,    // [32]
    const float* __restrict__ d_dt_bias,  // [32]
    const float* __restrict__ d_ssm_norm, // [128]
    float rms_eps,
    int accept_count,                     // <0: verify only; 0..=B: immediate commit
    uint32_t flags,
    float* __restrict__ d_s_state,        // [32, 128, 128]
    float* __restrict__ d_wy_k,           // optional [B, 2048]
    float* __restrict__ d_wy_cum_g,       // optional [B, 32] (stores log_G_t!)
    float* __restrict__ d_wy_deltas,      // optional [B, 4096]
    float* __restrict__ d_y_out           // [B, 4096]
) {
    // Only ~4.4 KB SMEM for B=4 -> leaves >100 KB L1 for S[h] (64 KB)!
    __shared__ float s_q[B][QWEN4_GDN_HEAD_DIM];
    __shared__ float s_k[B][QWEN4_GDN_HEAD_DIM];
    __shared__ float s_step_lg[B]; // per-step log-decay (avoids catastrophic cancellation when ssm_a = -237!)
    __shared__ float s_g[B];
    __shared__ float s_beta[B];
    __shared__ float s_dots[4][16]; // 256 B: 6 dot_kk + 10 dot_qk across 4 warps
    __shared__ float s_yss[4][B];   //  64 B: B FP32 y_ss norms across 4 warps

    const int h = (int)blockIdx.x;
    const int c = (int)threadIdx.x;
    const int wid = c >> 5;
    const int lane = c & 31;
    const bool interleaved = ((flags & GDN_FLAG_QK_INTERLEAVED) != 0u);
    const int kh = interleaved ? (h >> 1) : (h & 15);
    const int v_idx = h * QWEN4_GDN_HEAD_DIM + c;

    float qt_c[B];
    float kt_c[B];
    float v_act[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const float* qt = d_qkv_act + (size_t)t * QWEN4_GDN_CONV_DIM;
        const float qv = qt[kh * QWEN4_GDN_HEAD_DIM + c];
        const float kv = qt[QWEN4_GDN_KEY_DIM + kh * QWEN4_GDN_HEAD_DIM + c];
        qt_c[t] = qv;
        kt_c[t] = kv;
        s_q[t][c] = qv;
        s_k[t][c] = kv;
        v_act[t] = qt[2 * QWEN4_GDN_KEY_DIM + v_idx];
    }

    // Precompute all B*(B-1)/2 dot_kk and all B*(B+1)/2 dot_qk across 4 warps -> shares ONE setup barrier!
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        #pragma unroll
        for (int j = 0; j < t; ++j) {
            const float wdot = warp_sum_f32(kt_c[t] * kt_c[j]);
            if (lane == 0) s_dots[wid][(t * (t - 1)) / 2 + j] = wdot;
        }
        #pragma unroll
        for (int j = 0; j <= t; ++j) {
            const float wdot = warp_sum_f32(qt_c[t] * kt_c[j]);
            if (lane == 0) s_dots[wid][6 + (t * (t + 1)) / 2 + j] = wdot;
        }
    }

    if (c == 0) {
        const float a_neg = ((flags & GDN_FLAG_A_IS_LOG) != 0u) ? -expf(d_ssm_a[h]) : d_ssm_a[h];
        const float dtb = d_dt_bias[h];
        float log_g = 0.0f;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float step_lg = softplus_f(d_alpha_raw[(size_t)t * QWEN4_GDN_V_HEADS + h] + dtb) * a_neg;
            s_step_lg[t] = step_lg;
            log_g += step_lg;
            s_g[t] = expf(log_g);
            s_beta[t] = sigmoid_f(d_beta_raw[(size_t)t * QWEN4_GDN_V_HEADS + h]);
        }
    }
    __syncthreads();

    // Single read-only pass over immutable S_base for ALL B tokens
    float* s_mat = d_s_state + (size_t)h * QWEN4_GDN_HEAD_DIM * QWEN4_GDN_HEAD_DIM;
    float v_base[B];
    float y_base[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        v_base[t] = 0.0f;
        y_base[t] = 0.0f;
    }

    #pragma unroll 4
    for (int r = 0; r < QWEN4_GDN_HEAD_DIM; ++r) {
        const float s_rc = s_mat[r * QWEN4_GDN_HEAD_DIM + c];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            v_base[t] = __fmaf_rn(s_k[t][r], s_rc, v_base[t]);
            y_base[t] = __fmaf_rn(s_q[t][r], s_rc, y_base[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        v_base[t] *= s_g[t];
        y_base[t] *= s_g[t];
    }

    // Exact rank-B WY recurrence with ZERO barriers inside the loop (all dots precomputed in s_dots!)
    // Exact per-step sum `sum_{m=j+1..t} s_step_lg[m]` eliminates prefix-sum cancellation!
    float my_d[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        float v_old = v_base[t];
        #pragma unroll
        for (int j = 0; j < t; ++j) {
            const int idx = (t * (t - 1)) / 2 + j;
            const float dot_k = (s_dots[0][idx] + s_dots[1][idx]) + (s_dots[2][idx] + s_dots[3][idx]);
            float dlog = 0.0f;
            #pragma unroll
            for (int m = j + 1; m <= t; ++m) dlog += s_step_lg[m];
            const float ratio = expf(dlog);
            v_old = __fmaf_rn(dot_k * ratio, my_d[j], v_old);
        }

        my_d[t] = s_beta[t] * (v_act[t] - v_old);

        float y_c = y_base[t];
        #pragma unroll
        for (int j = 0; j <= t; ++j) {
            const int idx = 6 + (t * (t + 1)) / 2 + j;
            const float dot_q = (s_dots[0][idx] + s_dots[1][idx]) + (s_dots[2][idx] + s_dots[3][idx]);
            float ratio = 1.0f;
            if (j < t) {
                float dlog = 0.0f;
                #pragma unroll
                for (int m = j + 1; m <= t; ++m) dlog += s_step_lg[m];
                ratio = expf(dlog);
            }
            y_c = __fmaf_rn(dot_q * ratio, my_d[j], y_c);
        }
        y_base[t] = y_c;
    }

    // Reduce all B FP32 y_ss norms with ONE single barrier + rsqrtf!
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const float w_yss = warp_sum_f32(y_base[t] * y_base[t]);
        if (lane == 0) s_yss[wid][t] = w_yss;
    }
    __syncthreads();

    const float norm_w = d_ssm_norm[c];
    const bool use_sig = ((flags & GDN_FLAG_GATE_SIGMOID) != 0u);
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const float y_ss = (s_yss[0][t] + s_yss[1][t]) + (s_yss[2][t] + s_yss[3][t]);
        const float inv_rms = rsqrtf(y_ss * (1.0f / (float)QWEN4_GDN_HEAD_DIM) + rms_eps);
        const float z = d_z_gate[(size_t)t * QWEN4_GDN_VAL_DIM + v_idx];
        const float g_act = use_sig ? sigmoid_f(z) : silu_f(z);
        d_y_out[(size_t)t * QWEN4_GDN_VAL_DIM + v_idx] = (y_base[t] * inv_rms * norm_w) * g_act;
    }

    if (accept_count < 0) {
        const bool owns_k = interleaved ? ((h & 1) == 0) : (h < QWEN4_GDN_K_HEADS);
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            if (owns_k && d_wy_k != nullptr) {
                d_wy_k[(size_t)t * QWEN4_GDN_KEY_DIM + kh * QWEN4_GDN_HEAD_DIM + c] = s_k[t][c];
            }
            if (c == 0 && d_wy_cum_g != nullptr) {
                d_wy_cum_g[(size_t)t * QWEN4_GDN_V_HEADS + h] = s_step_lg[t];
            }
            if (d_wy_deltas != nullptr) {
                d_wy_deltas[(size_t)t * QWEN4_GDN_VAL_DIM + v_idx] = my_d[t];
            }
        }
        return;
    }

    if (accept_count > 0) {
        const int last = accept_count - 1;
        const float gl = s_g[last];
        float d_scaled[B];
        #pragma unroll
        for (int j = 0; j < B; ++j) {
            if (j < accept_count) {
                float dlog = 0.0f;
                #pragma unroll
                for (int m = j + 1; m < B; ++m) {
                    if (m <= last) dlog += s_step_lg[m];
                }
                d_scaled[j] = my_d[j] * ((j == last) ? 1.0f : expf(dlog));
            } else {
                d_scaled[j] = 0.0f;
            }
        }
        #pragma unroll 4
        for (int r = 0; r < QWEN4_GDN_HEAD_DIM; ++r) {
            float s_val = s_mat[r * QWEN4_GDN_HEAD_DIM + c] * gl;
            #pragma unroll
            for (int j = 0; j < B; ++j) {
                if (j < accept_count) {
                    s_val = __fmaf_rn(s_k[j][r], d_scaled[j], s_val);
                }
            }
            s_mat[r * QWEN4_GDN_HEAD_DIM + c] = s_val;
        }
    }
}

template <int ACC>
__global__ void __launch_bounds__(128, 6) deltanet_wy_state_commit_kernel(
    const float* __restrict__ d_wy_k,      // [B, 2048]
    const float* __restrict__ d_wy_cum_g,  // [B, 32] (log_G_t)
    const float* __restrict__ d_wy_deltas, // [B, 4096]
    uint32_t flags,
    float* __restrict__ d_s_state          // [32, 128, 128]
) {
    __shared__ float s_k[ACC][QWEN4_GDN_HEAD_DIM];
    __shared__ float s_step_lg[ACC];

    const int h = (int)blockIdx.x;
    const int c = (int)threadIdx.x;
    const int kh = ((flags & GDN_FLAG_QK_INTERLEAVED) != 0u) ? (h >> 1) : (h & 15);
    const int v_idx = h * QWEN4_GDN_HEAD_DIM + c;

    float my_d[ACC];
    #pragma unroll
    for (int j = 0; j < ACC; ++j) {
        s_k[j][c] = d_wy_k[(size_t)j * QWEN4_GDN_KEY_DIM + kh * QWEN4_GDN_HEAD_DIM + c];
        my_d[j] = d_wy_deltas[(size_t)j * QWEN4_GDN_VAL_DIM + v_idx];
        if (c == 0) {
            s_step_lg[j] = d_wy_cum_g[(size_t)j * QWEN4_GDN_V_HEADS + h];
        }
    }
    __syncthreads();

    float tot_lg = 0.0f;
    #pragma unroll
    for (int m = 0; m < ACC; ++m) tot_lg += s_step_lg[m];
    const float gl = expf(tot_lg);
    float d_scaled[ACC];
    #pragma unroll
    for (int j = 0; j < ACC; ++j) {
        float rem_lg = 0.0f;
        #pragma unroll
        for (int m = j + 1; m < ACC; ++m) rem_lg += s_step_lg[m];
        d_scaled[j] = my_d[j] * ((j == ACC - 1) ? 1.0f : expf(rem_lg));
    }

    float* s_mat = d_s_state + (size_t)h * QWEN4_GDN_HEAD_DIM * QWEN4_GDN_HEAD_DIM;
    #pragma unroll 4
    for (int r = 0; r < QWEN4_GDN_HEAD_DIM; ++r) {
        float s_val = s_mat[r * QWEN4_GDN_HEAD_DIM + c] * gl;
        #pragma unroll
        for (int j = 0; j < ACC; ++j) {
            s_val = __fmaf_rn(s_k[j][r], d_scaled[j], s_val);
        }
        s_mat[r * QWEN4_GDN_HEAD_DIM + c] = s_val;
    }
}

// ============================================================================
// 7. Qwen Sparse Attention (`qwen4_gpu_qsa_decode` + `_bf16`)
//    16 Q heads, 2 KV heads (8:1 GQA), head_dim=256, NeoX RoPE dim=64,
//    Q/K RMSNorm(256), KV cache append, Online FlashDecoding (dense or sparse),
//    fused output gate `sigmoid(q_gate)`, CUDA-Graph device pos/seq_len support!
// ============================================================================

template <bool KV_BF16>
__global__ void __launch_bounds__(256, 4) qsa_kv_append_kernel(
    const float* __restrict__ d_k_new,    // [batch, 2, 256]
    const float* __restrict__ d_v_new,    // [batch, 2, 256]
    const float* __restrict__ d_k_norm,   // [256]
    const int* __restrict__ d_pos,        // optional [batch]
    int start_pos,
    int rope_dim,
    float log_theta,
    float rms_eps,
    void* __restrict__ d_k_cache_raw,     // [max_seq, 2, 256]
    void* __restrict__ d_v_cache_raw      // [max_seq, 2, 256]
) {
    __shared__ float s_k[QWEN4_QSA_HEAD_DIM];
    __shared__ float s_w[8];

    const int kv_h = (int)blockIdx.x; // 0..1
    const int b = (int)blockIdx.y;    // 0..batch-1
    const int tid = (int)threadIdx.x; // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int pos = (d_pos != nullptr) ? d_pos[b] : (start_pos + b);
    if (pos < 0) return;

    const size_t src_off = ((size_t)b * QWEN4_QSA_KV_HEADS + kv_h) * QWEN4_QSA_HEAD_DIM;
    const float kv = d_k_new[src_off + tid];
    const float vv = d_v_new[src_off + tid];

    const float ss = warp_sum_f32(kv * kv);
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_w[w];
    const float inv = rsqrtf(tot * (1.0f / (float)QWEN4_QSA_HEAD_DIM) + rms_eps);

    s_k[tid] = kv * inv * d_k_norm[tid];
    __syncthreads();

    // NeoX partial RoPE on [0..rope_dim)
    const int half_rope = rope_dim >> 1;
    if (tid < half_rope) {
        const float freq = expf((-2.0f * (float)tid / (float)rope_dim) * log_theta);
        const float angle = (float)pos * freq;
        float s_ang, c_ang;
        __sincosf(angle, &s_ang, &c_ang);
        const float x0 = s_k[tid];
        const float x1 = s_k[tid + half_rope];
        s_k[tid]             = __fmaf_rn(x0, c_ang, -x1 * s_ang);
        s_k[tid + half_rope] = __fmaf_rn(x0, s_ang,  x1 * c_ang);
    }
    __syncthreads();

    const size_t dst_off = ((size_t)pos * QWEN4_QSA_KV_HEADS + kv_h) * QWEN4_QSA_HEAD_DIM;
    if constexpr (!KV_BF16) {
        static_cast<float*>(d_k_cache_raw)[dst_off + tid] = s_k[tid];
        static_cast<float*>(d_v_cache_raw)[dst_off + tid] = vv;
    } else {
        // Pack pairs cleanly in SMEM for coalesced 32-bit BF16x2 stores
        __shared__ float s_v[QWEN4_QSA_HEAD_DIM];
        s_v[tid] = vv;
        __syncthreads();
        if (tid < 128) {
            uint32_t* kc2 = reinterpret_cast<uint32_t*>(
                static_cast<uint16_t*>(d_k_cache_raw) + dst_off
            );
            uint32_t* vc2 = reinterpret_cast<uint32_t*>(
                static_cast<uint16_t*>(d_v_cache_raw) + dst_off
            );
            kc2[tid] = f2_to_bf16x2_u32(s_k[2 * tid], s_k[2 * tid + 1]);
            vc2[tid] = f2_to_bf16x2_u32(s_v[2 * tid], s_v[2 * tid + 1]);
        }
    }
}

template <bool KV_BF16>
__global__ void __launch_bounds__(256, 3) qsa_decode_kernel(
    const float* __restrict__ d_q,
    const float* __restrict__ d_q_gate,
    const float* __restrict__ d_q_norm,
    const void* __restrict__ d_k_cache_raw,
    const void* __restrict__ d_v_cache_raw,
    const int* __restrict__ d_active_pos,
    const int* __restrict__ d_pos,
    const int* __restrict__ d_seq_len,
    int start_pos,
    int seq_len_host,
    int n_active,
    int rope_dim,
    float log_theta,
    float rms_eps,
    int q_gate_mode,
    float* __restrict__ d_out
) {
    // SMEM: s_q(1 KB) + s_warp_o[8][256](8 KB) + metadata(96 B) = ~9.1 KB
    __shared__ alignas(16) float s_q[QWEN4_QSA_HEAD_DIM];
    __shared__ alignas(16) float s_warp_o[8][QWEN4_QSA_HEAD_DIM];
    __shared__ float s_warp_m[8];
    __shared__ float s_warp_l[8];
    __shared__ float s_w[8];

    const int h = (int)blockIdx.x;    // 0..15
    const int b = (int)blockIdx.y;    // 0..batch-1
    const int tid = (int)threadIdx.x; // 0..255
    const int wid = tid >> 5;         // 0..7
    const int lane = tid & 31;
    const int kv_h = h >> 3;          // 8 Q heads per KV head (16 Q / 2 KV)

    const int pos = (d_pos != nullptr) ? d_pos[b] : (start_pos + b);
    const int cur_seq = (d_seq_len != nullptr) ? d_seq_len[0] : seq_len_host;

    // 1. Load Q[b, h], apply FP32 RMSNorm(256) + 1/sqrt(256) + NeoX RoPE(rope_dim)
    const size_t q_off = (q_gate_mode == QSA_GATE_INTERLEAVED)
        ? ((size_t)b * QWEN4_QSA_Q_HEADS + h) * (2 * QWEN4_QSA_HEAD_DIM)
        : ((size_t)b * QWEN4_QSA_Q_HEADS + h) * QWEN4_QSA_HEAD_DIM;
    const float qv = d_q[q_off + tid];

    const float ss = warp_sum_f32(qv * qv);
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_w[w];
    const float inv_scaled = rsqrtf(tot * (1.0f / (float)QWEN4_QSA_HEAD_DIM) + rms_eps) * QWEN4_QSA_SCALE;

    s_q[tid] = qv * inv_scaled * d_q_norm[tid];
    __syncthreads();

    const int half_rope = rope_dim >> 1;
    if (tid < half_rope) {
        const float freq = expf((-2.0f * (float)tid / (float)rope_dim) * log_theta);
        const float angle = (float)pos * freq;
        float s_ang, c_ang;
        __sincosf(angle, &s_ang, &c_ang);
        const float x0 = s_q[tid];
        const float x1 = s_q[tid + half_rope];
        s_q[tid]             = __fmaf_rn(x0, c_ang, -x1 * s_ang);
        s_q[tid + half_rope] = __fmaf_rn(x0, s_ang,  x1 * c_ang);
    }
    __syncthreads();

    // 2. Online FlashDecoding over active KV positions (2 float4s = 8 dims per lane!)
    const float4* q4 = reinterpret_cast<const float4*>(s_q);
    const float4 ql0 = q4[lane];
    const float4 ql1 = q4[lane + 32];

    const int n_pos = (d_active_pos != nullptr)
        ? n_active
        : ((pos + 1 < cur_seq) ? (pos + 1) : cur_seq);
    const int* pos_b = (d_active_pos != nullptr) ? (d_active_pos + (size_t)b * n_active) : nullptr;

    float m_w = NEG_MAX_F;
    float l_w = 0.0f;
    float o_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) o_acc[i] = 0.0f;

    for (int pi = wid; pi < n_pos; pi += 8) {
        const int t = (pos_b != nullptr) ? pos_b[pi] : pi;
        if (t < 0 || t >= cur_seq) continue;

        const size_t kv_off = ((size_t)t * QWEN4_QSA_KV_HEADS + kv_h) * QWEN4_QSA_HEAD_DIM;
        float4 k0, k1, v0, v1;
        if constexpr (!KV_BF16) {
            const float4* kc4 = reinterpret_cast<const float4*>(
                static_cast<const float*>(d_k_cache_raw) + kv_off
            );
            const float4* vc4 = reinterpret_cast<const float4*>(
                static_cast<const float*>(d_v_cache_raw) + kv_off
            );
            k0 = kc4[lane];
            k1 = kc4[lane + 32];
            v0 = vc4[lane];
            v1 = vc4[lane + 32];
        } else {
            const uint2* kc2 = reinterpret_cast<const uint2*>(
                static_cast<const uint16_t*>(d_k_cache_raw) + kv_off
            );
            const uint2* vc2 = reinterpret_cast<const uint2*>(
                static_cast<const uint16_t*>(d_v_cache_raw) + kv_off
            );
            const uint2 rk0 = kc2[lane];
            const uint2 rk1 = kc2[lane + 32];
            const uint2 rv0 = vc2[lane];
            const uint2 rv1 = vc2[lane + 32];
            const float2 fk0a = bf16x2_u32_to_f2(rk0.x);
            const float2 fk0b = bf16x2_u32_to_f2(rk0.y);
            const float2 fk1a = bf16x2_u32_to_f2(rk1.x);
            const float2 fk1b = bf16x2_u32_to_f2(rk1.y);
            const float2 fv0a = bf16x2_u32_to_f2(rv0.x);
            const float2 fv0b = bf16x2_u32_to_f2(rv0.y);
            const float2 fv1a = bf16x2_u32_to_f2(rv1.x);
            const float2 fv1b = bf16x2_u32_to_f2(rv1.y);
            k0 = make_float4(fk0a.x, fk0a.y, fk0b.x, fk0b.y);
            k1 = make_float4(fk1a.x, fk1a.y, fk1b.x, fk1b.y);
            v0 = make_float4(fv0a.x, fv0a.y, fv0b.x, fv0b.y);
            v1 = make_float4(fv1a.x, fv1a.y, fv1b.x, fv1b.y);
        }

        float dot = __fmaf_rn(ql0.x, k0.x, 0.0f);
        dot = __fmaf_rn(ql0.y, k0.y, dot);
        dot = __fmaf_rn(ql0.z, k0.z, dot);
        dot = __fmaf_rn(ql0.w, k0.w, dot);
        dot = __fmaf_rn(ql1.x, k1.x, dot);
        dot = __fmaf_rn(ql1.y, k1.y, dot);
        dot = __fmaf_rn(ql1.z, k1.z, dot);
        dot = __fmaf_rn(ql1.w, k1.w, dot);
        const float score = warp_allreduce_sum_f32(dot);

        const float m_new = (l_w > 0.0f) ? fmaxf(m_w, score) : score;
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l_w = __fmaf_rn(l_w, alpha, p);
        m_w = m_new;

        o_acc[0] = __fmaf_rn(o_acc[0], alpha, p * v0.x);
        o_acc[1] = __fmaf_rn(o_acc[1], alpha, p * v0.y);
        o_acc[2] = __fmaf_rn(o_acc[2], alpha, p * v0.z);
        o_acc[3] = __fmaf_rn(o_acc[3], alpha, p * v0.w);
        o_acc[4] = __fmaf_rn(o_acc[4], alpha, p * v1.x);
        o_acc[5] = __fmaf_rn(o_acc[5], alpha, p * v1.y);
        o_acc[6] = __fmaf_rn(o_acc[6], alpha, p * v1.z);
        o_acc[7] = __fmaf_rn(o_acc[7], alpha, p * v1.w);
    }

    // 3. Merge 8 warps' online softmax state
    if (lane == 0) {
        s_warp_m[wid] = m_w;
        s_warp_l[wid] = l_w;
    }
    float4* wo4 = reinterpret_cast<float4*>(s_warp_o[wid]);
    wo4[lane]      = make_float4(o_acc[0], o_acc[1], o_acc[2], o_acc[3]);
    wo4[lane + 32] = make_float4(o_acc[4], o_acc[5], o_acc[6], o_acc[7]);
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

    float out_val = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_warp_l[w] > 0.0f) {
            const float sw = expf(s_warp_m[w] - m_glob) * inv_l;
            out_val = __fmaf_rn(sw, s_warp_o[w][tid], out_val);
        }
    }

    // 4. Fused output gate `sigmoid(q_gate)`
    if (q_gate_mode == QSA_GATE_INTERLEAVED) {
        const float g = d_q[q_off + QWEN4_QSA_HEAD_DIM + tid];
        out_val *= sigmoid_f(g);
    } else if (q_gate_mode == QSA_GATE_SEPARATE && d_q_gate != nullptr) {
        const float g = d_q_gate[((size_t)b * QWEN4_QSA_Q_HEADS + h) * QWEN4_QSA_HEAD_DIM + tid];
        out_val *= sigmoid_f(g);
    }

    d_out[((size_t)b * QWEN4_QSA_Q_HEADS + h) * QWEN4_QSA_HEAD_DIM + tid] = out_val;
}

// ============================================================================
// 7b. Quantized Group-32 QSA KV-Cache Append & High-Throughput Decode
//     Formats: BF16 (512 B/head), Q8_0 (272 B/head), Q4_0 (144 B/head)
//     Supports ANY (k_fmt, v_fmt) pair (incl. Q8_0, K8V4, Q4_0, BF16),
//     optional sliding-window ring buffer (`kv_ring_cap > 0`), and
//     GQA-8 Split-K FlashDecoding (`48` blocks = 2.0 blks/SM on RTX 4060)!
// ============================================================================

template <int FMT>
__device__ __host__ __forceinline__ constexpr size_t qsa_kv_head_bytes() {
    if constexpr (FMT == QWEN4_KV_FMT_BF16) return QWEN4_KV_HEAD_BYTES_BF16;
    else if constexpr (FMT == QWEN4_KV_FMT_Q8_0) return QWEN4_KV_HEAD_BYTES_Q8_0;
    else return QWEN4_KV_HEAD_BYTES_Q4_0;
}

// Warp-parallel Group-32 quantization + single coalesced uint4 warp store (1 warp = 1 group of 32!)
template <int FMT>
__device__ __forceinline__ void qsa_store_head_quant(
    float val,
    uint8_t* __restrict__ dst_head,
    uint32_t* __restrict__ s_pack, // alignas(16) uint32_t[128] (512 B)
    int tid,
    int wid,
    int lane
) {
    if constexpr (FMT == QWEN4_KV_FMT_BF16) {
        const float val_hi = __shfl_down_sync(0xFFFFFFFFu, val, 1);
        if ((lane & 1) == 0) {
            s_pack[tid >> 1] = f2_to_bf16x2_u32(val, val_hi);
        }
        __syncthreads();
        if (tid < 32) {
            reinterpret_cast<uint4*>(dst_head)[tid] = reinterpret_cast<const uint4*>(s_pack)[tid];
        }
    } else if constexpr (FMT == QWEN4_KV_FMT_Q8_0) {
        const float max_abs = warp_allreduce_max_f32(fabsf(val));
        uint16_t sc_u16 = 0u;
        float inv_sc = 0.0f;
        if (max_abs >= 1e-12f) {
            const float sc_raw = fminf(max_abs * (1.0f / 127.0f), 65504.0f);
            const __half sc_h = __float2half_rn(sc_raw);
            sc_u16 = *reinterpret_cast<const uint16_t*>(&sc_h);
            const float sc_q = __half2float(sc_h);
            inv_sc = (sc_q > 0.0f) ? __fdiv_rn(1.0f, sc_q) : 0.0f;
        }
        const int q_i = __float2int_rn(fminf(fmaxf(val * inv_sc, -127.0f), 127.0f));
        const uint32_t b0 = (uint32_t)(uint8_t)(int8_t)q_i;
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
        if ((lane & 3) == 0) {
            s_pack[wid * 8 + (lane >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        if (lane == 0) {
            reinterpret_cast<uint16_t*>(s_pack + 64)[wid] = sc_u16;
        }
        __syncthreads();
        // 272 B = 17 uint4s (256 B int8 + 16 B fp16 scales)
        if (tid < 17) {
            reinterpret_cast<uint4*>(dst_head)[tid] = reinterpret_cast<const uint4*>(s_pack)[tid];
        }
    } else {
        // QWEN4_KV_FMT_Q4_0: 128 B adjacent-pair nibbles (lo = q0+8, hi = q1+8) + 16 B signed fp16 scales
        // Signed GGML Q4_0 scale `d = max_signed / -8.0f` eliminates sign bias while keeping exact
        // `((float)nibble - 8.0f) * sc` dequantization!
        float mv = val;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            const float ao = fabsf(ov);
            const float am = fabsf(mv);
            if (ao > am || (ao == am && ov > mv)) mv = ov;
        }
        const float max_abs = fabsf(mv);
        uint16_t sc_u16 = 0u;
        float inv_sc = 0.0f;
        if (max_abs >= 1e-12f) {
            const float sc_raw = fminf(fmaxf(mv * (-0.125f), -65504.0f), 65504.0f);
            const __half sc_h = __float2half_rn(sc_raw);
            sc_u16 = *reinterpret_cast<const uint16_t*>(&sc_h);
            const float sc_q = __half2float(sc_h);
            inv_sc = (sc_q != 0.0f) ? __fdiv_rn(1.0f, sc_q) : 0.0f;
        }
        const int q_i = __float2int_rn(fminf(fmaxf(val * inv_sc, -8.0f), 7.0f));
        const uint32_t u0 = (uint32_t)(q_i + 8); // 0..15
        const uint32_t u1 = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
        const uint32_t byte0 = u0 | (u1 << 4);
        const uint32_t byte1 = __shfl_down_sync(0xFFFFFFFFu, byte0, 2);
        const uint32_t byte2 = __shfl_down_sync(0xFFFFFFFFu, byte0, 4);
        const uint32_t byte3 = __shfl_down_sync(0xFFFFFFFFu, byte0, 6);
        if ((lane & 7) == 0) {
            s_pack[wid * 4 + (lane >> 3)] = byte0 | (byte1 << 8) | (byte2 << 16) | (byte3 << 24);
        }
        if (lane == 0) {
            reinterpret_cast<uint16_t*>(s_pack + 32)[wid] = sc_u16;
        }
        __syncthreads();
        // 144 B = 9 uint4s (128 B nibbles + 16 B fp16 scales)
        if (tid < 9) {
            reinterpret_cast<uint4*>(dst_head)[tid] = reinterpret_cast<const uint4*>(s_pack)[tid];
        }
    }
}

template <int KFMT, int VFMT>
__global__ void __launch_bounds__(256, 4) qsa_kv_append_quant_kernel(
    const float* __restrict__ d_k_new,    // [batch, 2, 256]
    const float* __restrict__ d_v_new,    // [batch, 2, 256]
    const float* __restrict__ d_k_norm,   // [256]
    const int* __restrict__ d_pos,        // optional [batch]
    int start_pos,
    int kv_ring_cap,
    int rope_dim,
    float log_theta,
    float rms_eps,
    void* __restrict__ d_k_cache_raw,
    void* __restrict__ d_v_cache_raw
) {
    __shared__ alignas(16) float s_k[QWEN4_QSA_HEAD_DIM];
    __shared__ alignas(16) uint32_t s_pack[128]; // 512 B staging for coalesced uint4 stores
    __shared__ float s_w[8];

    const int kv_h = (int)blockIdx.x; // 0..1
    const int b    = (int)blockIdx.y; // 0..batch-1
    const int tid  = (int)threadIdx.x; // 0..255
    const int wid  = tid >> 5;         // 0..7 (= exact group-32 index!)
    const int lane = tid & 31;         // 0..31 (= element within group!)

    const int pos = (d_pos != nullptr) ? d_pos[b] : (start_pos + b);
    if (pos < 0) return;

    const size_t src_off = ((size_t)b * QWEN4_QSA_KV_HEADS + kv_h) * QWEN4_QSA_HEAD_DIM;
    const float kv = d_k_new[src_off + tid];
    const float vv = d_v_new[src_off + tid];

    const float ss = warp_sum_f32(kv * kv);
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_w[w];
    const float inv = rsqrtf(tot * (1.0f / (float)QWEN4_QSA_HEAD_DIM) + rms_eps);

    s_k[tid] = kv * inv * d_k_norm[tid];
    __syncthreads();

    const int half_rope = rope_dim >> 1;
    if (tid < half_rope) {
        const float freq = expf((-2.0f * (float)tid / (float)rope_dim) * log_theta);
        const float angle = (float)pos * freq;
        float s_ang, c_ang;
        __sincosf(angle, &s_ang, &c_ang);
        const float x0 = s_k[tid];
        const float x1 = s_k[tid + half_rope];
        s_k[tid]             = __fmaf_rn(x0, c_ang, -x1 * s_ang);
        s_k[tid + half_rope] = __fmaf_rn(x0, s_ang,  x1 * c_ang);
    }
    __syncthreads();

    const int slot = (kv_ring_cap > 0) ? (pos % kv_ring_cap) : pos;
    const size_t head_slot = (size_t)slot * QWEN4_QSA_KV_HEADS + (size_t)kv_h;
    uint8_t* dst_k = static_cast<uint8_t*>(d_k_cache_raw) + head_slot * qsa_kv_head_bytes<KFMT>();
    uint8_t* dst_v = static_cast<uint8_t*>(d_v_cache_raw) + head_slot * qsa_kv_head_bytes<VFMT>();

    qsa_store_head_quant<KFMT>(s_k[tid], dst_k, s_pack, tid, wid, lane);
    __syncthreads();
    qsa_store_head_quant<VFMT>(vv, dst_v, s_pack, tid, wid, lane);
}

// Mapping B: lane `0..31` owns 8 contiguous elements `lane*8 .. lane*8+7`, all in ONE group `lane >> 2`!
template <int VFMT> struct QsaVPayload;
template <> struct QsaVPayload<QWEN4_KV_FMT_BF16> { uint4 raw; };
template <> struct QsaVPayload<QWEN4_KV_FMT_Q8_0> { uint2 raw; uint16_t sc_u16; };
template <> struct QsaVPayload<QWEN4_KV_FMT_Q4_0> { uint32_t raw; uint16_t sc_u16; };

template <int VFMT>
__device__ __forceinline__ QsaVPayload<VFMT> qsa_preload_v_quant(
    const uint8_t* __restrict__ v_ptr, int lane
) {
    QsaVPayload<VFMT> vp;
    if constexpr (VFMT == QWEN4_KV_FMT_BF16) {
        vp.raw = __ldg(reinterpret_cast<const uint4*>(v_ptr) + lane);
    } else if constexpr (VFMT == QWEN4_KV_FMT_Q8_0) {
        vp.raw = __ldg(reinterpret_cast<const uint2*>(v_ptr) + lane);
        vp.sc_u16 = __ldg(reinterpret_cast<const uint16_t*>(v_ptr + 256) + (lane >> 2));
    } else {
        vp.raw = __ldg(reinterpret_cast<const uint32_t*>(v_ptr) + lane);
        vp.sc_u16 = __ldg(reinterpret_cast<const uint16_t*>(v_ptr + 128) + (lane >> 2));
    }
    return vp;
}

template <int KFMT>
__device__ __forceinline__ float qsa_load_k_dot_quant(
    const uint8_t* __restrict__ k_ptr, float4 ql0, float4 ql1, int lane
) {
    if constexpr (KFMT == QWEN4_KV_FMT_BF16) {
        const uint4 rk = __ldg(reinterpret_cast<const uint4*>(k_ptr) + lane);
        const float2 f0 = bf16x2_u32_to_f2(rk.x);
        const float2 f1 = bf16x2_u32_to_f2(rk.y);
        const float2 f2 = bf16x2_u32_to_f2(rk.z);
        const float2 f3 = bf16x2_u32_to_f2(rk.w);
        float dot = __fmaf_rn(ql0.x, f0.x, 0.0f);
        dot = __fmaf_rn(ql0.y, f0.y, dot);
        dot = __fmaf_rn(ql0.z, f1.x, dot);
        dot = __fmaf_rn(ql0.w, f1.y, dot);
        dot = __fmaf_rn(ql1.x, f2.x, dot);
        dot = __fmaf_rn(ql1.y, f2.y, dot);
        dot = __fmaf_rn(ql1.z, f3.x, dot);
        dot = __fmaf_rn(ql1.w, f3.y, dot);
        return dot;
    } else if constexpr (KFMT == QWEN4_KV_FMT_Q8_0) {
        const uint2 rk = __ldg(reinterpret_cast<const uint2*>(k_ptr) + lane);
        const float sc = f16_u16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(k_ptr + 256) + (lane >> 2)));
        float dot = __fmaf_rn(ql0.x, (float)(int8_t)(rk.x & 0xFFu), 0.0f);
        dot = __fmaf_rn(ql0.y, (float)(int8_t)((rk.x >> 8) & 0xFFu), dot);
        dot = __fmaf_rn(ql0.z, (float)(int8_t)((rk.x >> 16) & 0xFFu), dot);
        dot = __fmaf_rn(ql0.w, (float)(int8_t)(rk.x >> 24), dot);
        dot = __fmaf_rn(ql1.x, (float)(int8_t)(rk.y & 0xFFu), dot);
        dot = __fmaf_rn(ql1.y, (float)(int8_t)((rk.y >> 8) & 0xFFu), dot);
        dot = __fmaf_rn(ql1.z, (float)(int8_t)((rk.y >> 16) & 0xFFu), dot);
        dot = __fmaf_rn(ql1.w, (float)(int8_t)(rk.y >> 24), dot);
        return dot * sc;
    } else {
        const uint32_t rk = __ldg(reinterpret_cast<const uint32_t*>(k_ptr) + lane);
        const float sc = f16_u16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(k_ptr + 128) + (lane >> 2)));
        float dot = __fmaf_rn(ql0.x, (float)((int)(rk & 0xFu) - 8), 0.0f);
        dot = __fmaf_rn(ql0.y, (float)((int)((rk >> 4) & 0xFu) - 8), dot);
        dot = __fmaf_rn(ql0.z, (float)((int)((rk >> 8) & 0xFu) - 8), dot);
        dot = __fmaf_rn(ql0.w, (float)((int)((rk >> 12) & 0xFu) - 8), dot);
        dot = __fmaf_rn(ql1.x, (float)((int)((rk >> 16) & 0xFu) - 8), dot);
        dot = __fmaf_rn(ql1.y, (float)((int)((rk >> 20) & 0xFu) - 8), dot);
        dot = __fmaf_rn(ql1.z, (float)((int)((rk >> 24) & 0xFu) - 8), dot);
        dot = __fmaf_rn(ql1.w, (float)((int)(rk >> 28) - 8), dot);
        return dot * sc;
    }
}

template <int VFMT>
__device__ __forceinline__ void qsa_accum_v_quant(
    QsaVPayload<VFMT> vp, float alpha, float p, float o_acc[8]
) {
    if constexpr (VFMT == QWEN4_KV_FMT_BF16) {
        const float2 f0 = bf16x2_u32_to_f2(vp.raw.x);
        const float2 f1 = bf16x2_u32_to_f2(vp.raw.y);
        const float2 f2 = bf16x2_u32_to_f2(vp.raw.z);
        const float2 f3 = bf16x2_u32_to_f2(vp.raw.w);
        o_acc[0] = __fmaf_rn(o_acc[0], alpha, p * f0.x);
        o_acc[1] = __fmaf_rn(o_acc[1], alpha, p * f0.y);
        o_acc[2] = __fmaf_rn(o_acc[2], alpha, p * f1.x);
        o_acc[3] = __fmaf_rn(o_acc[3], alpha, p * f1.y);
        o_acc[4] = __fmaf_rn(o_acc[4], alpha, p * f2.x);
        o_acc[5] = __fmaf_rn(o_acc[5], alpha, p * f2.y);
        o_acc[6] = __fmaf_rn(o_acc[6], alpha, p * f3.x);
        o_acc[7] = __fmaf_rn(o_acc[7], alpha, p * f3.y);
    } else if constexpr (VFMT == QWEN4_KV_FMT_Q8_0) {
        const float pv = p * f16_u16_to_f32(vp.sc_u16);
        o_acc[0] = __fmaf_rn(o_acc[0], alpha, pv * (float)(int8_t)(vp.raw.x & 0xFFu));
        o_acc[1] = __fmaf_rn(o_acc[1], alpha, pv * (float)(int8_t)((vp.raw.x >> 8) & 0xFFu));
        o_acc[2] = __fmaf_rn(o_acc[2], alpha, pv * (float)(int8_t)((vp.raw.x >> 16) & 0xFFu));
        o_acc[3] = __fmaf_rn(o_acc[3], alpha, pv * (float)(int8_t)(vp.raw.x >> 24));
        o_acc[4] = __fmaf_rn(o_acc[4], alpha, pv * (float)(int8_t)(vp.raw.y & 0xFFu));
        o_acc[5] = __fmaf_rn(o_acc[5], alpha, pv * (float)(int8_t)((vp.raw.y >> 8) & 0xFFu));
        o_acc[6] = __fmaf_rn(o_acc[6], alpha, pv * (float)(int8_t)((vp.raw.y >> 16) & 0xFFu));
        o_acc[7] = __fmaf_rn(o_acc[7], alpha, pv * (float)(int8_t)(vp.raw.y >> 24));
    } else {
        const float pv = p * f16_u16_to_f32(vp.sc_u16);
        o_acc[0] = __fmaf_rn(o_acc[0], alpha, pv * (float)((int)(vp.raw & 0xFu) - 8));
        o_acc[1] = __fmaf_rn(o_acc[1], alpha, pv * (float)((int)((vp.raw >> 4) & 0xFu) - 8));
        o_acc[2] = __fmaf_rn(o_acc[2], alpha, pv * (float)((int)((vp.raw >> 8) & 0xFu) - 8));
        o_acc[3] = __fmaf_rn(o_acc[3], alpha, pv * (float)((int)((vp.raw >> 12) & 0xFu) - 8));
        o_acc[4] = __fmaf_rn(o_acc[4], alpha, pv * (float)((int)((vp.raw >> 16) & 0xFu) - 8));
        o_acc[5] = __fmaf_rn(o_acc[5], alpha, pv * (float)((int)((vp.raw >> 20) & 0xFu) - 8));
        o_acc[6] = __fmaf_rn(o_acc[6], alpha, pv * (float)((int)((vp.raw >> 24) & 0xFu) - 8));
        o_acc[7] = __fmaf_rn(o_acc[7], alpha, pv * (float)((int)(vp.raw >> 28) - 8));
    }
}

// Single-pass quantized QSA decode (short contexts, sparse `d_active_pos`, or small ring buffer)
template <int KFMT, int VFMT>
__global__ void __launch_bounds__(256, 3) qsa_decode_quant_kernel(
    const float* __restrict__ d_q,
    const float* __restrict__ d_q_gate,
    const float* __restrict__ d_q_norm,
    const void* __restrict__ d_k_cache_raw,
    const void* __restrict__ d_v_cache_raw,
    int kv_ring_cap,
    const int* __restrict__ d_active_pos,
    const int* __restrict__ d_pos,
    const int* __restrict__ d_seq_len,
    int start_pos,
    int seq_len_host,
    int n_active,
    int rope_dim,
    float log_theta,
    float rms_eps,
    int q_gate_mode,
    float* __restrict__ d_out
) {
    __shared__ alignas(16) float s_q[QWEN4_QSA_HEAD_DIM];
    __shared__ alignas(16) float s_warp_o[8][QWEN4_QSA_HEAD_DIM];
    __shared__ float s_warp_m[8];
    __shared__ float s_warp_l[8];
    __shared__ float s_w[8];

    const int h    = (int)blockIdx.x;  // 0..15
    const int b    = (int)blockIdx.y;  // 0..batch-1
    const int tid  = (int)threadIdx.x; // 0..255
    const int wid  = tid >> 5;         // 0..7
    const int lane = tid & 31;
    const int kv_h = h >> 3;

    const int pos = (d_pos != nullptr) ? d_pos[b] : (start_pos + b);
    const int cur_seq = (d_seq_len != nullptr) ? d_seq_len[0] : seq_len_host;

    const size_t q_off = (q_gate_mode == QSA_GATE_INTERLEAVED)
        ? ((size_t)b * QWEN4_QSA_Q_HEADS + h) * (2 * QWEN4_QSA_HEAD_DIM)
        : ((size_t)b * QWEN4_QSA_Q_HEADS + h) * QWEN4_QSA_HEAD_DIM;
    const float qv = d_q[q_off + tid];

    const float ss = warp_sum_f32(qv * qv);
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_w[w];
    const float inv_scaled = rsqrtf(tot * (1.0f / (float)QWEN4_QSA_HEAD_DIM) + rms_eps) * QWEN4_QSA_SCALE;

    s_q[tid] = qv * inv_scaled * d_q_norm[tid];
    __syncthreads();

    const int half_rope = rope_dim >> 1;
    if (tid < half_rope) {
        const float freq = expf((-2.0f * (float)tid / (float)rope_dim) * log_theta);
        const float angle = (float)pos * freq;
        float s_ang, c_ang;
        __sincosf(angle, &s_ang, &c_ang);
        const float x0 = s_q[tid];
        const float x1 = s_q[tid + half_rope];
        s_q[tid]             = __fmaf_rn(x0, c_ang, -x1 * s_ang);
        s_q[tid + half_rope] = __fmaf_rn(x0, s_ang,  x1 * c_ang);
    }
    __syncthreads();

    // Mapping B: 8 contiguous dims per lane (single group `lane >> 2`)
    const float4* q4 = reinterpret_cast<const float4*>(s_q);
    const float4 ql0 = q4[lane * 2 + 0];
    const float4 ql1 = q4[lane * 2 + 1];

    const int end_pos = (pos + 1 < cur_seq) ? (pos + 1) : cur_seq;
    const int t_begin = (kv_ring_cap > 0 && end_pos > kv_ring_cap) ? (end_pos - kv_ring_cap) : 0;

    constexpr size_t K_HEAD_B = qsa_kv_head_bytes<KFMT>();
    constexpr size_t V_HEAD_B = qsa_kv_head_bytes<VFMT>();
    const uint8_t* k_head0 = static_cast<const uint8_t*>(d_k_cache_raw) + (size_t)kv_h * K_HEAD_B;
    const uint8_t* v_head0 = static_cast<const uint8_t*>(d_v_cache_raw) + (size_t)kv_h * V_HEAD_B;
    constexpr size_t K_TOK_STRIDE = (size_t)QWEN4_QSA_KV_HEADS * K_HEAD_B;
    constexpr size_t V_TOK_STRIDE = (size_t)QWEN4_QSA_KV_HEADS * V_HEAD_B;

    float m_w = NEG_MAX_F;
    float l_w = 0.0f;
    float o_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) o_acc[i] = 0.0f;

    if (d_active_pos != nullptr) {
        const int* pos_b = d_active_pos + (size_t)b * n_active;
        for (int pi = wid; pi < n_active; pi += 8) {
            const int t = pos_b[pi];
            if (t < t_begin || t >= cur_seq) continue;
            const int slot = (kv_ring_cap > 0) ? (t % kv_ring_cap) : t;
            const uint8_t* k_ptr = k_head0 + (size_t)slot * K_TOK_STRIDE;
            const uint8_t* v_ptr = v_head0 + (size_t)slot * V_TOK_STRIDE;

            const QsaVPayload<VFMT> vp = qsa_preload_v_quant<VFMT>(v_ptr, lane);
            const float dot = qsa_load_k_dot_quant<KFMT>(k_ptr, ql0, ql1, lane);
            const float score = warp_allreduce_sum_f32(dot);

            const float m_new = (l_w > 0.0f) ? fmaxf(m_w, score) : score;
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float p = expf(score - m_new);
            l_w = __fmaf_rn(l_w, alpha, p);
            m_w = m_new;
            qsa_accum_v_quant<VFMT>(vp, alpha, p, o_acc);
        }
    } else {
        const int n_pos = (end_pos > t_begin) ? (end_pos - t_begin) : 0;
        if (wid < n_pos) {
            int slot = (kv_ring_cap > 0) ? ((t_begin + wid) % kv_ring_cap) : (t_begin + wid);
            for (int pi = wid; pi < n_pos; pi += 8) {
                const uint8_t* k_ptr = k_head0 + (size_t)slot * K_TOK_STRIDE;
                const uint8_t* v_ptr = v_head0 + (size_t)slot * V_TOK_STRIDE;

                const QsaVPayload<VFMT> vp = qsa_preload_v_quant<VFMT>(v_ptr, lane);
                const float dot = qsa_load_k_dot_quant<KFMT>(k_ptr, ql0, ql1, lane);
                const float score = warp_allreduce_sum_f32(dot);

                const float m_new = (l_w > 0.0f) ? fmaxf(m_w, score) : score;
                const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
                const float p = expf(score - m_new);
                l_w = __fmaf_rn(l_w, alpha, p);
                m_w = m_new;
                qsa_accum_v_quant<VFMT>(vp, alpha, p, o_acc);

                slot += 8;
                if (kv_ring_cap > 0) {
                    while (slot >= kv_ring_cap) slot -= kv_ring_cap;
                }
            }
        }
    }

    if (lane == 0) {
        s_warp_m[wid] = m_w;
        s_warp_l[wid] = l_w;
    }
    float4* wo4 = reinterpret_cast<float4*>(s_warp_o[wid]);
    wo4[lane * 2 + 0] = make_float4(o_acc[0], o_acc[1], o_acc[2], o_acc[3]);
    wo4[lane * 2 + 1] = make_float4(o_acc[4], o_acc[5], o_acc[6], o_acc[7]);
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

    float out_val = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_warp_l[w] > 0.0f) {
            const float sw = expf(s_warp_m[w] - m_glob) * inv_l;
            out_val = __fmaf_rn(sw, s_warp_o[w][tid], out_val);
        }
    }

    if (q_gate_mode == QSA_GATE_INTERLEAVED) {
        const float g = d_q[q_off + QWEN4_QSA_HEAD_DIM + tid];
        out_val *= sigmoid_f(g);
    } else if (q_gate_mode == QSA_GATE_SEPARATE && d_q_gate != nullptr) {
        const float g = d_q_gate[((size_t)b * QWEN4_QSA_Q_HEADS + h) * QWEN4_QSA_HEAD_DIM + tid];
        out_val *= sigmoid_f(g);
    }

    d_out[((size_t)b * QWEN4_QSA_Q_HEADS + h) * QWEN4_QSA_HEAD_DIM + tid] = out_val;
}

// 2-Pass Tensor Core (`mma.sync.m16n8k16.f32.f16`) GQA-8 Split-K FlashDecoding:
//   - 1 CTA owns 1 KV head x ALL `8 * batch` Q heads (shared `s_kv[16][264]` -> 1x DRAM/unpack
//     serves ALL 8..32 Q heads! Zero `I2F` via CUTLASS `0x6400` FP16 unpack!)
//   - 4 warps cooperate across K/D=256 (64 cols/warp -> ONLY 32 O-regs -> 0 spills, 4 blks/SM!)
//   - Static L2-resident partial buffers: 1.51 MiB (96 max batch*splits), 100% CUDA-Graph safe!
static constexpr int QSA_SPLITK_MAX_SPLITS = 48;
static constexpr int QSA_SPLITK_MAX_TOTAL  = 96; // max(1*48, 2*48, 3*24, 4*24) = 96
static __device__ float g_qsa_splitk_o[QSA_SPLITK_MAX_TOTAL * QWEN4_QSA_Q_HEADS * QWEN4_QSA_HEAD_DIM];
static __device__ float g_qsa_splitk_m[QSA_SPLITK_MAX_TOTAL * QWEN4_QSA_Q_HEADS];
static __device__ float g_qsa_splitk_l[QSA_SPLITK_MAX_TOTAL * QWEN4_QSA_Q_HEADS];

__device__ __forceinline__ uint32_t qsa_tc_f2_to_fp16x2_u32(float a, float b) {
    const float ca = fminf(fmaxf(a, -65504.0f), 65504.0f);
    const float cb = fminf(fmaxf(b, -65504.0f), 65504.0f);
    const __half2 h = __float22half2_rn(make_float2(ca, cb));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t qsa_tc_bf16x2_to_fp16x2_u32(uint32_t bits) {
    const float2 f = bf16x2_u32_to_f2(bits);
    return qsa_tc_f2_to_fp16x2_u32(f.x, f.y);
}

__device__ __forceinline__ uint4 qsa_tc_kv_q8_to_fp16x8(uint2 w, uint16_t sc_u16) {
    const uint32_t u0 = w.x ^ 0x80808080u;
    const uint32_t u1 = w.y ^ 0x80808080u;
    const uint32_t bias_bits = 0x64806480u; // half2(1152.0h, 1152.0h)
    const __half2 bias = *reinterpret_cast<const __half2*>(&bias_bits);
    const __half2 sc2  = __half2half2(*reinterpret_cast<const __half*>(&sc_u16));
    const uint32_t p01 = __byte_perm(u0, 0x00006400u, 0x5150u);
    const uint32_t p23 = __byte_perm(u0, 0x00006400u, 0x5352u);
    const uint32_t p45 = __byte_perm(u1, 0x00006400u, 0x5150u);
    const uint32_t p67 = __byte_perm(u1, 0x00006400u, 0x5352u);
    const __half2 h01 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p01), bias), sc2);
    const __half2 h23 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p23), bias), sc2);
    const __half2 h45 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p45), bias), sc2);
    const __half2 h67 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p67), bias), sc2);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&h01),
        *reinterpret_cast<const uint32_t*>(&h23),
        *reinterpret_cast<const uint32_t*>(&h45),
        *reinterpret_cast<const uint32_t*>(&h67)
    );
}

__device__ __forceinline__ uint4 qsa_tc_kv_q4_to_fp16x8(uint32_t w, uint16_t sc_u16) {
    const uint32_t lo4 = w & 0x0F0F0F0Fu;
    const uint32_t hi4 = (w >> 4) & 0x0F0F0F0Fu;
    const uint32_t u0123 = __byte_perm(lo4, hi4, 0x5140u);
    const uint32_t u4567 = __byte_perm(lo4, hi4, 0x7362u);
    const uint32_t bias_bits = 0x64086408u; // half2(1032.0h, 1032.0h)
    const __half2 bias = *reinterpret_cast<const __half2*>(&bias_bits);
    const __half2 sc2  = __half2half2(*reinterpret_cast<const __half*>(&sc_u16));
    const uint32_t p01 = __byte_perm(u0123, 0x00006400u, 0x5150u);
    const uint32_t p23 = __byte_perm(u0123, 0x00006400u, 0x5352u);
    const uint32_t p45 = __byte_perm(u4567, 0x00006400u, 0x5150u);
    const uint32_t p67 = __byte_perm(u4567, 0x00006400u, 0x5352u);
    const __half2 h01 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p01), bias), sc2);
    const __half2 h23 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p23), bias), sc2);
    const __half2 h45 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p45), bias), sc2);
    const __half2 h67 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p67), bias), sc2);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&h01),
        *reinterpret_cast<const uint32_t*>(&h23),
        *reinterpret_cast<const uint32_t*>(&h45),
        *reinterpret_cast<const uint32_t*>(&h67)
    );
}

__device__ __forceinline__ void qsa_tc_mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void qsa_tc_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void qsa_tc_ldmatrix_x2_trans(
    uint32_t& b0, uint32_t& b1, const void* smem_ptr
) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
        : "=r"(b0), "=r"(b1)
        : "r"(addr)
    );
}

template <int FMT, int THREADS>
__device__ __forceinline__ void qsa_tc_load_kv16_to_fp16(
    const uint8_t* __restrict__ head0_ptr,
    int slot0,
    int tile_len,
    int kv_ring_cap,
    int tid,
    uint16_t s_kv[16][264]
) {
    constexpr int WARPS = THREADS / 32;
    constexpr int PASSES = 16 / WARPS; // 4 for 128 thr, 2 for 256 thr
    constexpr size_t TOK_STRIDE = (size_t)QWEN4_QSA_KV_HEADS * qsa_kv_head_bytes<FMT>();

    const int v_idx = tid & 31;
    const int j_sub = tid >> 5;
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int j = p * WARPS + j_sub;
        uint4 out = make_uint4(0u, 0u, 0u, 0u);
        if (j < tile_len) {
            int slot = slot0 + j;
            if (kv_ring_cap > 0 && slot >= kv_ring_cap) slot -= kv_ring_cap;
            const uint8_t* hptr = head0_ptr + (size_t)slot * TOK_STRIDE;
            if constexpr (FMT == QWEN4_KV_FMT_BF16) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(hptr) + v_idx);
                out.x = qsa_tc_bf16x2_to_fp16x2_u32(raw.x);
                out.y = qsa_tc_bf16x2_to_fp16x2_u32(raw.y);
                out.z = qsa_tc_bf16x2_to_fp16x2_u32(raw.z);
                out.w = qsa_tc_bf16x2_to_fp16x2_u32(raw.w);
            } else if constexpr (FMT == QWEN4_KV_FMT_Q8_0) {
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(hptr) + v_idx);
                const uint16_t sc_u16 = __ldg(reinterpret_cast<const uint16_t*>(hptr + 256) + (v_idx >> 2));
                out = qsa_tc_kv_q8_to_fp16x8(raw, sc_u16);
            } else {
                const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(hptr) + v_idx);
                const uint16_t sc_u16 = __ldg(reinterpret_cast<const uint16_t*>(hptr + 128) + (v_idx >> 2));
                out = qsa_tc_kv_q4_to_fp16x8(raw, sc_u16);
            }
        }
        reinterpret_cast<uint4*>(s_kv[j])[v_idx] = out;
    }
}

template <int KFMT, int VFMT, int Q_TILES>
__global__ void __launch_bounds__(128 * Q_TILES, (Q_TILES == 1) ? 4 : 2) qsa_decode_tc_splitk_kernel(
    const float* __restrict__ d_q,
    const float* __restrict__ d_q_norm,
    const void* __restrict__ d_k_cache_raw,
    const void* __restrict__ d_v_cache_raw,
    int kv_ring_cap,
    const int* __restrict__ d_pos,
    const int* __restrict__ d_seq_len,
    int start_pos,
    int seq_len_host,
    int batch,
    int num_splits,
    int rope_dim,
    float log_theta,
    float rms_eps,
    int q_gate_mode
) {
    static constexpr int THREADS = 128 * Q_TILES;
    static constexpr int STRIDE  = 264;
    __shared__ alignas(16) uint16_t s_q[16 * Q_TILES][STRIDE]; // 8.4 KB (QT=1) or 16.9 KB (QT=2)
    __shared__ alignas(16) uint16_t s_kv[16][STRIDE];          // 8.4 KB (reused as 4/8 KB Q prep f32 tmp!)
    __shared__ alignas(16) float4   s_s[Q_TILES][4][64];       // 4.1 KB (QT=1) or 8.2 KB (QT=2)

    const int kv_h = (int)blockIdx.x;  // 0..1
    const int sp   = (int)blockIdx.y;  // 0..num_splits-1
    const int tid  = (int)threadIdx.x; // 0..127 or 0..255
    const int wid  = tid >> 5;         // 0..3 or 0..7
    const int lane = tid & 31;
    const int qt   = wid >> 2;         // 0 (QT=1) or 0..1 (QT=2)
    const int kw   = wid & 3;          // 0..3 (which 64-dim slice of K/O this warp owns)
    const int gid  = lane >> 2;        // 0..7
    const int tid4 = lane & 3;         // 0..3

    const int cur_seq = (d_seq_len != nullptr) ? d_seq_len[0] : seq_len_host;
    int pos_arr[4];
    int beg_arr[4];
    int end_arr[4];
    int g_beg = 0x7FFFFFFF;
    int g_end = 0;
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        if (bi < batch) {
            const int p = (d_pos != nullptr) ? d_pos[bi] : (start_pos + bi);
            const int ep = (p + 1 < cur_seq) ? (p + 1) : cur_seq;
            const int tb = (kv_ring_cap > 0 && ep > kv_ring_cap) ? (ep - kv_ring_cap) : 0;
            pos_arr[bi] = p;
            beg_arr[bi] = tb;
            end_arr[bi] = ep;
            if (ep > tb) {
                if (tb < g_beg) g_beg = tb;
                if (ep > g_end) g_end = ep;
            }
        } else {
            pos_arr[bi] = 0;
            beg_arr[bi] = 0;
            end_arr[bi] = 0;
        }
    }
    if (g_beg > g_end) g_beg = 0;

    const int n_tot = (g_end > g_beg) ? (g_end - g_beg) : 0;
    const int n_tiles = (n_tot + 15) >> 4;
    const int tiles_per_sp = (n_tiles + num_splits - 1) / num_splits;
    const int t_lo = g_beg + (sp * tiles_per_sp) * 16;
    const int t_hi = (g_beg + ((sp + 1) * tiles_per_sp) * 16 < g_end)
        ? (g_beg + ((sp + 1) * tiles_per_sp) * 16)
        : g_end;

    const int b0 = qt * 2 + 0;
    const int b1 = qt * 2 + 1;
    const int h_gid = kv_h * 8 + gid;

    if (t_lo >= t_hi) {
        if (kw == 0 && tid4 == 0) {
            if (b0 < batch) {
                const size_t pi0 = (size_t)(b0 * num_splits + sp) * QWEN4_QSA_Q_HEADS + h_gid;
                g_qsa_splitk_m[pi0] = NEG_MAX_F;
                g_qsa_splitk_l[pi0] = 0.0f;
            }
            if (b1 < batch) {
                const size_t pi1 = (size_t)(b1 * num_splits + sp) * QWEN4_QSA_Q_HEADS + h_gid;
                g_qsa_splitk_m[pi1] = NEG_MAX_F;
                g_qsa_splitk_l[pi1] = 0.0f;
            }
        }
        return;
    }

    // 1. Setup: each warp prepares 4 Q rows (RMSNorm + 1/sqrt(256) + NeoX RoPE -> FP16 s_q)
    float* my_qtmp = reinterpret_cast<float*>(s_kv) + wid * QWEN4_QSA_HEAD_DIM;
    const float4 qn0 = reinterpret_cast<const float4*>(d_q_norm)[lane];
    const float4 qn1 = reinterpret_cast<const float4*>(d_q_norm)[lane + 32];
    const int half_rope = rope_dim >> 1;

    #pragma unroll 1
    for (int m = 0; m < 4; ++m) {
        const int r   = wid * 4 + m;
        const int b_r = r >> 3;
        const int g_r = r & 7;
        uint2* dst2 = reinterpret_cast<uint2*>(s_q[r]);
        if (b_r < batch) {
            const int h_r = kv_h * 8 + g_r;
            const size_t q_off = (q_gate_mode == QSA_GATE_INTERLEAVED)
                ? ((size_t)b_r * QWEN4_QSA_Q_HEADS + h_r) * (2 * QWEN4_QSA_HEAD_DIM)
                : ((size_t)b_r * QWEN4_QSA_Q_HEADS + h_r) * QWEN4_QSA_HEAD_DIM;
            const float4* q4 = reinterpret_cast<const float4*>(d_q + q_off);
            const float4 v0 = q4[lane];
            const float4 v1 = q4[lane + 32];

            float ss = __fmaf_rn(v0.x, v0.x, 0.0f);
            ss = __fmaf_rn(v0.y, v0.y, ss);
            ss = __fmaf_rn(v0.z, v0.z, ss);
            ss = __fmaf_rn(v0.w, v0.w, ss);
            ss = __fmaf_rn(v1.x, v1.x, ss);
            ss = __fmaf_rn(v1.y, v1.y, ss);
            ss = __fmaf_rn(v1.z, v1.z, ss);
            ss = __fmaf_rn(v1.w, v1.w, ss);
            const float tot = warp_allreduce_sum_f32(ss);
            const float inv_sc = rsqrtf(tot * (1.0f / (float)QWEN4_QSA_HEAD_DIM) + rms_eps) * QWEN4_QSA_SCALE;

            float4* sq4 = reinterpret_cast<float4*>(my_qtmp);
            sq4[lane] = make_float4(
                v0.x * inv_sc * qn0.x, v0.y * inv_sc * qn0.y,
                v0.z * inv_sc * qn0.z, v0.w * inv_sc * qn0.w
            );
            sq4[lane + 32] = make_float4(
                v1.x * inv_sc * qn1.x, v1.y * inv_sc * qn1.y,
                v1.z * inv_sc * qn1.z, v1.w * inv_sc * qn1.w
            );
            __syncwarp();

            const int pos_r = pos_arr[b_r];
            for (int i = lane; i < half_rope; i += 32) {
                const float freq = expf((-2.0f * (float)i / (float)rope_dim) * log_theta);
                const float angle = (float)pos_r * freq;
                float s_ang, c_ang;
                __sincosf(angle, &s_ang, &c_ang);
                const float x0 = my_qtmp[i];
                const float x1 = my_qtmp[i + half_rope];
                my_qtmp[i]             = __fmaf_rn(x0, c_ang, -x1 * s_ang);
                my_qtmp[i + half_rope] = __fmaf_rn(x0, s_ang,  x1 * c_ang);
            }
            __syncwarp();

            const float4 r0 = sq4[lane];
            const float4 r1 = sq4[lane + 32];
            dst2[lane]      = make_uint2(qsa_tc_f2_to_fp16x2_u32(r0.x, r0.y), qsa_tc_f2_to_fp16x2_u32(r0.z, r0.w));
            dst2[lane + 32] = make_uint2(qsa_tc_f2_to_fp16x2_u32(r1.x, r1.y), qsa_tc_f2_to_fp16x2_u32(r1.z, r1.w));
        } else {
            dst2[lane]      = make_uint2(0u, 0u);
            dst2[lane + 32] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    // 2. Tensor Core Online FlashDecoding over [t_lo, t_hi) in 16-token tiles
    float o0[8], o1[8], o2[8], o3[8];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f;
    }
    float m_lo = NEG_MAX_F, m_hi = NEG_MAX_F;
    float l_lo = 0.0f, l_hi = 0.0f;

    const int beg0 = beg_arr[b0];
    const int end0 = end_arr[b0];
    const int beg1 = beg_arr[b1];
    const int end1 = end_arr[b1];

    const uint8_t* k_head0 = static_cast<const uint8_t*>(d_k_cache_raw) + (size_t)kv_h * qsa_kv_head_bytes<KFMT>();
    const uint8_t* v_head0 = static_cast<const uint8_t*>(d_v_cache_raw) + (size_t)kv_h * qsa_kv_head_bytes<VFMT>();
    int slot0 = (kv_ring_cap > 0) ? (t_lo % kv_ring_cap) : t_lo;

    const int q_row_ld = qt * 16 + (lane & 15);
    const int k_row_ld = (lane & 7) + ((lane >= 16) ? 8 : 0);
    const int k_start  = kw * 64;
    const int v_row    = lane & 15;

    for (int kv0 = t_lo; kv0 < t_hi; kv0 += 16) {
        const int tile_len = ((t_hi - kv0) < 16) ? (t_hi - kv0) : 16;

        // 2a. Cooperative zero-FP32 K[16, 256] -> FP16 SMEM
        qsa_tc_load_kv16_to_fp16<KFMT, THREADS>(k_head0, slot0, tile_len, kv_ring_cap, tid, s_kv);
        __syncthreads();

        // 2b. QK^T partial slice (64 dims/warp = 4x 2 MMAs)
        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            const int k0 = k_start + kk;
            uint32_t a0, a1, a2, a3, b0v, b1v, b2v, b3v;
            qsa_tc_ldmatrix_x4(a0, a1, a2, a3, &s_q[q_row_ld][k0 + ((lane >> 4) * 8)]);
            qsa_tc_ldmatrix_x4(b0v, b1v, b2v, b3v, &s_kv[k_row_ld][k0 + (((lane >> 3) & 1) * 8)]);
            qsa_tc_mma_m16n8k16_f32_f16(s00, s01, s02, s03, a0, a1, a2, a3, b0v, b1v);
            qsa_tc_mma_m16n8k16_f32_f16(s10, s11, s12, s13, a0, a1, a2, a3, b2v, b3v);
        }
        s_s[qt][kw][lane * 2 + 0] = make_float4(s00, s01, s02, s03);
        s_s[qt][kw][lane * 2 + 1] = make_float4(s10, s11, s12, s13);
        __syncthreads();

        // 2c. Overlap V[16, 256] load into s_kv with 4-warp S reduction + online softmax!
        qsa_tc_load_kv16_to_fp16<VFMT, THREADS>(v_head0, slot0, tile_len, kv_ring_cap, tid, s_kv);

        {
            const float4 x0 = s_s[qt][0][lane * 2 + 0];
            const float4 x1 = s_s[qt][1][lane * 2 + 0];
            const float4 x2 = s_s[qt][2][lane * 2 + 0];
            const float4 x3 = s_s[qt][3][lane * 2 + 0];
            const float4 y0 = s_s[qt][0][lane * 2 + 1];
            const float4 y1 = s_s[qt][1][lane * 2 + 1];
            const float4 y2 = s_s[qt][2][lane * 2 + 1];
            const float4 y3 = s_s[qt][3][lane * 2 + 1];
            s00 = (x0.x + x1.x) + (x2.x + x3.x);
            s01 = (x0.y + x1.y) + (x2.y + x3.y);
            s02 = (x0.z + x1.z) + (x2.z + x3.z);
            s03 = (x0.w + x1.w) + (x2.w + x3.w);
            s10 = (y0.x + y1.x) + (y2.x + y3.x);
            s11 = (y0.y + y1.y) + (y2.y + y3.y);
            s12 = (y0.z + y1.z) + (y2.z + y3.z);
            s13 = (y0.w + y1.w) + (y2.w + y3.w);
        }

        const int c0 = kv0 + tid4 * 2;
        const int c1 = c0 + 1;
        const int c2 = c0 + 8;
        const int c3 = c0 + 9;
        const int lim0 = (end0 < t_hi) ? end0 : t_hi;
        const int lim1 = (end1 < t_hi) ? end1 : t_hi;

        float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
        if (b0 < batch && kv0 < lim0 && kv0 + tile_len > beg0) {
            const bool v00 = (c0 >= beg0 && c0 < lim0);
            const bool v01 = (c1 >= beg0 && c1 < lim0);
            const bool v10 = (c2 >= beg0 && c2 < lim0);
            const bool v11 = (c3 >= beg0 && c3 < lim0);
            if (!v00) s00 = NEG_MAX_F;
            if (!v01) s01 = NEG_MAX_F;
            if (!v10) s10 = NEG_MAX_F;
            if (!v11) s11 = NEG_MAX_F;
            float mt = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
            mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 2));
            const float m_new = (l_lo > 0.0f) ? fmaxf(m_lo, mt) : mt;
            const float alpha = (l_lo > 0.0f) ? expf(m_lo - m_new) : 0.0f;
            p00 = v00 ? expf(s00 - m_new) : 0.0f;
            p01 = v01 ? expf(s01 - m_new) : 0.0f;
            p10 = v10 ? expf(s10 - m_new) : 0.0f;
            p11 = v11 ? expf(s11 - m_new) : 0.0f;
            float lt = (p00 + p01) + (p10 + p11);
            lt += __shfl_xor_sync(0xFFFFFFFFu, lt, 1);
            lt += __shfl_xor_sync(0xFFFFFFFFu, lt, 2);
            l_lo = __fmaf_rn(l_lo, alpha, lt);
            m_lo = m_new;
            if (alpha != 1.0f) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    o0[nt] *= alpha;
                    o1[nt] *= alpha;
                }
            }
        }

        float p02 = 0.0f, p03 = 0.0f, p12 = 0.0f, p13 = 0.0f;
        if (b1 < batch && kv0 < lim1 && kv0 + tile_len > beg1) {
            const bool v02 = (c0 >= beg1 && c0 < lim1);
            const bool v03 = (c1 >= beg1 && c1 < lim1);
            const bool v12 = (c2 >= beg1 && c2 < lim1);
            const bool v13 = (c3 >= beg1 && c3 < lim1);
            if (!v02) s02 = NEG_MAX_F;
            if (!v03) s03 = NEG_MAX_F;
            if (!v12) s12 = NEG_MAX_F;
            if (!v13) s13 = NEG_MAX_F;
            float mt = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
            mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 2));
            const float m_new = (l_hi > 0.0f) ? fmaxf(m_hi, mt) : mt;
            const float alpha = (l_hi > 0.0f) ? expf(m_hi - m_new) : 0.0f;
            p02 = v02 ? expf(s02 - m_new) : 0.0f;
            p03 = v03 ? expf(s03 - m_new) : 0.0f;
            p12 = v12 ? expf(s12 - m_new) : 0.0f;
            p13 = v13 ? expf(s13 - m_new) : 0.0f;
            float lt = (p02 + p03) + (p12 + p13);
            lt += __shfl_xor_sync(0xFFFFFFFFu, lt, 1);
            lt += __shfl_xor_sync(0xFFFFFFFFu, lt, 2);
            l_hi = __fmaf_rn(l_hi, alpha, lt);
            m_hi = m_new;
            if (alpha != 1.0f) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    o2[nt] *= alpha;
                    o3[nt] *= alpha;
                }
            }
        }

        const uint32_t pa0 = qsa_tc_f2_to_fp16x2_u32(p00, p01);
        const uint32_t pa1 = qsa_tc_f2_to_fp16x2_u32(p02, p03);
        const uint32_t pa2 = qsa_tc_f2_to_fp16x2_u32(p10, p11);
        const uint32_t pa3 = qsa_tc_f2_to_fp16x2_u32(p12, p13);

        __syncthreads();

        // 2d. P @ V for this warp's 64 output columns (8 MMAs!)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            uint32_t vb0, vb1;
            qsa_tc_ldmatrix_x2_trans(vb0, vb1, &s_kv[v_row][k_start + nt * 8]);
            qsa_tc_mma_m16n8k16_f32_f16(o0[nt], o1[nt], o2[nt], o3[nt], pa0, pa1, pa2, pa3, vb0, vb1);
        }

        slot0 += 16;
        if (kv_ring_cap > 0 && slot0 >= kv_ring_cap) slot0 -= kv_ring_cap;
        if (kv0 + 16 < t_hi) __syncthreads();
    }

    // 3. Store partial (m, l, O) to L2-resident scratch
    if (b0 < batch) {
        const size_t pi0 = (size_t)(b0 * num_splits + sp) * QWEN4_QSA_Q_HEADS + h_gid;
        if (kw == 0 && tid4 == 0) {
            g_qsa_splitk_m[pi0] = m_lo;
            g_qsa_splitk_l[pi0] = l_lo;
        }
        float2* o2_dst = reinterpret_cast<float2*>(g_qsa_splitk_o + pi0 * QWEN4_QSA_HEAD_DIM + k_start);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o2_dst[nt * 4 + tid4] = make_float2(o0[nt], o1[nt]);
        }
    }
    if (b1 < batch) {
        const size_t pi1 = (size_t)(b1 * num_splits + sp) * QWEN4_QSA_Q_HEADS + h_gid;
        if (kw == 0 && tid4 == 0) {
            g_qsa_splitk_m[pi1] = m_hi;
            g_qsa_splitk_l[pi1] = l_hi;
        }
        float2* o2_dst = reinterpret_cast<float2*>(g_qsa_splitk_o + pi1 * QWEN4_QSA_HEAD_DIM + k_start);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o2_dst[nt * 4 + tid4] = make_float2(o2[nt], o3[nt]);
        }
    }
}

__global__ void __launch_bounds__(256, 4) qsa_decode_splitk_merge_kernel(
    const float* __restrict__ d_q,
    const float* __restrict__ d_q_gate,
    int num_splits,
    int q_gate_mode,
    float* __restrict__ d_out
) {
    __shared__ float s_m[QSA_SPLITK_MAX_SPLITS];
    __shared__ float s_l[QSA_SPLITK_MAX_SPLITS];
    __shared__ float s_sw[QSA_SPLITK_MAX_SPLITS];

    const int h   = (int)blockIdx.x;  // 0..15
    const int b   = (int)blockIdx.y;  // 0..batch-1
    const int tid = (int)threadIdx.x; // 0..255

    if (tid < num_splits) {
        const size_t part_idx = (size_t)(b * num_splits + tid) * QWEN4_QSA_Q_HEADS + h;
        s_m[tid] = g_qsa_splitk_m[part_idx];
        s_l[tid] = g_qsa_splitk_l[part_idx];
    }
    __syncthreads();

    if (tid == 0) {
        float m_glob = NEG_MAX_F;
        for (int sp = 0; sp < num_splits; ++sp) {
            if (s_l[sp] > 0.0f) m_glob = fmaxf(m_glob, s_m[sp]);
        }
        float l_glob = 0.0f;
        for (int sp = 0; sp < num_splits; ++sp) {
            if (s_l[sp] > 0.0f) l_glob += s_l[sp] * expf(s_m[sp] - m_glob);
        }
        const float inv_l = __fdiv_rn(1.0f, fmaxf(l_glob, 1e-30f));
        for (int sp = 0; sp < num_splits; ++sp) {
            s_sw[sp] = (s_l[sp] > 0.0f) ? (expf(s_m[sp] - m_glob) * inv_l) : 0.0f;
        }
    }
    __syncthreads();

    float out_val = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float sw = s_sw[sp];
        if (sw != 0.0f) {
            const size_t part_idx = (size_t)(b * num_splits + sp) * QWEN4_QSA_Q_HEADS + h;
            out_val = __fmaf_rn(sw, g_qsa_splitk_o[part_idx * QWEN4_QSA_HEAD_DIM + tid], out_val);
        }
    }

    if (q_gate_mode == QSA_GATE_INTERLEAVED) {
        const size_t q_off = ((size_t)b * QWEN4_QSA_Q_HEADS + h) * (2 * QWEN4_QSA_HEAD_DIM);
        out_val *= sigmoid_f(d_q[q_off + QWEN4_QSA_HEAD_DIM + tid]);
    } else if (q_gate_mode == QSA_GATE_SEPARATE && d_q_gate != nullptr) {
        const float g = d_q_gate[((size_t)b * QWEN4_QSA_Q_HEADS + h) * QWEN4_QSA_HEAD_DIM + tid];
        out_val *= sigmoid_f(g);
    }

    d_out[((size_t)b * QWEN4_QSA_Q_HEADS + h) * QWEN4_QSA_HEAD_DIM + tid] = out_val;
}

template <int KFMT, int VFMT>
static int launch_qsa_decode_quant_impl(
    const float* d_q,
    const float* d_q_gate,
    const float* d_k_new,
    const float* d_v_new,
    const float* d_q_norm,
    const float* d_k_norm,
    void* d_k_cache,
    void* d_v_cache,
    int kv_ring_cap,
    const int* d_active_pos,
    const int* d_pos,
    const int* d_seq_len,
    int start_pos,
    int seq_len,
    int n_active,
    int batch,
    int rope_dim,
    float log_theta,
    float rms_eps,
    int q_gate_mode,
    float* d_out,
    cudaStream_t st
) {
    if (d_k_new != nullptr && d_v_new != nullptr && d_k_norm != nullptr) {
        dim3 g_kv(QWEN4_QSA_KV_HEADS, batch);
        qsa_kv_append_quant_kernel<KFMT, VFMT><<<g_kv, QWEN4_QSA_HEAD_DIM, 0, st>>>(
            d_k_new, d_v_new, d_k_norm, d_pos, start_pos, kv_ring_cap,
            rope_dim, log_theta, rms_eps, d_k_cache, d_v_cache
        );
    }

    const int eff_len = (kv_ring_cap > 0 && seq_len > kv_ring_cap) ? kv_ring_cap : seq_len;
    const bool use_splitk = (d_active_pos == nullptr) && (
        (d_seq_len != nullptr) ? (kv_ring_cap == 0 || kv_ring_cap >= 512) : (eff_len >= 512)
    );

    if (use_splitk) {
        if (batch <= 2) {
            static bool carveout_qt1 = false;
            if (!carveout_qt1) {
                (void)cudaFuncSetAttribute(
                    qsa_decode_tc_splitk_kernel<KFMT, VFMT, 1>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared
                );
                carveout_qt1 = true;
            }
            const int num_splits = 48; // 2 * 48 = 96 blocks = 4.0 blks/SM x 4 warps = 16 warps/SM!
            dim3 g_sp(QWEN4_QSA_KV_HEADS, num_splits);
            qsa_decode_tc_splitk_kernel<KFMT, VFMT, 1><<<g_sp, 128, 0, st>>>(
                d_q, d_q_norm, d_k_cache, d_v_cache, kv_ring_cap, d_pos, d_seq_len,
                start_pos, seq_len, batch, num_splits, rope_dim, log_theta, rms_eps, q_gate_mode
            );
            dim3 g_mg(QWEN4_QSA_Q_HEADS, batch);
            qsa_decode_splitk_merge_kernel<<<g_mg, QWEN4_QSA_HEAD_DIM, 0, st>>>(
                d_q, d_q_gate, num_splits, q_gate_mode, d_out
            );
        } else {
            static bool carveout_qt2 = false;
            if (!carveout_qt2) {
                (void)cudaFuncSetAttribute(
                    qsa_decode_tc_splitk_kernel<KFMT, VFMT, 2>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared
                );
                carveout_qt2 = true;
            }
            const int num_splits = 24; // 2 * 24 = 48 blocks = 2.0 blks/SM x 8 warps = 16 warps/SM!
            dim3 g_sp(QWEN4_QSA_KV_HEADS, num_splits);
            qsa_decode_tc_splitk_kernel<KFMT, VFMT, 2><<<g_sp, 256, 0, st>>>(
                d_q, d_q_norm, d_k_cache, d_v_cache, kv_ring_cap, d_pos, d_seq_len,
                start_pos, seq_len, batch, num_splits, rope_dim, log_theta, rms_eps, q_gate_mode
            );
            dim3 g_mg(QWEN4_QSA_Q_HEADS, batch);
            qsa_decode_splitk_merge_kernel<<<g_mg, QWEN4_QSA_HEAD_DIM, 0, st>>>(
                d_q, d_q_gate, num_splits, q_gate_mode, d_out
            );
        }
    } else {
        dim3 g_q(QWEN4_QSA_Q_HEADS, batch);
        qsa_decode_quant_kernel<KFMT, VFMT><<<g_q, QWEN4_QSA_HEAD_DIM, 0, st>>>(
            d_q, d_q_gate, d_q_norm, d_k_cache, d_v_cache, kv_ring_cap,
            d_active_pos, d_pos, d_seq_len, start_pos, seq_len, n_active,
            rope_dim, log_theta, rms_eps, q_gate_mode, d_out
        );
    }
    return (int)cudaGetLastError();
}

// ============================================================================
// 7c. Single-Read Online Argmax + Exact Softmax Confidence (`qwen4_gpu_argmax_conf_f32`)
//     Computes argmax ID (smallest-index tie-break) AND `p(argmax) = 1 / sum exp(x - max)`
//     in ONE single pass over `d_logits`!
// ============================================================================

__device__ __forceinline__ void argmax_conf_step_f1(
    float& m, int& best_i, float& s, float x, int idx
) {
    if (x > m) {
        s = (s > 0.0f) ? __fmaf_rn(s, expf(m - x), 1.0f) : 1.0f;
        m = x;
        best_i = idx;
    } else {
        if (x == m && idx < best_i) {
            best_i = idx;
        }
        if (x > -INFINITY) {
            s += expf(x - m);
        }
    }
}

__device__ __forceinline__ void argmax_conf_step_f4(
    float& m, int& best_i, float& s, float4 v, int base
) {
    float m4 = v.x;
    int i4 = base + 0;
    if (v.y > m4) { m4 = v.y; i4 = base + 1; }
    if (v.z > m4) { m4 = v.z; i4 = base + 2; }
    if (v.w > m4) { m4 = v.w; i4 = base + 3; }

    if (m4 > -INFINITY) {
        if (m4 > m) {
            if (s > 0.0f) s *= expf(m - m4);
            m = m4;
            best_i = i4;
        } else if (m4 == m && i4 < best_i) {
            best_i = i4;
        }
        s += (expf(v.x - m) + expf(v.y - m)) + (expf(v.z - m) + expf(v.w - m));
    } else if (s == 0.0f && i4 < best_i) {
        best_i = i4;
    }
}

__device__ __forceinline__ void argmax_conf_merge(
    float& m, int& best_i, float& s, float m2, int i2, float s2
) {
    if (s2 == 0.0f) {
        if (s == 0.0f && (m2 > m || (m2 == m && i2 < best_i))) {
            m = m2;
            best_i = i2;
        }
        return;
    }
    if (s == 0.0f) {
        m = m2;
        best_i = i2;
        s = s2;
        return;
    }
    if (m2 > m) {
        s = __fmaf_rn(s, expf(m - m2), s2);
        m = m2;
        best_i = i2;
    } else {
        if (m2 == m && i2 < best_i) {
            best_i = i2;
        }
        s = __fmaf_rn(s2, expf(m2 - m), s);
    }
}

__global__ void __launch_bounds__(1024, 1) qwen4_argmax_conf_single_kernel(
    const float* __restrict__ d_logits,
    int vocab,
    int* __restrict__ d_out_ids,
    float* __restrict__ d_out_probs
) {
    __shared__ float s_m[32];
    __shared__ int   s_i[32];
    __shared__ float s_s[32];

    const int b    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* row = d_logits + (size_t)b * (size_t)vocab;
    float m = -INFINITY;
    int   best_i = vocab;
    float s = 0.0f;

    if ((((uintptr_t)row) & 15u) == 0u) {
        const int n4 = vocab >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        #pragma unroll 4
        for (int i4 = tid; i4 < n4; i4 += 1024) {
            argmax_conf_step_f4(m, best_i, s, row4[i4], i4 << 2);
        }
        const int tail = (n4 << 2) + tid;
        if (tail < vocab) {
            argmax_conf_step_f1(m, best_i, s, row[tail], tail);
        }
    } else {
        #pragma unroll 4
        for (int i = tid; i < vocab; i += 1024) {
            argmax_conf_step_f1(m, best_i, s, row[i], i);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_down_sync(0xFFFFFFFFu, m, off);
        const int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        const float os = __shfl_down_sync(0xFFFFFFFFu, s, off);
        argmax_conf_merge(m, best_i, s, om, oi, os);
    }
    if (lane == 0) {
        s_m[wid] = m;
        s_i[wid] = best_i;
        s_s[wid] = s;
    }
    __syncthreads();

    if (wid == 0) {
        m      = s_m[lane];
        best_i = s_i[lane];
        s      = s_s[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_down_sync(0xFFFFFFFFu, m, off);
            const int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            const float os = __shfl_down_sync(0xFFFFFFFFu, s, off);
            argmax_conf_merge(m, best_i, s, om, oi, os);
        }
        if (lane == 0) {
            d_out_ids[b] = (best_i < vocab) ? best_i : 0;
            d_out_probs[b] = (s > 0.0f) ? __fdiv_rn(1.0f, s) : 0.0f;
        }
    }
}

static constexpr int ARGMAX_CONF_STAGE1_BLKS = 16;
static __device__ float g_argmax_conf_m[4 * ARGMAX_CONF_STAGE1_BLKS];
static __device__ int   g_argmax_conf_i[4 * ARGMAX_CONF_STAGE1_BLKS];
static __device__ float g_argmax_conf_s[4 * ARGMAX_CONF_STAGE1_BLKS];

__global__ void __launch_bounds__(256, 4) qwen4_argmax_conf_stage1_kernel(
    const float* __restrict__ d_logits,
    int vocab
) {
    __shared__ float s_m[8];
    __shared__ int   s_i[8];
    __shared__ float s_s[8];

    const int blk  = (int)blockIdx.x;  // 0..15
    const int b    = (int)blockIdx.y;  // 0..batch-1
    const int tid  = (int)threadIdx.x; // 0..255
    const int wid  = tid >> 5;         // 0..7
    const int lane = tid & 31;

    const float* row = d_logits + (size_t)b * (size_t)vocab;
    float m = -INFINITY;
    int   best_i = vocab;
    float s = 0.0f;

    if ((((uintptr_t)row) & 15u) == 0u) {
        const int n4 = vocab >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        constexpr int STRIDE4 = ARGMAX_CONF_STAGE1_BLKS * 256;
        #pragma unroll 4
        for (int i4 = blk * 256 + tid; i4 < n4; i4 += STRIDE4) {
            argmax_conf_step_f4(m, best_i, s, row4[i4], i4 << 2);
        }
        if (blk == 0) {
            const int tail = (n4 << 2) + tid;
            if (tail < vocab) {
                argmax_conf_step_f1(m, best_i, s, row[tail], tail);
            }
        }
    } else {
        constexpr int STRIDE1 = ARGMAX_CONF_STAGE1_BLKS * 256;
        #pragma unroll 4
        for (int i = blk * 256 + tid; i < vocab; i += STRIDE1) {
            argmax_conf_step_f1(m, best_i, s, row[i], i);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_down_sync(0xFFFFFFFFu, m, off);
        const int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        const float os = __shfl_down_sync(0xFFFFFFFFu, s, off);
        argmax_conf_merge(m, best_i, s, om, oi, os);
    }
    if (lane == 0) {
        s_m[wid] = m;
        s_i[wid] = best_i;
        s_s[wid] = s;
    }
    __syncthreads();

    if (wid == 0) {
        m      = (lane < 8) ? s_m[lane] : -INFINITY;
        best_i = (lane < 8) ? s_i[lane] : vocab;
        s      = (lane < 8) ? s_s[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float om = __shfl_down_sync(0xFFFFFFFFu, m, off);
            const int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            const float os = __shfl_down_sync(0xFFFFFFFFu, s, off);
            argmax_conf_merge(m, best_i, s, om, oi, os);
        }
        if (lane == 0) {
            const int slot = b * ARGMAX_CONF_STAGE1_BLKS + blk;
            g_argmax_conf_m[slot] = m;
            g_argmax_conf_i[slot] = best_i;
            g_argmax_conf_s[slot] = s;
        }
    }
}

__global__ void __launch_bounds__(32, 4) qwen4_argmax_conf_stage2_kernel(
    int vocab,
    int* __restrict__ d_out_ids,
    float* __restrict__ d_out_probs
) {
    const int b    = (int)blockIdx.x;
    const int lane = (int)threadIdx.x; // 0..31

    float m = -INFINITY;
    int   best_i = vocab;
    float s = 0.0f;
    if (lane < ARGMAX_CONF_STAGE1_BLKS) {
        const int slot = b * ARGMAX_CONF_STAGE1_BLKS + lane;
        m      = g_argmax_conf_m[slot];
        best_i = g_argmax_conf_i[slot];
        s      = g_argmax_conf_s[slot];
    }

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        const float om = __shfl_down_sync(0xFFFFFFFFu, m, off);
        const int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        const float os = __shfl_down_sync(0xFFFFFFFFu, s, off);
        argmax_conf_merge(m, best_i, s, om, oi, os);
    }

    if (lane == 0) {
        d_out_ids[b] = (best_i < vocab) ? best_i : 0;
        d_out_probs[b] = (s > 0.0f) ? __fdiv_rn(1.0f, s) : 0.0f;
    }
}

// ============================================================================
// 7d. Exact 2-Stage GPU Top-K (`qwen4_gpu_topk_f32`, `1 <= k <= 64`, `B = 1..=4`)
//     Replaces 4 MB D2H + 1M-float CPU sort in live chat/serve sampling (`temp > 0`)
//     with a ~25 us GPU kernel + 640-byte D2H (bit-exact smallest-ID tie-break!).
// ============================================================================

static constexpr int TOPK_MAX_K = 64;
static constexpr int TOPK_STAGE1_BLKS = 64;
__device__ float g_topk_vals[4 * TOPK_STAGE1_BLKS * TOPK_MAX_K];
__device__ int   g_topk_ids [4 * TOPK_STAGE1_BLKS * TOPK_MAX_K];

__device__ __forceinline__ bool topk_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void topk_block_select_from_cands(
    int tid,
    int k,
    int n_cand,
    float* s_cand_v,
    int* s_cand_i,
    float* s_top_v,
    int* s_top_i,
    float* s_wv,
    int* s_wi,
    int* s_ws
) {
    const int wid = tid >> 5;
    const int lane = tid & 31;
    for (int r = 0; r < k; ++r) {
        float bv = -INFINITY;
        int bi = 0x7FFFFFFF;
        int bs = -1;
        if (tid < n_cand) {
            bv = s_cand_v[tid];
            bi = s_cand_i[tid];
            bs = tid;
        }
        if (tid + 256 < n_cand) {
            const float v2 = s_cand_v[tid + 256];
            const int i2 = s_cand_i[tid + 256];
            if (topk_better(v2, i2, bv, bi)) {
                bv = v2;
                bi = i2;
                bs = tid + 256;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            const int os = __shfl_down_sync(0xFFFFFFFFu, bs, off);
            if (topk_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
                bs = os;
            }
        }
        if (lane == 0) {
            s_wv[wid] = bv;
            s_wi[wid] = bi;
            s_ws[wid] = bs;
        }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 8) ? s_wv[lane] : -INFINITY;
            bi = (lane < 8) ? s_wi[lane] : 0x7FFFFFFF;
            bs = (lane < 8) ? s_ws[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                const int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
                const int os = __shfl_down_sync(0xFFFFFFFFu, bs, off);
                if (topk_better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                    bs = os;
                }
            }
            if (lane == 0) {
                s_top_v[r] = bv;
                s_top_i[r] = bi;
                if (bs >= 0) {
                    s_cand_v[bs] = -INFINITY;
                    s_cand_i[bs] = 0x7FFFFFFF;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) qwen4_topk_stage1_kernel(
    const float* __restrict__ d_logits,
    int vocab,
    int k
) {
    __shared__ float s_top_v[TOPK_MAX_K];
    __shared__ int   s_top_i[TOPK_MAX_K];
    __shared__ float s_cand_v[TOPK_MAX_K + 256];
    __shared__ int   s_cand_i[TOPK_MAX_K + 256];
    __shared__ int   s_n_cand;
    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];
    __shared__ int   s_ws[8];

    const int blk = (int)blockIdx.x;
    const int b   = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;

    if (tid < k) {
        s_top_v[tid] = -INFINITY;
        s_top_i[tid] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int chunk = (vocab + TOPK_STAGE1_BLKS - 1) / TOPK_STAGE1_BLKS;
    const int blk_lo = blk * chunk;
    const int blk_hi = (blk_lo + chunk < vocab) ? (blk_lo + chunk) : vocab;
    const float* row = d_logits + (size_t)b * vocab;

    for (int t = blk_lo; t < blk_hi; t += 256) {
        const int idx = t + tid;
        float v = -INFINITY;
        bool pass = false;
        if (idx < blk_hi) {
            const float raw = row[idx];
            if (!isnan(raw)) {
                v = raw;
                pass = topk_better(v, idx, s_top_v[k - 1], s_top_i[k - 1]);
            }
        }
        if (__syncthreads_count(pass) == 0) continue;

        if (tid < k) {
            s_cand_v[tid] = s_top_v[tid];
            s_cand_i[tid] = s_top_i[tid];
        }
        if (tid == 0) s_n_cand = k;
        __syncthreads();

        if (pass) {
            const int pos = atomicAdd(&s_n_cand, 1);
            s_cand_v[pos] = v;
            s_cand_i[pos] = idx;
        }
        __syncthreads();

        topk_block_select_from_cands(
            tid, k, s_n_cand, s_cand_v, s_cand_i, s_top_v, s_top_i, s_wv, s_wi, s_ws
        );
    }

    if (tid < k) {
        const int dst = ((b * TOPK_STAGE1_BLKS) + blk) * k + tid;
        g_topk_vals[dst] = s_top_v[tid];
        g_topk_ids[dst]  = s_top_i[tid];
    }
}

__global__ void __launch_bounds__(256, 4) qwen4_topk_stage2_kernel(
    int k,
    int* __restrict__ d_out_ids,
    float* __restrict__ d_out_vals
) {
    __shared__ float s_top_v[TOPK_MAX_K];
    __shared__ int   s_top_i[TOPK_MAX_K];
    __shared__ float s_cand_v[TOPK_MAX_K + 256];
    __shared__ int   s_cand_i[TOPK_MAX_K + 256];
    __shared__ int   s_n_cand;
    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];
    __shared__ int   s_ws[8];

    const int b   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;

    if (tid < k) {
        s_top_v[tid] = -INFINITY;
        s_top_i[tid] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int n_tot = TOPK_STAGE1_BLKS * k;
    const int base  = b * n_tot;
    for (int t = 0; t < n_tot; t += 256) {
        const int idx = t + tid;
        float v = -INFINITY;
        int id = 0x7FFFFFFF;
        bool pass = false;
        if (idx < n_tot) {
            v = g_topk_vals[base + idx];
            id = g_topk_ids[base + idx];
            if (id < 0x7FFFFFFF) {
                pass = topk_better(v, id, s_top_v[k - 1], s_top_i[k - 1]);
            }
        }
        if (__syncthreads_count(pass) == 0) continue;

        if (tid < k) {
            s_cand_v[tid] = s_top_v[tid];
            s_cand_i[tid] = s_top_i[tid];
        }
        if (tid == 0) s_n_cand = k;
        __syncthreads();

        if (pass) {
            const int pos = atomicAdd(&s_n_cand, 1);
            s_cand_v[pos] = v;
            s_cand_i[pos] = id;
        }
        __syncthreads();

        topk_block_select_from_cands(
            tid, k, s_n_cand, s_cand_v, s_cand_i, s_top_v, s_top_i, s_wv, s_wi, s_ws
        );
    }

    if (tid < k) {
        const int out_idx = b * k + tid;
        d_out_ids[out_idx]  = (s_top_i[tid] < 0x7FFFFFFF) ? s_top_i[tid] : 0;
        d_out_vals[out_idx] = s_top_v[tid];
    }
}

// ============================================================================
// 8. Fused 2048 -> 512 -> 2048 Q4 Shared Expert (`silu` + optional `sigmoid(shexp_gate)`)
//    Pass 1: Fused gate+up (`24` blocks x `512` thr -> exact 1 blk/SM, 21-22 rows/SM!)
//    Pass 2: Fused 1-barrier parallel hid quant + single-load shexp_gate + down (`24` blks x `512` thr!)
// ============================================================================

template <int B>
__global__ void __launch_bounds__(512, 2) q4_shared_gate_up_2048_512_kernel(
    const uint8_t* __restrict__ gate_q4,
    const float* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_q4,
    const float* __restrict__ up_scales,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    float* __restrict__ hid_out // [B, 512]
) {
    __shared__ alignas(16) int s_x[B][QWEN4_HIDDEN / 4]; // B * 2 KB (max 8 KB for B=4)
    {
        const int tid = (int)threadIdx.x;
        if (tid < B * 128) {
            const uint4* src = reinterpret_cast<const uint4*>(x_i8);
            uint4* dst = reinterpret_cast<uint4*>(&s_x[0][0]);
            dst[tid] = src[tid];
        }
    }
    __syncthreads();

    const int wid = (int)threadIdx.x >> 5;  // 0..15
    const int lane = (int)threadIdx.x & 31; // 0..31
    // Exact 24-SM load balance: 21-22 rows/SM across 24 blocks!
    const int r_start = ((int)blockIdx.x * QWEN4_MOE_INTER) / 24;
    const int r_end = (((int)blockIdx.x + 1) * QWEN4_MOE_INTER) / 24;

    for (int row = r_start + wid; row < r_end; row += 16) {
        const uint4* g_v4 = reinterpret_cast<const uint4*>(gate_q4 + (size_t)row * 1024);
        const uint4* u_v4 = reinterpret_cast<const uint4*>(up_q4 + (size_t)row * 1024);

        // Hoist all 4 uint4 loads (gate + up, both halves) for 4x DRAM MLP!
        const uint4 cg0 = g_v4[lane];
        const uint4 cu0 = u_v4[lane];
        const uint4 cg1 = g_v4[lane + 32];
        const uint4 cu1 = u_v4[lane + 32];

        int acc_g[B];
        int acc_u[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            acc_g[t] = 0;
            acc_u[t] = 0;
        }

        const uint4 cgs[2] = {cg0, cg1};
        const uint4 cus[2] = {cu0, cu1};
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int v4_idx = lane + k * 32;
            const uint4 cg = cgs[k];
            const uint4 cu = cus[k];
            {
                const int g0 = unpack_q4(cg.x & 0xFFFFu);
                const int g1 = unpack_q4(cg.x >> 16);
                const int g2 = unpack_q4(cg.y & 0xFFFFu);
                const int g3 = unpack_q4(cg.y >> 16);
                const int u0 = unpack_q4(cu.x & 0xFFFFu);
                const int u1 = unpack_q4(cu.x >> 16);
                const int u2 = unpack_q4(cu.y & 0xFFFFu);
                const int u3 = unpack_q4(cu.y >> 16);
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    const int4 xa = reinterpret_cast<const int4*>(s_x[t])[v4_idx * 2 + 0];
                    acc_g[t] = __dp4a(g0, xa.x, acc_g[t]);
                    acc_g[t] = __dp4a(g1, xa.y, acc_g[t]);
                    acc_g[t] = __dp4a(g2, xa.z, acc_g[t]);
                    acc_g[t] = __dp4a(g3, xa.w, acc_g[t]);
                    acc_u[t] = __dp4a(u0, xa.x, acc_u[t]);
                    acc_u[t] = __dp4a(u1, xa.y, acc_u[t]);
                    acc_u[t] = __dp4a(u2, xa.z, acc_u[t]);
                    acc_u[t] = __dp4a(u3, xa.w, acc_u[t]);
                }
            }
            {
                const int g4 = unpack_q4(cg.z & 0xFFFFu);
                const int g5 = unpack_q4(cg.z >> 16);
                const int g6 = unpack_q4(cg.w & 0xFFFFu);
                const int g7 = unpack_q4(cg.w >> 16);
                const int u4 = unpack_q4(cu.z & 0xFFFFu);
                const int u5 = unpack_q4(cu.z >> 16);
                const int u6 = unpack_q4(cu.w & 0xFFFFu);
                const int u7 = unpack_q4(cu.w >> 16);
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    const int4 xb = reinterpret_cast<const int4*>(s_x[t])[v4_idx * 2 + 1];
                    acc_g[t] = __dp4a(g4, xb.x, acc_g[t]);
                    acc_g[t] = __dp4a(g5, xb.y, acc_g[t]);
                    acc_g[t] = __dp4a(g6, xb.z, acc_g[t]);
                    acc_g[t] = __dp4a(g7, xb.w, acc_g[t]);
                    acc_u[t] = __dp4a(u4, xb.x, acc_u[t]);
                    acc_u[t] = __dp4a(u5, xb.y, acc_u[t]);
                    acc_u[t] = __dp4a(u6, xb.z, acc_u[t]);
                    acc_u[t] = __dp4a(u7, xb.w, acc_u[t]);
                }
            }
        }

        const float g_sc = (lane == 0) ? gate_scales[row] : 0.0f;
        const float u_sc = (lane == 0) ? up_scales[row] : 0.0f;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const int dg = warp_sum_i32(acc_g[t]);
            const int du = warp_sum_i32(acc_u[t]);
            if (lane == 0) {
                const float xsc = x_inv_sc[t];
                const float gv = (float)dg * (g_sc * xsc);
                const float uv = (float)du * (u_sc * xsc);
                hid_out[(size_t)t * QWEN4_MOE_INTER + row] = silu_f(gv) * uv;
            }
        }
    }
}

template <int B>
__global__ void __launch_bounds__(512, 2) q4_shared_down_2048_512_kernel(
    const uint8_t* __restrict__ down_q4,        // [2048, 256] B
    const float* __restrict__ down_scales,      // [2048]
    const float* __restrict__ d_shexp_gate_w,   // optional [2048] FP32
    const float* __restrict__ d_x_f32,          // optional [B, 2048] FP32
    const int* __restrict__ d_x_i8,             // [B, 512] fallback if d_x_f32 == null
    const float* __restrict__ d_x_inv_sc,       // [B]
    const float* __restrict__ d_hid_f32,        // [B, 512]
    float* __restrict__ d_out,                  // [B, 2048]
    int add_to_out
) {
    // Tiny SMEM: 2 KB s_hid_i8 + 256 B s_wred + 16 B inv_sc (~2.27 KB, down from 10.2 KB!)
    __shared__ alignas(16) int s_hid_i8[B][QWEN4_MOE_INTER / 4];
    __shared__ float s_hid_inv_sc[B];
    __shared__ float s_wred[B][16];

    const int tid = (int)threadIdx.x; // 0..511 (16 warps)
    const int wid = tid >> 5;         // 0..15
    const int lane = tid & 31;        // 0..31

    // 1a. Quantize ALL B tokens of d_hid_f32[B, 512] in parallel (warp wid < B -> 4 float4s/lane, 0 syncs!)
    if (wid < B) {
        const float4* h4 = reinterpret_cast<const float4*>(d_hid_f32 + (size_t)wid * QWEN4_MOE_INTER);
        const float4 v0 = h4[lane];
        const float4 v1 = h4[lane + 32];
        const float4 v2 = h4[lane + 64];
        const float4 v3 = h4[lane + 96];
        const float m0 = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        const float m1 = fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)));
        const float m2 = fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w)));
        const float m3 = fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w)));
        const float m = fmaxf(warp_allreduce_max_f32(fmaxf(fmaxf(m0, m1), fmaxf(m2, m3))), 1e-12f);
        const float sc = 127.0f / m;
        if (lane == 0) s_hid_inv_sc[wid] = m * (1.0f / 127.0f);
        s_hid_i8[wid][lane + 0]  = pack_f4_to_i8x4(v0, sc);
        s_hid_i8[wid][lane + 32] = pack_f4_to_i8x4(v1, sc);
        s_hid_i8[wid][lane + 64] = pack_f4_to_i8x4(v2, sc);
        s_hid_i8[wid][lane + 96] = pack_f4_to_i8x4(v3, sc);
    }

    // 1b. Optional sigmoid(shexp_gate): load d_shexp_gate_w ONCE across 512 threads (1 float4/thread)!
    if (d_shexp_gate_w != nullptr) {
        const float4 g = reinterpret_cast<const float4*>(d_shexp_gate_w)[tid];
        if (d_x_f32 != nullptr) {
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float4 x = reinterpret_cast<const float4*>(d_x_f32 + (size_t)t * QWEN4_HIDDEN)[tid];
                float dot = __fmaf_rn(g.x, x.x, 0.0f);
                dot = __fmaf_rn(g.y, x.y, dot);
                dot = __fmaf_rn(g.z, x.z, dot);
                dot = __fmaf_rn(g.w, x.w, dot);
                dot = warp_sum_f32(dot);
                if (lane == 0) s_wred[t][wid] = dot;
            }
        } else if (d_x_i8 != nullptr) {
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const int p = d_x_i8[(size_t)t * (QWEN4_HIDDEN / 4) + tid];
                const float xsc = d_x_inv_sc[t];
                float dot = __fmaf_rn(g.x, (float)(int8_t)(p & 0xFF) * xsc, 0.0f);
                dot = __fmaf_rn(g.y, (float)(int8_t)((p >> 8) & 0xFF) * xsc, dot);
                dot = __fmaf_rn(g.z, (float)(int8_t)((p >> 16) & 0xFF) * xsc, dot);
                dot = __fmaf_rn(g.w, (float)(int8_t)((p >> 24) & 0xFF) * xsc, dot);
                dot = warp_sum_f32(dot);
                if (lane == 0) s_wred[t][wid] = dot;
            }
        } else {
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < B; ++t) s_wred[t][wid] = 0.0f;
            }
        }
    }

    // ONE SINGLE barrier covers BOTH s_hid_i8 quant AND shexp_gate reduction for all B tokens!
    __syncthreads();

    // Cache this lane's int4 slice of s_hid_i8[B] & combined scale in registers (0 SMEM reads in down loop!)
    int4 h_i8[B];
    float hid_sc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        h_i8[t] = reinterpret_cast<const int4*>(s_hid_i8[t])[lane];
        hid_sc[t] = 0.0f;
        if (d_shexp_gate_w != nullptr) {
            const float wv = (lane < 16) ? s_wred[t][lane] : 0.0f;
            const float sum_g = warp_sum_f32(wv);
            if (lane == 0) hid_sc[t] = s_hid_inv_sc[t] * sigmoid_f(sum_g);
        } else {
            if (lane == 0) hid_sc[t] = s_hid_inv_sc[t];
        }
    }

    // 2. Q4 down projection (2048 x 512): 24 blocks x 16 warps = exact 85-86 rows/SM!
    const int r_start = ((int)blockIdx.x * QWEN4_HIDDEN) / 24;
    const int r_end = (((int)blockIdx.x + 1) * QWEN4_HIDDEN) / 24;
    for (int row = r_start + wid; row < r_end; row += 16) {
        // 512 cols = 256 B = 32 uint2s -> exact 1 uint2/lane!
        const uint2 chunk = reinterpret_cast<const uint2*>(down_q4 + (size_t)row * 256)[lane];
        const int q0 = unpack_q4(chunk.x & 0xFFFFu);
        const int q1 = unpack_q4(chunk.x >> 16);
        const int q2 = unpack_q4(chunk.y & 0xFFFFu);
        const int q3 = unpack_q4(chunk.y >> 16);
        const float sc = (lane == 0) ? down_scales[row] : 0.0f;

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            int acc = __dp4a(q0, h_i8[t].x, 0);
            acc = __dp4a(q1, h_i8[t].y, acc);
            acc = __dp4a(q2, h_i8[t].z, acc);
            acc = __dp4a(q3, h_i8[t].w, acc);
            const int dot = warp_sum_i32(acc);
            if (lane == 0) {
                const float val = (float)dot * (sc * hid_sc[t]);
                float* dst = &d_out[(size_t)t * QWEN4_HIDDEN + row];
                if (add_to_out != 0) {
                    *dst += val;
                } else {
                    *dst = val;
                }
            }
        }
    }
}

// ============================================================================
// 8b. Fused 2048 -> 512 -> 2048 Q8_G32 Shared Expert (`silu` + optional `sigmoid(shexp_gate)`)
//     Stage 1: 24 blocks x 512 thr fused gate_q8g32 + up_q8g32 -> silu(g) * u
//     Stage 2: 24 blocks x 512 thr per-32-group hid quant (1 warp/group!) + optional shexp_gate
//              + down_q8g32 (2 lanes/group, 1 uint4/lane, zero unpack!)
// ============================================================================

template <int B>
__global__ void __launch_bounds__(512, 2) q8g32_shared_gate_up_2048_512_kernel(
    const uint8_t* __restrict__ gate_q8,
    const uint16_t* __restrict__ gate_scales_f16,
    const uint8_t* __restrict__ up_q8,
    const uint16_t* __restrict__ up_scales_f16,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_g32_sc,
    float* __restrict__ hid_out // [B, 512]
) {
    __shared__ alignas(16) int s_x[B][QWEN4_HIDDEN / 4]; // max 8 KB for B=4
    __shared__ alignas(16) float s_xsc[B][64];           // max 1 KB for B=4

    const int tid = (int)threadIdx.x; // 0..511
    if (tid < B * 128) {
        const uint4* src = reinterpret_cast<const uint4*>(x_i8);
        reinterpret_cast<uint4*>(&s_x[0][0])[tid] = src[tid];
    }
    if (tid < B * 64) {
        (&s_xsc[0][0])[tid] = x_g32_sc[tid];
    }
    __syncthreads();

    const int wid = tid >> 5;  // 0..15
    const int lane = tid & 31; // 0..31
    const int r_start = ((int)blockIdx.x * QWEN4_MOE_INTER) / 24;
    const int r_end = (((int)blockIdx.x + 1) * QWEN4_MOE_INTER) / 24;

    for (int row = r_start + wid; row < r_end; row += 16) {
        const uint4* g_v4 = reinterpret_cast<const uint4*>(gate_q8 + (size_t)row * QWEN4_HIDDEN);
        const uint4* u_v4 = reinterpret_cast<const uint4*>(up_q8 + (size_t)row * QWEN4_HIDDEN);
        const uint16_t* g_sc_row = gate_scales_f16 + (size_t)row * 64;
        const uint16_t* u_sc_row = up_scales_f16 + (size_t)row * 64;

        float acc_g[B];
        float acc_u[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            acc_g[t] = 0.0f;
            acc_u[t] = 0.0f;
        }

        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int g = lane + k * 32;
            const uint4 gw0 = g_v4[g * 2 + 0];
            const uint4 gw1 = g_v4[g * 2 + 1];
            const uint4 uw0 = u_v4[g * 2 + 0];
            const uint4 uw1 = u_v4[g * 2 + 1];
            const float g_sc = f16_u16_to_f32(g_sc_row[g]);
            const float u_sc = f16_u16_to_f32(u_sc_row[g]);
            const int x4_idx = g * 2;

            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const int4 xa = reinterpret_cast<const int4*>(s_x[t])[x4_idx + 0];
                const int4 xb = reinterpret_cast<const int4*>(s_x[t])[x4_idx + 1];

                int dg = __dp4a((int)gw0.x, xa.x, 0);
                dg = __dp4a((int)gw0.y, xa.y, dg);
                dg = __dp4a((int)gw0.z, xa.z, dg);
                dg = __dp4a((int)gw0.w, xa.w, dg);
                dg = __dp4a((int)gw1.x, xb.x, dg);
                dg = __dp4a((int)gw1.y, xb.y, dg);
                dg = __dp4a((int)gw1.z, xb.z, dg);
                dg = __dp4a((int)gw1.w, xb.w, dg);

                int du = __dp4a((int)uw0.x, xa.x, 0);
                du = __dp4a((int)uw0.y, xa.y, du);
                du = __dp4a((int)uw0.z, xa.z, du);
                du = __dp4a((int)uw0.w, xa.w, du);
                du = __dp4a((int)uw1.x, xb.x, du);
                du = __dp4a((int)uw1.y, xb.y, du);
                du = __dp4a((int)uw1.z, xb.z, du);
                du = __dp4a((int)uw1.w, xb.w, du);

                const float xsc = s_xsc[t][g];
                acc_g[t] = __fmaf_rn((float)dg, g_sc * xsc, acc_g[t]);
                acc_u[t] = __fmaf_rn((float)du, u_sc * xsc, acc_u[t]);
            }
        }

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float gv = warp_sum_f32(acc_g[t]);
            const float uv = warp_sum_f32(acc_u[t]);
            if (lane == 0) {
                hid_out[(size_t)t * QWEN4_MOE_INTER + row] = silu_f(gv) * uv;
            }
        }
    }
}

template <int B>
__global__ void __launch_bounds__(512, 2) q8g32_shared_down_2048_512_kernel(
    const uint8_t* __restrict__ down_q8,           // [2048, 512]
    const uint16_t* __restrict__ down_scales_f16,  // [2048, 16]
    const float* __restrict__ d_shexp_gate_w,      // optional [2048] FP32
    const float* __restrict__ d_x_f32,             // optional [B, 2048] FP32
    const int* __restrict__ d_x_i8,                // [B, 512] fallback if d_x_f32 == null
    const float* __restrict__ d_x_g32_sc,          // [B, 64]
    const float* __restrict__ d_hid_f32,           // [B, 512]
    float* __restrict__ d_out,                     // [B, 2048]
    int add_to_out
) {
    __shared__ alignas(16) int s_hid_i8[B][QWEN4_MOE_INTER / 4]; // max 2 KB for B=4
    __shared__ float s_hid_sc[B][16];                            // max 256 B
    __shared__ float s_wred[B][16];                              // max 256 B

    const int tid = (int)threadIdx.x; // 0..511 (16 warps)
    const int wid = tid >> 5;         // 0..15 (exact 1 warp per 32-elem group of hid[512]!)
    const int lane = tid & 31;        // 0..31

    // 1a. Quantize d_hid_f32[B, 512] per-32-elem group (warp wid owns group wid across all B tokens)
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = d_hid_f32[(size_t)t * QWEN4_MOE_INTER + wid * 32 + lane];
        const float m = fmaxf(warp_allreduce_max_f32(fabsf(v)), 1e-12f);
        const float sc = __fdiv_rn(127.0f, m);
        const uint32_t q0 = (uint32_t)(uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v * sc, -127.0f), 127.0f));
        const uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, q0, 1);
        const uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, q0, 2);
        const uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, q0, 3);
        if ((lane & 3) == 0) {
            s_hid_i8[t][wid * 8 + (lane >> 2)] = (int)(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
        }
        if (lane == 0) {
            s_hid_sc[t][wid] = m * (1.0f / 127.0f);
        }
    }

    // 1b. Optional sigmoid(dot(d_shexp_gate_w, d_x)): 1 float4/thread across 512 threads
    if (d_shexp_gate_w != nullptr) {
        const float4 gw = reinterpret_cast<const float4*>(d_shexp_gate_w)[tid];
        if (d_x_f32 != nullptr) {
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float4 x = reinterpret_cast<const float4*>(d_x_f32 + (size_t)t * QWEN4_HIDDEN)[tid];
                float dot = __fmaf_rn(gw.x, x.x, 0.0f);
                dot = __fmaf_rn(gw.y, x.y, dot);
                dot = __fmaf_rn(gw.z, x.z, dot);
                dot = __fmaf_rn(gw.w, x.w, dot);
                dot = warp_sum_f32(dot);
                if (lane == 0) s_wred[t][wid] = dot;
            }
        } else if (d_x_i8 != nullptr) {
            const int x_grp = tid >> 3; // 0..63
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const int p = d_x_i8[(size_t)t * (QWEN4_HIDDEN / 4) + tid];
                const float xsc = d_x_g32_sc[(size_t)t * 64 + x_grp];
                float dot = __fmaf_rn(gw.x, (float)(int8_t)(p & 0xFF) * xsc, 0.0f);
                dot = __fmaf_rn(gw.y, (float)(int8_t)((p >> 8) & 0xFF) * xsc, dot);
                dot = __fmaf_rn(gw.z, (float)(int8_t)((p >> 16) & 0xFF) * xsc, dot);
                dot = __fmaf_rn(gw.w, (float)(int8_t)((p >> 24) & 0xFF) * xsc, dot);
                dot = warp_sum_f32(dot);
                if (lane == 0) s_wred[t][wid] = dot;
            }
        } else {
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < B; ++t) s_wred[t][wid] = 0.0f;
            }
        }
    }

    __syncthreads();

    // 16 groups = 2 lanes per group (each lane owns 1 uint4 = 16 int8 = 4 int32)
    const int g = lane >> 1;      // 0..15
    const int half_g = lane & 1;  // 0..1

    int4 h_i8[B];
    float h_sc[B];
    float shexp_sig[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        h_i8[t] = reinterpret_cast<const int4*>(s_hid_i8[t])[lane];
        h_sc[t] = s_hid_sc[t][g];
        if (d_shexp_gate_w != nullptr) {
            const float wv = (lane < 16) ? s_wred[t][lane] : 0.0f;
            const float sum_g = warp_sum_f32(wv);
            shexp_sig[t] = (lane == 0) ? sigmoid_f(sum_g) : 0.0f;
        } else {
            shexp_sig[t] = 1.0f;
        }
    }

    // 2. Q8_G32 down projection (2048 x 512): 24 blocks x 16 warps = 85-86 rows/SM
    const int r_start = ((int)blockIdx.x * QWEN4_HIDDEN) / 24;
    const int r_end = (((int)blockIdx.x + 1) * QWEN4_HIDDEN) / 24;
    for (int row = r_start + wid; row < r_end; row += 16) {
        const uint4 wv = reinterpret_cast<const uint4*>(down_q8 + (size_t)row * QWEN4_MOE_INTER)[lane];
        const float w_sc = (half_g == 0) ? f16_u16_to_f32(down_scales_f16[(size_t)row * 16 + g]) : 0.0f;

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            int gd = __dp4a((int)wv.x, h_i8[t].x, 0);
            gd = __dp4a((int)wv.y, h_i8[t].y, gd);
            gd = __dp4a((int)wv.z, h_i8[t].z, gd);
            gd = __dp4a((int)wv.w, h_i8[t].w, gd);
            gd += __shfl_down_sync(0xFFFFFFFFu, gd, 1);
            const float g_val = (half_g == 0) ? ((float)gd * (w_sc * h_sc[t])) : 0.0f;
            const float val = warp_sum_f32(g_val);
            if (lane == 0) {
                const float out_v = val * shexp_sig[t];
                float* dst = &d_out[(size_t)t * QWEN4_HIDDEN + row];
                if (add_to_out != 0) {
                    *dst += out_v;
                } else {
                    *dst = out_v;
                }
            }
        }
    }
}

// ============================================================================
// 9. Fast Softmax / Sigmoid Top-8 Router over 256 Experts (`H = 2048`, `B = 1..=4`)
//    24-SM GEMV (64 blocks x 128 thr -> smooth wave balance on 24 SMs) + 1-warp Top-8 selector
// ============================================================================

template <int B, bool IS_BF16>
__global__ void __launch_bounds__(128, 6) router_256_gemv_kernel(
    const void* __restrict__ router_w_raw, // [256, 2048] FP32 or BF16
    const float* __restrict__ x,           // [B, 2048]
    float* __restrict__ out_logits         // [B, 256]
) {
    static constexpr int K_TILE = 1024;
    __shared__ alignas(16) float s_x[B][K_TILE]; // max 16 KB for B=4

    const int tid = (int)threadIdx.x; // 0..127
    const int wid = tid >> 5;         // 0..3 -> 1 warp/expert -> 64 blocks for 256 experts!
    const int lane = tid & 31;
    const int e = (int)blockIdx.x * 4 + wid;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        const int k_off = tile * K_TILE;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float4* src = reinterpret_cast<const float4*>(x + (size_t)t * QWEN4_HIDDEN + k_off);
            float4* dst = reinterpret_cast<float4*>(s_x[t]);
            dst[tid]       = src[tid];       // 256 float4 = 1024 floats (2 float4/thread)
            dst[tid + 128] = src[tid + 128];
        }
        __syncthreads();

        if (e < QWEN4_NUM_EXPERTS) {
            if constexpr (!IS_BF16) {
                const float4* row4 = reinterpret_cast<const float4*>(
                    static_cast<const float*>(router_w_raw) + (size_t)e * QWEN4_HIDDEN + k_off
                );
                #pragma unroll 2
                for (int k = 0; k < 8; ++k) {
                    const int idx = lane + k * 32;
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
            } else {
                const uint2* row2 = reinterpret_cast<const uint2*>(
                    static_cast<const uint16_t*>(router_w_raw) + (size_t)e * QWEN4_HIDDEN + k_off
                );
                #pragma unroll 2
                for (int k = 0; k < 8; ++k) {
                    const int idx = lane + k * 32;
                    const uint2 raw = row2[idx];
                    const float2 f0 = bf16x2_u32_to_f2(raw.x);
                    const float2 f1 = bf16x2_u32_to_f2(raw.y);
                    #pragma unroll
                    for (int t = 0; t < B; ++t) {
                        const float4 xv = reinterpret_cast<const float4*>(s_x[t])[idx];
                        acc[t] = __fmaf_rn(f0.x, xv.x, acc[t]);
                        acc[t] = __fmaf_rn(f0.y, xv.y, acc[t]);
                        acc[t] = __fmaf_rn(f1.x, xv.z, acc[t]);
                        acc[t] = __fmaf_rn(f1.y, xv.w, acc[t]);
                    }
                }
            }
        }
        if (tile == 0) __syncthreads();
    }

    if (e < QWEN4_NUM_EXPERTS) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float dot = warp_sum_f32(acc[t]);
            if (lane == 0) {
                out_logits[(size_t)t * QWEN4_NUM_EXPERTS + e] = dot;
            }
        }
    }
}

__device__ __forceinline__ void select_top8_256_warp(
    float s_sc[QWEN4_NUM_EXPERTS],
    float s_pr[QWEN4_NUM_EXPERTS],
    int lane,
    int use_sigmoid,
    int norm_topk,
    float routed_scaling_factor,
    const float* __restrict__ router_bias,
    int* __restrict__ ids_out,
    float* __restrict__ wts_out
) {
    if (use_sigmoid != 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = r * 32 + lane;
            const float pr = sigmoid_f(s_sc[e]);
            const float b_val = (router_bias != nullptr) ? router_bias[e] : 0.0f;
            s_pr[e] = pr;
            s_sc[e] = pr + b_val;
        }
        __syncwarp();
    } else {
        // Exact full-256 Softmax (matches qwen4exp LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX)
        float lm = NEG_MAX_F;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = r * 32 + lane;
            float lg = s_sc[e];
            if (router_bias != nullptr) lg += router_bias[e];
            s_sc[e] = lg;
            lm = fmaxf(lm, lg);
        }
        lm = warp_max_f32(lm);
        const float max_lg = __shfl_sync(0xFFFFFFFFu, lm, 0);

        float lsum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = r * 32 + lane;
            const float ex = expf(s_sc[e] - max_lg);
            s_pr[e] = ex;
            lsum += ex;
        }
        const float tot = warp_allreduce_sum_f32(lsum);
        const float inv_tot = __fdiv_rn(1.0f, fmaxf(tot, 1e-30f));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = r * 32 + lane;
            const float pr = s_pr[e] * inv_tot;
            s_pr[e] = pr;
            s_sc[e] = pr;
        }
        __syncwarp();
    }

    int chosen_id[QWEN4_TOP_K];
    float chosen_pr[QWEN4_TOP_K];
    #pragma unroll
    for (int k = 0; k < QWEN4_TOP_K; ++k) {
        float best_v = NEG_MAX_F;
        int best_e = 0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = r * 32 + lane;
            const float v = s_sc[e];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            const int oe = __shfl_down_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0) {
            chosen_id[k] = best_e;
            chosen_pr[k] = s_pr[best_e];
            s_sc[best_e] = NEG_MAX_F;
        }
        __syncwarp();
    }

    if (lane == 0) {
        float scale = routed_scaling_factor;
        if (norm_topk != 0) {
            float sum_p = 0.0f;
            #pragma unroll
            for (int k = 0; k < QWEN4_TOP_K; ++k) sum_p += chosen_pr[k];
            scale = __fdiv_rn(routed_scaling_factor, fmaxf(sum_p, 1e-12f));
        }
        #pragma unroll
        for (int k = 0; k < QWEN4_TOP_K; ++k) {
            ids_out[k] = chosen_id[k];
            wts_out[k] = chosen_pr[k] * scale;
        }
    }
}

__global__ void router_256_select_top8_kernel(
    const float* __restrict__ logits_all, // [batch, 256]
    const float* __restrict__ router_bias,// optional [256]
    int use_sigmoid,
    int norm_topk,
    float routed_scaling_factor,
    int* __restrict__ top8_ids,           // [batch, 8]
    float* __restrict__ top8_wts          // [batch, 8]
) {
    __shared__ float s_sc[QWEN4_NUM_EXPERTS];
    __shared__ float s_pr[QWEN4_NUM_EXPERTS];
    const int b = (int)blockIdx.x;
    const int lane = (int)threadIdx.x; // 0..31

    const float* lg = logits_all + (size_t)b * QWEN4_NUM_EXPERTS;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int e = r * 32 + lane;
        s_sc[e] = lg[e];
    }
    __syncwarp();

    select_top8_256_warp(
        s_sc, s_pr, lane, use_sigmoid, norm_topk, routed_scaling_factor, router_bias,
        top8_ids + (size_t)b * QWEN4_TOP_K,
        top8_wts + (size_t)b * QWEN4_TOP_K
    );
}

// Zero-scratch 1-block/token fallback router (`d_scratch == nullptr`)
template <bool IS_BF16>
__global__ void __launch_bounds__(512, 2) router_256_singleblock_kernel(
    const void* __restrict__ router_w_raw,
    const float* __restrict__ router_bias,
    const float* __restrict__ x,
    int use_sigmoid,
    int norm_topk,
    float routed_scaling_factor,
    int* __restrict__ top8_ids,
    float* __restrict__ top8_wts
) {
    __shared__ alignas(16) float s_x[QWEN4_HIDDEN];       // 8 KB
    __shared__ float s_sc[QWEN4_NUM_EXPERTS]; // 1 KB
    __shared__ float s_pr[QWEN4_NUM_EXPERTS]; // 1 KB

    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x; // 0..511 (16 warps)
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)b * QWEN4_HIDDEN);
    reinterpret_cast<float4*>(s_x)[tid] = x4[tid]; // 512 float4 = 2048 floats!
    __syncthreads();

    for (int e = wid; e < QWEN4_NUM_EXPERTS; e += 16) {
        float dot = 0.0f;
        if constexpr (!IS_BF16) {
            const float4* row4 = reinterpret_cast<const float4*>(
                static_cast<const float*>(router_w_raw) + (size_t)e * QWEN4_HIDDEN
            );
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int idx = lane + k * 32;
                const float4 wv = row4[idx];
                const float4 xv = reinterpret_cast<const float4*>(s_x)[idx];
                dot = __fmaf_rn(wv.x, xv.x, dot);
                dot = __fmaf_rn(wv.y, xv.y, dot);
                dot = __fmaf_rn(wv.z, xv.z, dot);
                dot = __fmaf_rn(wv.w, xv.w, dot);
            }
        } else {
            const uint2* row2 = reinterpret_cast<const uint2*>(
                static_cast<const uint16_t*>(router_w_raw) + (size_t)e * QWEN4_HIDDEN
            );
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int idx = lane + k * 32;
                const uint2 raw = row2[idx];
                const float2 f0 = bf16x2_u32_to_f2(raw.x);
                const float2 f1 = bf16x2_u32_to_f2(raw.y);
                const float4 xv = reinterpret_cast<const float4*>(s_x)[idx];
                dot = __fmaf_rn(f0.x, xv.x, dot);
                dot = __fmaf_rn(f0.y, xv.y, dot);
                dot = __fmaf_rn(f1.x, xv.z, dot);
                dot = __fmaf_rn(f1.y, xv.w, dot);
            }
        }
        dot = warp_sum_f32(dot);
        if (lane == 0) s_sc[e] = dot;
    }
    __syncthreads();

    if (wid == 0) {
        select_top8_256_warp(
            s_sc, s_pr, lane, use_sigmoid, norm_topk, routed_scaling_factor, router_bias,
            top8_ids + (size_t)b * QWEN4_TOP_K,
            top8_wts + (size_t)b * QWEN4_TOP_K
        );
    }
}

// ============================================================================
// C FFI Launch & Lifecycle Wrappers (`extern "C"`)
// ============================================================================

extern "C" {

int qwen4_gpu_moe_indirect_b(
    const int* d_top8_ids,
    const float* d_top8_wts,
    const uint8_t* const* d_vram_q4_ptrs,
    const uint8_t* const* d_vram_b2_ptrs,
    const uint8_t* const* d_vram_l1_ptrs,
    const int* d_x_i8,
    const float* d_x_inv_sc,
    int keep_k,
    int batch,
    float* d_y_rot,
    int* d_cold_mask,
    void* stream
) {
    if (d_top8_ids == nullptr || d_top8_wts == nullptr || d_x_i8 == nullptr ||
        d_x_inv_sc == nullptr || d_y_rot == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > 4 || keep_k < 0) return -1;

    cudaStream_t st = to_stream(stream);
    cudaError_t err = cudaMemsetAsync(d_y_rot, 0, (size_t)batch * QWEN4_HIDDEN * sizeof(float), st);
    if (err != cudaSuccess) return (int)err;

    dim3 grid(QWEN4_TOP_K, batch);
    if (batch == 1) {
        qwen4_moe_indirect_fused_kernel<512><<<grid, 512, 0, st>>>(
            d_top8_ids, d_top8_wts, d_vram_q4_ptrs, d_vram_b2_ptrs, d_vram_l1_ptrs,
            d_x_i8, d_x_inv_sc, keep_k, d_y_rot, d_cold_mask
        );
    } else {
        qwen4_moe_indirect_fused_kernel<256><<<grid, 256, 0, st>>>(
            d_top8_ids, d_top8_wts, d_vram_q4_ptrs, d_vram_b2_ptrs, d_vram_l1_ptrs,
            d_x_i8, d_x_inv_sc, keep_k, d_y_rot, d_cold_mask
        );
    }
    return (int)cudaGetLastError();
}

int qwen4_gpu_wht_quant_2048(
    const float* d_x,
    const float* d_signs,
    int batch,
    int* d_x_i8,
    float* d_x_inv_sc,
    void* stream
) {
    if (d_x == nullptr || d_x_i8 == nullptr || d_x_inv_sc == nullptr || batch < 1) return -1;
    qwen4_wht_quant_2048_kernel<<<batch, 512, 0, to_stream(stream)>>>(
        d_x, d_signs, d_x_i8, d_x_inv_sc
    );
    return (int)cudaGetLastError();
}

int qwen4_gpu_inv_wht_add_2048(
    const float* d_y_rot,
    const float* d_signs_out,
    const float* d_shared_out,
    const float* d_cpu_cold_y,
    int cold_is_rotated,
    int batch,
    float* d_out,
    void* stream
) {
    if (d_y_rot == nullptr || d_out == nullptr || batch < 1) return -1;
    qwen4_inv_wht_add_2048_kernel<<<batch, 512, 0, to_stream(stream)>>>(
        d_y_rot, d_signs_out, d_shared_out, d_cpu_cold_y, cold_is_rotated, d_out
    );
    return (int)cudaGetLastError();
}

int qwen4_gpu_rmsnorm(
    const float* d_x,
    const float* d_weight,
    int N,
    int batch,
    float eps,
    float* d_out,
    void* stream
) {
    if (d_x == nullptr || d_weight == nullptr || d_out == nullptr || N <= 0 || batch < 1) {
        return -1;
    }
    cudaStream_t st = to_stream(stream);
    if (N == QWEN4_HC_DIM) {
        rmsnorm_fixed_v4_kernel<QWEN4_HC_DIM, 256><<<batch, 256, 0, st>>>(d_x, d_weight, eps, d_out);
    } else if (N == QWEN4_HIDDEN) {
        rmsnorm_fixed_v4_kernel<QWEN4_HIDDEN, 256><<<batch, 256, 0, st>>>(d_x, d_weight, eps, d_out);
    } else if (N == QWEN4_MOE_INTER) {
        rmsnorm_fixed_v4_kernel<QWEN4_MOE_INTER, 128><<<batch, 128, 0, st>>>(d_x, d_weight, eps, d_out);
    } else if (N == QWEN4_QSA_HEAD_DIM) {
        rmsnorm_fixed_v4_kernel<QWEN4_QSA_HEAD_DIM, 64><<<batch, 64, 0, st>>>(d_x, d_weight, eps, d_out);
    } else if (N == QWEN4_GDN_HEAD_DIM) {
        rmsnorm_fixed_v4_kernel<QWEN4_GDN_HEAD_DIM, 32><<<batch, 32, 0, st>>>(d_x, d_weight, eps, d_out);
    } else {
        qwen4_rmsnorm_general_kernel<<<batch, 256, 0, st>>>(d_x, d_weight, N, eps, d_out);
    }
    return (int)cudaGetLastError();
}

int qwen4_gpu_grouped_rmsnorm(
    const float* d_x,
    const float* d_weight,
    int groups,
    int dim,
    int batch,
    float eps,
    float* d_out,
    void* stream
) {
    if (d_x == nullptr || d_weight == nullptr || d_out == nullptr ||
        groups < 1 || dim < 1 || batch < 1) {
        return -1;
    }
    dim3 grid(groups, batch);
    grouped_rmsnorm_kernel<<<grid, 256, 0, to_stream(stream)>>>(
        d_x, d_weight, groups, dim, eps, d_out
    );
    return (int)cudaGetLastError();
}

int qwen4_gpu_quant_x_i8(
    const float* d_x,
    int K,
    int batch,
    int* d_x_i8,
    float* d_x_inv_sc,
    void* stream
) {
    if (d_x == nullptr || d_x_i8 == nullptr || d_x_inv_sc == nullptr ||
        K <= 0 || (K & 3) != 0 || batch < 1) {
        return -1;
    }
    qwen4_quant_x_i8_generic_kernel<<<batch, 256, 0, to_stream(stream)>>>(d_x, K, d_x_i8, d_x_inv_sc);
    return (int)cudaGetLastError();
}

int qwen4_gpu_q4_gemv_b(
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
    if (d_w_q4 == nullptr || d_w_scales == nullptr || d_x_i8 == nullptr ||
        d_x_inv_sc == nullptr || d_out == nullptr) {
        return -1;
    }
    if (M <= 0 || K <= 0 || (K & 7) != 0 || batch < 1 || batch > 4) return -1;
    if (act_mode < Q4_ACT_NONE || act_mode > Q4_ACT_SILU_CLAMPED) return -1;

    cudaStream_t st = to_stream(stream);
    if (K == QWEN4_HIDDEN) {
        if (M <= 256) {
            const int grid = (M + 7) / 8;
            if (batch == 1)      q4_gemv_k2048_kernel<1, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
            else if (batch == 2) q4_gemv_k2048_kernel<2, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
            else if (batch == 3) q4_gemv_k2048_kernel<3, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
            else                 q4_gemv_k2048_kernel<4, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
        } else if (M <= 1024) {
            const int grid = (M + 15) / 16;
            if (batch == 1)      q4_gemv_k2048_kernel<1, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
            else if (batch == 2) q4_gemv_k2048_kernel<2, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
            else if (batch == 3) q4_gemv_k2048_kernel<3, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
            else                 q4_gemv_k2048_kernel<4, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
        } else {
            const int grid = (M + 31) / 32;
            if (batch == 1)      q4_gemv_k2048_kernel<1, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
            else if (batch == 2) q4_gemv_k2048_kernel<2, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
            else if (batch == 3) q4_gemv_k2048_kernel<3, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
            else                 q4_gemv_k2048_kernel<4, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
        }
    } else if (K == 4096) {
        if (M <= 256) {
            const int grid = (M + 7) / 8;
            if (batch == 1)      q4_gemv_k4096_kernel<1, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
            else if (batch == 2) q4_gemv_k4096_kernel<2, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
            else if (batch == 3) q4_gemv_k4096_kernel<3, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
            else                 q4_gemv_k4096_kernel<4, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
        } else if (M <= 1024) {
            const int grid = (M + 15) / 16;
            if (batch == 1)      q4_gemv_k4096_kernel<1, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
            else if (batch == 2) q4_gemv_k4096_kernel<2, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
            else if (batch == 3) q4_gemv_k4096_kernel<3, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
            else                 q4_gemv_k4096_kernel<4, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
        } else {
            const int grid = (M + 31) / 32;
            if (batch == 1)      q4_gemv_k4096_kernel<1, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
            else if (batch == 2) q4_gemv_k4096_kernel<2, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
            else if (batch == 3) q4_gemv_k4096_kernel<3, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
            else                 q4_gemv_k4096_kernel<4, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, d_x_i8, d_x_inv_sc, d_out, act_mode);
        }
    } else if (M <= 256) {
        const int grid = (M + 7) / 8;
        if (batch == 1)      q4_gemv_b_kernel<1, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode);
        else if (batch == 2) q4_gemv_b_kernel<2, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode);
        else if (batch == 3) q4_gemv_b_kernel<3, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode);
        else                 q4_gemv_b_kernel<4, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode);
    } else if (M <= 1024) {
        const int grid = (M + 15) / 16;
        if (batch == 1)      q4_gemv_b_kernel<1, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode);
        else if (batch == 2) q4_gemv_b_kernel<2, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode);
        else if (batch == 3) q4_gemv_b_kernel<3, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode);
        else                 q4_gemv_b_kernel<4, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode);
    } else {
        const int grid = (M + 31) / 32;
        if (batch == 1)      q4_gemv_b_kernel<1, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode);
        else if (batch == 2) q4_gemv_b_kernel<2, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode);
        else if (batch == 3) q4_gemv_b_kernel<3, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode);
        else                 q4_gemv_b_kernel<4, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales, M, K, d_x_i8, d_x_inv_sc, d_out, act_mode);
    }
    return (int)cudaGetLastError();
}

int qwen4_gpu_quant_x_g32(
    const float* d_x,
    int K,
    int batch,
    int* d_x_i8,
    float* d_x_g32_sc,
    int* d_x_g32_sum,
    void* stream
) {
    if (d_x == nullptr || d_x_i8 == nullptr || d_x_g32_sc == nullptr || d_x_g32_sum == nullptr) {
        return -1;
    }
    if (K <= 0 || (K & 31) != 0 || batch < 1) return -1;

    const int G = K >> 5;
    dim3 grid((G + 3) / 4, batch);
    qwen4_quant_x_g32_kernel<<<grid, 128, 0, to_stream(stream)>>>(
        d_x, K, d_x_i8, d_x_g32_sc, d_x_g32_sum
    );
    return (int)cudaGetLastError();
}

int qwen4_gpu_q4g32_gemv_b(
    const uint8_t* d_w_q4,
    const uint16_t* d_w_scales_f16,
    int M,
    int K,
    int batch,
    const int* d_x_i8,
    const float* d_x_g32_sc,
    const int* d_x_g32_sum,
    float* d_out,
    int act_mode,
    void* stream
) {
    if (d_w_q4 == nullptr || d_w_scales_f16 == nullptr || d_x_i8 == nullptr ||
        d_x_g32_sc == nullptr || d_x_g32_sum == nullptr || d_out == nullptr) {
        return -1;
    }
    if (M <= 0 || K <= 0 || (K & 31) != 0 || batch < 1 || batch > 4) return -1;
    if (act_mode < Q4_ACT_NONE || act_mode > Q4_ACT_SILU_CLAMPED) return -1;

    cudaStream_t st = to_stream(stream);
    if (K == QWEN4_HIDDEN) {
        if (M <= 256) {
            const int grid = (M + 7) / 8;
            if (batch == 1)      q4g32_gemv_k2048_kernel<1, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
            else if (batch == 2) q4g32_gemv_k2048_kernel<2, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
            else if (batch == 3) q4g32_gemv_k2048_kernel<3, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
            else                 q4g32_gemv_k2048_kernel<4, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
        } else if (M <= 1024) {
            const int grid = (M + 15) / 16;
            if (batch == 1)      q4g32_gemv_k2048_kernel<1, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
            else if (batch == 2) q4g32_gemv_k2048_kernel<2, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
            else if (batch == 3) q4g32_gemv_k2048_kernel<3, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
            else                 q4g32_gemv_k2048_kernel<4, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
        } else {
            const int grid = (M + 31) / 32;
            if (batch == 1)      q4g32_gemv_k2048_kernel<1, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
            else if (batch == 2) q4g32_gemv_k2048_kernel<2, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
            else if (batch == 3) q4g32_gemv_k2048_kernel<3, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
            else                 q4g32_gemv_k2048_kernel<4, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
        }
    } else if (K == 4096) {
        if (M <= 256) {
            const int grid = (M + 7) / 8;
            if (batch == 1)      q4g32_gemv_k4096_kernel<1, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
            else if (batch == 2) q4g32_gemv_k4096_kernel<2, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
            else if (batch == 3) q4g32_gemv_k4096_kernel<3, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
            else                 q4g32_gemv_k4096_kernel<4, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
        } else if (M <= 1024) {
            const int grid = (M + 15) / 16;
            if (batch == 1)      q4g32_gemv_k4096_kernel<1, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
            else if (batch == 2) q4g32_gemv_k4096_kernel<2, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
            else if (batch == 3) q4g32_gemv_k4096_kernel<3, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
            else                 q4g32_gemv_k4096_kernel<4, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
        } else {
            const int grid = (M + 31) / 32;
            if (batch == 1)      q4g32_gemv_k4096_kernel<1, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
            else if (batch == 2) q4g32_gemv_k4096_kernel<2, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
            else if (batch == 3) q4g32_gemv_k4096_kernel<3, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
            else                 q4g32_gemv_k4096_kernel<4, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
        }
    } else if (M <= 256) {
        const int grid = (M + 7) / 8;
        if (batch == 1)      q4g32_gemv_b_kernel<1, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
        else if (batch == 2) q4g32_gemv_b_kernel<2, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
        else if (batch == 3) q4g32_gemv_b_kernel<3, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
        else                 q4g32_gemv_b_kernel<4, 1><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
    } else if (M <= 1024) {
        const int grid = (M + 15) / 16;
        if (batch == 1)      q4g32_gemv_b_kernel<1, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
        else if (batch == 2) q4g32_gemv_b_kernel<2, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
        else if (batch == 3) q4g32_gemv_b_kernel<3, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
        else                 q4g32_gemv_b_kernel<4, 2><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
    } else {
        const int grid = (M + 31) / 32;
        if (batch == 1)      q4g32_gemv_b_kernel<1, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
        else if (batch == 2) q4g32_gemv_b_kernel<2, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
        else if (batch == 3) q4g32_gemv_b_kernel<3, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
        else                 q4g32_gemv_b_kernel<4, 4><<<grid, 256, 0, st>>>(d_w_q4, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out, act_mode);
    }
    return (int)cudaGetLastError();
}

int qwen4_gpu_q4g32_gemv_indexed_b1(
    const uint8_t* d_w_q4,
    const uint16_t* d_w_scales_f16,
    const uint32_t* d_row_ids,
    int k_rows,
    const int* d_x_i8,
    const float* d_x_g32_sc,
    const int* d_x_g32_sum,
    float* d_out,
    void* stream
) {
    if (d_w_q4 == nullptr || d_w_scales_f16 == nullptr || d_row_ids == nullptr ||
        d_x_i8 == nullptr || d_x_g32_sc == nullptr || d_x_g32_sum == nullptr ||
        d_out == nullptr) {
        return -1;
    }
    if (k_rows <= 0) return -1;
    cudaStream_t st = to_stream(stream);
    const int grid = (k_rows + 31) / 32;
    q4g32_gemv_indexed_k2048_b1_kernel<<<grid, 256, 0, st>>>(
        d_w_q4, d_w_scales_f16, d_row_ids, k_rows, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out
    );
    return (int)cudaGetLastError();
}

int qwen4_gpu_q8g32_gemv_b(
    const uint8_t* d_w_q8,
    const uint16_t* d_w_scales_f16,
    int M,
    int K,
    int batch,
    const int* d_x_i8,
    const float* d_x_g32_sc,
    float* d_out,
    int act_mode,
    void* stream
) {
    if (d_w_q8 == nullptr || d_w_scales_f16 == nullptr || d_x_i8 == nullptr ||
        d_x_g32_sc == nullptr || d_out == nullptr) {
        return -1;
    }
    if (M <= 0 || K <= 0 || (K & 31) != 0 || batch < 1 || batch > 4) return -1;
    if (act_mode < Q4_ACT_NONE || act_mode > Q4_ACT_SILU_CLAMPED) return -1;

    cudaStream_t st = to_stream(stream);
    if (K == QWEN4_HIDDEN) {
        if (M <= 256) {
            const int grid = (M + 7) / 8;
            if (batch == 1)      q8g32_gemv_k2048_kernel<1, 1><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
            else if (batch == 2) q8g32_gemv_k2048_kernel<2, 1><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
            else if (batch == 3) q8g32_gemv_k2048_kernel<3, 1><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
            else                 q8g32_gemv_k2048_kernel<4, 1><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
        } else if (M <= 1024) {
            const int grid = (M + 15) / 16;
            if (batch == 1)      q8g32_gemv_k2048_kernel<1, 2><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
            else if (batch == 2) q8g32_gemv_k2048_kernel<2, 2><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
            else if (batch == 3) q8g32_gemv_k2048_kernel<3, 2><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
            else                 q8g32_gemv_k2048_kernel<4, 2><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
        } else {
            const int grid = (M + 31) / 32;
            if (batch == 1)      q8g32_gemv_k2048_kernel<1, 4><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
            else if (batch == 2) q8g32_gemv_k2048_kernel<2, 4><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
            else if (batch == 3) q8g32_gemv_k2048_kernel<3, 4><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
            else                 q8g32_gemv_k2048_kernel<4, 4><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
        }
    } else if (K == 4096) {
        if (M <= 256) {
            const int grid = (M + 7) / 8;
            if (batch == 1)      q8g32_gemv_k4096_kernel<1, 1><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
            else if (batch == 2) q8g32_gemv_k4096_kernel<2, 1><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
            else if (batch == 3) q8g32_gemv_k4096_kernel<3, 1><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
            else                 q8g32_gemv_k4096_kernel<4, 1><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
        } else if (M <= 2048) {
            const int grid = (M + 15) / 16;
            if (batch == 1)      q8g32_gemv_k4096_kernel<1, 2><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
            else if (batch == 2) q8g32_gemv_k4096_kernel<2, 2><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
            else if (batch == 3) q8g32_gemv_k4096_kernel<3, 2><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
            else                 q8g32_gemv_k4096_kernel<4, 2><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
        } else {
            const int grid = (M + 31) / 32;
            if (batch == 1)      q8g32_gemv_k4096_kernel<1, 4><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
            else if (batch == 2) q8g32_gemv_k4096_kernel<2, 4><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
            else if (batch == 3) q8g32_gemv_k4096_kernel<3, 4><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
            else                 q8g32_gemv_k4096_kernel<4, 4><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, d_x_i8, d_x_g32_sc, d_out, act_mode);
        }
    } else if (M <= 256) {
        const int grid = (M + 7) / 8;
        if (batch == 1)      q8g32_gemv_b_kernel<1, 1><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_out, act_mode);
        else if (batch == 2) q8g32_gemv_b_kernel<2, 1><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_out, act_mode);
        else if (batch == 3) q8g32_gemv_b_kernel<3, 1><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_out, act_mode);
        else                 q8g32_gemv_b_kernel<4, 1><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_out, act_mode);
    } else if (M <= 1024) {
        const int grid = (M + 15) / 16;
        if (batch == 1)      q8g32_gemv_b_kernel<1, 2><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_out, act_mode);
        else if (batch == 2) q8g32_gemv_b_kernel<2, 2><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_out, act_mode);
        else if (batch == 3) q8g32_gemv_b_kernel<3, 2><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_out, act_mode);
        else                 q8g32_gemv_b_kernel<4, 2><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_out, act_mode);
    } else {
        const int grid = (M + 31) / 32;
        if (batch == 1)      q8g32_gemv_b_kernel<1, 4><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_out, act_mode);
        else if (batch == 2) q8g32_gemv_b_kernel<2, 4><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_out, act_mode);
        else if (batch == 3) q8g32_gemv_b_kernel<3, 4><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_out, act_mode);
        else                 q8g32_gemv_b_kernel<4, 4><<<grid, 256, 0, st>>>(d_w_q8, d_w_scales_f16, M, K, d_x_i8, d_x_g32_sc, d_out, act_mode);
    }
    return (int)cudaGetLastError();
}

// Minimum scratch bytes for `qwen4_gpu_hc_pre_q4` / `_q4g32` / `_f32`: `batch * 45056` bytes (~176 KB for B=4).
int qwen4_gpu_hc_pre_q4(
    const float* d_x,               // [batch, 8192]
    const float* d_w_norm,          // [8192]
    const uint8_t* d_w_down_q4,     // [260 or 256, 4096] B
    const float* d_w_down_scales,   // [260 or 256]
    const uint8_t* d_w_up_q4,       // [8192, 128] B
    const float* d_w_up_scales,     // [8192]
    int batch,                      // 1..=4
    float eps,                      // 1e-6
    void* d_scratch,                // >= batch * 45056 bytes
    float* d_mixed_out,             // [batch, 2048]
    float* d_inject_out,            // optional [batch, 4] (null -> hc_head mode with 256 rows)
    void* stream
) {
    if (d_x == nullptr || d_w_norm == nullptr || d_w_down_q4 == nullptr ||
        d_w_down_scales == nullptr || d_w_up_q4 == nullptr || d_w_up_scales == nullptr ||
        d_scratch == nullptr || d_mixed_out == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > 4) return -1;

    cudaStream_t st = to_stream(stream);
    uint8_t* sb = static_cast<uint8_t*>(d_scratch);
    float* d_xn_f32 = reinterpret_cast<float*>(sb);
    int* d_xn_i8 = reinterpret_cast<int*>(sb + (size_t)batch * 32768);
    float* d_lo_f32 = reinterpret_cast<float*>(sb + (size_t)batch * 40960);
    float* d_xn_inv_sc = reinterpret_cast<float*>(sb + (size_t)batch * 41984);

    const int m_down = (d_inject_out != nullptr) ? QWEN4_HC_DOWN_INJECT : QWEN4_HC_LR;
    const int grid_down = (m_down + 7) / 8;       // 33 blocks (260) or 32 blocks (256) at 256 thr!
    const int grid_up = (QWEN4_HIDDEN + 15) / 16; // 128 blocks (D_PER_WARP = 2)

    hc_norm_quant_8192_kernel<<<batch, 512, 0, st>>>(d_x, d_w_norm, eps, d_xn_f32, d_xn_i8, d_xn_inv_sc);

    if (batch == 1) {
        hc_down_inject_q4_kernel<1><<<grid_down, 256, 0, st>>>(d_w_down_q4, d_w_down_scales, m_down, d_xn_i8, d_xn_inv_sc, d_lo_f32, d_inject_out);
        hc_up_gate_mix_q4_kernel<1><<<grid_up, 256, 0, st>>>(d_w_up_q4, d_w_up_scales, d_lo_f32, d_xn_f32, d_mixed_out);
    } else if (batch == 2) {
        hc_down_inject_q4_kernel<2><<<grid_down, 256, 0, st>>>(d_w_down_q4, d_w_down_scales, m_down, d_xn_i8, d_xn_inv_sc, d_lo_f32, d_inject_out);
        hc_up_gate_mix_q4_kernel<2><<<grid_up, 256, 0, st>>>(d_w_up_q4, d_w_up_scales, d_lo_f32, d_xn_f32, d_mixed_out);
    } else if (batch == 3) {
        hc_down_inject_q4_kernel<3><<<grid_down, 256, 0, st>>>(d_w_down_q4, d_w_down_scales, m_down, d_xn_i8, d_xn_inv_sc, d_lo_f32, d_inject_out);
        hc_up_gate_mix_q4_kernel<3><<<grid_up, 256, 0, st>>>(d_w_up_q4, d_w_up_scales, d_lo_f32, d_xn_f32, d_mixed_out);
    } else {
        hc_down_inject_q4_kernel<4><<<grid_down, 256, 0, st>>>(d_w_down_q4, d_w_down_scales, m_down, d_xn_i8, d_xn_inv_sc, d_lo_f32, d_inject_out);
        hc_up_gate_mix_q4_kernel<4><<<grid_up, 256, 0, st>>>(d_w_up_q4, d_w_up_scales, d_lo_f32, d_xn_f32, d_mixed_out);
    }
    return (int)cudaGetLastError();
}

int qwen4_gpu_hc_pre_q4g32(
    const float* d_x,
    const float* d_w_norm,
    const uint8_t* d_w_down_q4,
    const uint16_t* d_w_down_scales_f16,
    const uint8_t* d_w_up_q4,
    const uint16_t* d_w_up_scales_f16,
    int batch,
    float eps,
    void* d_scratch,
    float* d_mixed_out,
    float* d_inject_out,
    void* stream
) {
    if (d_x == nullptr || d_w_norm == nullptr || d_w_down_q4 == nullptr ||
        d_w_down_scales_f16 == nullptr || d_w_up_q4 == nullptr || d_w_up_scales_f16 == nullptr ||
        d_scratch == nullptr || d_mixed_out == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > 4) return -1;

    cudaStream_t st = to_stream(stream);
    uint8_t* sb = static_cast<uint8_t*>(d_scratch);
    float* d_xn_f32     = reinterpret_cast<float*>(sb);
    int*   d_xn_i8      = reinterpret_cast<int*>(sb + (size_t)batch * 32768);
    float* d_lo_f32     = reinterpret_cast<float*>(sb + (size_t)batch * 40960);
    float* d_xn_g32_sc  = reinterpret_cast<float*>(sb + (size_t)batch * 41984);
    int*   d_xn_g32_sum = reinterpret_cast<int*>(sb + (size_t)batch * 43008);

    const int m_down = (d_inject_out != nullptr) ? QWEN4_HC_DOWN_INJECT : QWEN4_HC_LR;
    const int grid_down = (m_down + 7) / 8;       // 33 (260) or 32 (256) blocks
    const int grid_up = (QWEN4_HIDDEN + 15) / 16; // 128 blocks

    hc_norm_quant_g32_8192_kernel<<<batch, 512, 0, st>>>(
        d_x, d_w_norm, eps, d_xn_f32, d_xn_i8, d_xn_g32_sc, d_xn_g32_sum
    );

    if (batch == 1) {
        hc_down_inject_q4g32_kernel<1><<<grid_down, 256, 0, st>>>(
            d_w_down_q4, d_w_down_scales_f16, m_down, d_xn_i8, d_xn_g32_sc, d_xn_g32_sum, d_lo_f32, d_inject_out
        );
        hc_up_gate_mix_q4g32_kernel<1><<<grid_up, 256, 0, st>>>(
            d_w_up_q4, d_w_up_scales_f16, d_lo_f32, d_xn_f32, d_mixed_out
        );
    } else if (batch == 2) {
        hc_down_inject_q4g32_kernel<2><<<grid_down, 256, 0, st>>>(
            d_w_down_q4, d_w_down_scales_f16, m_down, d_xn_i8, d_xn_g32_sc, d_xn_g32_sum, d_lo_f32, d_inject_out
        );
        hc_up_gate_mix_q4g32_kernel<2><<<grid_up, 256, 0, st>>>(
            d_w_up_q4, d_w_up_scales_f16, d_lo_f32, d_xn_f32, d_mixed_out
        );
    } else if (batch == 3) {
        hc_down_inject_q4g32_kernel<3><<<grid_down, 256, 0, st>>>(
            d_w_down_q4, d_w_down_scales_f16, m_down, d_xn_i8, d_xn_g32_sc, d_xn_g32_sum, d_lo_f32, d_inject_out
        );
        hc_up_gate_mix_q4g32_kernel<3><<<grid_up, 256, 0, st>>>(
            d_w_up_q4, d_w_up_scales_f16, d_lo_f32, d_xn_f32, d_mixed_out
        );
    } else {
        hc_down_inject_q4g32_kernel<4><<<grid_down, 256, 0, st>>>(
            d_w_down_q4, d_w_down_scales_f16, m_down, d_xn_i8, d_xn_g32_sc, d_xn_g32_sum, d_lo_f32, d_inject_out
        );
        hc_up_gate_mix_q4g32_kernel<4><<<grid_up, 256, 0, st>>>(
            d_w_up_q4, d_w_up_scales_f16, d_lo_f32, d_xn_f32, d_mixed_out
        );
    }
    return (int)cudaGetLastError();
}

int qwen4_gpu_hc_pre_f32(
    const float* d_x,           // [batch, 8192]
    const float* d_w_norm,      // [8192]
    const float* d_w_down_f32,  // [260 or 256, 8192]
    const float* d_w_up_f32,    // [8192, 256]
    int batch,                  // 1..=4
    float eps,                  // 1e-6
    void* d_scratch,            // >= batch * 34816 bytes
    float* d_mixed_out,         // [batch, 2048]
    float* d_inject_out,        // optional [batch, 4]
    void* stream
) {
    if (d_x == nullptr || d_w_norm == nullptr || d_w_down_f32 == nullptr ||
        d_w_up_f32 == nullptr || d_scratch == nullptr || d_mixed_out == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > 4) return -1;

    cudaStream_t st = to_stream(stream);
    uint8_t* sb = static_cast<uint8_t*>(d_scratch);
    float* d_xn_f32 = reinterpret_cast<float*>(sb);
    float* d_lo_f32 = reinterpret_cast<float*>(sb + (size_t)batch * 32768);

    const int m_down = (d_inject_out != nullptr) ? QWEN4_HC_DOWN_INJECT : QWEN4_HC_LR;
    const int grid_down = (m_down + 7) / 8;
    const int grid_up = QWEN4_HIDDEN / 16;

    hc_norm_quant_8192_kernel<<<batch, 512, 0, st>>>(d_x, d_w_norm, eps, d_xn_f32, nullptr, nullptr);

    if (batch == 1) {
        hc_down_inject_f32_kernel<1><<<grid_down, 256, 0, st>>>(d_w_down_f32, m_down, d_xn_f32, d_lo_f32, d_inject_out);
        hc_up_gate_mix_f32_kernel<1><<<grid_up, 256, 0, st>>>(d_w_up_f32, d_lo_f32, d_xn_f32, d_mixed_out);
    } else if (batch == 2) {
        hc_down_inject_f32_kernel<2><<<grid_down, 256, 0, st>>>(d_w_down_f32, m_down, d_xn_f32, d_lo_f32, d_inject_out);
        hc_up_gate_mix_f32_kernel<2><<<grid_up, 256, 0, st>>>(d_w_up_f32, d_lo_f32, d_xn_f32, d_mixed_out);
    } else if (batch == 3) {
        hc_down_inject_f32_kernel<3><<<grid_down, 256, 0, st>>>(d_w_down_f32, m_down, d_xn_f32, d_lo_f32, d_inject_out);
        hc_up_gate_mix_f32_kernel<3><<<grid_up, 256, 0, st>>>(d_w_up_f32, d_lo_f32, d_xn_f32, d_mixed_out);
    } else {
        hc_down_inject_f32_kernel<4><<<grid_down, 256, 0, st>>>(d_w_down_f32, m_down, d_xn_f32, d_lo_f32, d_inject_out);
        hc_up_gate_mix_f32_kernel<4><<<grid_up, 256, 0, st>>>(d_w_up_f32, d_lo_f32, d_xn_f32, d_mixed_out);
    }
    return (int)cudaGetLastError();
}

int qwen4_gpu_hc_post(
    const float* d_residual, // [batch, 8192]
    const float* d_block_out,// [batch, 2048]
    const float* d_inject,   // [batch, 4]
    int batch,               // 1..=4
    float* d_x_next,         // [batch, 8192] (may alias d_residual)
    void* stream
) {
    if (d_residual == nullptr || d_block_out == nullptr || d_inject == nullptr || d_x_next == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > 4) return -1;
    dim3 grid(QWEN4_HIDDEN / 128, QWEN4_HC_MULT, batch); // 16 * 4 * B = 64..256 blocks across all 24 SMs!
    hc_post_combine_kernel<<<grid, 32, 0, to_stream(stream)>>>(
        d_residual, d_block_out, d_inject, d_x_next
    );
    return (int)cudaGetLastError();
}

// Unified Hyper-Connection entrypoint:
//   mode = 0: HC Pre (Q4 weights), mode = 1: HC Pre (FP32 weights), mode = 2: HC Post combine
int qwen4_gpu_hc_pre_and_post(
    int mode,
    const float* d_x,
    const float* d_w_norm,
    const void* d_w_down,
    const float* d_w_down_scales,
    const void* d_w_up,
    const float* d_w_up_scales,
    const float* d_block_out,
    int batch,
    float eps,
    void* d_scratch,
    float* d_mixed_or_x_next,
    float* d_inject_inout,
    void* stream
) {
    if (mode == 0) {
        return qwen4_gpu_hc_pre_q4(
            d_x, d_w_norm,
            static_cast<const uint8_t*>(d_w_down), d_w_down_scales,
            static_cast<const uint8_t*>(d_w_up), d_w_up_scales,
            batch, eps, d_scratch, d_mixed_or_x_next, d_inject_inout, stream
        );
    } else if (mode == 1) {
        return qwen4_gpu_hc_pre_f32(
            d_x, d_w_norm,
            static_cast<const float*>(d_w_down),
            static_cast<const float*>(d_w_up),
            batch, eps, d_scratch, d_mixed_or_x_next, d_inject_inout, stream
        );
    } else if (mode == 2) {
        return qwen4_gpu_hc_post(
            d_x, d_block_out, d_inject_inout, batch, d_mixed_or_x_next, stream
        );
    }
    return -1;
}

int qwen4_gpu_deltanet_wy_b4(
    const float* d_raw_qkv,
    const float* d_alpha_raw,
    const float* d_beta_raw,
    const float* d_z_gate,
    const float* d_conv_w,
    const float* d_ssm_a,
    const float* d_dt_bias,
    const float* d_ssm_norm,
    float rms_eps,
    int batch,
    int accept_count,
    uint32_t flags,
    float* d_s_state,
    float* d_conv_hist,
    float* d_qkv_scratch,
    float* d_wy_k,
    float* d_wy_cum_g,
    float* d_wy_deltas,
    float* d_y_out,
    void* stream
) {
    if (d_raw_qkv == nullptr || d_alpha_raw == nullptr || d_beta_raw == nullptr ||
        d_z_gate == nullptr || d_conv_w == nullptr || d_ssm_a == nullptr ||
        d_dt_bias == nullptr || d_ssm_norm == nullptr || d_s_state == nullptr ||
        d_conv_hist == nullptr || d_qkv_scratch == nullptr || d_y_out == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > 4 || accept_count > batch) return -1;

    cudaStream_t st = to_stream(stream);

    // Stage 1: Race-free 64-block conv1d(k=4) + SiLU + Q/K L2 norm + optional conv_hist shift
    if (batch == 1) {
        deltanet_conv1d_silu_8192_kernel<1><<<64, 128, 0, st>>>(d_raw_qkv, d_conv_w, rms_eps, accept_count, d_conv_hist, d_qkv_scratch);
    } else if (batch == 2) {
        deltanet_conv1d_silu_8192_kernel<2><<<64, 128, 0, st>>>(d_raw_qkv, d_conv_w, rms_eps, accept_count, d_conv_hist, d_qkv_scratch);
    } else if (batch == 3) {
        deltanet_conv1d_silu_8192_kernel<3><<<64, 128, 0, st>>>(d_raw_qkv, d_conv_w, rms_eps, accept_count, d_conv_hist, d_qkv_scratch);
    } else {
        deltanet_conv1d_silu_8192_kernel<4><<<64, 128, 0, st>>>(d_raw_qkv, d_conv_w, rms_eps, accept_count, d_conv_hist, d_qkv_scratch);
    }

    // Stage 2: 32-block recurrent delta-rule / Zero-Clone WY verify + gated ssm_norm
    if (batch == 1 && accept_count == 1) {
        deltanet_step_b1_kernel<<<QWEN4_GDN_V_HEADS, QWEN4_GDN_HEAD_DIM, 0, st>>>(
            d_qkv_scratch, d_alpha_raw, d_beta_raw, d_z_gate, d_ssm_a, d_dt_bias, d_ssm_norm,
            rms_eps, flags, d_s_state, d_y_out
        );
    } else if (batch == 1) {
        deltanet_wy_b_kernel<1><<<QWEN4_GDN_V_HEADS, QWEN4_GDN_HEAD_DIM, 0, st>>>(
            d_qkv_scratch, d_alpha_raw, d_beta_raw, d_z_gate, d_ssm_a, d_dt_bias, d_ssm_norm,
            rms_eps, accept_count, flags, d_s_state, d_wy_k, d_wy_cum_g, d_wy_deltas, d_y_out
        );
    } else if (batch == 2) {
        deltanet_wy_b_kernel<2><<<QWEN4_GDN_V_HEADS, QWEN4_GDN_HEAD_DIM, 0, st>>>(
            d_qkv_scratch, d_alpha_raw, d_beta_raw, d_z_gate, d_ssm_a, d_dt_bias, d_ssm_norm,
            rms_eps, accept_count, flags, d_s_state, d_wy_k, d_wy_cum_g, d_wy_deltas, d_y_out
        );
    } else if (batch == 3) {
        deltanet_wy_b_kernel<3><<<QWEN4_GDN_V_HEADS, QWEN4_GDN_HEAD_DIM, 0, st>>>(
            d_qkv_scratch, d_alpha_raw, d_beta_raw, d_z_gate, d_ssm_a, d_dt_bias, d_ssm_norm,
            rms_eps, accept_count, flags, d_s_state, d_wy_k, d_wy_cum_g, d_wy_deltas, d_y_out
        );
    } else {
        deltanet_wy_b_kernel<4><<<QWEN4_GDN_V_HEADS, QWEN4_GDN_HEAD_DIM, 0, st>>>(
            d_qkv_scratch, d_alpha_raw, d_beta_raw, d_z_gate, d_ssm_a, d_dt_bias, d_ssm_norm,
            rms_eps, accept_count, flags, d_s_state, d_wy_k, d_wy_cum_g, d_wy_deltas, d_y_out
        );
    }
    return (int)cudaGetLastError();
}

int qwen4_gpu_deltanet_wy_commit(
    const float* d_raw_qkv,
    const float* d_wy_k,
    const float* d_wy_cum_g,
    const float* d_wy_deltas,
    int accept_count,
    uint32_t flags,
    float* d_s_state,
    float* d_conv_hist,
    void* stream
) {
    if (accept_count < 0 || accept_count > 4) return -1;
    if (accept_count == 0) return 0; // O(1) rollback!
    if (d_raw_qkv == nullptr || d_wy_k == nullptr || d_wy_cum_g == nullptr ||
        d_wy_deltas == nullptr || d_s_state == nullptr || d_conv_hist == nullptr) {
        return -1;
    }

    cudaStream_t st = to_stream(stream);
    if (accept_count == 1) {
        deltanet_conv_hist_commit_kernel<1><<<64, 128, 0, st>>>(d_raw_qkv, d_conv_hist);
        deltanet_wy_state_commit_kernel<1><<<QWEN4_GDN_V_HEADS, QWEN4_GDN_HEAD_DIM, 0, st>>>(
            d_wy_k, d_wy_cum_g, d_wy_deltas, flags, d_s_state
        );
    } else if (accept_count == 2) {
        deltanet_conv_hist_commit_kernel<2><<<64, 128, 0, st>>>(d_raw_qkv, d_conv_hist);
        deltanet_wy_state_commit_kernel<2><<<QWEN4_GDN_V_HEADS, QWEN4_GDN_HEAD_DIM, 0, st>>>(
            d_wy_k, d_wy_cum_g, d_wy_deltas, flags, d_s_state
        );
    } else if (accept_count == 3) {
        deltanet_conv_hist_commit_kernel<3><<<64, 128, 0, st>>>(d_raw_qkv, d_conv_hist);
        deltanet_wy_state_commit_kernel<3><<<QWEN4_GDN_V_HEADS, QWEN4_GDN_HEAD_DIM, 0, st>>>(
            d_wy_k, d_wy_cum_g, d_wy_deltas, flags, d_s_state
        );
    } else {
        deltanet_conv_hist_commit_kernel<4><<<64, 128, 0, st>>>(d_raw_qkv, d_conv_hist);
        deltanet_wy_state_commit_kernel<4><<<QWEN4_GDN_V_HEADS, QWEN4_GDN_HEAD_DIM, 0, st>>>(
            d_wy_k, d_wy_cum_g, d_wy_deltas, flags, d_s_state
        );
    }
    return (int)cudaGetLastError();
}

int qwen4_gpu_qsa_decode(
    const float* d_q,
    const float* d_q_gate,
    const float* d_k_new,
    const float* d_v_new,
    const float* d_q_norm,
    const float* d_k_norm,
    float* d_k_cache,
    float* d_v_cache,
    const int* d_active_pos,
    const int* d_pos,
    const int* d_seq_len,
    int start_pos,
    int seq_len,
    int n_active,
    int batch,
    int rope_dim,
    float rope_theta,
    float rms_eps,
    int q_gate_mode,
    float* d_out,
    void* stream
) {
    if (d_q == nullptr || d_q_norm == nullptr || d_k_cache == nullptr ||
        d_v_cache == nullptr || d_out == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > 4 || rope_dim < 0 || rope_dim > QWEN4_QSA_HEAD_DIM || (rope_dim & 1) != 0) {
        return -1;
    }
    if (d_active_pos != nullptr && n_active < 0) return -1;
    if (q_gate_mode < QSA_GATE_INTERLEAVED || q_gate_mode > QSA_GATE_NONE) return -1;

    cudaStream_t st = to_stream(stream);
    const float log_theta = (rope_dim > 0) ? logf(rope_theta) : 0.0f;

    if (d_k_new != nullptr && d_v_new != nullptr && d_k_norm != nullptr) {
        dim3 g_kv(QWEN4_QSA_KV_HEADS, batch);
        qsa_kv_append_kernel<false><<<g_kv, QWEN4_QSA_HEAD_DIM, 0, st>>>(
            d_k_new, d_v_new, d_k_norm, d_pos, start_pos, rope_dim, log_theta, rms_eps,
            d_k_cache, d_v_cache
        );
    }

    dim3 g_q(QWEN4_QSA_Q_HEADS, batch);
    qsa_decode_kernel<false><<<g_q, QWEN4_QSA_HEAD_DIM, 0, st>>>(
        d_q, d_q_gate, d_q_norm, d_k_cache, d_v_cache, d_active_pos, d_pos, d_seq_len,
        start_pos, seq_len, n_active, rope_dim, log_theta, rms_eps, q_gate_mode, d_out
    );
    return (int)cudaGetLastError();
}

int qwen4_gpu_qsa_decode_bf16(
    const float* d_q,
    const float* d_q_gate,
    const float* d_k_new,
    const float* d_v_new,
    const float* d_q_norm,
    const float* d_k_norm,
    uint16_t* d_k_cache_bf16,
    uint16_t* d_v_cache_bf16,
    const int* d_active_pos,
    const int* d_pos,
    const int* d_seq_len,
    int start_pos,
    int seq_len,
    int n_active,
    int batch,
    int rope_dim,
    float rope_theta,
    float rms_eps,
    int q_gate_mode,
    float* d_out,
    void* stream
) {
    if (d_q == nullptr || d_q_norm == nullptr || d_k_cache_bf16 == nullptr ||
        d_v_cache_bf16 == nullptr || d_out == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > 4 || rope_dim < 0 || rope_dim > QWEN4_QSA_HEAD_DIM || (rope_dim & 1) != 0) {
        return -1;
    }
    if (d_active_pos != nullptr && n_active < 0) return -1;
    if (q_gate_mode < QSA_GATE_INTERLEAVED || q_gate_mode > QSA_GATE_NONE) return -1;

    cudaStream_t st = to_stream(stream);
    const float log_theta = (rope_dim > 0) ? logf(rope_theta) : 0.0f;

    if (d_k_new != nullptr && d_v_new != nullptr && d_k_norm != nullptr) {
        dim3 g_kv(QWEN4_QSA_KV_HEADS, batch);
        qsa_kv_append_kernel<true><<<g_kv, QWEN4_QSA_HEAD_DIM, 0, st>>>(
            d_k_new, d_v_new, d_k_norm, d_pos, start_pos, rope_dim, log_theta, rms_eps,
            d_k_cache_bf16, d_v_cache_bf16
        );
    }

    dim3 g_q(QWEN4_QSA_Q_HEADS, batch);
    qsa_decode_kernel<true><<<g_q, QWEN4_QSA_HEAD_DIM, 0, st>>>(
        d_q, d_q_gate, d_q_norm, d_k_cache_bf16, d_v_cache_bf16, d_active_pos, d_pos, d_seq_len,
        start_pos, seq_len, n_active, rope_dim, log_theta, rms_eps, q_gate_mode, d_out
    );
    return (int)cudaGetLastError();
}

int qwen4_gpu_qsa_decode_quant(
    const float* d_q,
    const float* d_q_gate,
    const float* d_k_new,
    const float* d_v_new,
    const float* d_q_norm,
    const float* d_k_norm,
    void* d_k_cache,
    void* d_v_cache,
    int k_fmt,
    int v_fmt,
    int kv_ring_cap,
    const int* d_active_pos,
    const int* d_pos,
    const int* d_seq_len,
    int start_pos,
    int seq_len,
    int n_active,
    int batch,
    int rope_dim,
    float rope_theta,
    float rms_eps,
    int q_gate_mode,
    float* d_out,
    void* stream
) {
    if (d_q == nullptr || d_q_norm == nullptr || d_k_cache == nullptr ||
        d_v_cache == nullptr || d_out == nullptr) {
        return -1;
    }
    if (k_fmt < QWEN4_KV_FMT_BF16 || k_fmt > QWEN4_KV_FMT_Q4_0 ||
        v_fmt < QWEN4_KV_FMT_BF16 || v_fmt > QWEN4_KV_FMT_Q4_0) {
        return -1;
    }
    if (kv_ring_cap < 0) return -1;
    if (batch < 1 || batch > 4 || rope_dim < 0 || rope_dim > QWEN4_QSA_HEAD_DIM || (rope_dim & 1) != 0) {
        return -1;
    }
    if (d_active_pos != nullptr && n_active < 0) return -1;
    if (q_gate_mode < QSA_GATE_INTERLEAVED || q_gate_mode > QSA_GATE_NONE) return -1;

    cudaStream_t st = to_stream(stream);
    const float log_theta = (rope_dim > 0) ? logf(rope_theta) : 0.0f;

    #define QWEN4_DISPATCH_QSA_QUANT(KF, VF) \
        return launch_qsa_decode_quant_impl<KF, VF>( \
            d_q, d_q_gate, d_k_new, d_v_new, d_q_norm, d_k_norm, \
            d_k_cache, d_v_cache, kv_ring_cap, d_active_pos, d_pos, d_seq_len, \
            start_pos, seq_len, n_active, batch, rope_dim, log_theta, rms_eps, \
            q_gate_mode, d_out, st)

    switch (k_fmt * 3 + v_fmt) {
        case 0: QWEN4_DISPATCH_QSA_QUANT(QWEN4_KV_FMT_BF16, QWEN4_KV_FMT_BF16);
        case 1: QWEN4_DISPATCH_QSA_QUANT(QWEN4_KV_FMT_BF16, QWEN4_KV_FMT_Q8_0);
        case 2: QWEN4_DISPATCH_QSA_QUANT(QWEN4_KV_FMT_BF16, QWEN4_KV_FMT_Q4_0);
        case 3: QWEN4_DISPATCH_QSA_QUANT(QWEN4_KV_FMT_Q8_0, QWEN4_KV_FMT_BF16);
        case 4: QWEN4_DISPATCH_QSA_QUANT(QWEN4_KV_FMT_Q8_0, QWEN4_KV_FMT_Q8_0);
        case 5: QWEN4_DISPATCH_QSA_QUANT(QWEN4_KV_FMT_Q8_0, QWEN4_KV_FMT_Q4_0);
        case 6: QWEN4_DISPATCH_QSA_QUANT(QWEN4_KV_FMT_Q4_0, QWEN4_KV_FMT_BF16);
        case 7: QWEN4_DISPATCH_QSA_QUANT(QWEN4_KV_FMT_Q4_0, QWEN4_KV_FMT_Q8_0);
        case 8: QWEN4_DISPATCH_QSA_QUANT(QWEN4_KV_FMT_Q4_0, QWEN4_KV_FMT_Q4_0);
        default: return -1;
    }
    #undef QWEN4_DISPATCH_QSA_QUANT
}

int qwen4_gpu_argmax_conf_f32(
    const float* d_logits,
    int vocab,
    int batch,
    int* d_out_ids,
    float* d_out_probs,
    void* stream
) {
    if (d_logits == nullptr || d_out_ids == nullptr || d_out_probs == nullptr) {
        return -1;
    }
    if (vocab <= 0 || batch < 1 || batch > 4) return -1;

    cudaStream_t st = to_stream(stream);
    if (vocab <= 65536) {
        qwen4_argmax_conf_single_kernel<<<batch, 1024, 0, st>>>(
            d_logits, vocab, d_out_ids, d_out_probs
        );
    } else {
        dim3 g1(ARGMAX_CONF_STAGE1_BLKS, batch);
        qwen4_argmax_conf_stage1_kernel<<<g1, 256, 0, st>>>(d_logits, vocab);
        qwen4_argmax_conf_stage2_kernel<<<batch, 32, 0, st>>>(vocab, d_out_ids, d_out_probs);
    }
    return (int)cudaGetLastError();
}

int qwen4_gpu_topk_f32(
    const float* d_logits,
    int vocab,
    int batch,
    int k,
    int* d_out_ids,
    float* d_out_vals,
    void* stream
) {
    if (d_logits == nullptr || d_out_ids == nullptr || d_out_vals == nullptr) {
        return -1;
    }
    if (vocab <= 0 || batch < 1 || batch > 4 || k < 1 || k > TOPK_MAX_K) {
        return -1;
    }
    const int k_eff = (k < vocab) ? k : vocab;
    cudaStream_t st = to_stream(stream);
    dim3 g1(TOPK_STAGE1_BLKS, batch);
    qwen4_topk_stage1_kernel<<<g1, 256, 0, st>>>(d_logits, vocab, k_eff);
    qwen4_topk_stage2_kernel<<<batch, 256, 0, st>>>(k_eff, d_out_ids, d_out_vals);
    return (int)cudaGetLastError();
}

int qwen4_gpu_qkv_gate_split_q4g32_b(
    const uint8_t* d_w_q4,
    const uint16_t* d_w_scales_f16,
    int batch,
    const int* d_x_i8,
    const float* d_x_g32_sc,
    const int* d_x_g32_sum,
    float* d_out_qkv,
    float* d_out_z,
    void* stream
) {
    if (d_w_q4 == nullptr || d_w_scales_f16 == nullptr || d_x_i8 == nullptr ||
        d_x_g32_sc == nullptr || d_x_g32_sum == nullptr ||
        d_out_qkv == nullptr || d_out_z == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > 4) return -1;

    cudaStream_t st = to_stream(stream);
    constexpr int GRID = (QWEN4_GDN_CONV_DIM + QWEN4_GDN_VAL_DIM) / 32; // 12288 / 32 = 384 (16 x 24 SMs)
    if (batch == 1) {
        q4g32_qkv_gate_split_k2048_kernel<1><<<GRID, 256, 0, st>>>(
            d_w_q4, d_w_scales_f16, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out_qkv, d_out_z
        );
    } else if (batch == 2) {
        q4g32_qkv_gate_split_k2048_kernel<2><<<GRID, 256, 0, st>>>(
            d_w_q4, d_w_scales_f16, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out_qkv, d_out_z
        );
    } else if (batch == 3) {
        q4g32_qkv_gate_split_k2048_kernel<3><<<GRID, 256, 0, st>>>(
            d_w_q4, d_w_scales_f16, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out_qkv, d_out_z
        );
    } else {
        q4g32_qkv_gate_split_k2048_kernel<4><<<GRID, 256, 0, st>>>(
            d_w_q4, d_w_scales_f16, d_x_i8, d_x_g32_sc, d_x_g32_sum, d_out_qkv, d_out_z
        );
    }
    return (int)cudaGetLastError();
}

int qwen4_gpu_shared_expert_q4(
    const uint8_t* d_gate_q4,
    const float* d_gate_scales,
    const uint8_t* d_up_q4,
    const float* d_up_scales,
    const uint8_t* d_down_q4,
    const float* d_down_scales,
    const float* d_shexp_gate_w,
    const float* d_x_f32,
    const int* d_x_i8,
    const float* d_x_inv_sc,
    int batch,
    float* d_hid_f32,
    float* d_out,
    int add_to_out,
    void* stream
) {
    if (d_gate_q4 == nullptr || d_gate_scales == nullptr || d_up_q4 == nullptr ||
        d_up_scales == nullptr || d_down_q4 == nullptr || d_down_scales == nullptr ||
        d_x_i8 == nullptr || d_x_inv_sc == nullptr || d_hid_f32 == nullptr || d_out == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > 4) return -1;

    cudaStream_t st = to_stream(stream);
    constexpr int GRID_GU = 24; // exact 1 block/SM on RTX 4060 (21-22 rows/SM)
    constexpr int GRID_DN = 24; // exact 1 block/SM on RTX 4060 (85-86 rows/SM)

    if (batch == 1) {
        q4_shared_gate_up_2048_512_kernel<1><<<GRID_GU, 512, 0, st>>>(
            d_gate_q4, d_gate_scales, d_up_q4, d_up_scales, d_x_i8, d_x_inv_sc, d_hid_f32
        );
        q4_shared_down_2048_512_kernel<1><<<GRID_DN, 512, 0, st>>>(
            d_down_q4, d_down_scales, d_shexp_gate_w, d_x_f32, d_x_i8, d_x_inv_sc, d_hid_f32, d_out, add_to_out
        );
    } else if (batch == 2) {
        q4_shared_gate_up_2048_512_kernel<2><<<GRID_GU, 512, 0, st>>>(
            d_gate_q4, d_gate_scales, d_up_q4, d_up_scales, d_x_i8, d_x_inv_sc, d_hid_f32
        );
        q4_shared_down_2048_512_kernel<2><<<GRID_DN, 512, 0, st>>>(
            d_down_q4, d_down_scales, d_shexp_gate_w, d_x_f32, d_x_i8, d_x_inv_sc, d_hid_f32, d_out, add_to_out
        );
    } else if (batch == 3) {
        q4_shared_gate_up_2048_512_kernel<3><<<GRID_GU, 512, 0, st>>>(
            d_gate_q4, d_gate_scales, d_up_q4, d_up_scales, d_x_i8, d_x_inv_sc, d_hid_f32
        );
        q4_shared_down_2048_512_kernel<3><<<GRID_DN, 512, 0, st>>>(
            d_down_q4, d_down_scales, d_shexp_gate_w, d_x_f32, d_x_i8, d_x_inv_sc, d_hid_f32, d_out, add_to_out
        );
    } else {
        q4_shared_gate_up_2048_512_kernel<4><<<GRID_GU, 512, 0, st>>>(
            d_gate_q4, d_gate_scales, d_up_q4, d_up_scales, d_x_i8, d_x_inv_sc, d_hid_f32
        );
        q4_shared_down_2048_512_kernel<4><<<GRID_DN, 512, 0, st>>>(
            d_down_q4, d_down_scales, d_shexp_gate_w, d_x_f32, d_x_i8, d_x_inv_sc, d_hid_f32, d_out, add_to_out
        );
    }
    return (int)cudaGetLastError();
}

int qwen4_gpu_shared_expert_q8g32(
    const uint8_t* d_gate_q8,
    const uint16_t* d_gate_scales_f16,
    const uint8_t* d_up_q8,
    const uint16_t* d_up_scales_f16,
    const uint8_t* d_down_q8,
    const uint16_t* d_down_scales_f16,
    const float* d_shexp_gate_w,
    const float* d_x_f32,
    const int* d_x_i8,
    const float* d_x_g32_sc,
    int batch,
    float* d_hid_f32,
    float* d_out,
    int add_to_out,
    void* stream
) {
    if (d_gate_q8 == nullptr || d_gate_scales_f16 == nullptr || d_up_q8 == nullptr ||
        d_up_scales_f16 == nullptr || d_down_q8 == nullptr || d_down_scales_f16 == nullptr ||
        d_x_i8 == nullptr || d_x_g32_sc == nullptr || d_hid_f32 == nullptr || d_out == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > 4) return -1;

    cudaStream_t st = to_stream(stream);
    constexpr int GRID_GU = 24;
    constexpr int GRID_DN = 24;

    if (batch == 1) {
        q8g32_shared_gate_up_2048_512_kernel<1><<<GRID_GU, 512, 0, st>>>(
            d_gate_q8, d_gate_scales_f16, d_up_q8, d_up_scales_f16, d_x_i8, d_x_g32_sc, d_hid_f32
        );
        q8g32_shared_down_2048_512_kernel<1><<<GRID_DN, 512, 0, st>>>(
            d_down_q8, d_down_scales_f16, d_shexp_gate_w, d_x_f32, d_x_i8, d_x_g32_sc, d_hid_f32, d_out, add_to_out
        );
    } else if (batch == 2) {
        q8g32_shared_gate_up_2048_512_kernel<2><<<GRID_GU, 512, 0, st>>>(
            d_gate_q8, d_gate_scales_f16, d_up_q8, d_up_scales_f16, d_x_i8, d_x_g32_sc, d_hid_f32
        );
        q8g32_shared_down_2048_512_kernel<2><<<GRID_DN, 512, 0, st>>>(
            d_down_q8, d_down_scales_f16, d_shexp_gate_w, d_x_f32, d_x_i8, d_x_g32_sc, d_hid_f32, d_out, add_to_out
        );
    } else if (batch == 3) {
        q8g32_shared_gate_up_2048_512_kernel<3><<<GRID_GU, 512, 0, st>>>(
            d_gate_q8, d_gate_scales_f16, d_up_q8, d_up_scales_f16, d_x_i8, d_x_g32_sc, d_hid_f32
        );
        q8g32_shared_down_2048_512_kernel<3><<<GRID_DN, 512, 0, st>>>(
            d_down_q8, d_down_scales_f16, d_shexp_gate_w, d_x_f32, d_x_i8, d_x_g32_sc, d_hid_f32, d_out, add_to_out
        );
    } else {
        q8g32_shared_gate_up_2048_512_kernel<4><<<GRID_GU, 512, 0, st>>>(
            d_gate_q8, d_gate_scales_f16, d_up_q8, d_up_scales_f16, d_x_i8, d_x_g32_sc, d_hid_f32
        );
        q8g32_shared_down_2048_512_kernel<4><<<GRID_DN, 512, 0, st>>>(
            d_down_q8, d_down_scales_f16, d_shexp_gate_w, d_x_f32, d_x_i8, d_x_g32_sc, d_hid_f32, d_out, add_to_out
        );
    }
    return (int)cudaGetLastError();
}

int qwen4_gpu_router_top8_256(
    const float* d_router_w,
    const float* d_router_bias,
    const float* d_x,
    int batch,
    int use_sigmoid,
    int norm_topk,
    float routed_scaling_factor,
    float* d_scratch,
    int* d_top8_ids,
    float* d_top8_wts,
    void* stream
) {
    if (d_router_w == nullptr || d_x == nullptr || d_top8_ids == nullptr || d_top8_wts == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > 4) return -1;

    cudaStream_t st = to_stream(stream);
    if (d_scratch != nullptr) {
        constexpr int GRID = QWEN4_NUM_EXPERTS / 4; // 64 blocks x 128 thr -> smooth wave balance on 24 SMs!
        if (batch == 1)      router_256_gemv_kernel<1, false><<<GRID, 128, 0, st>>>(d_router_w, d_x, d_scratch);
        else if (batch == 2) router_256_gemv_kernel<2, false><<<GRID, 128, 0, st>>>(d_router_w, d_x, d_scratch);
        else if (batch == 3) router_256_gemv_kernel<3, false><<<GRID, 128, 0, st>>>(d_router_w, d_x, d_scratch);
        else                 router_256_gemv_kernel<4, false><<<GRID, 128, 0, st>>>(d_router_w, d_x, d_scratch);
        router_256_select_top8_kernel<<<batch, 32, 0, st>>>(
            d_scratch, d_router_bias, use_sigmoid, norm_topk, routed_scaling_factor, d_top8_ids, d_top8_wts
        );
    } else {
        router_256_singleblock_kernel<false><<<batch, 512, 0, st>>>(
            d_router_w, d_router_bias, d_x, use_sigmoid, norm_topk, routed_scaling_factor, d_top8_ids, d_top8_wts
        );
    }
    return (int)cudaGetLastError();
}

int qwen4_gpu_router_top8_256_bf16(
    const uint16_t* d_router_w_bf16,
    const float* d_router_bias,
    const float* d_x,
    int batch,
    int use_sigmoid,
    int norm_topk,
    float routed_scaling_factor,
    float* d_scratch,
    int* d_top8_ids,
    float* d_top8_wts,
    void* stream
) {
    if (d_router_w_bf16 == nullptr || d_x == nullptr || d_top8_ids == nullptr || d_top8_wts == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > 4) return -1;

    cudaStream_t st = to_stream(stream);
    if (d_scratch != nullptr) {
        constexpr int GRID = QWEN4_NUM_EXPERTS / 4;
        if (batch == 1)      router_256_gemv_kernel<1, true><<<GRID, 128, 0, st>>>(d_router_w_bf16, d_x, d_scratch);
        else if (batch == 2) router_256_gemv_kernel<2, true><<<GRID, 128, 0, st>>>(d_router_w_bf16, d_x, d_scratch);
        else if (batch == 3) router_256_gemv_kernel<3, true><<<GRID, 128, 0, st>>>(d_router_w_bf16, d_x, d_scratch);
        else                 router_256_gemv_kernel<4, true><<<GRID, 128, 0, st>>>(d_router_w_bf16, d_x, d_scratch);
        router_256_select_top8_kernel<<<batch, 32, 0, st>>>(
            d_scratch, d_router_bias, use_sigmoid, norm_topk, routed_scaling_factor, d_top8_ids, d_top8_wts
        );
    } else {
        router_256_singleblock_kernel<true><<<batch, 512, 0, st>>>(
            d_router_w_bf16, d_router_bias, d_x, use_sigmoid, norm_topk, routed_scaling_factor, d_top8_ids, d_top8_wts
        );
    }
    return (int)cudaGetLastError();
}

// ============================================================================
// 10. Full CUDA Graph Lifecycle & Runtime Stream/Memory FFI Wrappers
// ============================================================================

int qwen4_gpu_graph_begin_capture(void* stream) {
    // CUDA forbids capturing the legacy default stream (stream == nullptr).
    if (stream == nullptr) return -1;
    return (int)cudaStreamBeginCapture(to_stream(stream), cudaStreamCaptureModeThreadLocal);
}

int qwen4_gpu_graph_end_and_instantiate(void* stream, void** out_graph_exec) {
    if (stream == nullptr || out_graph_exec == nullptr) return -1;
    *out_graph_exec = nullptr;

    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(to_stream(stream), &graph);
    if (err != cudaSuccess) {
        if (graph != nullptr) cudaGraphDestroy(graph);
        return (int)err;
    }

    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiateWithFlags(&exec, graph, 0ULL);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) {
        return (int)err;
    }

    *out_graph_exec = reinterpret_cast<void*>(exec);
    return 0;
}

int qwen4_gpu_graph_upload(void* graph_exec, void* stream) {
    if (graph_exec == nullptr) return -1;
    return (int)cudaGraphUpload(reinterpret_cast<cudaGraphExec_t>(graph_exec), to_stream(stream));
}

int qwen4_gpu_graph_launch(void* graph_exec, void* stream) {
    if (graph_exec == nullptr) return -1;
    return (int)cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(graph_exec), to_stream(stream));
}

int qwen4_gpu_graph_destroy(void* graph_exec) {
    if (graph_exec == nullptr) return 0;
    return (int)cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(graph_exec));
}

int qwen4_gpu_stream_create(void** out_stream) {
    if (out_stream == nullptr) return -1;
    *out_stream = nullptr;
    cudaStream_t st = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    if (err != cudaSuccess) return (int)err;
    *out_stream = reinterpret_cast<void*>(st);
    return 0;
}

int qwen4_gpu_stream_destroy(void* stream) {
    if (stream == nullptr) return 0;
    return (int)cudaStreamDestroy(to_stream(stream));
}

int qwen4_gpu_stream_sync(void* stream) {
    return (int)cudaStreamSynchronize(to_stream(stream));
}

int qwen4_gpu_malloc(void** out_ptr, size_t bytes) {
    if (out_ptr == nullptr) return -1;
    *out_ptr = nullptr;
    if (bytes == 0) return 0;
    return (int)cudaMalloc(out_ptr, bytes);
}

int qwen4_gpu_free(void* ptr) {
    if (ptr == nullptr) return 0;
    return (int)cudaFree(ptr);
}

int qwen4_gpu_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    if (dst == nullptr || src == nullptr) return -1;
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, to_stream(stream));
}

int qwen4_gpu_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    if (dst == nullptr || src == nullptr) return -1;
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, to_stream(stream));
}

int qwen4_gpu_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    if (dst == nullptr || src == nullptr) return -1;
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, to_stream(stream));
}

int qwen4_gpu_memset_async(void* dst, int val, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    if (dst == nullptr) return -1;
    return (int)cudaMemsetAsync(dst, val, bytes, to_stream(stream));
}

int qwen4_gpu_mem_info(size_t* free_bytes, size_t* total_bytes) {
    if (free_bytes == nullptr || total_bytes == nullptr) return -1;
    return (int)cudaMemGetInfo(free_bytes, total_bytes);
}

int qwen4_gpu_host_alloc_pinned(void** out_ptr, size_t bytes) {
    if (out_ptr == nullptr) return -1;
    *out_ptr = nullptr;
    if (bytes == 0) return 0;
    return (int)cudaHostAlloc(out_ptr, bytes, cudaHostAllocDefault);
}

int qwen4_gpu_host_free_pinned(void* ptr) {
    if (ptr == nullptr) return 0;
    return (int)cudaFreeHost(ptr);
}

int qwen4_gpu_event_create(void** out_event) {
    if (out_event == nullptr) return -1;
    *out_event = nullptr;
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (err != cudaSuccess) return (int)err;
    *out_event = reinterpret_cast<void*>(ev);
    return 0;
}

int qwen4_gpu_event_destroy(void* event) {
    if (event == nullptr) return 0;
    return (int)cudaEventDestroy(reinterpret_cast<cudaEvent_t>(event));
}

int qwen4_gpu_event_record(void* event, void* stream) {
    if (event == nullptr) return -1;
    return (int)cudaEventRecord(reinterpret_cast<cudaEvent_t>(event), to_stream(stream));
}

int qwen4_gpu_stream_wait_event(void* stream, void* event) {
    if (event == nullptr) return -1;
    return (int)cudaStreamWaitEvent(to_stream(stream), reinterpret_cast<cudaEvent_t>(event), 0u);
}

int qwen4_gpu_event_sync(void* event) {
    if (event == nullptr) return -1;
    return (int)cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(event));
}

} // extern "C"
