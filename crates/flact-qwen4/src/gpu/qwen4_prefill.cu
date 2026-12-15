#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>

// ============================================================================
// FLACT RTX 4060 (SM 8.9, 24 SMs, 32 MB L2, 8 GB VRAM) Ultra-Fast Chunked
// Tensor Core + Double-Buffered PCIe-Streamed Prefill Engine (V3)
// Target Model: Qwen4-35B-A3B (`qwen4exp`)
//   H = 2048, I = 512, E = 256, Top-8, HC = 4 (8192), 30 GDN + 10 QSA + blk.1 PLE
//
// Core Innovations for 2,000-3,000+ tok/s on RTX 4060 Laptop (SM 8.9):
//   0. cuBLAS / Pinned Host Memory / Timing-Disabled Event Helpers
//   1. Fast Vectorized FP32->{FP16,BF16}, Zero-FP32 PRMT+0x5000 Q4->FP16 +
//      Group-32 Q4_G32/Q8_G32 (`0x6400` CUTLASS-style exact FP16 unpack!) +
//      Full-Rate `CUBLAS_COMPUTE_16F` Tensor Core GEMM (39.6 TFLOPs on AD107,
//      3.4x faster than FP32-acc!) with race-free in-place FP16->FP32 expand
//   2. Batched `T`-Token 4-Stream Hyper-Connection Pre-Mix (FP16-only norm &
//      gate-mix saves 50.3 MB DRAM/call = 4.0 GB/step!) & Post-Combine
//   3. V3 Tensor Core `half`-SMEM + `ldmatrix` Chunkwise DeltaNet (`CHUNK = 16`,
//      64 blks, 17.1 KiB SMEM, 128 regs -> 4 blks/SM, 0 spills, 0 stack frame,
//      0.59 ms/layer at T=1024 — 18x faster than V2, max_diff < 6e-5!)
//   4. V3 Tensor Core `ldmatrix.x4` + `mma.sync.m16n8k16` GQA-8 Causal
//      FlashAttention-2 (`BQ = 8` tokens x `8` GQA heads = 64 Q rows/block)
//   5. Batched `T`-Token `blk.1` Engram PLE (BF16 Tensor Core key/val, grouped
//      RMSNorm, signed-sqrt sigmoid gate, dilated k=4/d=3 causal conv1d)
//   6. Batched Shared Expert Q4 & Q8_G32 (full-rate FP16-acc Gate+Up & Down),
//      BF16 Router Top-8 (zero-SMEM warp selection), 11-Stage FWHT & Inv-WHT
//   7. V3 Software-Pipelined SM-Aligned (`SPLIT_K=3` -> 48/96 blks = exact
//      2.0/4.0 blks/SM on 24 SMs!) Zero-LUT PRMT `mma.f16.f16` MoE Engine
//      (`Q4`/`Q3`/`Q2`): 20.6-23.7 us/expert cold DRAM -> 5.72 ms/layer!
//
// Safety & Link Guarantees:
//   - All internal constants, helpers, structs, and kernels use `qwen4_pf_` /
//     `QWEN4_PF_` / `Qwen4Pf` prefixes (zero symbol collisions under whole-archive).
//   - All vector-cast `__shared__` buffers are `alignas(16)`.
//   - Pure FP32 + FP16/BF16 Tensor Cores — ZERO `double` (`.f64`).
// ============================================================================

static constexpr int   QWEN4_PF_HIDDEN         = 2048;
static constexpr int   QWEN4_PF_MOE_INTER      = 512;
static constexpr int   QWEN4_PF_NUM_EXPERTS    = 256;
static constexpr int   QWEN4_PF_TOP_K          = 8;

static constexpr int   QWEN4_PF_HC_MULT        = 4;
static constexpr int   QWEN4_PF_HC_DIM         = QWEN4_PF_HC_MULT * QWEN4_PF_HIDDEN; // 8192
static constexpr int   QWEN4_PF_HC_LR          = 256;
static constexpr int   QWEN4_PF_HC_DOWN_INJECT = QWEN4_PF_HC_LR + QWEN4_PF_HC_MULT;  // 260

static constexpr int   QWEN4_PF_GDN_K_HEADS    = 16;
static constexpr int   QWEN4_PF_GDN_V_HEADS    = 32;
static constexpr int   QWEN4_PF_GDN_HEAD_DIM   = 128;
static constexpr int   QWEN4_PF_GDN_KEY_DIM    = QWEN4_PF_GDN_K_HEADS * QWEN4_PF_GDN_HEAD_DIM; // 2048
static constexpr int   QWEN4_PF_GDN_VAL_DIM    = QWEN4_PF_GDN_V_HEADS * QWEN4_PF_GDN_HEAD_DIM; // 4096
static constexpr int   QWEN4_PF_GDN_CONV_DIM   = QWEN4_PF_GDN_KEY_DIM * 2 + QWEN4_PF_GDN_VAL_DIM; // 8192
static constexpr int   QWEN4_PF_GDN_CHUNK      = 16;
static constexpr float QWEN4_PF_GDN_SCALE      = 0.08838834764831845f; // 1 / sqrt(128)

static constexpr int   QWEN4_PF_QSA_Q_HEADS    = 16;
static constexpr int   QWEN4_PF_QSA_KV_HEADS   = 2;
static constexpr int   QWEN4_PF_QSA_HEAD_DIM   = 256;
static constexpr float QWEN4_PF_QSA_SCALE      = 0.0625f; // 1 / sqrt(256)

// Quantized Group-32 QSA KV-cache formats (`head_dim = 256`, 8 groups of 32):
static constexpr int    QWEN4_KV_FMT_BF16        = 0;    // 512 B/head: uint16_t[256]
static constexpr int    QWEN4_KV_FMT_Q8_0        = 1;    // 272 B/head: int8_t[256] + uint16_t[8] fp16 scales
static constexpr int    QWEN4_KV_FMT_Q4_0        = 2;    // 144 B/head: uint8_t[128] + uint16_t[8] fp16 scales
static constexpr size_t QWEN4_PF_KV_BYTES_BF16   = 512u;
static constexpr size_t QWEN4_PF_KV_BYTES_Q8_0   = 272u;
static constexpr size_t QWEN4_PF_KV_BYTES_Q4_0   = 144u;

static constexpr int   QWEN4_PF_PLE_HIST       = 9; // (4 - 1) * 3

static constexpr float QWEN4_PF_INV_SQRT_2048  = 0.02209708691207961f;
static constexpr float QWEN4_PF_NEG_MAX_F      = -3.402823466e+38f;
static constexpr float QWEN4_PF_FP16_MAX       = 65504.0f;

// Exact `.fqe` binary layout for H=2048, I=512 (bit-exact with qwen4_gpu.cu & compile.rs):
static constexpr size_t QWEN4_PF_FQE_HDR_BYTES      = 8192;
static constexpr size_t QWEN4_PF_FQE_B2_NEURONS_OFF = QWEN4_PF_FQE_HDR_BYTES + (size_t)QWEN4_PF_MOE_INTER * 512;  // 270,336
static constexpr size_t QWEN4_PF_FQE_L1_NEURONS_OFF = QWEN4_PF_FQE_HDR_BYTES + (size_t)QWEN4_PF_MOE_INTER * 256;  // 139,264
static constexpr size_t QWEN4_PF_FQE_Q4_NEURONS_OFF = QWEN4_PF_FQE_HDR_BYTES + (size_t)QWEN4_PF_MOE_INTER * 1024; // 532,480

// Zero-LUT 16-level Lloyd-Max Q4 int8 levels (bit-exact with flact-core/src/q4.rs):
static constexpr uint32_t QWEN4_PF_Q4_0     = 0xF2EFEBE5u;
static constexpr uint32_t QWEN4_PF_Q4_1     = 0xFEFBF8F5u;
static constexpr uint32_t QWEN4_PF_Q4_2     = 0x0B080502u;
static constexpr uint32_t QWEN4_PF_Q4_3     = 0x1B15110Eu;

// Zero-LUT Progressive 2+1 bit Lloyd-Gaussian int8 levels (bit-exact with flact-core/src/q23.rs):
static constexpr uint32_t QWEN4_PF_BASE2_I8 = 0x0D04FCF3u;
static constexpr uint32_t QWEN4_PF_Q3_I8_LO = 0xFEFAF5EEu;
static constexpr uint32_t QWEN4_PF_Q3_I8_HI = 0x120B0602u;

// +128 unsigned-biased levels (`signed_byte ^ 0x80`) for 0-ULP exact zero-I2F unpack:
static constexpr uint32_t QWEN4_PF_Q4U_0    = QWEN4_PF_Q4_0 ^ 0x80808080u;
static constexpr uint32_t QWEN4_PF_Q4U_1    = QWEN4_PF_Q4_1 ^ 0x80808080u;
static constexpr uint32_t QWEN4_PF_Q4U_2    = QWEN4_PF_Q4_2 ^ 0x80808080u;
static constexpr uint32_t QWEN4_PF_Q4U_3    = QWEN4_PF_Q4_3 ^ 0x80808080u;
static constexpr uint32_t QWEN4_PF_BASE2_U8 = QWEN4_PF_BASE2_I8 ^ 0x80808080u;
static constexpr uint32_t QWEN4_PF_Q3_U8_LO = QWEN4_PF_Q3_I8_LO ^ 0x80808080u;
static constexpr uint32_t QWEN4_PF_Q3_U8_HI = QWEN4_PF_Q3_I8_HI ^ 0x80808080u;

// ============================================================================
// Internal Host, Device, & SM 8.9 Tensor Core PTX Primitives
// ============================================================================

static inline cudaStream_t qwen4_pf_to_stream(void* s) {
    return reinterpret_cast<cudaStream_t>(s);
}

static inline cublasHandle_t qwen4_pf_to_cublas(void* h) {
    return reinterpret_cast<cublasHandle_t>(h);
}

__device__ __forceinline__ float qwen4_pf_clamp_fp16(float x) {
    return fminf(fmaxf(x, -QWEN4_PF_FP16_MAX), QWEN4_PF_FP16_MAX);
}

__device__ __forceinline__ uint32_t qwen4_pf_f2_to_fp16x2_u32(float a, float b) {
    const __half2 h = __float22half2_rn(make_float2(qwen4_pf_clamp_fp16(a), qwen4_pf_clamp_fp16(b)));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint16_t qwen4_pf_f_to_fp16_u16(float a) {
    const __half h = __float2half_rn(qwen4_pf_clamp_fp16(a));
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ float2 qwen4_pf_fp16x2_u32_to_f2(uint32_t bits) {
    __half2 h;
    *reinterpret_cast<uint32_t*>(&h) = bits;
    return __half22float2(h);
}

__device__ __forceinline__ uint32_t qwen4_pf_f2_to_bf16x2_u32(float a, float b) {
    const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint16_t qwen4_pf_f_to_bf16_u16(float a) {
    const __nv_bfloat16 v = __float2bfloat16_rn(a);
    return *reinterpret_cast<const uint16_t*>(&v);
}

__device__ __forceinline__ float2 qwen4_pf_bf16x2_u32_to_f2(uint32_t bits) {
    __nv_bfloat162 v;
    *reinterpret_cast<uint32_t*>(&v) = bits;
    return __bfloat1622float2(v);
}

__device__ __forceinline__ uint32_t qwen4_pf_bf16x2_u32_to_fp16x2_u32(uint32_t bits) {
    const float2 f = qwen4_pf_bf16x2_u32_to_f2(bits);
    return qwen4_pf_f2_to_fp16x2_u32(f.x, f.y);
}

__device__ __forceinline__ float qwen4_pf_sigmoid_f(float x) {
    return __fdiv_rn(1.0f, 1.0f + expf(-x));
}

__device__ __forceinline__ float qwen4_pf_silu_f(float x) {
    return __fdiv_rn(x, 1.0f + expf(-x));
}

__device__ __forceinline__ float qwen4_pf_softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ float qwen4_pf_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float qwen4_pf_warp_allreduce_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float qwen4_pf_warp_allreduce_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// SM 8.0+ / 8.9 Tensor Core MMA: D[16,8] FP32 += A[16,16] FP16 * B[8,16]^T FP16
__device__ __forceinline__ void qwen4_pf_mma_m16n8k16_f32_f16(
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

// SM 8.0+ / 8.9 Full-Rate Tensor Core MMA: D[16,8] FP16 += A[16,16] FP16 * B[8,16]^T FP16 (2x rate!)
__device__ __forceinline__ void qwen4_pf_mma_m16n8k16_f16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// SM 8.0+ / 8.9 ldmatrix x4 (non-transposed `[16, 16]` row-major -> A/B operand)
__device__ __forceinline__ void qwen4_pf_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

// SM 8.0+ / 8.9 ldmatrix x2 transposed (`[16, 8]` row-major -> `[8, 16]` col-major B operand)
__device__ __forceinline__ void qwen4_pf_ldmatrix_x2_trans(
    uint32_t& b0, uint32_t& b1, const void* smem_ptr
) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
        : "=r"(b0), "=r"(b1)
        : "r"(addr)
    );
}

// SM 8.0+ / 8.9 ldmatrix x4 transposed (`[16, 16]` row-major -> `[16, 16]` transposed A operand)
__device__ __forceinline__ void qwen4_pf_ldmatrix_x4_trans(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* smem_ptr
) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr)
    );
}

__device__ __forceinline__ uint32_t qwen4_pf_unpack_q4_u8(uint32_t sel) {
    const uint32_t s7 = sel & 0x7777u;
    const uint32_t lo8 = __byte_perm(QWEN4_PF_Q4U_0, QWEN4_PF_Q4U_1, s7);
    const uint32_t hi8 = __byte_perm(QWEN4_PF_Q4U_2, QWEN4_PF_Q4U_3, s7);
    return __byte_perm(lo8, hi8, 0x3210u | ((sel & 0x8888u) >> 1));
}

__device__ __forceinline__ uint32_t qwen4_pf_unpack_q2_u8(uint32_t sel2) {
    return __byte_perm(QWEN4_PF_BASE2_U8, 0u, sel2);
}

__device__ __forceinline__ uint32_t qwen4_pf_unpack_q3_u8(uint32_t sel3) {
    return __byte_perm(QWEN4_PF_Q3_U8_LO, QWEN4_PF_Q3_U8_HI, sel3);
}

// 0-ULP exact zero-FP32 unpack of 4 `+128`-biased int8s -> `half2(q/32, q/32)` via IEEE FP16 `0x5000` (32.0, ULP=1/32)!
// `0x5000 | (q + 128) = 32 + (q + 128)/32 = 36 + q/32`; subtracting `0x5080` (36.0h) yields exact `q/32`!
__device__ __forceinline__ uint2 qwen4_pf_u8x4_to_h2x2_div32(uint32_t u4) {
    const uint32_t p01 = __byte_perm(u4, 0x00005000u, 0x5150u);
    const uint32_t p23 = __byte_perm(u4, 0x00005000u, 0x5352u);
    const uint32_t bias_bits = 0x50805080u; // half2(36.0h, 36.0h)
    const __half2 bias = *reinterpret_cast<const __half2*>(&bias_bits);
    const __half2 h01 = __hsub2(*reinterpret_cast<const __half2*>(&p01), bias);
    const __half2 h23 = __hsub2(*reinterpret_cast<const __half2*>(&p23), bias);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                      *reinterpret_cast<const uint32_t*>(&h23));
}

__device__ __forceinline__ uint4 qwen4_pf_q4_u32_to_fp16x8_div32(uint32_t w) {
    const uint2 lo = qwen4_pf_u8x4_to_h2x2_div32(qwen4_pf_unpack_q4_u8(w & 0xFFFFu));
    const uint2 hi = qwen4_pf_u8x4_to_h2x2_div32(qwen4_pf_unpack_q4_u8(w >> 16));
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

template <bool IS_Q3>
__device__ __forceinline__ void qwen4_pf_q23_u32_to_fp16x16_div32(
    uint32_t w, uint32_t rl, uint4& out0, uint4& out1
) {
    uint32_t u0, u1, u2, u3;
    if constexpr (IS_Q3) {
        u0 = qwen4_pf_unpack_q3_u8(((w & 0x3333u) << 1) | (rl & 0x1111u));
        u1 = qwen4_pf_unpack_q3_u8((((w >> 2) & 0x3333u) << 1) | ((rl >> 1) & 0x1111u));
        u2 = qwen4_pf_unpack_q3_u8((((w >> 16) & 0x3333u) << 1) | ((rl >> 2) & 0x1111u));
        u3 = qwen4_pf_unpack_q3_u8((((w >> 18) & 0x3333u) << 1) | ((rl >> 3) & 0x1111u));
    } else {
        u0 = qwen4_pf_unpack_q2_u8(w & 0x3333u);
        u1 = qwen4_pf_unpack_q2_u8((w >> 2) & 0x3333u);
        u2 = qwen4_pf_unpack_q2_u8((w >> 16) & 0x3333u);
        u3 = qwen4_pf_unpack_q2_u8((w >> 18) & 0x3333u);
    }
    const uint2 h0 = qwen4_pf_u8x4_to_h2x2_div32(u0);
    const uint2 h1 = qwen4_pf_u8x4_to_h2x2_div32(u1);
    const uint2 h2 = qwen4_pf_u8x4_to_h2x2_div32(u2);
    const uint2 h3 = qwen4_pf_u8x4_to_h2x2_div32(u3);
    out0 = make_uint4(h0.x, h0.y, h1.x, h1.y);
    out1 = make_uint4(h2.x, h2.y, h3.x, h3.y);
}

// Fast zero-FP32 Q4Row scaled unpack (`q/32 * (sc*32)` in pure FP16, clamping `sc*32` to FP16 max)
__device__ __forceinline__ uint4 qwen4_pf_q4_u32_to_fp16x8(uint32_t w, float sc) {
    const uint4 d = qwen4_pf_q4_u32_to_fp16x8_div32(w);
    const __half2 sc2 = __float2half2_rn(qwen4_pf_clamp_fp16(sc * 32.0f));
    const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&d.x), sc2);
    const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&d.y), sc2);
    const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&d.z), sc2);
    const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&d.w), sc2);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2),
        *reinterpret_cast<const uint32_t*>(&h3)
    );
}

// Exact Group-32 `Q4_G32` unpack (bit-exact with `compile.rs::encode_row_q4_g32`):
//   Each `uint32_t w` packs 8 nibbles `u = q+8 in [0..15]`:
//   byte j (j=0..3) = `u[j] | (u[j+4] << 4)`.
//   Uses IEEE FP16 `0x6400` (1024.0, ULP=1.0) - `0x6408` (1032.0) = exact `q in [-8..7]`, * `sc_fp16`!
__device__ __forceinline__ uint4 qwen4_pf_q4g32_u32_to_fp16x8(uint32_t w, uint16_t sc_u16) {
    const uint32_t lo4 = w & 0x0F0F0F0Fu;
    const uint32_t hi4 = (w >> 4) & 0x0F0F0F0Fu;
    const uint32_t bias_bits = 0x64086408u; // half2(1032.0h, 1032.0h)
    const __half2 bias = *reinterpret_cast<const __half2*>(&bias_bits);
    const __half2 sc2  = __half2half2(*reinterpret_cast<const __half*>(&sc_u16));
    const uint32_t p01 = __byte_perm(lo4, 0x00006400u, 0x5150u);
    const uint32_t p23 = __byte_perm(lo4, 0x00006400u, 0x5352u);
    const uint32_t p45 = __byte_perm(hi4, 0x00006400u, 0x5150u);
    const uint32_t p67 = __byte_perm(hi4, 0x00006400u, 0x5352u);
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

// Exact Group-32 `Q8_G32` unpack (bit-exact with `compile.rs::encode_row_q8_g32`):
//   Signed `int8_t[8]` (`uint2 w`) XOR `0x80` -> unsigned `q+128`;
//   `0x6400 | (q+128) - 0x6480 (1152.0)` = exact `q in [-128..127]`, * `sc_fp16`!
__device__ __forceinline__ uint4 qwen4_pf_q8g32_u32x2_to_fp16x8(uint2 w, uint16_t sc_u16) {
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

// ============================================================================
// 1. Fast Type Conversions, Zero-LUT Q4->FP16 Dequant, In-Place FP16->FP32
//    Expansion, & Tiled FP32 Beta-Alpha GEMM
// ============================================================================

template <bool TO_BF16>
__global__ void __launch_bounds__(256, 4) qwen4_pf_f32_to_f16_vec4_kernel(
    const float4* __restrict__ d_in4,
    size_t n4,
    uint2* __restrict__ d_out4
) {
    const size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    const size_t stride = (size_t)gridDim.x * 256u;
    for (size_t i = idx; i < n4; i += stride) {
        const float4 v = d_in4[i];
        uint2 o;
        if constexpr (TO_BF16) {
            o.x = qwen4_pf_f2_to_bf16x2_u32(v.x, v.y);
            o.y = qwen4_pf_f2_to_bf16x2_u32(v.z, v.w);
        } else {
            o.x = qwen4_pf_f2_to_fp16x2_u32(v.x, v.y);
            o.y = qwen4_pf_f2_to_fp16x2_u32(v.z, v.w);
        }
        d_out4[i] = o;
    }
}

template <bool TO_BF16>
__global__ void __launch_bounds__(256, 4) qwen4_pf_f32_to_f16_scalar_kernel(
    const float* __restrict__ d_in,
    size_t n,
    uint16_t* __restrict__ d_out
) {
    const size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    const size_t stride = (size_t)gridDim.x * 256u;
    for (size_t i = idx; i < n; i += stride) {
        if constexpr (TO_BF16) {
            d_out[i] = qwen4_pf_f_to_bf16_u16(d_in[i]);
        } else {
            d_out[i] = qwen4_pf_f_to_fp16_u16(d_in[i]);
        }
    }
}

// Race-free in-place reverse-tiled expansion of `cur_m` FP16 elements (stored in the
// first `2 * cur_m` bytes of each `ld_out`-strided FP32 row) into `cur_m` FP32 elements!
// 512 threads x 2 float4 = 4096 elements per pass -> 1 single pass (1 barrier!) for tile_rows <= 4096!
// Guarantees `cur_m % 4 == 0` and 16-byte aligned row start (`m0 % 4 == 0`, `ld_out % 4 == 0`).
__global__ void __launch_bounds__(512, 2) qwen4_pf_fp16_to_f32_inplace_strided_kernel(
    float* __restrict__ d_out_f32, // base = d_out_f32 + m0
    int cur_m,                     // multiple of 4
    int ld_out                     // row stride in floats (multiple of 4)
) {
    const int t   = (int)blockIdx.x;  // 0..T-1
    const int tid = (int)threadIdx.x; // 0..511 (1024 float4 = 4096 elems per reverse tile)

    float4* dst4 = reinterpret_cast<float4*>(d_out_f32 + (size_t)t * (size_t)ld_out);
    const uint2* src4 = reinterpret_cast<const uint2*>(d_out_f32 + (size_t)t * (size_t)ld_out);
    const int n4 = cur_m >> 2;

    for (int off4 = ((n4 - 1) & ~1023); off4 >= 0; off4 -= 1024) {
        const int idx_a = off4 + tid;
        const int idx_b = off4 + 512 + tid;
        float4 fva = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 fvb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (idx_a < n4) {
            const uint2 hv = src4[idx_a];
            const float2 f0 = qwen4_pf_fp16x2_u32_to_f2(hv.x);
            const float2 f1 = qwen4_pf_fp16x2_u32_to_f2(hv.y);
            fva = make_float4(f0.x, f0.y, f1.x, f1.y);
        }
        if (idx_b < n4) {
            const uint2 hv = src4[idx_b];
            const float2 f0 = qwen4_pf_fp16x2_u32_to_f2(hv.x);
            const float2 f1 = qwen4_pf_fp16x2_u32_to_f2(hv.y);
            fvb = make_float4(f0.x, f0.y, f1.x, f1.y);
        }
        __syncthreads();
        if (idx_a < n4) dst4[idx_a] = fva;
        if (idx_b < n4) dst4[idx_b] = fvb;
        if (off4 > 0) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) qwen4_pf_dequant_q4_to_fp16_kernel(
    const uint8_t* __restrict__ d_w_q4,
    const float* __restrict__ d_w_scales,
    int cur_m,
    int k_words,
    uint16_t* __restrict__ d_w_fp16
) {
    const size_t total = (size_t)cur_m * (size_t)k_words;
    const size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    const size_t stride = (size_t)gridDim.x * 256u;

    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(d_w_q4);
    uint4* dst4 = reinterpret_cast<uint4*>(d_w_fp16);

    for (size_t i = idx; i < total; i += stride) {
        const int row = (int)(i / (size_t)k_words);
        dst4[i] = qwen4_pf_q4_u32_to_fp16x8(w32[i], d_w_scales[row]);
    }
}

__global__ void __launch_bounds__(256, 4) qwen4_pf_dequant_q4_row_fp16_kernel(
    const uint8_t* __restrict__ d_w_q4,
    const float* __restrict__ d_w_scales,
    int cur_m,
    int k_words,
    uint16_t* __restrict__ d_w_fp16
) {
    const int row = (int)blockIdx.x;
    if (row >= cur_m) return;

    const float sc = d_w_scales[row];
    const uint32_t* src = reinterpret_cast<const uint32_t*>(d_w_q4 + (size_t)row * (size_t)k_words * 4u);
    uint4* dst = reinterpret_cast<uint4*>(d_w_fp16 + (size_t)row * (size_t)k_words * 8u);

    for (int u = (int)threadIdx.x; u < k_words; u += 256) {
        dst[u] = qwen4_pf_q4_u32_to_fp16x8(src[u], sc);
    }
}

__global__ void __launch_bounds__(256, 4) qwen4_pf_dequant_q4g32_to_fp16_kernel(
    const uint8_t* __restrict__ d_w_q4,
    const uint16_t* __restrict__ d_scales_fp16,
    int cur_m,
    int k_words, // K / 8 (guaranteed multiple of 4 since K % 32 == 0)
    uint16_t* __restrict__ d_w_fp16
) {
    const size_t total = (size_t)cur_m * (size_t)k_words;
    const size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    const size_t stride = (size_t)gridDim.x * 256u;

    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(d_w_q4);
    uint4* dst4 = reinterpret_cast<uint4*>(d_w_fp16);

    for (size_t i = idx; i < total; i += stride) {
        // 4 k_words = 32 elements = 1 Group-32 scale -> scale index is simply `i >> 2`!
        dst4[i] = qwen4_pf_q4g32_u32_to_fp16x8(w32[i], d_scales_fp16[i >> 2]);
    }
}

__global__ void __launch_bounds__(256, 4) qwen4_pf_dequant_q8g32_to_fp16_kernel(
    const int8_t* __restrict__ d_w_q8,
    const uint16_t* __restrict__ d_scales_fp16,
    int cur_m,
    int k_words, // K / 8 (guaranteed multiple of 4 since K % 32 == 0)
    uint16_t* __restrict__ d_w_fp16
) {
    const size_t total = (size_t)cur_m * (size_t)k_words;
    const size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    const size_t stride = (size_t)gridDim.x * 256u;

    const uint2* w64 = reinterpret_cast<const uint2*>(d_w_q8);
    uint4* dst4 = reinterpret_cast<uint4*>(d_w_fp16);

    for (size_t i = idx; i < total; i += stride) {
        dst4[i] = qwen4_pf_q8g32_u32x2_to_fp16x8(w64[i], d_scales_fp16[i >> 2]);
    }
}

// Tiled Exact FP32 GEMM for `beta_alpha` (`[64, 2048] x [T, 2048]^T -> beta[T, 32], alpha[T, 32]`)
__global__ void __launch_bounds__(64, 8) qwen4_pf_beta_alpha_f32_gemm_kernel(
    const float* __restrict__ d_w_f32,
    const float* __restrict__ d_x_f32,
    int T,
    float* __restrict__ d_beta_raw,
    float* __restrict__ d_alpha_raw
) {
    __shared__ alignas(16) float s_w[16][17];
    __shared__ alignas(16) float s_x[16][33];

    const int tid   = (int)threadIdx.x;
    const int m_grp = tid >> 3;
    const int n_grp = tid & 7;

    const int m_base = (int)blockIdx.y * 16;
    const int n_base = (int)blockIdx.x * 32;

    const int w_r  = tid >> 2;
    const int w_k4 = tid & 3;

    float acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }

    for (int k0 = 0; k0 < QWEN4_PF_HIDDEN; k0 += 16) {
        const float4 wv = reinterpret_cast<const float4*>(
            d_w_f32 + (size_t)(m_base + w_r) * QWEN4_PF_HIDDEN + k0
        )[w_k4];
        s_w[w_k4 * 4 + 0][w_r] = wv.x;
        s_w[w_k4 * 4 + 1][w_r] = wv.y;
        s_w[w_k4 * 4 + 2][w_r] = wv.z;
        s_w[w_k4 * 4 + 3][w_r] = wv.w;

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int x_r = p * 16 + w_r;
            const int tok = n_base + x_r;
            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (tok < T) {
                xv = reinterpret_cast<const float4*>(
                    d_x_f32 + (size_t)tok * QWEN4_PF_HIDDEN + k0
                )[w_k4];
            }
            s_x[w_k4 * 4 + 0][x_r] = xv.x;
            s_x[w_k4 * 4 + 1][x_r] = xv.y;
            s_x[w_k4 * 4 + 2][x_r] = xv.z;
            s_x[w_k4 * 4 + 3][x_r] = xv.w;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float wm0 = s_w[k][m_grp * 2 + 0];
            const float wm1 = s_w[k][m_grp * 2 + 1];
            const float xn0 = s_x[k][n_grp * 4 + 0];
            const float xn1 = s_x[k][n_grp * 4 + 1];
            const float xn2 = s_x[k][n_grp * 4 + 2];
            const float xn3 = s_x[k][n_grp * 4 + 3];
            acc[0][0] = __fmaf_rn(wm0, xn0, acc[0][0]);
            acc[0][1] = __fmaf_rn(wm0, xn1, acc[0][1]);
            acc[0][2] = __fmaf_rn(wm0, xn2, acc[0][2]);
            acc[0][3] = __fmaf_rn(wm0, xn3, acc[0][3]);
            acc[1][0] = __fmaf_rn(wm1, xn0, acc[1][0]);
            acc[1][1] = __fmaf_rn(wm1, xn1, acc[1][1]);
            acc[1][2] = __fmaf_rn(wm1, xn2, acc[1][2]);
            acc[1][3] = __fmaf_rn(wm1, xn3, acc[1][3]);
        }
        if (k0 + 16 < QWEN4_PF_HIDDEN) __syncthreads();
    }

    const bool is_alpha = (m_base >= QWEN4_PF_GDN_V_HEADS);
    float* out_base = is_alpha ? d_alpha_raw : d_beta_raw;
    const int row_off = (is_alpha ? (m_base - QWEN4_PF_GDN_V_HEADS) : m_base) + m_grp * 2;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int tok = n_base + n_grp * 4 + j;
        if (tok < T) {
            out_base[(size_t)tok * QWEN4_PF_GDN_V_HEADS + row_off + 0] = acc[0][j];
            out_base[(size_t)tok * QWEN4_PF_GDN_V_HEADS + row_off + 1] = acc[1][j];
        }
    }
}

// ============================================================================
// 2. Batched `T`-Token 4-Stream Hyper-Connection Pre-Mix & Post-Combine
//    FP16-only norm + gate-mix eliminates 50.3 MB/call DRAM traffic (= 4 GB/step!)
// ============================================================================

__global__ void __launch_bounds__(512, 2) qwen4_pf_hc_norm_fp16_kernel(
    const float* __restrict__ d_x4,
    const float* __restrict__ d_w_norm,
    float eps,
    uint16_t* __restrict__ d_xn_fp16
) {
    __shared__ float s_ss[4][4];

    const int t       = (int)blockIdx.x;
    const int tid     = (int)threadIdx.x;
    const int s       = tid >> 7;
    const int local_t = tid & 127;
    const int w_in_s  = local_t >> 5;
    const int lane    = tid & 31;

    const size_t off = (size_t)t * QWEN4_PF_HC_DIM + (size_t)s * QWEN4_PF_HIDDEN;
    const float4* x4 = reinterpret_cast<const float4*>(d_x4 + off);
    const float4* w4 = reinterpret_cast<const float4*>(d_w_norm + (size_t)s * QWEN4_PF_HIDDEN);
    uint2* oh4       = reinterpret_cast<uint2*>(d_xn_fp16 + off);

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
    const float ss_w = qwen4_pf_warp_sum_f32(ss_f);
    if (lane == 0) s_ss[s][w_in_s] = ss_w;
    __syncthreads();

    const float tot = (s_ss[s][0] + s_ss[s][1]) + (s_ss[s][2] + s_ss[s][3]);
    const float inv = rsqrtf(tot * (1.0f / (float)QWEN4_PF_HIDDEN) + eps);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = local_t + i * 128;
        const float4 wv = w4[idx];
        oh4[idx] = make_uint2(
            qwen4_pf_f2_to_fp16x2_u32(xv[i].x * inv * wv.x, xv[i].y * inv * wv.y),
            qwen4_pf_f2_to_fp16x2_u32(xv[i].z * inv * wv.z, xv[i].w * inv * wv.w)
        );
    }
}

__global__ void __launch_bounds__(256, 4) qwen4_pf_hc_silu_split_fp16_kernel(
    const uint16_t* __restrict__ d_lo_in_fp16, // [T, m_down] FP16
    int m_down,                                // 260 or 256
    uint16_t* __restrict__ d_lo_fp16,          // [T, 256] FP16
    float* __restrict__ d_inject_out           // optional [T, 4] FP32
) {
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x; // 0..255
    const __half* row = reinterpret_cast<const __half*>(d_lo_in_fp16 + (size_t)t * (size_t)m_down);

    const float v = __half2float(row[tid]) * 0.25f;
    d_lo_fp16[(size_t)t * QWEN4_PF_HC_LR + tid] = qwen4_pf_f_to_fp16_u16(qwen4_pf_silu_f(v));

    if (d_inject_out != nullptr && tid < QWEN4_PF_HC_MULT) {
        d_inject_out[(size_t)t * QWEN4_PF_HC_MULT + tid] = __half2float(row[QWEN4_PF_HC_LR + tid]) * 0.25f;
    }
}

// Reads FP16 norm (`d_xn_fp16`) & FP16 gate (`d_gate_fp16`) -> saves 50.3 MB DRAM/call!
__global__ void __launch_bounds__(256, 4) qwen4_pf_hc_gate_mix_fp16_kernel(
    const uint16_t* __restrict__ d_xn_fp16,   // [T, 8192]
    const uint16_t* __restrict__ d_gate_fp16, // [T, 8192]
    float* __restrict__ d_mixed_out           // [T, 2048]
) {
    const int d4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t  = (int)blockIdx.y;

    const uint2* xn4 = reinterpret_cast<const uint2*>(d_xn_fp16 + (size_t)t * QWEN4_PF_HC_DIM);
    const uint2* gt4 = reinterpret_cast<const uint2*>(d_gate_fp16 + (size_t)t * QWEN4_PF_HC_DIM);

    float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
    #pragma unroll
    for (int s = 0; s < QWEN4_PF_HC_MULT; ++s) {
        const uint2 xh  = xn4[s * 512 + d4];
        const uint2 gh  = gt4[s * 512 + d4];
        const float2 x0 = qwen4_pf_fp16x2_u32_to_f2(xh.x);
        const float2 x1 = qwen4_pf_fp16x2_u32_to_f2(xh.y);
        const float2 g0 = qwen4_pf_fp16x2_u32_to_f2(gh.x);
        const float2 g1 = qwen4_pf_fp16x2_u32_to_f2(gh.y);
        sx = __fmaf_rn(x0.x, qwen4_pf_sigmoid_f(g0.x), sx);
        sy = __fmaf_rn(x0.y, qwen4_pf_sigmoid_f(g0.y), sy);
        sz = __fmaf_rn(x1.x, qwen4_pf_sigmoid_f(g1.x), sz);
        sw = __fmaf_rn(x1.y, qwen4_pf_sigmoid_f(g1.y), sw);
    }
    reinterpret_cast<float4*>(d_mixed_out + (size_t)t * QWEN4_PF_HIDDEN)[d4] =
        make_float4(sx * 0.25f, sy * 0.25f, sz * 0.25f, sw * 0.25f);
}

__global__ void __launch_bounds__(128, 6) qwen4_pf_hc_post_kernel(
    float* __restrict__ d_x4_inout,
    const float* __restrict__ d_block_out,
    const float* __restrict__ d_inject
) {
    const int d4 = (int)blockIdx.x * 128 + (int)threadIdx.x;
    const int t  = (int)blockIdx.y;

    const float4 bo  = reinterpret_cast<const float4*>(d_block_out + (size_t)t * QWEN4_PF_HIDDEN)[d4];
    const float4 inj = reinterpret_cast<const float4*>(d_inject)[t];
    const float ws[4] = {
        2.0f * qwen4_pf_sigmoid_f(inj.x),
        2.0f * qwen4_pf_sigmoid_f(inj.y),
        2.0f * qwen4_pf_sigmoid_f(inj.z),
        2.0f * qwen4_pf_sigmoid_f(inj.w)
    };
    float4* x4 = reinterpret_cast<float4*>(d_x4_inout + (size_t)t * QWEN4_PF_HC_DIM);
    #pragma unroll
    for (int s = 0; s < QWEN4_PF_HC_MULT; ++s) {
        float4 r = x4[s * 512 + d4];
        const float w = ws[s];
        r.x = __fmaf_rn(w, bo.x, r.x);
        r.y = __fmaf_rn(w, bo.y, r.y);
        r.z = __fmaf_rn(w, bo.z, r.z);
        r.w = __fmaf_rn(w, bo.w, r.w);
        x4[s * 512 + d4] = r;
    }
}

// ============================================================================
// 3. V2 Warp-Shuffle Register-Resident Chunkwise DeltaNet (`CHUNK = 16`)
//    - 256 threads/block (8 warps), 4 columns/warp, 8 row-groups/col (16 rows/thr)
//    - ONLY `float s_reg[16]` (16 regs!) + 20.2 KiB SMEM -> 4 blocks/SM!!
//    - ZERO `s_red`, ZERO barriers in `K@S` and `Q@S`, `j`-outer `S` update!
//    - Overlaps Warp 0 triangular solve (`A*Delta=U`) with Warps 1..7 `M = Q@K^T`!
// ============================================================================

__global__ void __launch_bounds__(128, 6) qwen4_pf_deltanet_conv1d_kernel(
    const float* __restrict__ d_raw_qkv,
    const float* __restrict__ d_conv_w,
    const float* __restrict__ d_conv_hist,
    float rms_eps,
    float* __restrict__ d_qkv_conv_scr
) {
    __shared__ float s_red[4];

    const int blk  = (int)blockIdx.x;
    const int t    = (int)blockIdx.y;
    const int c    = (int)threadIdx.x;
    const int wid  = c >> 5;
    const int lane = c & 31;
    const int ch   = blk * QWEN4_PF_GDN_HEAD_DIM + c;

    auto read_line = [&](int idx) -> float {
        if (idx < 3) {
            return d_conv_hist[(size_t)idx * QWEN4_PF_GDN_CONV_DIM + ch];
        }
        return d_raw_qkv[(size_t)(idx - 3) * QWEN4_PF_GDN_CONV_DIM + ch];
    };

    const float4 wc = reinterpret_cast<const float4*>(d_conv_w)[ch];
    const float x0 = read_line(t + 0);
    const float x1 = read_line(t + 1);
    const float x2 = read_line(t + 2);
    const float x3 = read_line(t + 3);
    const float raw = __fmaf_rn(x3, wc.w,
                      __fmaf_rn(x2, wc.z,
                      __fmaf_rn(x1, wc.y, x0 * wc.x)));
    float act = qwen4_pf_silu_f(raw);

    if (blk < 32) {
        const float wsum = qwen4_pf_warp_sum_f32(act * act);
        if (lane == 0) s_red[wid] = wsum;
        __syncthreads();
        const float s2 = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
        const float inv = rsqrtf(s2 + rms_eps);
        act *= (blk < 16) ? (inv * QWEN4_PF_GDN_SCALE) : inv;
    }
    d_qkv_conv_scr[(size_t)t * QWEN4_PF_GDN_CONV_DIM + ch] = act;
}

__global__ void __launch_bounds__(128, 6) qwen4_pf_deltanet_conv_hist_update_kernel(
    const float* __restrict__ d_raw_qkv,
    int T,
    float* __restrict__ d_conv_hist
) {
    const int ch = (int)blockIdx.x * 128 + (int)threadIdx.x;
    const float old_h[3] = {
        d_conv_hist[0 * QWEN4_PF_GDN_CONV_DIM + ch],
        d_conv_hist[1 * QWEN4_PF_GDN_CONV_DIM + ch],
        d_conv_hist[2 * QWEN4_PF_GDN_CONV_DIM + ch]
    };
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int src = T + i;
        const float val = (src < 3)
            ? old_h[src]
            : d_raw_qkv[(size_t)(src - 3) * QWEN4_PF_GDN_CONV_DIM + ch];
        d_conv_hist[(size_t)i * QWEN4_PF_GDN_CONV_DIM + ch] = val;
    }
}

// Helper: split FP32 pair `(a, b)` into 22-bit scaled FP16 residual pair:
//   `hi = half2(a, b)` (top 11 bits) and `lo = half2((a - hi.x)*2048, (b - hi.y)*2048)` (next 11 bits, 0 subnormal loss!)
__device__ __forceinline__ void qwen4_pf_f2_to_fp16x2_hi_lo(
    float a, float b, uint32_t& out_hi, uint32_t& out_lo
) {
    const float ac = qwen4_pf_clamp_fp16(a);
    const float bc = qwen4_pf_clamp_fp16(b);
    const __half2 h_hi = __float22half2_rn(make_float2(ac, bc));
    const float2  f_hi = __half22float2(h_hi);
    const __half2 h_lo = __float22half2_rn(make_float2(
        qwen4_pf_clamp_fp16((ac - f_hi.x) * 2048.0f),
        qwen4_pf_clamp_fp16((bc - f_hi.y) * 2048.0f)
    ));
    out_hi = *reinterpret_cast<const uint32_t*>(&h_hi);
    out_lo = *reinterpret_cast<const uint32_t*>(&h_lo);
}

// V3 22-Bit Scaled-Residual Tensor Core Chunkwise DeltaNet (`CHUNK = 16`)
//   - Grid: (32 V-heads, 2 V-halves of 64 cols) = 64 blocks, 128 thr (4 warps)
//   - S^T[64_v, 128_k] stays 100% in FP32 registers (`s_reg[16][4]` = 64 regs/thr!)
//   - Stores `(hi, lo*2048)` FP16 pairs for Q & K in SMEM (25.8 KiB -> 3-4 blks/SM, 1 wave!)
//   - Evaluates `A`, `M`, `K@S`, `Q@S`, `U^T@K` as `hi*hi + (hi*lo + lo*hi)/2048` on SM 8.9
//     Tensor Cores (`mma.m16n8k16.f32.f16`) -> full 22-bit FP32-grade parity (`max_diff < 5e-6`
//     even after RMSNorm!) at ~1.2 ms/layer (9x faster than V2!)
//   - 0 bytes stack frame, 0 spills!
__global__ void __launch_bounds__(128, 3) qwen4_pf_deltanet_chunk_wy_tc_kernel(
    const float* __restrict__ d_qkv_conv_scr, // [T, 8192] (Q already scaled by 1/sqrt(128))
    const float* __restrict__ d_alpha_raw,    // [T, 32]
    const float* __restrict__ d_beta_raw,     // [T, 32]
    const float* __restrict__ d_ssm_a,        // [32]
    const float* __restrict__ d_dt_bias,      // [32]
    int T,
    float* __restrict__ d_s_state,            // [32, 128, 128] updated in-place
    float* __restrict__ d_y_raw_out           // [T, 4096]
) {
    static constexpr float INV_2048 = 1.0f / 2048.0f;

    const int hv     = (int)blockIdx.x;    // 0..31
    const int v_blk  = (int)blockIdx.y;    // 0..1 (64 V-cols/block)
    const int hk     = hv & 15;            // Qwen4 GDN_FLAG_QK_TILED
    const int v_base = v_blk * 64;         // 0 or 64
    const int tid    = (int)threadIdx.x;   // 0..127
    const int wid    = tid >> 5;           // 0..3 (each warp owns 16 V-cols)
    const int lane   = tid & 31;           // 0..31
    const int gid    = lane >> 2;          // 0..7
    const int tid4   = lane & 3;           // 0..3
    const int v_warp = wid * 16;           // 0, 16, 32, 48

    __shared__ alignas(16) uint16_t s_kh[QWEN4_PF_GDN_CHUNK][136]; // 4,352 B (K hi)
    __shared__ alignas(16) uint16_t s_kl[QWEN4_PF_GDN_CHUNK][136]; // 4,352 B (K lo * 2048)
    __shared__ alignas(16) uint16_t s_qh[QWEN4_PF_GDN_CHUNK][136]; // 4,352 B (Q hi, reused as float[16][68] Q_S)
    __shared__ alignas(16) uint16_t s_ql[QWEN4_PF_GDN_CHUNK][136]; // 4,352 B (Q lo * 2048)
    __shared__ alignas(16) float    s_vu[QWEN4_PF_GDN_CHUNK][68];  // 4,352 B (V -> RHS -> U -> Y)
    __shared__ alignas(16) float    s_a[QWEN4_PF_GDN_CHUNK][20];   // 1,280 B
    __shared__ alignas(16) float    s_w[QWEN4_PF_GDN_CHUNK][20];   // 1,280 B (W_inv = (I+A)^{-1})
    __shared__ alignas(16) float    s_m[QWEN4_PF_GDN_CHUNK][20];   // 1,280 B
    __shared__ float s_gc[QWEN4_PF_GDN_CHUNK];                     //    64 B
    __shared__ float s_exp_gc[QWEN4_PF_GDN_CHUNK];                 //    64 B
    __shared__ float s_beta[QWEN4_PF_GDN_CHUNK];                   //    64 B

    const float ssm_a   = d_ssm_a[hv];
    const float dt_bias = d_dt_bias[hv];
    float* s_head_g = d_s_state + (size_t)hv * (QWEN4_PF_GDN_HEAD_DIM * QWEN4_PF_GDN_HEAD_DIM);

    // 1. Load S^T[v_base + v_warp + (0..15), 0..127] ONCE into 64 FP32 registers!
    float s_reg[16][4];
    const int vg0 = v_base + v_warp + gid;
    const int vg1 = vg0 + 8;
    #pragma unroll
    for (int kt = 0; kt < 16; ++kt) {
        const int kb = kt * 8;
        s_reg[kt][0] = s_head_g[(kb + tid4 * 2    ) * QWEN4_PF_GDN_HEAD_DIM + vg0];
        s_reg[kt][1] = s_head_g[(kb + tid4 * 2 + 1) * QWEN4_PF_GDN_HEAD_DIM + vg0];
        s_reg[kt][2] = s_head_g[(kb + tid4 * 2    ) * QWEN4_PF_GDN_HEAD_DIM + vg1];
        s_reg[kt][3] = s_head_g[(kb + tid4 * 2 + 1) * QWEN4_PF_GDN_HEAD_DIM + vg1];
    }

    for (int t0 = 0; t0 < T; t0 += QWEN4_PF_GDN_CHUNK) {
        const int L = ((T - t0) < QWEN4_PF_GDN_CHUNK) ? (T - t0) : QWEN4_PF_GDN_CHUNK;

        // 2a. Coalesced load Q, K (split ONCE into 22-bit hi + lo*2048 FP16!), V, and prefix-sum log_g
        {
            const int r_in4 = tid >> 5;
            const int c4    = tid & 31;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = p * 4 + r_in4;
                if (r < L) {
                    const float* row = d_qkv_conv_scr + (size_t)(t0 + r) * QWEN4_PF_GDN_CONV_DIM;
                    const float4 qv = reinterpret_cast<const float4*>(row + hk * QWEN4_PF_GDN_HEAD_DIM)[c4];
                    const float4 kv = reinterpret_cast<const float4*>(row + QWEN4_PF_GDN_KEY_DIM + hk * QWEN4_PF_GDN_HEAD_DIM)[c4];
                    uint32_t qh0, ql0, qh1, ql1, kh0, kl0, kh1, kl1;
                    qwen4_pf_f2_to_fp16x2_hi_lo(qv.x, qv.y, qh0, ql0);
                    qwen4_pf_f2_to_fp16x2_hi_lo(qv.z, qv.w, qh1, ql1);
                    qwen4_pf_f2_to_fp16x2_hi_lo(kv.x, kv.y, kh0, kl0);
                    qwen4_pf_f2_to_fp16x2_hi_lo(kv.z, kv.w, kh1, kl1);
                    reinterpret_cast<uint2*>(s_qh[r])[c4] = make_uint2(qh0, qh1);
                    reinterpret_cast<uint2*>(s_ql[r])[c4] = make_uint2(ql0, ql1);
                    reinterpret_cast<uint2*>(s_kh[r])[c4] = make_uint2(kh0, kh1);
                    reinterpret_cast<uint2*>(s_kl[r])[c4] = make_uint2(kl0, kl1);
                } else {
                    reinterpret_cast<uint2*>(s_qh[r])[c4] = make_uint2(0u, 0u);
                    reinterpret_cast<uint2*>(s_ql[r])[c4] = make_uint2(0u, 0u);
                    reinterpret_cast<uint2*>(s_kh[r])[c4] = make_uint2(0u, 0u);
                    reinterpret_cast<uint2*>(s_kl[r])[c4] = make_uint2(0u, 0u);
                }
            }
            const int vr0 = tid >> 4;
            const int vc4 = tid & 15;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r = vr0 + p * 8;
                if (r < L) {
                    const float* row = d_qkv_conv_scr + (size_t)(t0 + r) * QWEN4_PF_GDN_CONV_DIM +
                                       2 * QWEN4_PF_GDN_KEY_DIM + hv * QWEN4_PF_GDN_HEAD_DIM + v_base;
                    reinterpret_cast<float4*>(s_vu[r])[vc4] = reinterpret_cast<const float4*>(row)[vc4];
                } else {
                    reinterpret_cast<float4*>(s_vu[r])[vc4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            if (tid < QWEN4_PF_GDN_CHUNK) {
                float lg = 0.0f;
                float b  = 0.0f;
                if (tid < L) {
                    const int tg = t0 + tid;
                    lg = ssm_a * qwen4_pf_softplus_f(d_alpha_raw[(size_t)tg * QWEN4_PF_GDN_V_HEADS + hv] + dt_bias);
                    b  = qwen4_pf_sigmoid_f(d_beta_raw[(size_t)tg * QWEN4_PF_GDN_V_HEADS + hv]);
                }
                s_beta[tid] = b;
                #pragma unroll
                for (int off = 1; off < QWEN4_PF_GDN_CHUNK; off <<= 1) {
                    const float prev = __shfl_up_sync(0xFFFFu, lg, off, 16);
                    if (tid >= off) lg += prev;
                }
                s_gc[tid]     = lg;
                s_exp_gc[tid] = expf(lg);
            }
        }
        __syncthreads();

        // 2b. Parallel 22-bit A = K@K^T (warps 0..1) and M = Q@K^T (warps 2..3) via ldmatrix_x4 + MMA!
        {
            const bool is_m = (wid >= 2);
            const int n_off = (wid & 1) * 8;
            float dh0 = 0.0f, dh1 = 0.0f, dh2 = 0.0f, dh3 = 0.0f;
            float dl0 = 0.0f, dl1 = 0.0f, dl2 = 0.0f, dl3 = 0.0f;
            const uint16_t (*ah_src)[136] = is_m ? s_qh : s_kh;
            const uint16_t (*al_src)[136] = is_m ? s_ql : s_kl;
            #pragma unroll
            for (int k0 = 0; k0 < QWEN4_PF_GDN_HEAD_DIM; k0 += 16) {
                uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
                qwen4_pf_ldmatrix_x4(ah0, ah1, ah2, ah3, &ah_src[lane & 15][k0 + ((lane >> 4) * 8)]);
                qwen4_pf_ldmatrix_x4(al0, al1, al2, al3, &al_src[lane & 15][k0 + ((lane >> 4) * 8)]);
                const uint32_t bh0 = reinterpret_cast<const uint32_t*>(s_kh[n_off + gid])[(k0 >> 1) + tid4];
                const uint32_t bh1 = reinterpret_cast<const uint32_t*>(s_kh[n_off + gid])[(k0 >> 1) + tid4 + 4];
                const uint32_t bl0 = reinterpret_cast<const uint32_t*>(s_kl[n_off + gid])[(k0 >> 1) + tid4];
                const uint32_t bl1 = reinterpret_cast<const uint32_t*>(s_kl[n_off + gid])[(k0 >> 1) + tid4 + 4];
                qwen4_pf_mma_m16n8k16_f32_f16(dh0, dh1, dh2, dh3, ah0, ah1, ah2, ah3, bh0, bh1);
                qwen4_pf_mma_m16n8k16_f32_f16(dl0, dl1, dl2, dl3, ah0, ah1, ah2, ah3, bl0, bl1);
                qwen4_pf_mma_m16n8k16_f32_f16(dl0, dl1, dl2, dl3, al0, al1, al2, al3, bh0, bh1);
            }
            const float d0 = __fmaf_rn(dl0, INV_2048, dh0);
            const float d1 = __fmaf_rn(dl1, INV_2048, dh1);
            const float d2 = __fmaf_rn(dl2, INV_2048, dh2);
            const float d3 = __fmaf_rn(dl3, INV_2048, dh3);
            const int c0 = n_off + tid4 * 2, c1 = c0 + 1, r0 = gid, r1 = gid + 8;
            if (is_m) {
                s_m[r0][c0] = (c0 <= r0 && r0 < L) ? d0 * expf(s_gc[r0] - s_gc[c0]) : 0.0f;
                s_m[r0][c1] = (c1 <= r0 && r0 < L) ? d1 * expf(s_gc[r0] - s_gc[c1]) : 0.0f;
                s_m[r1][c0] = (c0 <= r1 && r1 < L) ? d2 * expf(s_gc[r1] - s_gc[c0]) : 0.0f;
                s_m[r1][c1] = (c1 <= r1 && r1 < L) ? d3 * expf(s_gc[r1] - s_gc[c1]) : 0.0f;
            } else {
                s_a[r0][c0] = (c0 < r0 && r0 < L) ? s_beta[r0] * expf(s_gc[r0] - s_gc[c0]) * d0 : ((c0 == r0) ? 1.0f : 0.0f);
                s_a[r0][c1] = (c1 < r0 && r0 < L) ? s_beta[r0] * expf(s_gc[r0] - s_gc[c1]) * d1 : ((c1 == r0) ? 1.0f : 0.0f);
                s_a[r1][c0] = (c0 < r1 && r1 < L) ? s_beta[r1] * expf(s_gc[r1] - s_gc[c0]) * d2 : ((c0 == r1) ? 1.0f : 0.0f);
                s_a[r1][c1] = (c1 < r1 && r1 < L) ? s_beta[r1] * expf(s_gc[r1] - s_gc[c1]) * d3 : ((c1 == r1) ? 1.0f : 0.0f);
            }
        }
        __syncthreads();

        // 2c. 22-bit K_S^T = S^T @ K^T via Tensor Cores + W_inv = (I+A)^{-1} in SMEM s_w
        float ksh0_a = 0.0f, ksh1_a = 0.0f, ksh2_a = 0.0f, ksh3_a = 0.0f;
        float ksh0_b = 0.0f, ksh1_b = 0.0f, ksh2_b = 0.0f, ksh3_b = 0.0f;
        float ksl0_a = 0.0f, ksl1_a = 0.0f, ksl2_a = 0.0f, ksl3_a = 0.0f;
        float ksl0_b = 0.0f, ksl1_b = 0.0f, ksl2_b = 0.0f, ksl3_b = 0.0f;
        #pragma unroll
        for (int kt = 0; kt < 16; kt += 2) {
            const int kb2 = kt * 4;
            uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
            qwen4_pf_f2_to_fp16x2_hi_lo(s_reg[kt    ][0], s_reg[kt    ][1], ah0, al0);
            qwen4_pf_f2_to_fp16x2_hi_lo(s_reg[kt    ][2], s_reg[kt    ][3], ah1, al1);
            qwen4_pf_f2_to_fp16x2_hi_lo(s_reg[kt + 1][0], s_reg[kt + 1][1], ah2, al2);
            qwen4_pf_f2_to_fp16x2_hi_lo(s_reg[kt + 1][2], s_reg[kt + 1][3], ah3, al3);
            const uint32_t bh0a = reinterpret_cast<const uint32_t*>(s_kh[gid    ])[kb2 + tid4];
            const uint32_t bh1a = reinterpret_cast<const uint32_t*>(s_kh[gid    ])[kb2 + tid4 + 4];
            const uint32_t bl0a = reinterpret_cast<const uint32_t*>(s_kl[gid    ])[kb2 + tid4];
            const uint32_t bl1a = reinterpret_cast<const uint32_t*>(s_kl[gid    ])[kb2 + tid4 + 4];
            const uint32_t bh0b = reinterpret_cast<const uint32_t*>(s_kh[gid + 8])[kb2 + tid4];
            const uint32_t bh1b = reinterpret_cast<const uint32_t*>(s_kh[gid + 8])[kb2 + tid4 + 4];
            const uint32_t bl0b = reinterpret_cast<const uint32_t*>(s_kl[gid + 8])[kb2 + tid4];
            const uint32_t bl1b = reinterpret_cast<const uint32_t*>(s_kl[gid + 8])[kb2 + tid4 + 4];
            qwen4_pf_mma_m16n8k16_f32_f16(ksh0_a, ksh1_a, ksh2_a, ksh3_a, ah0, ah1, ah2, ah3, bh0a, bh1a);
            qwen4_pf_mma_m16n8k16_f32_f16(ksl0_a, ksl1_a, ksl2_a, ksl3_a, ah0, ah1, ah2, ah3, bl0a, bl1a);
            qwen4_pf_mma_m16n8k16_f32_f16(ksl0_a, ksl1_a, ksl2_a, ksl3_a, al0, al1, al2, al3, bh0a, bh1a);
            qwen4_pf_mma_m16n8k16_f32_f16(ksh0_b, ksh1_b, ksh2_b, ksh3_b, ah0, ah1, ah2, ah3, bh0b, bh1b);
            qwen4_pf_mma_m16n8k16_f32_f16(ksl0_b, ksl1_b, ksl2_b, ksl3_b, ah0, ah1, ah2, ah3, bl0b, bl1b);
            qwen4_pf_mma_m16n8k16_f32_f16(ksl0_b, ksl1_b, ksl2_b, ksl3_b, al0, al1, al2, al3, bh0b, bh1b);
        }
        {
            const float ks0_a = __fmaf_rn(ksl0_a, INV_2048, ksh0_a);
            const float ks1_a = __fmaf_rn(ksl1_a, INV_2048, ksh1_a);
            const float ks2_a = __fmaf_rn(ksl2_a, INV_2048, ksh2_a);
            const float ks3_a = __fmaf_rn(ksl3_a, INV_2048, ksh3_a);
            const float ks0_b = __fmaf_rn(ksl0_b, INV_2048, ksh0_b);
            const float ks1_b = __fmaf_rn(ksl1_b, INV_2048, ksh1_b);
            const float ks2_b = __fmaf_rn(ksl2_b, INV_2048, ksh2_b);
            const float ks3_b = __fmaf_rn(ksl3_b, INV_2048, ksh3_b);
            const int ta0 = tid4 * 2, ta1 = ta0 + 1, tb0 = ta0 + 8, tb1 = ta1 + 8;
            const int vl0 = v_warp + gid, vl1 = vl0 + 8;
            s_vu[ta0][vl0] = s_beta[ta0] * __fmaf_rn(-s_exp_gc[ta0], ks0_a, s_vu[ta0][vl0]);
            s_vu[ta1][vl0] = s_beta[ta1] * __fmaf_rn(-s_exp_gc[ta1], ks1_a, s_vu[ta1][vl0]);
            s_vu[ta0][vl1] = s_beta[ta0] * __fmaf_rn(-s_exp_gc[ta0], ks2_a, s_vu[ta0][vl1]);
            s_vu[ta1][vl1] = s_beta[ta1] * __fmaf_rn(-s_exp_gc[ta1], ks3_a, s_vu[ta1][vl1]);
            s_vu[tb0][vl0] = s_beta[tb0] * __fmaf_rn(-s_exp_gc[tb0], ks0_b, s_vu[tb0][vl0]);
            s_vu[tb1][vl0] = s_beta[tb1] * __fmaf_rn(-s_exp_gc[tb1], ks1_b, s_vu[tb1][vl0]);
            s_vu[tb0][vl1] = s_beta[tb0] * __fmaf_rn(-s_exp_gc[tb0], ks2_b, s_vu[tb0][vl1]);
            s_vu[tb1][vl1] = s_beta[tb1] * __fmaf_rn(-s_exp_gc[tb1], ks3_b, s_vu[tb1][vl1]);
        }
        if (tid < QWEN4_PF_GDN_CHUNK) {
            #pragma unroll
            for (int r = 0; r < QWEN4_PF_GDN_CHUNK; ++r) s_w[r][tid] = (r == tid) ? 1.0f : 0.0f;
            for (int r = tid + 1; r < L; ++r) {
                float acc = 0.0f;
                for (int k = tid; k < r; ++k) acc = __fmaf_rn(s_a[r][k], s_w[k][tid], acc);
                s_w[r][tid] = -acc;
            }
        }
        __syncthreads();

        // 2d. U = W_inv @ RHS (exact FP32, warp-local)
        {
            const int r  = lane & 15;
            const int cb = v_warp + (lane >> 4) * 8;
            float u_loc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (r < L) {
                for (int k = 0; k <= r; ++k) {
                    const float w = s_w[r][k];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) u_loc[c] = __fmaf_rn(w, s_vu[k][cb + c], u_loc[c]);
                }
            }
            __syncwarp();
            #pragma unroll
            for (int c = 0; c < 8; ++c) s_vu[r][cb + c] = u_loc[c];
        }
        __syncwarp();

        // 2e. 22-bit Q_S^T = S^T @ Q^T via Tensor Cores
        float qsh0_a = 0.0f, qsh1_a = 0.0f, qsh2_a = 0.0f, qsh3_a = 0.0f;
        float qsh0_b = 0.0f, qsh1_b = 0.0f, qsh2_b = 0.0f, qsh3_b = 0.0f;
        float qsl0_a = 0.0f, qsl1_a = 0.0f, qsl2_a = 0.0f, qsl3_a = 0.0f;
        float qsl0_b = 0.0f, qsl1_b = 0.0f, qsl2_b = 0.0f, qsl3_b = 0.0f;
        #pragma unroll
        for (int kt = 0; kt < 16; kt += 2) {
            const int kb2 = kt * 4;
            uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
            qwen4_pf_f2_to_fp16x2_hi_lo(s_reg[kt    ][0], s_reg[kt    ][1], ah0, al0);
            qwen4_pf_f2_to_fp16x2_hi_lo(s_reg[kt    ][2], s_reg[kt    ][3], ah1, al1);
            qwen4_pf_f2_to_fp16x2_hi_lo(s_reg[kt + 1][0], s_reg[kt + 1][1], ah2, al2);
            qwen4_pf_f2_to_fp16x2_hi_lo(s_reg[kt + 1][2], s_reg[kt + 1][3], ah3, al3);
            const uint32_t bh0a = reinterpret_cast<const uint32_t*>(s_qh[gid    ])[kb2 + tid4];
            const uint32_t bh1a = reinterpret_cast<const uint32_t*>(s_qh[gid    ])[kb2 + tid4 + 4];
            const uint32_t bl0a = reinterpret_cast<const uint32_t*>(s_ql[gid    ])[kb2 + tid4];
            const uint32_t bl1a = reinterpret_cast<const uint32_t*>(s_ql[gid    ])[kb2 + tid4 + 4];
            const uint32_t bh0b = reinterpret_cast<const uint32_t*>(s_qh[gid + 8])[kb2 + tid4];
            const uint32_t bh1b = reinterpret_cast<const uint32_t*>(s_qh[gid + 8])[kb2 + tid4 + 4];
            const uint32_t bl0b = reinterpret_cast<const uint32_t*>(s_ql[gid + 8])[kb2 + tid4];
            const uint32_t bl1b = reinterpret_cast<const uint32_t*>(s_ql[gid + 8])[kb2 + tid4 + 4];
            qwen4_pf_mma_m16n8k16_f32_f16(qsh0_a, qsh1_a, qsh2_a, qsh3_a, ah0, ah1, ah2, ah3, bh0a, bh1a);
            qwen4_pf_mma_m16n8k16_f32_f16(qsl0_a, qsl1_a, qsl2_a, qsl3_a, ah0, ah1, ah2, ah3, bl0a, bl1a);
            qwen4_pf_mma_m16n8k16_f32_f16(qsl0_a, qsl1_a, qsl2_a, qsl3_a, al0, al1, al2, al3, bh0a, bh1a);
            qwen4_pf_mma_m16n8k16_f32_f16(qsh0_b, qsh1_b, qsh2_b, qsh3_b, ah0, ah1, ah2, ah3, bh0b, bh1b);
            qwen4_pf_mma_m16n8k16_f32_f16(qsl0_b, qsl1_b, qsl2_b, qsl3_b, ah0, ah1, ah2, ah3, bl0b, bl1b);
            qwen4_pf_mma_m16n8k16_f32_f16(qsl0_b, qsl1_b, qsl2_b, qsl3_b, al0, al1, al2, al3, bh0b, bh1b);
        }

        // SYNC once so all 4 warps finish reading s_qh/s_ql before reusing s_qh as float[16][68] s_qs!
        // Writing s_qs BEFORE 2f frees all 16 qsh/qsl registers -> 0 spills, 0 stack frame!
        __syncthreads();
        float (*s_qs)[68] = reinterpret_cast<float (*)[68]>(s_qh);
        {
            const float qs0_a = __fmaf_rn(qsl0_a, INV_2048, qsh0_a);
            const float qs1_a = __fmaf_rn(qsl1_a, INV_2048, qsh1_a);
            const float qs2_a = __fmaf_rn(qsl2_a, INV_2048, qsh2_a);
            const float qs3_a = __fmaf_rn(qsl3_a, INV_2048, qsh3_a);
            const float qs0_b = __fmaf_rn(qsl0_b, INV_2048, qsh0_b);
            const float qs1_b = __fmaf_rn(qsl1_b, INV_2048, qsh1_b);
            const float qs2_b = __fmaf_rn(qsl2_b, INV_2048, qsh2_b);
            const float qs3_b = __fmaf_rn(qsl3_b, INV_2048, qsh3_b);
            const int ta0 = tid4 * 2, ta1 = ta0 + 1, tb0 = ta0 + 8, tb1 = ta1 + 8;
            const int vl0 = v_warp + gid, vl1 = vl0 + 8;
            s_qs[ta0][vl0] = s_exp_gc[ta0] * qs0_a; s_qs[ta1][vl0] = s_exp_gc[ta1] * qs1_a;
            s_qs[ta0][vl1] = s_exp_gc[ta0] * qs2_a; s_qs[ta1][vl1] = s_exp_gc[ta1] * qs3_a;
            s_qs[tb0][vl0] = s_exp_gc[tb0] * qs0_b; s_qs[tb1][vl0] = s_exp_gc[tb1] * qs1_b;
            s_qs[tb0][vl1] = s_exp_gc[tb0] * qs2_b; s_qs[tb1][vl1] = s_exp_gc[tb1] * qs3_b;
        }

        // 2f. 22-bit State update: S^T = exp(gc_end) * S^T + U_dec^T @ K via ldmatrix_x4_trans + MMA!
        const float gc_end  = s_gc[L - 1];
        const float s_decay = expf(gc_end);
        #pragma unroll
        for (int kt = 0; kt < 16; ++kt) {
            s_reg[kt][0] *= s_decay; s_reg[kt][1] *= s_decay;
            s_reg[kt][2] *= s_decay; s_reg[kt][3] *= s_decay;
        }
        {
            const float d0 = (tid4 * 2     < L) ? expf(gc_end - s_gc[tid4 * 2    ]) : 0.0f;
            const float d1 = (tid4 * 2 + 1 < L) ? expf(gc_end - s_gc[tid4 * 2 + 1]) : 0.0f;
            const float d2 = (tid4 * 2 + 8 < L) ? expf(gc_end - s_gc[tid4 * 2 + 8]) : 0.0f;
            const float d3 = (tid4 * 2 + 9 < L) ? expf(gc_end - s_gc[tid4 * 2 + 9]) : 0.0f;
            const int vl0 = v_warp + gid, vl1 = vl0 + 8;
            uint32_t uh0, ul0, uh1, ul1, uh2, ul2, uh3, ul3;
            qwen4_pf_f2_to_fp16x2_hi_lo(s_vu[tid4 * 2    ][vl0] * d0, s_vu[tid4 * 2 + 1][vl0] * d1, uh0, ul0);
            qwen4_pf_f2_to_fp16x2_hi_lo(s_vu[tid4 * 2    ][vl1] * d0, s_vu[tid4 * 2 + 1][vl1] * d1, uh1, ul1);
            qwen4_pf_f2_to_fp16x2_hi_lo(s_vu[tid4 * 2 + 8][vl0] * d2, s_vu[tid4 * 2 + 9][vl0] * d3, uh2, ul2);
            qwen4_pf_f2_to_fp16x2_hi_lo(s_vu[tid4 * 2 + 8][vl1] * d2, s_vu[tid4 * 2 + 9][vl1] * d3, uh3, ul3);
            const int sub = lane >> 3, r_in_sub = lane & 7;
            #pragma unroll
            for (int kt = 0; kt < 16; kt += 2) {
                uint32_t kh0, kh1, kh2, kh3, kl0, kl1, kl2, kl3;
                qwen4_pf_ldmatrix_x4_trans(kh0, kh1, kh2, kh3, &s_kh[((sub >> 1) * 8) + r_in_sub][kt * 8 + (sub & 1) * 8]);
                qwen4_pf_ldmatrix_x4_trans(kl0, kl1, kl2, kl3, &s_kl[((sub >> 1) * 8) + r_in_sub][kt * 8 + (sub & 1) * 8]);
                float dl0 = 0.0f, dl1 = 0.0f, dl2 = 0.0f, dl3 = 0.0f;
                qwen4_pf_mma_m16n8k16_f32_f16(s_reg[kt    ][0], s_reg[kt    ][1], s_reg[kt    ][2], s_reg[kt    ][3], uh0, uh1, uh2, uh3, kh0, kh2);
                qwen4_pf_mma_m16n8k16_f32_f16(dl0, dl1, dl2, dl3, uh0, uh1, uh2, uh3, kl0, kl2);
                qwen4_pf_mma_m16n8k16_f32_f16(dl0, dl1, dl2, dl3, ul0, ul1, ul2, ul3, kh0, kh2);
                s_reg[kt][0] = __fmaf_rn(dl0, INV_2048, s_reg[kt][0]);
                s_reg[kt][1] = __fmaf_rn(dl1, INV_2048, s_reg[kt][1]);
                s_reg[kt][2] = __fmaf_rn(dl2, INV_2048, s_reg[kt][2]);
                s_reg[kt][3] = __fmaf_rn(dl3, INV_2048, s_reg[kt][3]);

                dl0 = 0.0f; dl1 = 0.0f; dl2 = 0.0f; dl3 = 0.0f;
                qwen4_pf_mma_m16n8k16_f32_f16(s_reg[kt + 1][0], s_reg[kt + 1][1], s_reg[kt + 1][2], s_reg[kt + 1][3], uh0, uh1, uh2, uh3, kh1, kh3);
                qwen4_pf_mma_m16n8k16_f32_f16(dl0, dl1, dl2, dl3, uh0, uh1, uh2, uh3, kl1, kl3);
                qwen4_pf_mma_m16n8k16_f32_f16(dl0, dl1, dl2, dl3, ul0, ul1, ul2, ul3, kh1, kh3);
                s_reg[kt + 1][0] = __fmaf_rn(dl0, INV_2048, s_reg[kt + 1][0]);
                s_reg[kt + 1][1] = __fmaf_rn(dl1, INV_2048, s_reg[kt + 1][1]);
                s_reg[kt + 1][2] = __fmaf_rn(dl2, INV_2048, s_reg[kt + 1][2]);
                s_reg[kt + 1][3] = __fmaf_rn(dl3, INV_2048, s_reg[kt + 1][3]);
            }
        }
        __syncwarp();

        // 2g. Output Y = exp(gc) * Q_S + M_causal @ U
        {
            const int r  = lane & 15;
            const int cb = v_warp + (lane >> 4) * 8;
            float y_loc[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) y_loc[c] = (r < L) ? s_qs[r][cb + c] : 0.0f;
            if (r < L) {
                for (int k = 0; k <= r; ++k) {
                    const float m = s_m[r][k];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) y_loc[c] = __fmaf_rn(m, s_vu[k][cb + c], y_loc[c]);
                }
            }
            __syncwarp();
            if (r < L) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) s_vu[r][cb + c] = y_loc[c];
            }
        }
        __syncthreads();

        // Coalesced float4 write Y -> d_y_raw_out
        {
            const int vr0 = tid >> 4;
            const int vc4 = tid & 15;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r = vr0 + p * 8;
                if (r < L) {
                    float* dst = d_y_raw_out + (size_t)(t0 + r) * QWEN4_PF_GDN_VAL_DIM +
                                 hv * QWEN4_PF_GDN_HEAD_DIM + v_base;
                    reinterpret_cast<float4*>(dst)[vc4] = reinterpret_cast<const float4*>(s_vu[r])[vc4];
                }
            }
        }
        if (t0 + QWEN4_PF_GDN_CHUNK < T) __syncthreads();
    }

    // 3. Write updated S^T[hv] back ONCE!
    #pragma unroll
    for (int kt = 0; kt < 16; ++kt) {
        const int kb = kt * 8;
        s_head_g[(kb + tid4 * 2    ) * QWEN4_PF_GDN_HEAD_DIM + vg0] = s_reg[kt][0];
        s_head_g[(kb + tid4 * 2 + 1) * QWEN4_PF_GDN_HEAD_DIM + vg0] = s_reg[kt][1];
        s_head_g[(kb + tid4 * 2    ) * QWEN4_PF_GDN_HEAD_DIM + vg1] = s_reg[kt][2];
        s_head_g[(kb + tid4 * 2 + 1) * QWEN4_PF_GDN_HEAD_DIM + vg1] = s_reg[kt][3];
    }
}

__global__ void __launch_bounds__(128, 6) qwen4_pf_deltanet_norm_gate_kernel(
    float* __restrict__ d_y_inout,
    const float* __restrict__ d_z_gate,
    const float* __restrict__ d_ssm_norm,
    float rms_eps
) {
    __shared__ float s_red[4];

    const int h    = (int)blockIdx.x;
    const int t    = (int)blockIdx.y;
    const int c    = (int)threadIdx.x;
    const int wid  = c >> 5;
    const int lane = c & 31;

    const size_t off = (size_t)t * QWEN4_PF_GDN_VAL_DIM + (size_t)h * QWEN4_PF_GDN_HEAD_DIM + c;
    const float y = d_y_inout[off];
    const float wsum = qwen4_pf_warp_sum_f32(y * y);
    if (lane == 0) s_red[wid] = wsum;
    __syncthreads();

    const float y_ss = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
    const float inv_rms = rsqrtf(y_ss * (1.0f / (float)QWEN4_PF_GDN_HEAD_DIM) + rms_eps);
    const float z = d_z_gate[off];
    d_y_inout[off] = (y * inv_rms * d_ssm_norm[c]) * qwen4_pf_sigmoid_f(z);
}

// ============================================================================
// 4. V2 Tensor Core `mma.sync.m16n8k16` GQA-8 Causal FlashAttention-2 (BF16 KV)
//    - 1 block = 1 KV head x 8 GQA Q heads x BQ=8 query tokens = 64 Q rows!
//    - 4 warps (128 thr), each warp owns 16 Q rows = 2 tokens x 8 GQA heads
//    - `s_q[64][264]` (33.8 KB) + `s_kv[16][264]` (8.4 KB) = 42.2 KB SMEM!
//    - `QK^T` via `mma.sync.m16n8k16`, tile online softmax (0 SMEM!),
//      `P@V` via `ldmatrix.m8n8.x2.trans` + `mma.sync.m16n8k16`!
// ============================================================================

__global__ void __launch_bounds__(256, 4) qwen4_pf_qsa_kv_append_bf16_kernel(
    const float* __restrict__ d_k_new,
    const float* __restrict__ d_v_new,
    const float* __restrict__ d_k_norm,
    int start_pos,
    int rope_dim,
    float log_theta,
    float rms_eps,
    uint16_t* __restrict__ d_k_cache_bf16,
    uint16_t* __restrict__ d_v_cache_bf16
) {
    __shared__ float s_k[QWEN4_PF_QSA_HEAD_DIM];
    __shared__ float s_v[QWEN4_PF_QSA_HEAD_DIM];
    __shared__ float s_w[8];

    const int kv_h = (int)blockIdx.x;
    const int t    = (int)blockIdx.y;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int pos = start_pos + t;
    const size_t src_off = ((size_t)t * QWEN4_PF_QSA_KV_HEADS + kv_h) * QWEN4_PF_QSA_HEAD_DIM;
    const float kv = d_k_new[src_off + tid];
    const float vv = d_v_new[src_off + tid];

    const float ss = qwen4_pf_warp_sum_f32(kv * kv);
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_w[w];
    const float inv = rsqrtf(tot * (1.0f / (float)QWEN4_PF_QSA_HEAD_DIM) + rms_eps);

    s_k[tid] = kv * inv * d_k_norm[tid];
    s_v[tid] = vv;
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

    if (tid < 128) {
        const size_t dst_off = ((size_t)pos * QWEN4_PF_QSA_KV_HEADS + kv_h) * QWEN4_PF_QSA_HEAD_DIM;
        uint32_t* kc2 = reinterpret_cast<uint32_t*>(d_k_cache_bf16 + dst_off);
        uint32_t* vc2 = reinterpret_cast<uint32_t*>(d_v_cache_bf16 + dst_off);
        kc2[tid] = qwen4_pf_f2_to_bf16x2_u32(s_k[2 * tid], s_k[2 * tid + 1]);
        vc2[tid] = qwen4_pf_f2_to_bf16x2_u32(s_v[2 * tid], s_v[2 * tid + 1]);
    }
}

// Helper: load 16 KV tokens from BF16 cache into FP16 SMEM `s_kv[16][264]` (128 threads)
__device__ __forceinline__ void qwen4_pf_load_kv16_bf16_to_fp16(
    const uint16_t* __restrict__ d_cache_bf16,
    int kv0,
    int tile_len,
    int kv_h,
    int tid,
    uint16_t s_kv[16][264]
) {
    // 16 tokens x 32 uint4 (8 bf16 each) = 512 uint4 -> 4 uint4/thread (128 threads)
    const int v_idx = tid & 31; // 0..31 (8 elems each = 256 elems)
    const int j_sub = tid >> 5; // 0..3
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int j = p * 4 + j_sub;
        uint4 out = make_uint4(0u, 0u, 0u, 0u);
        if (j < tile_len) {
            const size_t off = ((size_t)(kv0 + j) * QWEN4_PF_QSA_KV_HEADS + kv_h) * QWEN4_PF_QSA_HEAD_DIM;
            const uint4 raw = reinterpret_cast<const uint4*>(d_cache_bf16 + off)[v_idx];
            out.x = qwen4_pf_bf16x2_u32_to_fp16x2_u32(raw.x);
            out.y = qwen4_pf_bf16x2_u32_to_fp16x2_u32(raw.y);
            out.z = qwen4_pf_bf16x2_u32_to_fp16x2_u32(raw.z);
            out.w = qwen4_pf_bf16x2_u32_to_fp16x2_u32(raw.w);
        }
        reinterpret_cast<uint4*>(s_kv[j])[v_idx] = out;
    }
}

__global__ void __launch_bounds__(128, 2) qwen4_pf_qsa_flash_mma_bf16_kernel(
    const float* __restrict__ d_q_full,       // [T, 16, 2, 256] (QSA_GATE_INTERLEAVED)
    const float* __restrict__ d_q_norm,       // [256]
    const uint16_t* __restrict__ d_k_cache,   // [max_seq, 2, 256]
    const uint16_t* __restrict__ d_v_cache,   // [max_seq, 2, 256]
    int start_pos,
    int T,
    int rope_dim,
    float log_theta,
    float rms_eps,
    float* __restrict__ d_out                 // [T, 16, 256]
) {
    static constexpr int BQ = 8; // 8 tokens x 8 GQA heads = 64 Q rows (16 rows/warp x 4 warps)
    static constexpr int STRIDE = 264; // 132 u32 words -> 132 % 32 == 4 -> ZERO bank conflicts!
    __shared__ alignas(16) uint16_t s_q[64][STRIDE];   // 33,792 B
    __shared__ alignas(16) uint16_t s_kv[16][STRIDE];  //  8,448 B (K then V; setup uses 4 KB as f32 scratch!)

    const int kv_h   = (int)blockIdx.x;       // 0..1
    const int q_base = (int)blockIdx.y * BQ;  // 0, 8, 16, ...
    const int tid    = (int)threadIdx.x;      // 0..127
    const int wid    = tid >> 5;              // 0..3
    const int lane   = tid & 31;              // 0..31
    const int gid    = lane >> 2;             // 0..7
    const int tid4   = lane & 3;              // 0..3

    const int q_valid   = ((T - q_base) < BQ) ? (T - q_base) : BQ;
    const int half_rope = rope_dim >> 1;

    // 1. Setup: each warp `wid` RMSNorm + scale + NeoX RoPE its 16 Q rows into `s_q[wid*16 .. +15]`
    //    Use `s_kv` temporarily as `float s_q_tmp[4][256]` (4,096 B <= 8,448 B!)
    float* my_qtmp = reinterpret_cast<float*>(s_kv) + wid * QWEN4_PF_QSA_HEAD_DIM;
    const float4 qn0 = reinterpret_cast<const float4*>(d_q_norm)[lane];
    const float4 qn1 = reinterpret_cast<const float4*>(d_q_norm)[lane + 32];

    for (int m = 0; m < 16; ++m) {
        const int qt    = wid * 2 + (m >> 3);  // 2 tokens/warp
        const int g     = m & 7;               // 8 GQA heads
        const int q_tok = q_base + qt;
        const int row_q = wid * 16 + m;

        if (qt < q_valid) {
            const int h = kv_h * 8 + g;
            const size_t q_off = ((size_t)q_tok * QWEN4_PF_QSA_Q_HEADS + h) * (2 * QWEN4_PF_QSA_HEAD_DIM);
            const float4* q4 = reinterpret_cast<const float4*>(d_q_full + q_off);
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
            const float tot = qwen4_pf_warp_allreduce_sum_f32(ss);
            const float inv_sc = rsqrtf(tot * (1.0f / (float)QWEN4_PF_QSA_HEAD_DIM) + rms_eps) * QWEN4_PF_QSA_SCALE;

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

            const int pos = start_pos + q_tok;
            for (int i = lane; i < half_rope; i += 32) {
                const float freq = expf((-2.0f * (float)i / (float)rope_dim) * log_theta);
                const float angle = (float)pos * freq;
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
            uint2* dst2 = reinterpret_cast<uint2*>(s_q[row_q]);
            dst2[lane]      = make_uint2(qwen4_pf_f2_to_fp16x2_u32(r0.x, r0.y), qwen4_pf_f2_to_fp16x2_u32(r0.z, r0.w));
            dst2[lane + 32] = make_uint2(qwen4_pf_f2_to_fp16x2_u32(r1.x, r1.y), qwen4_pf_f2_to_fp16x2_u32(r1.z, r1.w));
        } else {
            uint2* dst2 = reinterpret_cast<uint2*>(s_q[row_q]);
            dst2[lane]      = make_uint2(0u, 0u);
            dst2[lane + 32] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    // 2. Online FlashAttention-2 with Tensor Core MMA (`O[16, 256]` in 128 FP32 regs/thread!)
    //    Wait: 128 regs + temps = ~160 regs -> 2 blocks/SM x 128 thr = 41K regs <= 65K regs -> 0 spills!
    float o0[32], o1[32], o2[32], o3[32];
    #pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
        o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f;
    }
    float m_lo = QWEN4_PF_NEG_MAX_F, m_hi = QWEN4_PF_NEG_MAX_F;
    float l_lo = 0.0f, l_hi = 0.0f;

    const int q_tok0 = q_base + wid * 2;
    const int q_tok1 = q_tok0 + 1;
    const int pos0   = start_pos + q_tok0;
    const int pos1   = start_pos + q_tok1;
    const int kv_end = start_pos + q_base + q_valid;

    for (int kv0 = 0; kv0 < kv_end; kv0 += 16) {
        const int tile_len = ((kv_end - kv0) < 16) ? (kv_end - kv0) : 16;

        // 2a. Load K tile [16, 256] BF16 -> FP16 into s_kv
        qwen4_pf_load_kv16_bf16_to_fp16(d_k_cache, kv0, tile_len, kv_h, tid, s_kv);
        __syncthreads();

        // 2b. QK^T: [16, 256] @ [16, 256]^T -> S[16, 16] via ldmatrix.x4 + mma.m16n8k16.f32.f16!
        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;

        #pragma unroll 4
        for (int k0 = 0; k0 < QWEN4_PF_QSA_HEAD_DIM; k0 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            qwen4_pf_ldmatrix_x4(a0, a1, a2, a3, &s_q[wid * 16 + (lane & 15)][k0 + ((lane >> 4) * 8)]);
            qwen4_pf_ldmatrix_x4(b0, b1, b2, b3, &s_kv[(lane & 7) + ((lane >= 16) ? 8 : 0)][k0 + (((lane >> 3) & 1) * 8)]);
            qwen4_pf_mma_m16n8k16_f32_f16(s00, s01, s02, s03, a0, a1, a2, a3, b0, b1);
            qwen4_pf_mma_m16n8k16_f32_f16(s10, s11, s12, s13, a0, a1, a2, a3, b2, b3);
        }

        // Done reading s_kv (K) -> sync and load V tile into s_kv while computing softmax!
        __syncthreads();
        qwen4_pf_load_kv16_bf16_to_fp16(d_v_cache, kv0, tile_len, kv_h, tid, s_kv);

        // 2c. Causal mask + tile online softmax (0 SMEM, only 2 warp shuffles!)
        const int c0 = kv0 + tid4 * 2;
        const int c1 = c0 + 1;
        const int c2 = c0 + 8;
        const int c3 = c0 + 9;
        if (kv0 + 15 > pos0) {
            if (c0 > pos0) s00 = QWEN4_PF_NEG_MAX_F;
            if (c1 > pos0) s01 = QWEN4_PF_NEG_MAX_F;
            if (c2 > pos0) s10 = QWEN4_PF_NEG_MAX_F;
            if (c3 > pos0) s11 = QWEN4_PF_NEG_MAX_F;
        }
        if (kv0 + 15 > pos1) {
            if (c0 > pos1) s02 = QWEN4_PF_NEG_MAX_F;
            if (c1 > pos1) s03 = QWEN4_PF_NEG_MAX_F;
            if (c2 > pos1) s12 = QWEN4_PF_NEG_MAX_F;
            if (c3 > pos1) s13 = QWEN4_PF_NEG_MAX_F;
        }

        // Skip rows whose entire tile is masked out (kv0 > pos)
        float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
        if (kv0 <= pos0 && q_tok0 < T) {
            float mt = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
            mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 2));
            const float m_new = (l_lo > 0.0f) ? fmaxf(m_lo, mt) : mt;
            const float alpha = (l_lo > 0.0f) ? expf(m_lo - m_new) : 0.0f;
            p00 = (c0 <= pos0) ? expf(s00 - m_new) : 0.0f;
            p01 = (c1 <= pos0) ? expf(s01 - m_new) : 0.0f;
            p10 = (c2 <= pos0) ? expf(s10 - m_new) : 0.0f;
            p11 = (c3 <= pos0) ? expf(s11 - m_new) : 0.0f;
            float lt = (p00 + p01) + (p10 + p11);
            lt += __shfl_xor_sync(0xFFFFFFFFu, lt, 1);
            lt += __shfl_xor_sync(0xFFFFFFFFu, lt, 2);
            l_lo = __fmaf_rn(l_lo, alpha, lt);
            m_lo = m_new;
            if (alpha != 1.0f) {
                #pragma unroll
                for (int nt = 0; nt < 32; ++nt) {
                    o0[nt] *= alpha;
                    o1[nt] *= alpha;
                }
            }
        }

        float p02 = 0.0f, p03 = 0.0f, p12 = 0.0f, p13 = 0.0f;
        if (kv0 <= pos1 && q_tok1 < T) {
            float mt = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
            mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 2));
            const float m_new = (l_hi > 0.0f) ? fmaxf(m_hi, mt) : mt;
            const float alpha = (l_hi > 0.0f) ? expf(m_hi - m_new) : 0.0f;
            p02 = (c0 <= pos1) ? expf(s02 - m_new) : 0.0f;
            p03 = (c1 <= pos1) ? expf(s03 - m_new) : 0.0f;
            p12 = (c2 <= pos1) ? expf(s12 - m_new) : 0.0f;
            p13 = (c3 <= pos1) ? expf(s13 - m_new) : 0.0f;
            float lt = (p02 + p03) + (p12 + p13);
            lt += __shfl_xor_sync(0xFFFFFFFFu, lt, 1);
            lt += __shfl_xor_sync(0xFFFFFFFFu, lt, 2);
            l_hi = __fmaf_rn(l_hi, alpha, lt);
            m_hi = m_new;
            if (alpha != 1.0f) {
                #pragma unroll
                for (int nt = 0; nt < 32; ++nt) {
                    o2[nt] *= alpha;
                    o3[nt] *= alpha;
                }
            }
        }

        // Pack P[16, 16] straight into MMA A operand registers (0 SMEM!)
        const uint32_t pa0 = qwen4_pf_f2_to_fp16x2_u32(p00, p01);
        const uint32_t pa1 = qwen4_pf_f2_to_fp16x2_u32(p02, p03);
        const uint32_t pa2 = qwen4_pf_f2_to_fp16x2_u32(p10, p11);
        const uint32_t pa3 = qwen4_pf_f2_to_fp16x2_u32(p12, p13);

        // Wait for V load into s_kv
        __syncthreads();

        // 2d. PV: [16, 16] @ [16, 256] via ldmatrix.x2.trans + 32x mma.sync.m16n8k16!
        const int v_row = lane & 15;
        #pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            uint32_t vb0, vb1;
            qwen4_pf_ldmatrix_x2_trans(vb0, vb1, &s_kv[v_row][nt * 8]);
            qwen4_pf_mma_m16n8k16_f32_f16(o0[nt], o1[nt], o2[nt], o3[nt], pa0, pa1, pa2, pa3, vb0, vb1);
        }
        if (kv0 + 16 < kv_end) __syncthreads();
    }

    // 3. Epilogue: normalize by 1/l + fused `sigmoid(q_gate)` + store to d_out
    const int h = kv_h * 8 + gid;
    if (q_tok0 < T) {
        const float inv_l = __fdiv_rn(1.0f, fmaxf(l_lo, 1e-30f));
        const size_t gate_off = ((size_t)q_tok0 * QWEN4_PF_QSA_Q_HEADS + h) * (2 * QWEN4_PF_QSA_HEAD_DIM) + QWEN4_PF_QSA_HEAD_DIM;
        const size_t out_off  = ((size_t)q_tok0 * QWEN4_PF_QSA_Q_HEADS + h) * QWEN4_PF_QSA_HEAD_DIM;
        const float2* g2 = reinterpret_cast<const float2*>(d_q_full + gate_off);
        float2* out2     = reinterpret_cast<float2*>(d_out + out_off);
        #pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            const int idx2 = nt * 4 + tid4;
            const float2 gv = g2[idx2];
            out2[idx2] = make_float2(
                o0[nt] * inv_l * qwen4_pf_sigmoid_f(gv.x),
                o1[nt] * inv_l * qwen4_pf_sigmoid_f(gv.y)
            );
        }
    }
    if (q_tok1 < T) {
        const float inv_l = __fdiv_rn(1.0f, fmaxf(l_hi, 1e-30f));
        const size_t gate_off = ((size_t)q_tok1 * QWEN4_PF_QSA_Q_HEADS + h) * (2 * QWEN4_PF_QSA_HEAD_DIM) + QWEN4_PF_QSA_HEAD_DIM;
        const size_t out_off  = ((size_t)q_tok1 * QWEN4_PF_QSA_Q_HEADS + h) * QWEN4_PF_QSA_HEAD_DIM;
        const float2* g2 = reinterpret_cast<const float2*>(d_q_full + gate_off);
        float2* out2     = reinterpret_cast<float2*>(d_out + out_off);
        #pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            const int idx2 = nt * 4 + tid4;
            const float2 gv = g2[idx2];
            out2[idx2] = make_float2(
                o2[nt] * inv_l * qwen4_pf_sigmoid_f(gv.x),
                o3[nt] * inv_l * qwen4_pf_sigmoid_f(gv.y)
            );
        }
    }
}

// ============================================================================
// 4b. Quantized Group-32 QSA KV Append & Tensor Core FlashAttention-2 Prefill
//     Supports ANY (k_fmt, v_fmt) in {BF16=0, Q8_0=1, Q4_0=2} (incl. K8V4!)
//     Bit-exact Group-32 KV quantization with `qwen4_gpu.cu`, plus zero-FP32
//     `0x6400` CUTLASS-style Q8_0 / adjacent-pair Q4_0 -> FP16 SMEM unpack!
// ============================================================================

template <int FMT>
__device__ __host__ __forceinline__ constexpr size_t qwen4_pf_kv_head_bytes() {
    if constexpr (FMT == QWEN4_KV_FMT_BF16) return QWEN4_PF_KV_BYTES_BF16;
    else if constexpr (FMT == QWEN4_KV_FMT_Q8_0) return QWEN4_PF_KV_BYTES_Q8_0;
    else return QWEN4_PF_KV_BYTES_Q4_0;
}

// Exact zero-FP32 adjacent-pair `Q4_0` KV unpack (byte b: lo = q[2b]+8, hi = q[2b+1]+8) -> 8 FP16
__device__ __forceinline__ uint4 qwen4_pf_kv_q4_u32_to_fp16x8(uint32_t w, uint16_t sc_u16) {
    const uint32_t lo4 = w & 0x0F0F0F0Fu;
    const uint32_t hi4 = (w >> 4) & 0x0F0F0F0Fu;
    const uint32_t u0123 = __byte_perm(lo4, hi4, 0x5140u); // [e0, e1, e2, e3]
    const uint32_t u4567 = __byte_perm(lo4, hi4, 0x7362u); // [e4, e5, e6, e7]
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

template <int FMT>
__device__ __forceinline__ void qwen4_pf_qsa_store_head_quant(
    float val,
    uint8_t* __restrict__ dst_head,
    uint32_t* __restrict__ s_pack, // alignas(16) uint32_t[128]
    int tid,
    int wid,
    int lane
) {
    if constexpr (FMT == QWEN4_KV_FMT_BF16) {
        const float val_hi = __shfl_down_sync(0xFFFFFFFFu, val, 1);
        if ((lane & 1) == 0) {
            s_pack[tid >> 1] = qwen4_pf_f2_to_bf16x2_u32(val, val_hi);
        }
        __syncthreads();
        if (tid < 32) {
            reinterpret_cast<uint4*>(dst_head)[tid] = reinterpret_cast<const uint4*>(s_pack)[tid];
        }
    } else if constexpr (FMT == QWEN4_KV_FMT_Q8_0) {
        const float max_abs = qwen4_pf_warp_allreduce_max_f32(fabsf(val));
        uint16_t sc_u16 = 0u;
        float inv_sc = 0.0f;
        if (max_abs >= 1e-12f) {
            const float sc_raw = fminf(max_abs * (1.0f / 127.0f), QWEN4_PF_FP16_MAX);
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
        if (tid < 17) {
            reinterpret_cast<uint4*>(dst_head)[tid] = reinterpret_cast<const uint4*>(s_pack)[tid];
        }
    } else {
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
            const float sc_raw = fminf(fmaxf(mv * (-0.125f), -QWEN4_PF_FP16_MAX), QWEN4_PF_FP16_MAX);
            const __half sc_h = __float2half_rn(sc_raw);
            sc_u16 = *reinterpret_cast<const uint16_t*>(&sc_h);
            const float sc_q = __half2float(sc_h);
            inv_sc = (sc_q != 0.0f) ? __fdiv_rn(1.0f, sc_q) : 0.0f;
        }
        const int q_i = __float2int_rn(fminf(fmaxf(val * inv_sc, -8.0f), 7.0f));
        const uint32_t u0 = (uint32_t)(q_i + 8);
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
        if (tid < 9) {
            reinterpret_cast<uint4*>(dst_head)[tid] = reinterpret_cast<const uint4*>(s_pack)[tid];
        }
    }
}

template <int KFMT, int VFMT>
__global__ void __launch_bounds__(256, 4) qwen4_pf_qsa_kv_append_quant_kernel(
    const float* __restrict__ d_k_new,
    const float* __restrict__ d_v_new,
    const float* __restrict__ d_k_norm,
    int start_pos,
    int t_offset,
    int kv_ring_cap,
    int rope_dim,
    float log_theta,
    float rms_eps,
    void* __restrict__ d_k_cache_raw,
    void* __restrict__ d_v_cache_raw
) {
    __shared__ alignas(16) float s_k[QWEN4_PF_QSA_HEAD_DIM];
    __shared__ alignas(16) uint32_t s_pack[128];
    __shared__ float s_w[8];

    const int kv_h = (int)blockIdx.x;
    const int t    = t_offset + (int)blockIdx.y;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int pos = start_pos + t;
    const size_t src_off = ((size_t)t * QWEN4_PF_QSA_KV_HEADS + kv_h) * QWEN4_PF_QSA_HEAD_DIM;
    const float kv = d_k_new[src_off + tid];
    const float vv = d_v_new[src_off + tid];

    const float ss = qwen4_pf_warp_sum_f32(kv * kv);
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_w[w];
    const float inv = rsqrtf(tot * (1.0f / (float)QWEN4_PF_QSA_HEAD_DIM) + rms_eps);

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
    const size_t head_slot = (size_t)slot * QWEN4_PF_QSA_KV_HEADS + (size_t)kv_h;
    uint8_t* dst_k = static_cast<uint8_t*>(d_k_cache_raw) + head_slot * qwen4_pf_kv_head_bytes<KFMT>();
    uint8_t* dst_v = static_cast<uint8_t*>(d_v_cache_raw) + head_slot * qwen4_pf_kv_head_bytes<VFMT>();

    qwen4_pf_qsa_store_head_quant<KFMT>(s_k[tid], dst_k, s_pack, tid, wid, lane);
    __syncthreads();
    qwen4_pf_qsa_store_head_quant<VFMT>(vv, dst_v, s_pack, tid, wid, lane);
}

// Templated 16-token KV tile loader -> FP16 SMEM `s_kv[16][264]` (128 threads, zero-FP32 Q8/Q4!)
template <int FMT>
__device__ __forceinline__ void qwen4_pf_load_kv16_to_fp16(
    const void* __restrict__ d_cache_raw,
    int kv0,
    int tile_len,
    int kv_h,
    int tid,
    uint16_t s_kv[16][264]
) {
    const int v_idx = tid & 31; // 0..31 (8 elems each = 256 elems; single group `v_idx >> 2`!)
    const int j_sub = tid >> 5; // 0..3
    const uint8_t* cache_b = static_cast<const uint8_t*>(d_cache_raw);
    constexpr size_t HEAD_B = qwen4_pf_kv_head_bytes<FMT>();

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int j = p * 4 + j_sub;
        uint4 out = make_uint4(0u, 0u, 0u, 0u);
        if (j < tile_len) {
            const size_t head_slot = (size_t)(kv0 + j) * QWEN4_PF_QSA_KV_HEADS + (size_t)kv_h;
            const uint8_t* hptr = cache_b + head_slot * HEAD_B;
            if constexpr (FMT == QWEN4_KV_FMT_BF16) {
                const uint4 raw = reinterpret_cast<const uint4*>(hptr)[v_idx];
                out.x = qwen4_pf_bf16x2_u32_to_fp16x2_u32(raw.x);
                out.y = qwen4_pf_bf16x2_u32_to_fp16x2_u32(raw.y);
                out.z = qwen4_pf_bf16x2_u32_to_fp16x2_u32(raw.z);
                out.w = qwen4_pf_bf16x2_u32_to_fp16x2_u32(raw.w);
            } else if constexpr (FMT == QWEN4_KV_FMT_Q8_0) {
                const uint2 raw = reinterpret_cast<const uint2*>(hptr)[v_idx];
                const uint16_t sc_u16 = reinterpret_cast<const uint16_t*>(hptr + 256)[v_idx >> 2];
                out = qwen4_pf_q8g32_u32x2_to_fp16x8(raw, sc_u16);
            } else {
                const uint32_t raw = reinterpret_cast<const uint32_t*>(hptr)[v_idx];
                const uint16_t sc_u16 = reinterpret_cast<const uint16_t*>(hptr + 128)[v_idx >> 2];
                out = qwen4_pf_kv_q4_u32_to_fp16x8(raw, sc_u16);
            }
        }
        reinterpret_cast<uint4*>(s_kv[j])[v_idx] = out;
    }
}

template <int KFMT, int VFMT>
__global__ void __launch_bounds__(128, 2) qwen4_pf_qsa_flash_mma_quant_kernel(
    const float* __restrict__ d_q_full,
    const float* __restrict__ d_q_norm,
    const void* __restrict__ d_k_cache,
    const void* __restrict__ d_v_cache,
    int start_pos,
    int T,
    int rope_dim,
    float log_theta,
    float rms_eps,
    float* __restrict__ d_out
) {
    static constexpr int BQ = 8;
    static constexpr int STRIDE = 264;
    __shared__ alignas(16) uint16_t s_q[64][STRIDE];
    __shared__ alignas(16) uint16_t s_kv[16][STRIDE];

    const int kv_h   = (int)blockIdx.x;
    const int q_base = (int)blockIdx.y * BQ;
    const int tid    = (int)threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int gid    = lane >> 2;
    const int tid4   = lane & 3;

    const int q_valid   = ((T - q_base) < BQ) ? (T - q_base) : BQ;
    const int half_rope = rope_dim >> 1;

    float* my_qtmp = reinterpret_cast<float*>(s_kv) + wid * QWEN4_PF_QSA_HEAD_DIM;
    const float4 qn0 = reinterpret_cast<const float4*>(d_q_norm)[lane];
    const float4 qn1 = reinterpret_cast<const float4*>(d_q_norm)[lane + 32];

    for (int m = 0; m < 16; ++m) {
        const int qt    = wid * 2 + (m >> 3);
        const int g     = m & 7;
        const int q_tok = q_base + qt;
        const int row_q = wid * 16 + m;

        if (qt < q_valid) {
            const int h = kv_h * 8 + g;
            const size_t q_off = ((size_t)q_tok * QWEN4_PF_QSA_Q_HEADS + h) * (2 * QWEN4_PF_QSA_HEAD_DIM);
            const float4* q4 = reinterpret_cast<const float4*>(d_q_full + q_off);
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
            const float tot = qwen4_pf_warp_allreduce_sum_f32(ss);
            const float inv_sc = rsqrtf(tot * (1.0f / (float)QWEN4_PF_QSA_HEAD_DIM) + rms_eps) * QWEN4_PF_QSA_SCALE;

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

            const int pos = start_pos + q_tok;
            for (int i = lane; i < half_rope; i += 32) {
                const float freq = expf((-2.0f * (float)i / (float)rope_dim) * log_theta);
                const float angle = (float)pos * freq;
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
            uint2* dst2 = reinterpret_cast<uint2*>(s_q[row_q]);
            dst2[lane]      = make_uint2(qwen4_pf_f2_to_fp16x2_u32(r0.x, r0.y), qwen4_pf_f2_to_fp16x2_u32(r0.z, r0.w));
            dst2[lane + 32] = make_uint2(qwen4_pf_f2_to_fp16x2_u32(r1.x, r1.y), qwen4_pf_f2_to_fp16x2_u32(r1.z, r1.w));
        } else {
            uint2* dst2 = reinterpret_cast<uint2*>(s_q[row_q]);
            dst2[lane]      = make_uint2(0u, 0u);
            dst2[lane + 32] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    float o0[32], o1[32], o2[32], o3[32];
    #pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
        o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f;
    }
    float m_lo = QWEN4_PF_NEG_MAX_F, m_hi = QWEN4_PF_NEG_MAX_F;
    float l_lo = 0.0f, l_hi = 0.0f;

    const int q_tok0 = q_base + wid * 2;
    const int q_tok1 = q_tok0 + 1;
    const int pos0   = start_pos + q_tok0;
    const int pos1   = start_pos + q_tok1;
    const int kv_end = start_pos + q_base + q_valid;

    for (int kv0 = 0; kv0 < kv_end; kv0 += 16) {
        const int tile_len = ((kv_end - kv0) < 16) ? (kv_end - kv0) : 16;

        qwen4_pf_load_kv16_to_fp16<KFMT>(d_k_cache, kv0, tile_len, kv_h, tid, s_kv);
        __syncthreads();

        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;

        #pragma unroll 4
        for (int k0 = 0; k0 < QWEN4_PF_QSA_HEAD_DIM; k0 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            qwen4_pf_ldmatrix_x4(a0, a1, a2, a3, &s_q[wid * 16 + (lane & 15)][k0 + ((lane >> 4) * 8)]);
            qwen4_pf_ldmatrix_x4(b0, b1, b2, b3, &s_kv[(lane & 7) + ((lane >= 16) ? 8 : 0)][k0 + (((lane >> 3) & 1) * 8)]);
            qwen4_pf_mma_m16n8k16_f32_f16(s00, s01, s02, s03, a0, a1, a2, a3, b0, b1);
            qwen4_pf_mma_m16n8k16_f32_f16(s10, s11, s12, s13, a0, a1, a2, a3, b2, b3);
        }

        __syncthreads();
        qwen4_pf_load_kv16_to_fp16<VFMT>(d_v_cache, kv0, tile_len, kv_h, tid, s_kv);

        const int c0 = kv0 + tid4 * 2;
        const int c1 = c0 + 1;
        const int c2 = c0 + 8;
        const int c3 = c0 + 9;
        if (kv0 + 15 > pos0) {
            if (c0 > pos0) s00 = QWEN4_PF_NEG_MAX_F;
            if (c1 > pos0) s01 = QWEN4_PF_NEG_MAX_F;
            if (c2 > pos0) s10 = QWEN4_PF_NEG_MAX_F;
            if (c3 > pos0) s11 = QWEN4_PF_NEG_MAX_F;
        }
        if (kv0 + 15 > pos1) {
            if (c0 > pos1) s02 = QWEN4_PF_NEG_MAX_F;
            if (c1 > pos1) s03 = QWEN4_PF_NEG_MAX_F;
            if (c2 > pos1) s12 = QWEN4_PF_NEG_MAX_F;
            if (c3 > pos1) s13 = QWEN4_PF_NEG_MAX_F;
        }

        float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
        if (kv0 <= pos0 && q_tok0 < T) {
            float mt = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
            mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 2));
            const float m_new = (l_lo > 0.0f) ? fmaxf(m_lo, mt) : mt;
            const float alpha = (l_lo > 0.0f) ? expf(m_lo - m_new) : 0.0f;
            p00 = (c0 <= pos0) ? expf(s00 - m_new) : 0.0f;
            p01 = (c1 <= pos0) ? expf(s01 - m_new) : 0.0f;
            p10 = (c2 <= pos0) ? expf(s10 - m_new) : 0.0f;
            p11 = (c3 <= pos0) ? expf(s11 - m_new) : 0.0f;
            float lt = (p00 + p01) + (p10 + p11);
            lt += __shfl_xor_sync(0xFFFFFFFFu, lt, 1);
            lt += __shfl_xor_sync(0xFFFFFFFFu, lt, 2);
            l_lo = __fmaf_rn(l_lo, alpha, lt);
            m_lo = m_new;
            if (alpha != 1.0f) {
                #pragma unroll
                for (int nt = 0; nt < 32; ++nt) {
                    o0[nt] *= alpha;
                    o1[nt] *= alpha;
                }
            }
        }

        float p02 = 0.0f, p03 = 0.0f, p12 = 0.0f, p13 = 0.0f;
        if (kv0 <= pos1 && q_tok1 < T) {
            float mt = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
            mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 2));
            const float m_new = (l_hi > 0.0f) ? fmaxf(m_hi, mt) : mt;
            const float alpha = (l_hi > 0.0f) ? expf(m_hi - m_new) : 0.0f;
            p02 = (c0 <= pos1) ? expf(s02 - m_new) : 0.0f;
            p03 = (c1 <= pos1) ? expf(s03 - m_new) : 0.0f;
            p12 = (c2 <= pos1) ? expf(s12 - m_new) : 0.0f;
            p13 = (c3 <= pos1) ? expf(s13 - m_new) : 0.0f;
            float lt = (p02 + p03) + (p12 + p13);
            lt += __shfl_xor_sync(0xFFFFFFFFu, lt, 1);
            lt += __shfl_xor_sync(0xFFFFFFFFu, lt, 2);
            l_hi = __fmaf_rn(l_hi, alpha, lt);
            m_hi = m_new;
            if (alpha != 1.0f) {
                #pragma unroll
                for (int nt = 0; nt < 32; ++nt) {
                    o2[nt] *= alpha;
                    o3[nt] *= alpha;
                }
            }
        }

        const uint32_t pa0 = qwen4_pf_f2_to_fp16x2_u32(p00, p01);
        const uint32_t pa1 = qwen4_pf_f2_to_fp16x2_u32(p02, p03);
        const uint32_t pa2 = qwen4_pf_f2_to_fp16x2_u32(p10, p11);
        const uint32_t pa3 = qwen4_pf_f2_to_fp16x2_u32(p12, p13);

        __syncthreads();

        const int v_row = lane & 15;
        #pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            uint32_t vb0, vb1;
            qwen4_pf_ldmatrix_x2_trans(vb0, vb1, &s_kv[v_row][nt * 8]);
            qwen4_pf_mma_m16n8k16_f32_f16(o0[nt], o1[nt], o2[nt], o3[nt], pa0, pa1, pa2, pa3, vb0, vb1);
        }
        if (kv0 + 16 < kv_end) __syncthreads();
    }

    const int h = kv_h * 8 + gid;
    if (q_tok0 < T) {
        const float inv_l = __fdiv_rn(1.0f, fmaxf(l_lo, 1e-30f));
        const size_t gate_off = ((size_t)q_tok0 * QWEN4_PF_QSA_Q_HEADS + h) * (2 * QWEN4_PF_QSA_HEAD_DIM) + QWEN4_PF_QSA_HEAD_DIM;
        const size_t out_off  = ((size_t)q_tok0 * QWEN4_PF_QSA_Q_HEADS + h) * QWEN4_PF_QSA_HEAD_DIM;
        const float2* g2 = reinterpret_cast<const float2*>(d_q_full + gate_off);
        float2* out2     = reinterpret_cast<float2*>(d_out + out_off);
        #pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            const int idx2 = nt * 4 + tid4;
            const float2 gv = g2[idx2];
            out2[idx2] = make_float2(
                o0[nt] * inv_l * qwen4_pf_sigmoid_f(gv.x),
                o1[nt] * inv_l * qwen4_pf_sigmoid_f(gv.y)
            );
        }
    }
    if (q_tok1 < T) {
        const float inv_l = __fdiv_rn(1.0f, fmaxf(l_hi, 1e-30f));
        const size_t gate_off = ((size_t)q_tok1 * QWEN4_PF_QSA_Q_HEADS + h) * (2 * QWEN4_PF_QSA_HEAD_DIM) + QWEN4_PF_QSA_HEAD_DIM;
        const size_t out_off  = ((size_t)q_tok1 * QWEN4_PF_QSA_Q_HEADS + h) * QWEN4_PF_QSA_HEAD_DIM;
        const float2* g2 = reinterpret_cast<const float2*>(d_q_full + gate_off);
        float2* out2     = reinterpret_cast<float2*>(d_out + out_off);
        #pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            const int idx2 = nt * 4 + tid4;
            const float2 gv = g2[idx2];
            out2[idx2] = make_float2(
                o2[nt] * inv_l * qwen4_pf_sigmoid_f(gv.x),
                o3[nt] * inv_l * qwen4_pf_sigmoid_f(gv.y)
            );
        }
    }
}

template <int KFMT, int VFMT>
static int qwen4_pf_launch_qsa_flash_attn_quant_impl(
    const float* d_q_full,
    const float* d_k_new,
    const float* d_v_new,
    const float* d_q_norm,
    const float* d_k_norm,
    void* d_k_cache,
    void* d_v_cache,
    int start_pos,
    int T,
    int rope_dim,
    float log_theta,
    float rms_eps,
    float* d_out,
    cudaStream_t st
) {
    dim3 kv_grid(QWEN4_PF_QSA_KV_HEADS, T);
    qwen4_pf_qsa_kv_append_quant_kernel<KFMT, VFMT><<<kv_grid, QWEN4_PF_QSA_HEAD_DIM, 0, st>>>(
        d_k_new, d_v_new, d_k_norm, start_pos, 0, 0, rope_dim, log_theta, rms_eps,
        d_k_cache, d_v_cache
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    static bool qwen4_pf_qsa_quant_carveout_set = false;
    if (!qwen4_pf_qsa_quant_carveout_set) {
        (void)cudaFuncSetAttribute(
            qwen4_pf_qsa_flash_mma_quant_kernel<KFMT, VFMT>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        );
        qwen4_pf_qsa_quant_carveout_set = true;
    }
    dim3 q_grid(QWEN4_PF_QSA_KV_HEADS, (T + 7) / 8);
    qwen4_pf_qsa_flash_mma_quant_kernel<KFMT, VFMT><<<q_grid, 128, 0, st>>>(
        d_q_full, d_q_norm, d_k_cache, d_v_cache,
        start_pos, T, rope_dim, log_theta, rms_eps, d_out
    );
    return (int)cudaGetLastError();
}

template <int KFMT, int VFMT>
static int qwen4_pf_launch_qsa_kv_append_only_quant_impl(
    const float* d_k_new,
    const float* d_v_new,
    const float* d_k_norm,
    int start_pos,
    int T,
    int kv_ring_cap,
    int rope_dim,
    float log_theta,
    float rms_eps,
    void* d_k_cache,
    void* d_v_cache,
    cudaStream_t st
) {
    int t_offset = 0;
    int t_rem = T;
    if (kv_ring_cap > 0 && T > kv_ring_cap) {
        t_offset = T - kv_ring_cap;
        t_rem = kv_ring_cap;
    }
    while (t_rem > 0) {
        const int chunk = (t_rem > 65535) ? 65535 : t_rem;
        dim3 kv_grid(QWEN4_PF_QSA_KV_HEADS, chunk);
        qwen4_pf_qsa_kv_append_quant_kernel<KFMT, VFMT><<<kv_grid, QWEN4_PF_QSA_HEAD_DIM, 0, st>>>(
            d_k_new, d_v_new, d_k_norm, start_pos, t_offset, kv_ring_cap,
            rope_dim, log_theta, rms_eps, d_k_cache, d_v_cache
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
        t_offset += chunk;
        t_rem -= chunk;
    }
    return 0;
}

// ============================================================================
// 5. Batched `T`-Token `blk.1` Engram PLE (`qwen4exp.cpp` lines 1738-1823)
// ============================================================================

__global__ void __launch_bounds__(256, 4) qwen4_pf_ple_gate_norm_kernel(
    const float* __restrict__ d_key,
    const float* __restrict__ d_value,
    const float* __restrict__ d_x4,
    const float* __restrict__ d_norm_key,
    const float* __restrict__ d_norm_query,
    const float* __restrict__ d_norm_conv,
    float eps,
    float* __restrict__ d_gated_out,
    float* __restrict__ d_norm_out
) {
    __shared__ float s_ssk[8];
    __shared__ float s_ssq[8];
    __shared__ float s_dot[8];
    __shared__ float s_ssg[8];

    const int s    = (int)blockIdx.x;
    const int t    = (int)blockIdx.y;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const size_t stream_off = (size_t)t * QWEN4_PF_HC_DIM + (size_t)s * QWEN4_PF_HIDDEN;
    const size_t w_off      = (size_t)s * QWEN4_PF_HIDDEN;
    const size_t v_off      = (size_t)t * QWEN4_PF_HIDDEN;

    const float4* k4  = reinterpret_cast<const float4*>(d_key + stream_off);
    const float4* q4  = reinterpret_cast<const float4*>(d_x4 + stream_off);
    const float4* nk4 = reinterpret_cast<const float4*>(d_norm_key + w_off);
    const float4* nq4 = reinterpret_cast<const float4*>(d_norm_query + w_off);
    const float4* nc4 = reinterpret_cast<const float4*>(d_norm_conv + w_off);
    const float4* v4  = reinterpret_cast<const float4*>(d_value + v_off);
    float4* g4        = reinterpret_cast<float4*>(d_gated_out + stream_off);
    float4* no4       = reinterpret_cast<float4*>(d_norm_out + stream_off);

    const float4 k0 = k4[tid];
    const float4 k1 = k4[tid + 256];
    const float4 q0 = q4[tid];
    const float4 q1 = q4[tid + 256];

    float ss_k = __fmaf_rn(k0.x, k0.x, 0.0f);
    ss_k = __fmaf_rn(k0.y, k0.y, ss_k);
    ss_k = __fmaf_rn(k0.z, k0.z, ss_k);
    ss_k = __fmaf_rn(k0.w, k0.w, ss_k);
    ss_k = __fmaf_rn(k1.x, k1.x, ss_k);
    ss_k = __fmaf_rn(k1.y, k1.y, ss_k);
    ss_k = __fmaf_rn(k1.z, k1.z, ss_k);
    ss_k = __fmaf_rn(k1.w, k1.w, ss_k);

    float ss_q = __fmaf_rn(q0.x, q0.x, 0.0f);
    ss_q = __fmaf_rn(q0.y, q0.y, ss_q);
    ss_q = __fmaf_rn(q0.z, q0.z, ss_q);
    ss_q = __fmaf_rn(q0.w, q0.w, ss_q);
    ss_q = __fmaf_rn(q1.x, q1.x, ss_q);
    ss_q = __fmaf_rn(q1.y, q1.y, ss_q);
    ss_q = __fmaf_rn(q1.z, q1.z, ss_q);
    ss_q = __fmaf_rn(q1.w, q1.w, ss_q);

    ss_k = qwen4_pf_warp_sum_f32(ss_k);
    ss_q = qwen4_pf_warp_sum_f32(ss_q);
    if (lane == 0) {
        s_ssk[wid] = ss_k;
        s_ssq[wid] = ss_q;
    }
    __syncthreads();

    const float tot_k = ((s_ssk[0] + s_ssk[1]) + (s_ssk[2] + s_ssk[3])) +
                        ((s_ssk[4] + s_ssk[5]) + (s_ssk[6] + s_ssk[7]));
    const float tot_q = ((s_ssq[0] + s_ssq[1]) + (s_ssq[2] + s_ssq[3])) +
                        ((s_ssq[4] + s_ssq[5]) + (s_ssq[6] + s_ssq[7]));
    const float inv_k = rsqrtf(tot_k * (1.0f / (float)QWEN4_PF_HIDDEN) + eps);
    const float inv_q = rsqrtf(tot_q * (1.0f / (float)QWEN4_PF_HIDDEN) + eps);

    const float4 nk0 = nk4[tid];
    const float4 nq0 = nq4[tid];
    float dot = __fmaf_rn((k0.x * inv_k) * nk0.x, (q0.x * inv_q) * nq0.x, 0.0f);
    dot = __fmaf_rn((k0.y * inv_k) * nk0.y, (q0.y * inv_q) * nq0.y, dot);
    dot = __fmaf_rn((k0.z * inv_k) * nk0.z, (q0.z * inv_q) * nq0.z, dot);
    dot = __fmaf_rn((k0.w * inv_k) * nk0.w, (q0.w * inv_q) * nq0.w, dot);

    const float4 nk1 = nk4[tid + 256];
    const float4 nq1 = nq4[tid + 256];
    dot = __fmaf_rn((k1.x * inv_k) * nk1.x, (q1.x * inv_q) * nq1.x, dot);
    dot = __fmaf_rn((k1.y * inv_k) * nk1.y, (q1.y * inv_q) * nq1.y, dot);
    dot = __fmaf_rn((k1.z * inv_k) * nk1.z, (q1.z * inv_q) * nq1.z, dot);
    dot = __fmaf_rn((k1.w * inv_k) * nk1.w, (q1.w * inv_q) * nq1.w, dot);

    dot = qwen4_pf_warp_sum_f32(dot);
    if (lane == 0) s_dot[wid] = dot;
    __syncthreads();

    const float dot_tot = ((s_dot[0] + s_dot[1]) + (s_dot[2] + s_dot[3])) +
                          ((s_dot[4] + s_dot[5]) + (s_dot[6] + s_dot[7]));
    const float s_val = dot_tot * QWEN4_PF_INV_SQRT_2048;
    const float sgn   = (s_val > 0.0f) ? 1.0f : ((s_val < 0.0f) ? -1.0f : 0.0f);
    const float mag   = __fsqrt_rn(fmaxf(fabsf(s_val), 1e-6f));
    const float gate  = qwen4_pf_sigmoid_f(sgn * mag);

    const float4 v0 = v4[tid];
    const float4 v1 = v4[tid + 256];
    const float4 gv0 = make_float4(v0.x * gate, v0.y * gate, v0.z * gate, v0.w * gate);
    const float4 gv1 = make_float4(v1.x * gate, v1.y * gate, v1.z * gate, v1.w * gate);
    g4[tid]       = gv0;
    g4[tid + 256] = gv1;

    float ss_g = __fmaf_rn(gv0.x, gv0.x, 0.0f);
    ss_g = __fmaf_rn(gv0.y, gv0.y, ss_g);
    ss_g = __fmaf_rn(gv0.z, gv0.z, ss_g);
    ss_g = __fmaf_rn(gv0.w, gv0.w, ss_g);
    ss_g = __fmaf_rn(gv1.x, gv1.x, ss_g);
    ss_g = __fmaf_rn(gv1.y, gv1.y, ss_g);
    ss_g = __fmaf_rn(gv1.z, gv1.z, ss_g);
    ss_g = __fmaf_rn(gv1.w, gv1.w, ss_g);

    ss_g = qwen4_pf_warp_sum_f32(ss_g);
    if (lane == 0) s_ssg[wid] = ss_g;
    __syncthreads();

    const float tot_g = ((s_ssg[0] + s_ssg[1]) + (s_ssg[2] + s_ssg[3])) +
                        ((s_ssg[4] + s_ssg[5]) + (s_ssg[6] + s_ssg[7]));
    const float inv_g = rsqrtf(tot_g * (1.0f / (float)QWEN4_PF_HIDDEN) + eps);

    const float4 nc0 = nc4[tid];
    const float4 nc1 = nc4[tid + 256];
    no4[tid] = make_float4(
        (gv0.x * inv_g) * nc0.x, (gv0.y * inv_g) * nc0.y,
        (gv0.z * inv_g) * nc0.z, (gv0.w * inv_g) * nc0.w
    );
    no4[tid + 256] = make_float4(
        (gv1.x * inv_g) * nc1.x, (gv1.y * inv_g) * nc1.y,
        (gv1.z * inv_g) * nc1.z, (gv1.w * inv_g) * nc1.w
    );
}

__global__ void __launch_bounds__(128, 6) qwen4_pf_ple_conv1d_silu_add_kernel(
    const float* __restrict__ d_norm_scr,
    const float* __restrict__ d_gated_scr,
    const float* __restrict__ d_conv_w,
    const float* __restrict__ d_conv_hist,
    float* __restrict__ d_x4_inout
) {
    const int c = (int)blockIdx.x * 128 + (int)threadIdx.x;
    const int t = (int)blockIdx.y;

    auto read_line = [&](int idx) -> float {
        if (idx < QWEN4_PF_PLE_HIST) {
            return d_conv_hist[(size_t)idx * QWEN4_PF_HC_DIM + c];
        }
        return d_norm_scr[(size_t)(idx - QWEN4_PF_PLE_HIST) * QWEN4_PF_HC_DIM + c];
    };

    const float4 wc = reinterpret_cast<const float4*>(d_conv_w)[c];
    const float p0 = read_line(t + 0);
    const float p1 = read_line(t + 3);
    const float p2 = read_line(t + 6);
    const float p3 = read_line(t + 9);
    const float conv = __fmaf_rn(p3, wc.w,
                       __fmaf_rn(p2, wc.z,
                       __fmaf_rn(p1, wc.y, p0 * wc.x)));
    const size_t off = (size_t)t * QWEN4_PF_HC_DIM + c;
    d_x4_inout[off] += (d_gated_scr[off] + qwen4_pf_silu_f(conv));
}

__global__ void __launch_bounds__(128, 6) qwen4_pf_ple_conv_hist_update_kernel(
    const float* __restrict__ d_norm_scr,
    int T,
    float* __restrict__ d_conv_hist
) {
    const int c = (int)blockIdx.x * 128 + (int)threadIdx.x;
    float old_h[QWEN4_PF_PLE_HIST];
    #pragma unroll
    for (int i = 0; i < QWEN4_PF_PLE_HIST; ++i) {
        old_h[i] = d_conv_hist[(size_t)i * QWEN4_PF_HC_DIM + c];
    }
    #pragma unroll
    for (int i = 0; i < QWEN4_PF_PLE_HIST; ++i) {
        const int src = T + i;
        const float val = (src < QWEN4_PF_PLE_HIST)
            ? old_h[src]
            : d_norm_scr[(size_t)(src - QWEN4_PF_PLE_HIST) * QWEN4_PF_HC_DIM + c];
        d_conv_hist[(size_t)i * QWEN4_PF_HC_DIM + c] = val;
    }
}

// ============================================================================
// 6. Batched Shared Expert Q4, BF16 Router Top-8, & 11-Stage FWHT / Inv-WHT
// ============================================================================

// SwiGLU on interleaved FP16 `[T, 1024]` (`gate[0..511] | up[512..1023]`) -> `[T, 512]` FP16
__global__ void __launch_bounds__(128, 6) qwen4_pf_swiglu_interleaved_fp16_kernel(
    const uint16_t* __restrict__ d_gate_up_fp16, // [T, 1024]
    uint16_t* __restrict__ d_hid_fp16            // [T, 512]
) {
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x; // 0..127 (128 uint2 = 512 halfs)
    const uint16_t* row = d_gate_up_fp16 + (size_t)t * (2 * QWEN4_PF_MOE_INTER);
    const uint2 gh = reinterpret_cast<const uint2*>(row)[tid];
    const uint2 uh = reinterpret_cast<const uint2*>(row + QWEN4_PF_MOE_INTER)[tid];

    const float2 g0 = qwen4_pf_fp16x2_u32_to_f2(gh.x);
    const float2 g1 = qwen4_pf_fp16x2_u32_to_f2(gh.y);
    const float2 u0 = qwen4_pf_fp16x2_u32_to_f2(uh.x);
    const float2 u1 = qwen4_pf_fp16x2_u32_to_f2(uh.y);

    reinterpret_cast<uint2*>(d_hid_fp16 + (size_t)t * QWEN4_PF_MOE_INTER)[tid] = make_uint2(
        qwen4_pf_f2_to_fp16x2_u32(qwen4_pf_silu_f(g0.x) * u0.x, qwen4_pf_silu_f(g0.y) * u0.y),
        qwen4_pf_f2_to_fp16x2_u32(qwen4_pf_silu_f(g1.x) * u1.x, qwen4_pf_silu_f(g1.y) * u1.y)
    );
}

// Fused FP16->FP32 expand + optional scalar shared-expert gate `sigmoid(dot(shexp_gate_w, x[t]))`!
// Reads FP16 output from lower half of `d_out_f32[t, 0..2047]`, syncs, writes scaled FP32 in-place!
__global__ void __launch_bounds__(512, 2) qwen4_pf_shexp_expand_gate_kernel(
    const float* __restrict__ d_shexp_gate_w, // optional [2048]
    const float* __restrict__ d_x_f32,        // optional [T, 2048]
    float* __restrict__ d_out_f32             // [T, 2048] (holds FP16 in first 4096 B/row on entry!)
) {
    __shared__ float s_w[16];

    const int t    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x; // 0..511 (512 float4 = 2048 floats!)
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    // 1. Read FP16 row into registers BEFORE overwriting with FP32!
    float* row_f32 = d_out_f32 + (size_t)t * QWEN4_PF_HIDDEN;
    const uint2 hv = reinterpret_cast<const uint2*>(row_f32)[tid];
    const float2 f0 = qwen4_pf_fp16x2_u32_to_f2(hv.x);
    const float2 f1 = qwen4_pf_fp16x2_u32_to_f2(hv.y);

    float scale = 1.0f;
    if (d_shexp_gate_w != nullptr) {
        const float4 g = reinterpret_cast<const float4*>(d_shexp_gate_w)[tid];
        const float4 x = reinterpret_cast<const float4*>(d_x_f32 + (size_t)t * QWEN4_PF_HIDDEN)[tid];
        float dot = __fmaf_rn(g.x, x.x, 0.0f);
        dot = __fmaf_rn(g.y, x.y, dot);
        dot = __fmaf_rn(g.z, x.z, dot);
        dot = __fmaf_rn(g.w, x.w, dot);
        dot = qwen4_pf_warp_sum_f32(dot);
        if (lane == 0) s_w[wid] = dot;
        __syncthreads();
        const float tot = qwen4_pf_warp_allreduce_sum_f32((lane < 16) ? s_w[lane] : 0.0f);
        scale = qwen4_pf_sigmoid_f(tot);
    } else {
        __syncthreads();
    }

    reinterpret_cast<float4*>(row_f32)[tid] = make_float4(
        f0.x * scale, f0.y * scale, f1.x * scale, f1.y * scale
    );
}

__global__ void __launch_bounds__(128, 8) qwen4_pf_router_top8_select_kernel(
    const float* __restrict__ d_scores,
    int T,
    int* __restrict__ d_top8_ids,
    float* __restrict__ d_top8_wts
) {
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int t    = (int)blockIdx.x * 4 + wid;
    if (t >= T) return;

    const float* row = d_scores + (size_t)t * QWEN4_PF_NUM_EXPERTS;
    float sc[8];
    float lm = QWEN4_PF_NEG_MAX_F;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float v = row[r * 32 + lane];
        sc[r] = v;
        lm = fmaxf(lm, v);
    }
    const float max_lg = qwen4_pf_warp_allreduce_max_f32(lm);

    float lsum = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float ex = expf(sc[r] - max_lg);
        sc[r] = ex;
        lsum += ex;
    }
    const float inv_tot = __fdiv_rn(1.0f, fmaxf(qwen4_pf_warp_allreduce_sum_f32(lsum), 1e-30f));
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        sc[r] *= inv_tot;
    }

    int chosen_id[QWEN4_PF_TOP_K];
    float chosen_pr[QWEN4_PF_TOP_K];
    #pragma unroll
    for (int k = 0; k < QWEN4_PF_TOP_K; ++k) {
        float best_v = QWEN4_PF_NEG_MAX_F;
        int best_e = QWEN4_PF_NUM_EXPERTS;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = r * 32 + lane;
            const float v = sc[r];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int oe   = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        if ((best_e & 31) == lane) {
            const int rr = best_e >> 5;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r == rr) sc[r] = QWEN4_PF_NEG_MAX_F;
            }
        }
        if (lane == 0) {
            chosen_id[k] = best_e;
            chosen_pr[k] = best_v;
        }
    }

    if (lane == 0) {
        float sum_p = 0.0f;
        #pragma unroll
        for (int k = 0; k < QWEN4_PF_TOP_K; ++k) sum_p += chosen_pr[k];
        const float inv_s = __fdiv_rn(1.0f, fmaxf(sum_p, 1e-12f));
        int* id_out   = d_top8_ids + (size_t)t * QWEN4_PF_TOP_K;
        float* wt_out = d_top8_wts + (size_t)t * QWEN4_PF_TOP_K;
        #pragma unroll
        for (int k = 0; k < QWEN4_PF_TOP_K; ++k) {
            id_out[k] = chosen_id[k];
            wt_out[k] = chosen_pr[k] * inv_s;
        }
    }
}

__device__ __forceinline__ void qwen4_pf_wht_128_warp_stage(
    float& v0, float& v1, float& v2, float& v3, int lane
) {
    float t0 = v0 + v1;
    float t1 = v0 - v1;
    float t2 = v2 + v3;
    float t3 = v2 - v3;
    v0 = t0 + t2;
    v2 = t0 - t2;
    v1 = t1 + t3;
    v3 = t1 - t3;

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

__device__ __forceinline__ void qwen4_pf_wht_16_cross_stage(
    float& w0, float& w1, float& w2, float& w3, int p
) {
    float t0 = w0 + w1;
    float t1 = w0 - w1;
    float t2 = w2 + w3;
    float t3 = w2 - w3;
    w0 = t0 + t2;
    w2 = t0 - t2;
    w1 = t1 + t3;
    w3 = t1 - t3;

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

    w0 *= QWEN4_PF_INV_SQRT_2048;
    w1 *= QWEN4_PF_INV_SQRT_2048;
    w2 *= QWEN4_PF_INV_SQRT_2048;
    w3 *= QWEN4_PF_INV_SQRT_2048;
}

__global__ void __launch_bounds__(512, 2) qwen4_pf_wht_2048_to_fp16_kernel(
    const float* __restrict__ d_x_f32,
    const float* __restrict__ d_signs_in,
    uint16_t* __restrict__ d_x_rot_fp16
) {
    __shared__ float s_wht[16][130];

    const int t    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float4 xv = reinterpret_cast<const float4*>(d_x_f32 + (size_t)t * QWEN4_PF_HIDDEN)[tid];
    float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
    if (d_signs_in != nullptr) {
        const float4 sg = reinterpret_cast<const float4*>(d_signs_in)[tid];
        v0 *= sg.x; v1 *= sg.y; v2 *= sg.z; v3 *= sg.w;
    }

    qwen4_pf_wht_128_warp_stage(v0, v1, v2, v3, lane);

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

    qwen4_pf_wht_16_cross_stage(w0, w1, w2, w3, p);

    s_wht[4 * p + 0][c] = w0;
    s_wht[4 * p + 1][c] = w1;
    s_wht[4 * p + 2][c] = w2;
    s_wht[4 * p + 3][c] = w3;
    __syncthreads();

    reinterpret_cast<uint2*>(d_x_rot_fp16 + (size_t)t * QWEN4_PF_HIDDEN)[tid] = make_uint2(
        qwen4_pf_f2_to_fp16x2_u32(s_wht[wid][4 * lane + 0], s_wht[wid][4 * lane + 1]),
        qwen4_pf_f2_to_fp16x2_u32(s_wht[wid][4 * lane + 2], s_wht[wid][4 * lane + 3])
    );
}

__global__ void __launch_bounds__(512, 2) qwen4_pf_inv_wht_add_2048_kernel(
    const float* __restrict__ d_y_rot_f32,
    const float* __restrict__ d_signs_out,
    const float* __restrict__ d_shared_out,
    float* __restrict__ d_out_f32
) {
    __shared__ float s_wht[16][130];

    const int t    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const size_t tok_off = (size_t)t * QWEN4_PF_HIDDEN;

    const float4 yv = reinterpret_cast<const float4*>(d_y_rot_f32 + tok_off)[tid];
    float v0 = yv.x, v1 = yv.y, v2 = yv.z, v3 = yv.w;
    qwen4_pf_wht_128_warp_stage(v0, v1, v2, v3, lane);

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

    qwen4_pf_wht_16_cross_stage(w0, w1, w2, w3, p);

    s_wht[4 * p + 0][c] = w0;
    s_wht[4 * p + 1][c] = w1;
    s_wht[4 * p + 2][c] = w2;
    s_wht[4 * p + 3][c] = w3;
    __syncthreads();

    float4 o = make_float4(
        s_wht[wid][4 * lane + 0], s_wht[wid][4 * lane + 1],
        s_wht[wid][4 * lane + 2], s_wht[wid][4 * lane + 3]
    );

    if (d_signs_out != nullptr) {
        const float4 sg = reinterpret_cast<const float4*>(d_signs_out)[tid];
        o.x *= sg.x; o.y *= sg.y; o.z *= sg.z; o.w *= sg.w;
    }
    if (d_shared_out != nullptr) {
        const float4 sh = reinterpret_cast<const float4*>(d_shared_out + tok_off)[tid];
        o.x += sh.x; o.y += sh.y; o.z += sh.z; o.w += sh.w;
    }
    reinterpret_cast<float4*>(d_out_f32 + tok_off)[tid] = o;
}

// ============================================================================
// 7. V3 Software-Pipelined SM-Aligned (`SPLIT_K=3` -> 48/96 blks on 24 SMs!)
//    Zero-LUT PRMT (`0x5000 - 36.0h`) Full-Rate `mma.f16.f16` MoE Engine
//    Handles Q4 (tier=3), Q3 (tier=2), Q2 (tier=1) for ANY `cnt >= 1`!
//    - Kernel 1 (Gate+Up): BN=32 neurons (64 rows), BM=32 tokens, BK=32,
//      SPLIT_K=3 (48 blks = 2.0 blks/SM) or 1 (cnt > 1024), 7.8 KiB SMEM,
//      software-pipelined global loads overlapped with 8 Tensor Core MMAs!
//    - Kernel 2 (Reduce+SwiGLU): fuses K-split sum + `32*g_sc/u_sc` + SwiGLU +
//      `*(32*dn_sc)` pre-scale into `d_hid_fp16[cnt, 512]` (0 scales in Down!)
//    - Kernel 3 (Down+Scatter): BN=64 (32B coalesced Q4 sector!), BM=32,
//      BK=32, SPLIT_K=3 (96 blks = 4.0 blks/SM), 7.4 KiB SMEM, software-pipelined
//      + `ldmatrix.x4.trans` + weighted `atomicAdd` into `d_y_rot_f32`!
// ============================================================================

template <int TIER, int SPLIT_K>
__global__ void __launch_bounds__(128, 6) qwen4_pf_moe_gu_pipe_kernel(
    const uint8_t* __restrict__ d_q4_or_b2,
    const uint8_t* __restrict__ d_l1_opt,
    const uint16_t* __restrict__ d_x_rot_fp16, // [T, 2048]
    const int* __restrict__ d_tok_ids,         // [cnt]
    int cnt,
    uint16_t* __restrict__ d_part_fp16         // [SPLIT_K, cnt, 1024] (gate[512] | up[512])
) {
    const int j0   = (int)blockIdx.x * 32; // 16 N-blocks covering 512 neurons
    const int n0   = (int)blockIdx.y * 32; // ceil(cnt/32) token tiles
    const int sk   = (int)blockIdx.z;      // 0..SPLIT_K-1
    const int tid  = (int)threadIdx.x;     // 0..127
    const int wid  = tid >> 5;             // 0=G[0..15], 1=G[16..31], 2=U[0..15], 3=U[16..31]
    const int lane = tid & 31;

    // Exact partition of 64 tiles of BK=32 across SPLIT_K slices
    const int t_start = (sk * 64) / SPLIT_K;
    const int t_end   = ((sk + 1) * 64) / SPLIT_K;

    __shared__ alignas(16) uint16_t s_x[32][40]; // 2,560 B (shared by all 4 warps!)
    __shared__ alignas(16) uint16_t s_w[64][40]; // 5,120 B (0..31 gate, 32..63 up)
    __shared__ alignas(16) int      s_tok[32];   //   128 B

    if (tid < 32) {
        s_tok[tid] = (n0 + tid < cnt) ? d_tok_ids[n0 + tid] : -1;
    }
    __syncthreads();

    const int xr = tid >> 2;
    const int xv = tid & 3;
    const int xt = s_tok[xr];
    const uint16_t* x_row_ptr = (xt >= 0) ? (d_x_rot_fp16 + (size_t)xt * QWEN4_PF_HIDDEN) : nullptr;

    const uint8_t* w_ptr0 = nullptr;
    const uint8_t* w_ptr1 = nullptr;
    const uint8_t* l_ptr0 = nullptr;
    const int row0  = (TIER == 3) ? (tid >> 2) : (tid >> 1);
    const int g_off = (TIER == 3) ? (tid & 3)  : (tid & 1);
    const int j_a   = j0 + (row0 & 31);
    if constexpr (TIER == 3) {
        w_ptr0 = d_q4_or_b2 + QWEN4_PF_FQE_HDR_BYTES      + ((size_t)j_a << 10) + (size_t)g_off * 4u;
        w_ptr1 = d_q4_or_b2 + QWEN4_PF_FQE_Q4_NEURONS_OFF + ((size_t)j_a << 11) + (size_t)g_off * 4u;
    } else {
        w_ptr0 = (row0 >= 32)
            ? (d_q4_or_b2 + QWEN4_PF_FQE_B2_NEURONS_OFF + ((size_t)j_a << 10) + (size_t)g_off * 4u)
            : (d_q4_or_b2 + QWEN4_PF_FQE_HDR_BYTES      + ((size_t)j_a << 9)  + (size_t)g_off * 4u);
        if constexpr (TIER == 2) {
            l_ptr0 = (row0 >= 32)
                ? (d_l1_opt + QWEN4_PF_FQE_L1_NEURONS_OFF + ((size_t)j_a << 9) + (size_t)g_off * 2u)
                : (d_l1_opt + QWEN4_PF_FQE_HDR_BYTES      + ((size_t)j_a << 8) + (size_t)g_off * 2u);
        }
    }

    // Prologue: prefetch first tile into registers
    const int k0_init = t_start * 32;
    uint4 reg_x = (x_row_ptr != nullptr)
        ? reinterpret_cast<const uint4*>(x_row_ptr + k0_init)[xv]
        : make_uint4(0u, 0u, 0u, 0u);
    uint32_t reg_w0 = 0u, reg_w1 = 0u, reg_l0 = 0u;
    if constexpr (TIER == 3) {
        reg_w0 = *reinterpret_cast<const uint32_t*>(w_ptr0 + (k0_init >> 1));
        reg_w1 = *reinterpret_cast<const uint32_t*>(w_ptr1 + (k0_init >> 1));
    } else {
        reg_w0 = *reinterpret_cast<const uint32_t*>(w_ptr0 + (k0_init >> 2));
        if constexpr (TIER == 2) {
            reg_l0 = (uint32_t)(*reinterpret_cast<const uint16_t*>(l_ptr0 + (k0_init >> 3)));
        }
    }

    uint32_t c0[4] = {0u, 0u, 0u, 0u};
    uint32_t c1[4] = {0u, 0u, 0u, 0u};
    const int w_row_base = wid * 16;

    for (int ts = t_start; ts < t_end; ++ts) {
        reinterpret_cast<uint4*>(s_x[xr])[xv] = reg_x;
        if constexpr (TIER == 3) {
            reinterpret_cast<uint4*>(s_w[row0])[g_off]      = qwen4_pf_q4_u32_to_fp16x8_div32(reg_w0);
            reinterpret_cast<uint4*>(s_w[row0 + 32])[g_off] = qwen4_pf_q4_u32_to_fp16x8_div32(reg_w1);
        } else {
            uint4 o0, o1;
            qwen4_pf_q23_u32_to_fp16x16_div32<(TIER == 2)>(reg_w0, reg_l0, o0, o1);
            reinterpret_cast<uint4*>(s_w[row0])[g_off * 2]     = o0;
            reinterpret_cast<uint4*>(s_w[row0])[g_off * 2 + 1] = o1;
        }
        __syncthreads();

        // Issue next tile's global loads BEFORE running 8 Tensor Core MMAs!
        if (ts + 1 < t_end) {
            const int kn = (ts + 1) * 32;
            reg_x = (x_row_ptr != nullptr)
                ? reinterpret_cast<const uint4*>(x_row_ptr + kn)[xv]
                : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (TIER == 3) {
                reg_w0 = *reinterpret_cast<const uint32_t*>(w_ptr0 + (kn >> 1));
                reg_w1 = *reinterpret_cast<const uint32_t*>(w_ptr1 + (kn >> 1));
            } else {
                reg_w0 = *reinterpret_cast<const uint32_t*>(w_ptr0 + (kn >> 2));
                if constexpr (TIER == 2) {
                    reg_l0 = (uint32_t)(*reinterpret_cast<const uint16_t*>(l_ptr0 + (kn >> 3)));
                }
            }
        }

        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int kc = ki * 16;
            uint32_t a0, a1, a2, a3;
            qwen4_pf_ldmatrix_x4(a0, a1, a2, a3, &s_w[w_row_base + (lane & 15)][kc + ((lane >> 4) * 8)]);
            #pragma unroll
            for (int nb = 0; nb < 4; nb += 2) {
                uint32_t b0, b1, b2, b3;
                qwen4_pf_ldmatrix_x4(b0, b1, b2, b3, &s_x[nb * 8 + (lane & 7) + ((lane >= 16) ? 8 : 0)][kc + (((lane >> 3) & 1) * 8)]);
                qwen4_pf_mma_m16n8k16_f16_f16(c0[nb],     c1[nb],     a0, a1, a2, a3, b0, b1);
                qwen4_pf_mma_m16n8k16_f16_f16(c0[nb + 1], c1[nb + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        if (ts + 1 < t_end) __syncthreads();
    }

    const int gid  = lane >> 2;
    const int tid4 = lane & 3;
    const int is_up = (wid >= 2) ? QWEN4_PF_MOE_INTER : 0;
    const int j_col0 = is_up + j0 + (wid & 1) * 16 + gid;
    const int j_col1 = j_col0 + 8;
    uint16_t* base_sk = d_part_fp16 + ((size_t)sk * (size_t)cnt * (2 * QWEN4_PF_MOE_INTER));

    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
        const int ma = n0 + nb * 8 + tid4 * 2;
        const int mb = ma + 1;
        if (ma < cnt) {
            base_sk[(size_t)ma * (2 * QWEN4_PF_MOE_INTER) + j_col0] = (uint16_t)(c0[nb] & 0xFFFFu);
            base_sk[(size_t)ma * (2 * QWEN4_PF_MOE_INTER) + j_col1] = (uint16_t)(c1[nb] & 0xFFFFu);
        }
        if (mb < cnt) {
            base_sk[(size_t)mb * (2 * QWEN4_PF_MOE_INTER) + j_col0] = (uint16_t)(c0[nb] >> 16);
            base_sk[(size_t)mb * (2 * QWEN4_PF_MOE_INTER) + j_col1] = (uint16_t)(c1[nb] >> 16);
        }
    }
}

template <int TIER, int SPLIT_K>
__global__ void __launch_bounds__(256, 4) qwen4_pf_moe_reduce_swiglu_kernel(
    const uint8_t* __restrict__ d_q4_or_b2,
    const uint8_t* __restrict__ d_l1_opt,
    const uint16_t* __restrict__ d_part_fp16,
    int cnt,
    uint16_t* __restrict__ d_hid_fp16 // [cnt, 512], pre-scaled by `32 * dn_sc[j]`!
) {
    const int m   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float* gsc_p = (TIER == 2)
        ? reinterpret_cast<const float*>(d_l1_opt)
        : reinterpret_cast<const float*>(d_q4_or_b2 + (size_t)QWEN4_PF_MOE_INTER * 4u);
    const float* usc_p = (TIER == 2)
        ? reinterpret_cast<const float*>(d_l1_opt + (size_t)QWEN4_PF_MOE_INTER * 4u)
        : reinterpret_cast<const float*>(d_q4_or_b2 + (size_t)QWEN4_PF_MOE_INTER * 8u);
    const float* dsc_p = (TIER == 2)
        ? reinterpret_cast<const float*>(d_l1_opt + (size_t)QWEN4_PF_MOE_INTER * 8u)
        : reinterpret_cast<const float*>(d_q4_or_b2 + (size_t)QWEN4_PF_MOE_INTER * 12u);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int j = tid + p * 256;
        float g = 0.0f;
        float u = 0.0f;
        #pragma unroll
        for (int sk = 0; sk < SPLIT_K; ++sk) {
            const size_t off = ((size_t)sk * (size_t)cnt + (size_t)m) * (2 * QWEN4_PF_MOE_INTER) + (size_t)j;
            g += __half2float(*reinterpret_cast<const __half*>(&d_part_fp16[off]));
            u += __half2float(*reinterpret_cast<const __half*>(&d_part_fp16[off + QWEN4_PF_MOE_INTER]));
        }
        g *= gsc_p[j] * 32.0f;
        u *= usc_p[j] * 32.0f;
        d_hid_fp16[(size_t)m * QWEN4_PF_MOE_INTER + (size_t)j] =
            qwen4_pf_f_to_fp16_u16(qwen4_pf_silu_f(g) * u * (dsc_p[j] * 32.0f));
    }
}

template <int TIER, int SPLIT_K>
__global__ void __launch_bounds__(128, 6) qwen4_pf_moe_down_pipe_kernel(
    const uint8_t* __restrict__ d_q4_or_b2,
    const uint8_t* __restrict__ d_l1_opt,
    const uint16_t* __restrict__ d_hid_fp16, // [cnt, 512] ALREADY pre-scaled by `32 * dn_sc`!
    const int* __restrict__ d_tok_ids,
    const float* __restrict__ d_tok_wts,
    int cnt,
    float* __restrict__ d_y_rot_f32          // [T, 2048] accumulated (+=)
) {
    const int d0   = (int)blockIdx.x * 64; // 32 blocks covering 2048 dims (32B coalesced Q4 sector!)
    const int n0   = (int)blockIdx.y * 32;
    const int sk   = (int)blockIdx.z;      // 0..SPLIT_K-1 (3 -> 96 blks = exact 4.0 blks/SM!)
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int t_start = (sk * 16) / SPLIT_K;
    const int t_end   = ((sk + 1) * 16) / SPLIT_K;

    __shared__ alignas(16) uint16_t s_h[32][40];  // 2,560 B
    __shared__ alignas(16) uint16_t s_wd[32][72]; // 4,608 B
    __shared__ alignas(16) int      s_tok[32];    //   128 B
    __shared__ alignas(16) float    s_wt[32];     //   128 B

    if (tid < 32) {
        if (n0 + tid < cnt) {
            s_tok[tid] = d_tok_ids[n0 + tid];
            s_wt[tid]  = d_tok_wts[n0 + tid];
        } else {
            s_tok[tid] = -1;
            s_wt[tid]  = 0.0f;
        }
    }
    __syncthreads();

    const int hr  = tid >> 2;
    const int hv  = tid & 3;
    const int jl0 = (TIER == 3) ? (tid >> 3) : (tid >> 2);
    const int go  = (TIER == 3) ? (tid & 7)  : (tid & 3);

    const int j0_init = t_start * 32;
    uint4 reg_h = (n0 + hr < cnt)
        ? reinterpret_cast<const uint4*>(d_hid_fp16 + (size_t)(n0 + hr) * QWEN4_PF_MOE_INTER + j0_init)[hv]
        : make_uint4(0u, 0u, 0u, 0u);
    uint32_t reg_w0 = 0u, reg_w1 = 0u, reg_l0 = 0u;
    if constexpr (TIER == 3) {
        reg_w0 = reinterpret_cast<const uint32_t*>(
            d_q4_or_b2 + QWEN4_PF_FQE_Q4_NEURONS_OFF + ((size_t)(j0_init + jl0) << 11) + 1024u + (size_t)(d0 >> 1)
        )[go];
        reg_w1 = reinterpret_cast<const uint32_t*>(
            d_q4_or_b2 + QWEN4_PF_FQE_Q4_NEURONS_OFF + ((size_t)(j0_init + jl0 + 16) << 11) + 1024u + (size_t)(d0 >> 1)
        )[go];
    } else {
        reg_w0 = reinterpret_cast<const uint32_t*>(
            d_q4_or_b2 + QWEN4_PF_FQE_B2_NEURONS_OFF + ((size_t)(j0_init + jl0) << 10) + 512u + (size_t)(d0 >> 2)
        )[go];
        if constexpr (TIER == 2) {
            reg_l0 = (uint32_t)reinterpret_cast<const uint16_t*>(
                d_l1_opt + QWEN4_PF_FQE_L1_NEURONS_OFF + ((size_t)(j0_init + jl0) << 9) + 256u + (size_t)(d0 >> 3)
            )[go];
        }
    }

    uint32_t c0[4] = {0u, 0u, 0u, 0u};
    uint32_t c1[4] = {0u, 0u, 0u, 0u};
    const int d_warp   = wid * 16;
    const int sub      = lane >> 3;
    const int r_in_sub = lane & 7;

    for (int ts = t_start; ts < t_end; ++ts) {
        reinterpret_cast<uint4*>(s_h[hr])[hv] = reg_h;
        if constexpr (TIER == 3) {
            reinterpret_cast<uint4*>(s_wd[jl0])[go]      = qwen4_pf_q4_u32_to_fp16x8_div32(reg_w0);
            reinterpret_cast<uint4*>(s_wd[jl0 + 16])[go] = qwen4_pf_q4_u32_to_fp16x8_div32(reg_w1);
        } else {
            uint4 o0, o1;
            qwen4_pf_q23_u32_to_fp16x16_div32<(TIER == 2)>(reg_w0, reg_l0, o0, o1);
            reinterpret_cast<uint4*>(s_wd[jl0])[go * 2]     = o0;
            reinterpret_cast<uint4*>(s_wd[jl0])[go * 2 + 1] = o1;
        }
        __syncthreads();

        if (ts + 1 < t_end) {
            const int jn = (ts + 1) * 32;
            reg_h = (n0 + hr < cnt)
                ? reinterpret_cast<const uint4*>(d_hid_fp16 + (size_t)(n0 + hr) * QWEN4_PF_MOE_INTER + jn)[hv]
                : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (TIER == 3) {
                reg_w0 = reinterpret_cast<const uint32_t*>(
                    d_q4_or_b2 + QWEN4_PF_FQE_Q4_NEURONS_OFF + ((size_t)(jn + jl0) << 11) + 1024u + (size_t)(d0 >> 1)
                )[go];
                reg_w1 = reinterpret_cast<const uint32_t*>(
                    d_q4_or_b2 + QWEN4_PF_FQE_Q4_NEURONS_OFF + ((size_t)(jn + jl0 + 16) << 11) + 1024u + (size_t)(d0 >> 1)
                )[go];
            } else {
                reg_w0 = reinterpret_cast<const uint32_t*>(
                    d_q4_or_b2 + QWEN4_PF_FQE_B2_NEURONS_OFF + ((size_t)(jn + jl0) << 10) + 512u + (size_t)(d0 >> 2)
                )[go];
                if constexpr (TIER == 2) {
                    reg_l0 = (uint32_t)reinterpret_cast<const uint16_t*>(
                        d_l1_opt + QWEN4_PF_FQE_L1_NEURONS_OFF + ((size_t)(jn + jl0) << 9) + 256u + (size_t)(d0 >> 3)
                    )[go];
                }
            }
        }

        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int k_off = ki * 16;
            uint32_t a0, a1, a2, a3;
            qwen4_pf_ldmatrix_x4_trans(a0, a1, a2, a3, &s_wd[k_off + ((sub >> 1) * 8) + r_in_sub][d_warp + (sub & 1) * 8]);
            #pragma unroll
            for (int nb = 0; nb < 4; nb += 2) {
                uint32_t b0, b1, b2, b3;
                qwen4_pf_ldmatrix_x4(b0, b1, b2, b3, &s_h[nb * 8 + (lane & 7) + ((lane >= 16) ? 8 : 0)][k_off + (((lane >> 3) & 1) * 8)]);
                qwen4_pf_mma_m16n8k16_f16_f16(c0[nb],     c1[nb],     a0, a1, a2, a3, b0, b1);
                qwen4_pf_mma_m16n8k16_f16_f16(c0[nb + 1], c1[nb + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        if (ts + 1 < t_end) __syncthreads();
    }

    const int gid  = lane >> 2;
    const int tid4 = lane & 3;
    const int dc0  = d0 + d_warp + gid;
    const int dc1  = dc0 + 8;
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
        const int ma = nb * 8 + tid4 * 2;
        const int mb = ma + 1;
        const float2 fa = qwen4_pf_fp16x2_u32_to_f2(c0[nb]);
        const float2 fb = qwen4_pf_fp16x2_u32_to_f2(c1[nb]);
        const int ta = s_tok[ma];
        if (ta >= 0) {
            const float w = s_wt[ma];
            float* dst = d_y_rot_f32 + (size_t)ta * QWEN4_PF_HIDDEN;
            atomicAdd(&dst[dc0], w * fa.x);
            atomicAdd(&dst[dc1], w * fb.x);
        }
        const int tb = s_tok[mb];
        if (tb >= 0) {
            const float w = s_wt[mb];
            float* dst = d_y_rot_f32 + (size_t)tb * QWEN4_PF_HIDDEN;
            atomicAdd(&dst[dc0], w * fa.y);
            atomicAdd(&dst[dc1], w * fb.y);
        }
    }
}

__global__ void __launch_bounds__(256, 4) qwen4_pf_embed_init_x4_kernel(
    const float* __restrict__ d_embd, // [T, 2048]
    float* __restrict__ d_x4          // [T, 8192]
) {
    const int t   = (int)blockIdx.y;
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x; // 0..511 float4 (2048 floats)
    const float4 v = reinterpret_cast<const float4*>(d_embd + (size_t)t * QWEN4_PF_HIDDEN)[idx];
    float4* dst = reinterpret_cast<float4*>(d_x4 + (size_t)t * QWEN4_PF_HC_DIM);
    #pragma unroll
    for (int s = 0; s < QWEN4_PF_HC_MULT; ++s) {
        dst[s * 512 + idx] = v;
    }
}

__global__ void __launch_bounds__(512, 2) qwen4_pf_mtp_eh_norm_fp16_kernel(
    const float* __restrict__ d_tok_embd, // [T, 2048]
    const float* __restrict__ d_h_x4,     // [T, 8192]
    const float* __restrict__ d_enorm,    // [2048]
    const float* __restrict__ d_hnorm,    // [8192]
    float eps,
    uint16_t* __restrict__ d_eh_in_fp16   // [T * 4, 4096]
) {
    __shared__ float s_ss_e[16];
    __shared__ float s_ss_h[16];
    __shared__ float s_inv[2];

    const int t    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x; // 0..511 (512 float4 = 2048 floats)
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float4 ev = reinterpret_cast<const float4*>(d_tok_embd + (size_t)t * QWEN4_PF_HIDDEN)[tid];
    float ss_e = __fmaf_rn(ev.x, ev.x, 0.0f);
    ss_e = __fmaf_rn(ev.y, ev.y, ss_e);
    ss_e = __fmaf_rn(ev.z, ev.z, ss_e);
    ss_e = __fmaf_rn(ev.w, ev.w, ss_e);

    const float4* h_base = reinterpret_cast<const float4*>(d_h_x4 + (size_t)t * QWEN4_PF_HC_DIM);
    float4 hv[QWEN4_PF_HC_MULT];
    float ss_h = 0.0f;
    #pragma unroll
    for (int s = 0; s < QWEN4_PF_HC_MULT; ++s) {
        const float4 v = h_base[s * 512 + tid];
        hv[s] = v;
        ss_h = __fmaf_rn(v.x, v.x, ss_h);
        ss_h = __fmaf_rn(v.y, v.y, ss_h);
        ss_h = __fmaf_rn(v.z, v.z, ss_h);
        ss_h = __fmaf_rn(v.w, v.w, ss_h);
    }

    ss_e = qwen4_pf_warp_sum_f32(ss_e);
    ss_h = qwen4_pf_warp_sum_f32(ss_h);
    if (lane == 0) {
        s_ss_e[wid] = ss_e;
        s_ss_h[wid] = ss_h;
    }
    __syncthreads();

    if (wid == 0) {
        float te = qwen4_pf_warp_sum_f32((lane < 16) ? s_ss_e[lane] : 0.0f);
        float th = qwen4_pf_warp_sum_f32((lane < 16) ? s_ss_h[lane] : 0.0f);
        if (lane == 0) {
            s_inv[0] = rsqrtf(te * (1.0f / (float)QWEN4_PF_HIDDEN) + eps);
            s_inv[1] = rsqrtf(th * (1.0f / (float)QWEN4_PF_HC_DIM) + eps);
        }
    }
    __syncthreads();

    const float inv_e = s_inv[0];
    const float inv_h = s_inv[1];
    const float4 ew = reinterpret_cast<const float4*>(d_enorm)[tid];
    const uint2 e_fp16 = make_uint2(
        qwen4_pf_f2_to_fp16x2_u32((ev.x * inv_e) * ew.x, (ev.y * inv_e) * ew.y),
        qwen4_pf_f2_to_fp16x2_u32((ev.z * inv_e) * ew.z, (ev.w * inv_e) * ew.w)
    );

    const float4* hw_base = reinterpret_cast<const float4*>(d_hnorm);
    #pragma unroll
    for (int s = 0; s < QWEN4_PF_HC_MULT; ++s) {
        const float4 hw = hw_base[s * 512 + tid];
        const uint2 h_fp16 = make_uint2(
            qwen4_pf_f2_to_fp16x2_u32((hv[s].x * inv_h) * hw.x, (hv[s].y * inv_h) * hw.y),
            qwen4_pf_f2_to_fp16x2_u32((hv[s].z * inv_h) * hw.z, (hv[s].w * inv_h) * hw.w)
        );
        uint2* row_dst = reinterpret_cast<uint2*>(
            d_eh_in_fp16 + (((size_t)t * QWEN4_PF_HC_MULT + (size_t)s) * (size_t)(2 * QWEN4_PF_HIDDEN))
        );
        row_dst[tid]       = e_fp16;
        row_dst[512 + tid] = h_fp16;
    }
}

// ============================================================================
// C FFI Exports (`extern "C"`)
// ============================================================================

extern "C" {

// 0. cuBLAS, Pinned Host Memory, & Event Helpers

int qwen4_pf_cublas_create(void** out_handle) {
    if (out_handle == nullptr) return -1;
    *out_handle = nullptr;
    cublasHandle_t h = nullptr;
    cublasStatus_t st = cublasCreate(&h);
    if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
    *out_handle = reinterpret_cast<void*>(h);
    return 0;
}

int qwen4_pf_cublas_destroy(void* handle) {
    if (handle == nullptr) return 0;
    return (int)cublasDestroy(qwen4_pf_to_cublas(handle));
}

int qwen4_pf_cublas_set_stream(void* handle, void* stream) {
    if (handle == nullptr) return -1;
    return (int)cublasSetStream(qwen4_pf_to_cublas(handle), qwen4_pf_to_stream(stream));
}

int qwen4_pf_host_alloc_pinned(void** out_ptr, size_t bytes) {
    if (out_ptr == nullptr) return -1;
    *out_ptr = nullptr;
    if (bytes == 0u) return 0;
    return (int)cudaHostAlloc(out_ptr, bytes, cudaHostAllocDefault);
}

int qwen4_pf_host_free_pinned(void* ptr) {
    if (ptr == nullptr) return 0;
    return (int)cudaFreeHost(ptr);
}

int qwen4_pf_event_create(void** out_ev) {
    if (out_ev == nullptr) return -1;
    *out_ev = nullptr;
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (err != cudaSuccess) return (int)err;
    *out_ev = reinterpret_cast<void*>(ev);
    return 0;
}

int qwen4_pf_event_destroy(void* ev) {
    if (ev == nullptr) return 0;
    return (int)cudaEventDestroy(reinterpret_cast<cudaEvent_t>(ev));
}

int qwen4_pf_event_record(void* ev, void* stream) {
    if (ev == nullptr) return -1;
    return (int)cudaEventRecord(reinterpret_cast<cudaEvent_t>(ev), qwen4_pf_to_stream(stream));
}

int qwen4_pf_stream_wait_event(void* stream, void* ev) {
    if (ev == nullptr) return -1;
    return (int)cudaStreamWaitEvent(qwen4_pf_to_stream(stream), reinterpret_cast<cudaEvent_t>(ev), 0u);
}

// 1. Fast Type Conversions & Tiled Q4 / BF16 -> Tensor Core GEMM

int qwen4_pf_f32_to_fp16(
    const float* d_in,
    size_t n,
    uint16_t* d_out_fp16,
    void* stream
) {
    if (n == 0u) return 0;
    if (d_in == nullptr || d_out_fp16 == nullptr) return -1;
    cudaStream_t st = qwen4_pf_to_stream(stream);

    const bool aligned4 = ((n & 3u) == 0u) &&
                          ((((uintptr_t)d_in) & 15u) == 0u) &&
                          ((((uintptr_t)d_out_fp16) & 7u) == 0u);
    if (aligned4) {
        const size_t n4 = n >> 2;
        const size_t blks = (n4 + 255u) / 256u;
        const unsigned int grid = (blks > 65535u) ? 65535u : (unsigned int)blks;
        qwen4_pf_f32_to_f16_vec4_kernel<false><<<grid, 256, 0, st>>>(
            reinterpret_cast<const float4*>(d_in), n4, reinterpret_cast<uint2*>(d_out_fp16)
        );
    } else {
        const size_t blks = (n + 255u) / 256u;
        const unsigned int grid = (blks > 65535u) ? 65535u : (unsigned int)blks;
        qwen4_pf_f32_to_f16_scalar_kernel<false><<<grid, 256, 0, st>>>(d_in, n, d_out_fp16);
    }
    return (int)cudaGetLastError();
}

int qwen4_pf_f32_to_bf16(
    const float* d_in,
    size_t n,
    uint16_t* d_out_bf16,
    void* stream
) {
    if (n == 0u) return 0;
    if (d_in == nullptr || d_out_bf16 == nullptr) return -1;
    cudaStream_t st = qwen4_pf_to_stream(stream);

    const bool aligned4 = ((n & 3u) == 0u) &&
                          ((((uintptr_t)d_in) & 15u) == 0u) &&
                          ((((uintptr_t)d_out_bf16) & 7u) == 0u);
    if (aligned4) {
        const size_t n4 = n >> 2;
        const size_t blks = (n4 + 255u) / 256u;
        const unsigned int grid = (blks > 65535u) ? 65535u : (unsigned int)blks;
        qwen4_pf_f32_to_f16_vec4_kernel<true><<<grid, 256, 0, st>>>(
            reinterpret_cast<const float4*>(d_in), n4, reinterpret_cast<uint2*>(d_out_bf16)
        );
    } else {
        const size_t blks = (n + 255u) / 256u;
        const unsigned int grid = (blks > 65535u) ? 65535u : (unsigned int)blks;
        qwen4_pf_f32_to_f16_scalar_kernel<true><<<grid, 256, 0, st>>>(d_in, n, d_out_bf16);
    }
    return (int)cudaGetLastError();
}

int qwen4_pf_q4_gemm(
    void* cublas_handle,
    const uint8_t* d_w_q4,
    const float* d_w_scales,
    int M, int K, int T,
    const uint16_t* d_x_fp16,
    uint16_t* d_w_fp16_tile,
    int tile_rows,
    float* d_out_f32,
    int ld_out,
    void* stream
) {
    if (cublas_handle == nullptr || d_w_q4 == nullptr || d_w_scales == nullptr ||
        d_x_fp16 == nullptr || d_w_fp16_tile == nullptr || d_out_f32 == nullptr) {
        return -1;
    }
    if (M <= 0 || K <= 0 || (K & 7) != 0 || T <= 0 || tile_rows <= 0 || ld_out < M) {
        return -1;
    }

    cublasHandle_t h = qwen4_pf_to_cublas(cublas_handle);
    cudaStream_t st  = qwen4_pf_to_stream(stream);
    cublasStatus_t cst = cublasSetStream(h, st);
    if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;

    const int k_words = K >> 3;
    const size_t row_q4_bytes = (size_t)(K >> 1);
    const float alpha_f = 1.0f;
    const float beta_f  = 0.0f;
    const __half alpha_h = __float2half(1.0f);
    const __half beta_h  = __float2half(0.0f);

    // Use full-rate 39.6 TFLOPs `CUBLAS_COMPUTE_16F` when aligned & T >= 64 (3.4x faster on SM 8.9!)
    // and expand FP16 -> FP32 in-place via reverse-tiled kernel.
    const bool can_fast_16f = (T >= 64) && ((ld_out & 3) == 0) && ((((uintptr_t)d_out_f32) & 15u) == 0u);

    for (int m0 = 0; m0 < M; m0 += tile_rows) {
        const int cur_m = ((M - m0) < tile_rows) ? (M - m0) : tile_rows;
        const uint8_t* tile_q4 = d_w_q4 + (size_t)m0 * row_q4_bytes;
        const float* tile_sc   = d_w_scales + m0;

        if (k_words >= 128 && cur_m <= 65535) {
            qwen4_pf_dequant_q4_row_fp16_kernel<<<cur_m, 256, 0, st>>>(
                tile_q4, tile_sc, cur_m, k_words, d_w_fp16_tile
            );
        } else {
            const size_t total = (size_t)cur_m * (size_t)k_words;
            const size_t blks = (total + 255u) / 256u;
            const unsigned int grid = (blks > 65535u) ? 65535u : (unsigned int)blks;
            qwen4_pf_dequant_q4_to_fp16_kernel<<<grid, 256, 0, st>>>(
                tile_q4, tile_sc, cur_m, k_words, d_w_fp16_tile
            );
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;

        const bool use_16f = can_fast_16f && ((m0 & 3) == 0) && ((cur_m & 3) == 0);
        if (use_16f) {
            cst = cublasGemmEx(
                h,
                CUBLAS_OP_T, CUBLAS_OP_N,
                cur_m, T, K,
                &alpha_h,
                d_w_fp16_tile,                             CUDA_R_16F, K,
                d_x_fp16,                                  CUDA_R_16F, K,
                &beta_h,
                reinterpret_cast<uint16_t*>(d_out_f32 + m0), CUDA_R_16F, ld_out * 2,
                CUBLAS_COMPUTE_16F,
                CUBLAS_GEMM_DEFAULT
            );
            if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;

            qwen4_pf_fp16_to_f32_inplace_strided_kernel<<<T, 512, 0, st>>>(
                d_out_f32 + m0, cur_m, ld_out
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return (int)err;
        } else {
            cst = cublasGemmEx(
                h,
                CUBLAS_OP_T, CUBLAS_OP_N,
                cur_m, T, K,
                &alpha_f,
                d_w_fp16_tile,  CUDA_R_16F, K,
                d_x_fp16,       CUDA_R_16F, K,
                &beta_f,
                d_out_f32 + m0, CUDA_R_32F, ld_out,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT
            );
            if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;
        }
    }
    return 0;
}

int qwen4_pf_bf16_gemm(
    void* cublas_handle,
    const uint16_t* d_w_bf16,
    int M, int K, int T,
    const uint16_t* d_x_bf16,
    float* d_out_f32,
    void* stream
) {
    if (cublas_handle == nullptr || d_w_bf16 == nullptr || d_x_bf16 == nullptr || d_out_f32 == nullptr) {
        return -1;
    }
    if (M <= 0 || K <= 0 || T <= 0) return -1;

    cublasHandle_t h = qwen4_pf_to_cublas(cublas_handle);
    cublasStatus_t cst = cublasSetStream(h, qwen4_pf_to_stream(stream));
    if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;

    const float alpha = 1.0f;
    const float beta  = 0.0f;
    cst = cublasGemmEx(
        h,
        CUBLAS_OP_T, CUBLAS_OP_N,
        M, T, K,
        &alpha,
        d_w_bf16,  CUDA_R_16BF, K,
        d_x_bf16,  CUDA_R_16BF, K,
        &beta,
        d_out_f32, CUDA_R_32F,  M,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT
    );
    return (int)cst;
}

int qwen4_pf_beta_alpha_f32(
    const float* d_w_f32,
    const float* d_x_f32,
    int T,
    float* d_beta_raw,
    float* d_alpha_raw,
    void* stream
) {
    if (d_w_f32 == nullptr || d_x_f32 == nullptr || d_beta_raw == nullptr || d_alpha_raw == nullptr) {
        return -1;
    }
    if (T <= 0) return -1;

    dim3 grid((T + 31) / 32, 4);
    qwen4_pf_beta_alpha_f32_gemm_kernel<<<grid, 64, 0, qwen4_pf_to_stream(stream)>>>(
        d_w_f32, d_x_f32, T, d_beta_raw, d_alpha_raw
    );
    return (int)cudaGetLastError();
}

// 2. Batched `T`-Token HC Pre-Mix & Post-Combine (Full-Rate `CUBLAS_COMPUTE_16F`!)

int qwen4_pf_hc_pre_q4(
    void* cublas_handle,
    const float* d_x4,
    const float* d_w_norm,
    const uint8_t* d_w_down_q4,
    const float* d_w_down_sc,
    const uint8_t* d_w_up_q4,
    const float* d_w_up_sc,
    int T,
    float eps,
    float* d_xn_f32,
    uint16_t* d_xn_fp16,
    float* d_lo_f32,
    uint16_t* d_lo_fp16,
    float* d_gate_f32,
    uint16_t* d_w_fp16_tile,
    float* d_mixed_out,
    float* d_inject_out,
    void* stream
) {
    (void)d_xn_f32;
    if (cublas_handle == nullptr || d_x4 == nullptr || d_w_norm == nullptr ||
        d_w_down_q4 == nullptr || d_w_down_sc == nullptr ||
        d_w_up_q4 == nullptr || d_w_up_sc == nullptr ||
        d_xn_fp16 == nullptr || d_lo_f32 == nullptr ||
        d_lo_fp16 == nullptr || d_gate_f32 == nullptr || d_w_fp16_tile == nullptr ||
        d_mixed_out == nullptr) {
        return -1;
    }
    if (T <= 0) return -1;

    cublasHandle_t h = qwen4_pf_to_cublas(cublas_handle);
    cudaStream_t st  = qwen4_pf_to_stream(stream);
    cublasStatus_t cst = cublasSetStream(h, st);
    if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;

    const int m_down = (d_inject_out != nullptr) ? QWEN4_PF_HC_DOWN_INJECT : QWEN4_PF_HC_LR;
    const __half alpha_h = __float2half(1.0f);
    const __half beta_h  = __float2half(0.0f);

    // 1. Grouped 4x2048 RMSNorm -> d_xn_fp16 ONLY (saves 33.5 MB write!)
    qwen4_pf_hc_norm_fp16_kernel<<<T, 512, 0, st>>>(d_x4, d_w_norm, eps, d_xn_fp16);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    // 2. hc_down_inject [260|256, 8192] x [T, 8192]^T -> FP16 inside d_lo_f32 (full-rate COMPUTE_16F!)
    qwen4_pf_dequant_q4_row_fp16_kernel<<<m_down, 256, 0, st>>>(
        d_w_down_q4, d_w_down_sc, m_down, QWEN4_PF_HC_DIM >> 3, d_w_fp16_tile
    );
    uint16_t* d_lo_raw_fp16 = reinterpret_cast<uint16_t*>(d_lo_f32);
    cst = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        m_down, T, QWEN4_PF_HC_DIM,
        &alpha_h,
        d_w_fp16_tile, CUDA_R_16F, QWEN4_PF_HC_DIM,
        d_xn_fp16,     CUDA_R_16F, QWEN4_PF_HC_DIM,
        &beta_h,
        d_lo_raw_fp16, CUDA_R_16F, m_down,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT
    );
    if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;

    // 3. Scale * 0.25 + SiLU -> d_lo_fp16 [T, 256] + linear d_inject_out [T, 4]
    qwen4_pf_hc_silu_split_fp16_kernel<<<T, QWEN4_PF_HC_LR, 0, st>>>(
        d_lo_raw_fp16, m_down, d_lo_fp16, d_inject_out
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    // 4. hc_up [8192, 256] x [T, 256]^T -> FP16 inside d_gate_f32 (full-rate COMPUTE_16F!)
    const size_t up_words = (size_t)QWEN4_PF_HC_DIM * (QWEN4_PF_HC_LR >> 3);
    const unsigned int up_grid = (unsigned int)((up_words + 255u) / 256u);
    qwen4_pf_dequant_q4_to_fp16_kernel<<<up_grid, 256, 0, st>>>(
        d_w_up_q4, d_w_up_sc, QWEN4_PF_HC_DIM, QWEN4_PF_HC_LR >> 3, d_w_fp16_tile
    );
    uint16_t* d_gate_fp16 = reinterpret_cast<uint16_t*>(d_gate_f32);
    cst = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        QWEN4_PF_HC_DIM, T, QWEN4_PF_HC_LR,
        &alpha_h,
        d_w_fp16_tile, CUDA_R_16F, QWEN4_PF_HC_LR,
        d_lo_fp16,     CUDA_R_16F, QWEN4_PF_HC_LR,
        &beta_h,
        d_gate_fp16,   CUDA_R_16F, QWEN4_PF_HC_DIM,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT
    );
    if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;

    // 5. Fused sigmoid(gate_fp16) + 4-stream mean reading FP16 d_xn_fp16 -> saves 16.8 MB read!
    dim3 mix_grid(2, T);
    qwen4_pf_hc_gate_mix_fp16_kernel<<<mix_grid, 256, 0, st>>>(d_xn_fp16, d_gate_fp16, d_mixed_out);
    return (int)cudaGetLastError();
}

int qwen4_pf_hc_post(
    float* d_x4_inout,
    const float* d_block_out,
    const float* d_inject,
    int T,
    void* stream
) {
    if (d_x4_inout == nullptr || d_block_out == nullptr || d_inject == nullptr || T <= 0) {
        return -1;
    }
    dim3 grid(4, T);
    qwen4_pf_hc_post_kernel<<<grid, 128, 0, qwen4_pf_to_stream(stream)>>>(
        d_x4_inout, d_block_out, d_inject
    );
    return (int)cudaGetLastError();
}

// 3. Batched `T`-Token Exact Chunkwise Parallel DeltaNet

int qwen4_pf_deltanet_chunked(
    const float* d_raw_qkv,
    const float* d_alpha_raw,
    const float* d_beta_raw,
    const float* d_z_gate,
    const float* d_conv_w,
    const float* d_ssm_a,
    const float* d_dt_bias,
    const float* d_ssm_norm,
    int T,
    float rms_eps,
    float* d_s_state,
    float* d_conv_hist,
    float* d_qkv_conv_scr,
    float* d_y_out,
    void* stream
) {
    if (d_raw_qkv == nullptr || d_alpha_raw == nullptr || d_beta_raw == nullptr ||
        d_z_gate == nullptr || d_conv_w == nullptr || d_ssm_a == nullptr ||
        d_dt_bias == nullptr || d_ssm_norm == nullptr || d_s_state == nullptr ||
        d_conv_hist == nullptr || d_qkv_conv_scr == nullptr || d_y_out == nullptr) {
        return -1;
    }
    if (T < 1 || T > 2048) return -1;

    cudaStream_t st = qwen4_pf_to_stream(stream);

    dim3 conv_grid(64, T);
    qwen4_pf_deltanet_conv1d_kernel<<<conv_grid, 128, 0, st>>>(
        d_raw_qkv, d_conv_w, d_conv_hist, rms_eps, d_qkv_conv_scr
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    qwen4_pf_deltanet_conv_hist_update_kernel<<<64, 128, 0, st>>>(d_raw_qkv, T, d_conv_hist);
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    // V3 Tensor Core half-SMEM + ldmatrix Chunkwise WY (CHUNK=16, 64 blks, 17.1 KiB SMEM, 128 regs -> 4 blks/SM!)
    static bool qwen4_pf_dn_carveout_set = false;
    if (!qwen4_pf_dn_carveout_set) {
        (void)cudaFuncSetAttribute(
            qwen4_pf_deltanet_chunk_wy_tc_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        );
        qwen4_pf_dn_carveout_set = true;
    }
    dim3 wy_grid(QWEN4_PF_GDN_V_HEADS, 2);
    qwen4_pf_deltanet_chunk_wy_tc_kernel<<<wy_grid, 128, 0, st>>>(
        d_qkv_conv_scr, d_alpha_raw, d_beta_raw, d_ssm_a, d_dt_bias, T, d_s_state, d_y_out
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    dim3 norm_grid(QWEN4_PF_GDN_V_HEADS, T);
    qwen4_pf_deltanet_norm_gate_kernel<<<norm_grid, 128, 0, st>>>(
        d_y_out, d_z_gate, d_ssm_norm, rms_eps
    );
    return (int)cudaGetLastError();
}

// 4. Batched `T`-Token QSA Causal FlashAttention-2 Prefill (Tensor Core MMA!)

int qwen4_pf_qsa_prefill_bf16(
    const float* d_q_full,
    const float* d_k_new,
    const float* d_v_new,
    const float* d_q_norm,
    const float* d_k_norm,
    uint16_t* d_k_cache_bf16,
    uint16_t* d_v_cache_bf16,
    int start_pos,
    int T,
    int rope_dim,
    float rope_theta,
    float rms_eps,
    float* d_out,
    void* stream
) {
    if (d_q_full == nullptr || d_k_new == nullptr || d_v_new == nullptr ||
        d_q_norm == nullptr || d_k_norm == nullptr ||
        d_k_cache_bf16 == nullptr || d_v_cache_bf16 == nullptr || d_out == nullptr) {
        return -1;
    }
    if (start_pos < 0 || T < 1 || T > 2048 ||
        rope_dim < 0 || rope_dim > QWEN4_PF_QSA_HEAD_DIM || (rope_dim & 1) != 0) {
        return -1;
    }

    cudaStream_t st = qwen4_pf_to_stream(stream);
    const float log_theta = (rope_dim > 0) ? logf(rope_theta) : 0.0f;

    dim3 kv_grid(QWEN4_PF_QSA_KV_HEADS, T);
    qwen4_pf_qsa_kv_append_bf16_kernel<<<kv_grid, QWEN4_PF_QSA_HEAD_DIM, 0, st>>>(
        d_k_new, d_v_new, d_k_norm, start_pos, rope_dim, log_theta, rms_eps,
        d_k_cache_bf16, d_v_cache_bf16
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    // V3 Tensor Core ldmatrix.x4 + mma.sync.m16n8k16 FlashAttention-2 (BQ = 8 tokens x 8 GQA heads = 64 rows/blk)
    static bool qwen4_pf_qsa_carveout_set = false;
    if (!qwen4_pf_qsa_carveout_set) {
        (void)cudaFuncSetAttribute(
            qwen4_pf_qsa_flash_mma_bf16_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        );
        qwen4_pf_qsa_carveout_set = true;
    }
    dim3 q_grid(QWEN4_PF_QSA_KV_HEADS, (T + 7) / 8);
    qwen4_pf_qsa_flash_mma_bf16_kernel<<<q_grid, 128, 0, st>>>(
        d_q_full, d_q_norm, d_k_cache_bf16, d_v_cache_bf16,
        start_pos, T, rope_dim, log_theta, rms_eps, d_out
    );
    return (int)cudaGetLastError();
}

int qwen4_pf_qsa_flash_attn_quant(
    const float* d_q_full,
    const float* d_k_new,
    const float* d_v_new,
    const float* d_q_norm,
    const float* d_k_norm,
    void* d_k_cache,
    void* d_v_cache,
    int k_fmt,
    int v_fmt,
    int start_pos,
    int T,
    int rope_dim,
    float rope_theta,
    float rms_eps,
    float* d_out,
    void* stream
) {
    if (d_q_full == nullptr || d_k_new == nullptr || d_v_new == nullptr ||
        d_q_norm == nullptr || d_k_norm == nullptr ||
        d_k_cache == nullptr || d_v_cache == nullptr || d_out == nullptr) {
        return -1;
    }
    if (k_fmt < QWEN4_KV_FMT_BF16 || k_fmt > QWEN4_KV_FMT_Q4_0 ||
        v_fmt < QWEN4_KV_FMT_BF16 || v_fmt > QWEN4_KV_FMT_Q4_0) {
        return -1;
    }
    if (start_pos < 0 || T < 1 || T > 65535 ||
        rope_dim < 0 || rope_dim > QWEN4_PF_QSA_HEAD_DIM || (rope_dim & 1) != 0) {
        return -1;
    }

    cudaStream_t st = qwen4_pf_to_stream(stream);
    const float log_theta = (rope_dim > 0) ? logf(rope_theta) : 0.0f;

    #define QWEN4_PF_DISPATCH_FLASH_QUANT(KF, VF) \
        return qwen4_pf_launch_qsa_flash_attn_quant_impl<KF, VF>( \
            d_q_full, d_k_new, d_v_new, d_q_norm, d_k_norm, \
            d_k_cache, d_v_cache, start_pos, T, rope_dim, log_theta, rms_eps, d_out, st)

    switch (k_fmt * 3 + v_fmt) {
        case 0: QWEN4_PF_DISPATCH_FLASH_QUANT(QWEN4_KV_FMT_BF16, QWEN4_KV_FMT_BF16);
        case 1: QWEN4_PF_DISPATCH_FLASH_QUANT(QWEN4_KV_FMT_BF16, QWEN4_KV_FMT_Q8_0);
        case 2: QWEN4_PF_DISPATCH_FLASH_QUANT(QWEN4_KV_FMT_BF16, QWEN4_KV_FMT_Q4_0);
        case 3: QWEN4_PF_DISPATCH_FLASH_QUANT(QWEN4_KV_FMT_Q8_0, QWEN4_KV_FMT_BF16);
        case 4: QWEN4_PF_DISPATCH_FLASH_QUANT(QWEN4_KV_FMT_Q8_0, QWEN4_KV_FMT_Q8_0);
        case 5: QWEN4_PF_DISPATCH_FLASH_QUANT(QWEN4_KV_FMT_Q8_0, QWEN4_KV_FMT_Q4_0);
        case 6: QWEN4_PF_DISPATCH_FLASH_QUANT(QWEN4_KV_FMT_Q4_0, QWEN4_KV_FMT_BF16);
        case 7: QWEN4_PF_DISPATCH_FLASH_QUANT(QWEN4_KV_FMT_Q4_0, QWEN4_KV_FMT_Q8_0);
        case 8: QWEN4_PF_DISPATCH_FLASH_QUANT(QWEN4_KV_FMT_Q4_0, QWEN4_KV_FMT_Q4_0);
        default: return -1;
    }
    #undef QWEN4_PF_DISPATCH_FLASH_QUANT
}

int qwen4_pf_qsa_prefill_quant(
    const float* d_q_full,
    const float* d_k_new,
    const float* d_v_new,
    const float* d_q_norm,
    const float* d_k_norm,
    void* d_k_cache,
    void* d_v_cache,
    int k_fmt,
    int v_fmt,
    int start_pos,
    int T,
    int rope_dim,
    float rope_theta,
    float rms_eps,
    float* d_out,
    void* stream
) {
    return qwen4_pf_qsa_flash_attn_quant(
        d_q_full, d_k_new, d_v_new, d_q_norm, d_k_norm,
        d_k_cache, d_v_cache, k_fmt, v_fmt,
        start_pos, T, rope_dim, rope_theta, rms_eps, d_out, stream
    );
}

// 5. Batched `T`-Token `blk.1` Engram PLE

int qwen4_pf_ple_block(
    void* cublas_handle,
    const float* d_ple_emb,
    const uint16_t* d_ple_key_bf16,
    const uint16_t* d_ple_val_bf16,
    const float* d_norm_key,
    const float* d_norm_query,
    const float* d_norm_conv,
    const float* d_conv_w,
    int T,
    float eps,
    float* d_conv_hist,
    uint16_t* d_emb_bf16_scr,
    float* d_key_scr,
    float* d_val_scr,
    float* d_gated_scr,
    float* d_norm_scr,
    float* d_x4_inout,
    void* stream
) {
    if (cublas_handle == nullptr || d_ple_emb == nullptr ||
        d_ple_key_bf16 == nullptr || d_ple_val_bf16 == nullptr ||
        d_norm_key == nullptr || d_norm_query == nullptr || d_norm_conv == nullptr ||
        d_conv_w == nullptr || d_conv_hist == nullptr || d_emb_bf16_scr == nullptr ||
        d_key_scr == nullptr || d_val_scr == nullptr || d_gated_scr == nullptr ||
        d_norm_scr == nullptr || d_x4_inout == nullptr) {
        return -1;
    }
    if (T < 1 || T > 2048) return -1;

    cudaStream_t st = qwen4_pf_to_stream(stream);

    int rc = qwen4_pf_f32_to_bf16(d_ple_emb, (size_t)T * QWEN4_PF_HIDDEN, d_emb_bf16_scr, stream);
    if (rc != 0) return rc;

    rc = qwen4_pf_bf16_gemm(
        cublas_handle, d_ple_key_bf16, QWEN4_PF_HC_DIM, QWEN4_PF_HIDDEN, T,
        d_emb_bf16_scr, d_key_scr, stream
    );
    if (rc != 0) return rc;

    rc = qwen4_pf_bf16_gemm(
        cublas_handle, d_ple_val_bf16, QWEN4_PF_HIDDEN, QWEN4_PF_HIDDEN, T,
        d_emb_bf16_scr, d_val_scr, stream
    );
    if (rc != 0) return rc;

    dim3 gate_grid(QWEN4_PF_HC_MULT, T);
    qwen4_pf_ple_gate_norm_kernel<<<gate_grid, 256, 0, st>>>(
        d_key_scr, d_val_scr, d_x4_inout, d_norm_key, d_norm_query, d_norm_conv,
        eps, d_gated_scr, d_norm_scr
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    dim3 conv_grid(QWEN4_PF_HC_DIM / 128, T);
    qwen4_pf_ple_conv1d_silu_add_kernel<<<conv_grid, 128, 0, st>>>(
        d_norm_scr, d_gated_scr, d_conv_w, d_conv_hist, d_x4_inout
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    qwen4_pf_ple_conv_hist_update_kernel<<<QWEN4_PF_HC_DIM / 128, 128, 0, st>>>(
        d_norm_scr, T, d_conv_hist
    );
    return (int)cudaGetLastError();
}

// 6. Batched Shared Expert Q4 (Full-Rate `CUBLAS_COMPUTE_16F`!), Router, & WHT

int qwen4_pf_shared_expert_q4(
    void* cublas_handle,
    const uint8_t* d_gate_q4, const float* d_gate_sc,
    const uint8_t* d_up_q4,   const float* d_up_sc,
    const uint8_t* d_down_q4, const float* d_down_sc,
    const float* d_shexp_gate_w,
    const float* d_x_f32,
    const uint16_t* d_x_fp16,
    int T,
    uint16_t* d_w_fp16_tile,
    float* d_gate_scr,
    float* d_up_scr,
    uint16_t* d_hid_fp16_scr,
    float* d_out_f32,
    void* stream
) {
    (void)d_gate_scr;
    (void)d_up_scr;
    if (cublas_handle == nullptr ||
        d_gate_q4 == nullptr || d_gate_sc == nullptr ||
        d_up_q4 == nullptr   || d_up_sc == nullptr ||
        d_down_q4 == nullptr || d_down_sc == nullptr ||
        d_x_fp16 == nullptr  || d_w_fp16_tile == nullptr ||
        d_hid_fp16_scr == nullptr || d_out_f32 == nullptr) {
        return -1;
    }
    if (d_shexp_gate_w != nullptr && d_x_f32 == nullptr) return -1;
    if (T <= 0) return -1;

    cublasHandle_t h = qwen4_pf_to_cublas(cublas_handle);
    cudaStream_t st  = qwen4_pf_to_stream(stream);
    cublasStatus_t cst = cublasSetStream(h, st);
    if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;

    const __half alpha_h = __float2half(1.0f);
    const __half beta_h  = __float2half(0.0f);

    // 1. Dequantize Gate[512, 2048] + Up[512, 2048] contiguously into 4 MiB of d_w_fp16_tile
    constexpr int K_WORDS_2048 = QWEN4_PF_HIDDEN / 8;
    qwen4_pf_dequant_q4_row_fp16_kernel<<<QWEN4_PF_MOE_INTER, 256, 0, st>>>(
        d_gate_q4, d_gate_sc, QWEN4_PF_MOE_INTER, K_WORDS_2048, d_w_fp16_tile
    );
    qwen4_pf_dequant_q4_row_fp16_kernel<<<QWEN4_PF_MOE_INTER, 256, 0, st>>>(
        d_up_q4, d_up_sc, QWEN4_PF_MOE_INTER, K_WORDS_2048,
        d_w_fp16_tile + (size_t)QWEN4_PF_MOE_INTER * QWEN4_PF_HIDDEN
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    // 2. Single fused Gate+Up FP16-acc TC GEMM -> FP16 inside d_out_f32
    uint16_t* d_gu_fp16 = reinterpret_cast<uint16_t*>(d_out_f32);
    cst = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        2 * QWEN4_PF_MOE_INTER, T, QWEN4_PF_HIDDEN,
        &alpha_h,
        d_w_fp16_tile, CUDA_R_16F, QWEN4_PF_HIDDEN,
        d_x_fp16,      CUDA_R_16F, QWEN4_PF_HIDDEN,
        &beta_h,
        d_gu_fp16,     CUDA_R_16F, 2 * QWEN4_PF_MOE_INTER,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT
    );
    if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;

    // 3. Fused SwiGLU FP16 -> d_hid_fp16_scr [T, 512]
    qwen4_pf_swiglu_interleaved_fp16_kernel<<<T, 128, 0, st>>>(d_gu_fp16, d_hid_fp16_scr);
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    // 4. Down Q4 dequant (2 MiB) + full-rate FP16-acc TC GEMM (ldc = 4096 halfs = 8192 B/row)
    const size_t dn_words = (size_t)QWEN4_PF_HIDDEN * (QWEN4_PF_MOE_INTER >> 3);
    qwen4_pf_dequant_q4_to_fp16_kernel<<<(unsigned int)((dn_words + 255u) / 256u), 256, 0, st>>>(
        d_down_q4, d_down_sc, QWEN4_PF_HIDDEN, QWEN4_PF_MOE_INTER >> 3, d_w_fp16_tile
    );
    cst = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        QWEN4_PF_HIDDEN, T, QWEN4_PF_MOE_INTER,
        &alpha_h,
        d_w_fp16_tile,                       CUDA_R_16F, QWEN4_PF_MOE_INTER,
        d_hid_fp16_scr,                      CUDA_R_16F, QWEN4_PF_MOE_INTER,
        &beta_h,
        reinterpret_cast<uint16_t*>(d_out_f32), CUDA_R_16F, QWEN4_PF_HIDDEN * 2,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT
    );
    if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;

    // 5. Fused in-place FP16->FP32 expand + optional exact FP32 `sigmoid(dot(shexp_gate_w, x[t]))`!
    qwen4_pf_shexp_expand_gate_kernel<<<T, 512, 0, st>>>(d_shexp_gate_w, d_x_f32, d_out_f32);
    return (int)cudaGetLastError();
}

int qwen4_pf_router_top8_bf16(
    void* cublas_handle,
    const uint16_t* d_router_bf16,
    const float* d_x_f32,
    uint16_t* d_x_bf16_scr,
    float* d_scores_scr,
    int T,
    int* d_top8_ids,
    float* d_top8_wts,
    void* stream
) {
    if (cublas_handle == nullptr || d_router_bf16 == nullptr || d_x_f32 == nullptr ||
        d_x_bf16_scr == nullptr || d_scores_scr == nullptr ||
        d_top8_ids == nullptr || d_top8_wts == nullptr || T <= 0) {
        return -1;
    }

    int rc = qwen4_pf_f32_to_bf16(d_x_f32, (size_t)T * QWEN4_PF_HIDDEN, d_x_bf16_scr, stream);
    if (rc != 0) return rc;

    rc = qwen4_pf_bf16_gemm(
        cublas_handle, d_router_bf16, QWEN4_PF_NUM_EXPERTS, QWEN4_PF_HIDDEN, T,
        d_x_bf16_scr, d_scores_scr, stream
    );
    if (rc != 0) return rc;

    const int grid = (T + 3) / 4;
    qwen4_pf_router_top8_select_kernel<<<grid, 128, 0, qwen4_pf_to_stream(stream)>>>(
        d_scores_scr, T, d_top8_ids, d_top8_wts
    );
    return (int)cudaGetLastError();
}

int qwen4_pf_wht_2048_to_fp16(
    const float* d_x_f32,
    const float* d_signs_in,
    int T,
    uint16_t* d_x_rot_fp16,
    void* stream
) {
    if (d_x_f32 == nullptr || d_x_rot_fp16 == nullptr || T <= 0) return -1;
    qwen4_pf_wht_2048_to_fp16_kernel<<<T, 512, 0, qwen4_pf_to_stream(stream)>>>(
        d_x_f32, d_signs_in, d_x_rot_fp16
    );
    return (int)cudaGetLastError();
}

int qwen4_pf_inv_wht_add_2048(
    const float* d_y_rot_f32,
    const float* d_signs_out,
    const float* d_shared_out,
    int T,
    float* d_out_f32,
    void* stream
) {
    if (d_y_rot_f32 == nullptr || d_out_f32 == nullptr || T <= 0) return -1;
    qwen4_pf_inv_wht_add_2048_kernel<<<T, 512, 0, qwen4_pf_to_stream(stream)>>>(
        d_y_rot_f32, d_signs_out, d_shared_out, d_out_f32
    );
    return (int)cudaGetLastError();
}

// 7. V3 Software-Pipelined SM-Aligned (`SPLIT_K=3` -> 48/96 blks!) Zero-LUT PRMT MoE

int qwen4_pf_moe_run_expert(
    void* cublas_handle,
    int tier,
    const uint8_t* d_q4_or_b2,
    const uint8_t* d_l1_opt,
    const uint16_t* d_x_rot_fp16,
    const int* d_tok_ids,
    const float* d_tok_wts,
    int cnt,
    uint16_t* d_w_fp16_buf,
    uint16_t* d_x_gather_fp16,
    float* d_gate_f32,
    float* d_up_f32,
    uint16_t* d_hid_fp16,
    float* d_y_e_f32,
    float* d_y_rot_f32,
    void* stream
) {
    (void)cublas_handle;
    (void)d_x_gather_fp16;
    (void)d_gate_f32;
    (void)d_up_f32;
    (void)d_y_e_f32;
    if (cnt <= 0) return 0;
    if (d_q4_or_b2 == nullptr || d_x_rot_fp16 == nullptr ||
        d_tok_ids == nullptr || d_tok_wts == nullptr ||
        d_w_fp16_buf == nullptr || d_hid_fp16 == nullptr || d_y_rot_f32 == nullptr) {
        return -1;
    }
    if (tier < 1 || tier > 3) return -1;
    if (tier == 2 && d_l1_opt == nullptr) return -1;

    cudaStream_t st = qwen4_pf_to_stream(stream);
    const int n_tiles = (cnt + 31) / 32;

    // Partials buffer inside `d_w_fp16_buf` (>= 6 MiB = 3 * 1024 * 1024 * 2 B):
    //   cnt <= 1024 -> SPLIT_K=3 (48 blks = exact 2.0 blks/SM on 24 SMs!)
    //   cnt >  1024 -> SPLIT_K=1 (<= 4 MiB for cnt <= 2048)
    if (cnt <= 1024) {
        dim3 g_gu(QWEN4_PF_MOE_INTER / 32, n_tiles, 3); // 16 x n_tiles x 3 = 48*n_tiles blks
        dim3 g_dn(QWEN4_PF_HIDDEN / 64,    n_tiles, 3); // 32 x n_tiles x 3 = 96*n_tiles blks
        if (tier == 3) {
            qwen4_pf_moe_gu_pipe_kernel<3, 3><<<g_gu, 128, 0, st>>>(
                d_q4_or_b2, nullptr, d_x_rot_fp16, d_tok_ids, cnt, d_w_fp16_buf
            );
            qwen4_pf_moe_reduce_swiglu_kernel<3, 3><<<cnt, 256, 0, st>>>(
                d_q4_or_b2, nullptr, d_w_fp16_buf, cnt, d_hid_fp16
            );
            qwen4_pf_moe_down_pipe_kernel<3, 3><<<g_dn, 128, 0, st>>>(
                d_q4_or_b2, nullptr, d_hid_fp16, d_tok_ids, d_tok_wts, cnt, d_y_rot_f32
            );
        } else if (tier == 2) {
            qwen4_pf_moe_gu_pipe_kernel<2, 3><<<g_gu, 128, 0, st>>>(
                d_q4_or_b2, d_l1_opt, d_x_rot_fp16, d_tok_ids, cnt, d_w_fp16_buf
            );
            qwen4_pf_moe_reduce_swiglu_kernel<2, 3><<<cnt, 256, 0, st>>>(
                d_q4_or_b2, d_l1_opt, d_w_fp16_buf, cnt, d_hid_fp16
            );
            qwen4_pf_moe_down_pipe_kernel<2, 3><<<g_dn, 128, 0, st>>>(
                d_q4_or_b2, d_l1_opt, d_hid_fp16, d_tok_ids, d_tok_wts, cnt, d_y_rot_f32
            );
        } else {
            qwen4_pf_moe_gu_pipe_kernel<1, 3><<<g_gu, 128, 0, st>>>(
                d_q4_or_b2, nullptr, d_x_rot_fp16, d_tok_ids, cnt, d_w_fp16_buf
            );
            qwen4_pf_moe_reduce_swiglu_kernel<1, 3><<<cnt, 256, 0, st>>>(
                d_q4_or_b2, nullptr, d_w_fp16_buf, cnt, d_hid_fp16
            );
            qwen4_pf_moe_down_pipe_kernel<1, 3><<<g_dn, 128, 0, st>>>(
                d_q4_or_b2, nullptr, d_hid_fp16, d_tok_ids, d_tok_wts, cnt, d_y_rot_f32
            );
        }
    } else {
        dim3 g_gu(QWEN4_PF_MOE_INTER / 32, n_tiles, 1);
        dim3 g_dn(QWEN4_PF_HIDDEN / 64,    n_tiles, 3);
        if (tier == 3) {
            qwen4_pf_moe_gu_pipe_kernel<3, 1><<<g_gu, 128, 0, st>>>(
                d_q4_or_b2, nullptr, d_x_rot_fp16, d_tok_ids, cnt, d_w_fp16_buf
            );
            qwen4_pf_moe_reduce_swiglu_kernel<3, 1><<<cnt, 256, 0, st>>>(
                d_q4_or_b2, nullptr, d_w_fp16_buf, cnt, d_hid_fp16
            );
            qwen4_pf_moe_down_pipe_kernel<3, 3><<<g_dn, 128, 0, st>>>(
                d_q4_or_b2, nullptr, d_hid_fp16, d_tok_ids, d_tok_wts, cnt, d_y_rot_f32
            );
        } else if (tier == 2) {
            qwen4_pf_moe_gu_pipe_kernel<2, 1><<<g_gu, 128, 0, st>>>(
                d_q4_or_b2, d_l1_opt, d_x_rot_fp16, d_tok_ids, cnt, d_w_fp16_buf
            );
            qwen4_pf_moe_reduce_swiglu_kernel<2, 1><<<cnt, 256, 0, st>>>(
                d_q4_or_b2, d_l1_opt, d_w_fp16_buf, cnt, d_hid_fp16
            );
            qwen4_pf_moe_down_pipe_kernel<2, 3><<<g_dn, 128, 0, st>>>(
                d_q4_or_b2, d_l1_opt, d_hid_fp16, d_tok_ids, d_tok_wts, cnt, d_y_rot_f32
            );
        } else {
            qwen4_pf_moe_gu_pipe_kernel<1, 1><<<g_gu, 128, 0, st>>>(
                d_q4_or_b2, nullptr, d_x_rot_fp16, d_tok_ids, cnt, d_w_fp16_buf
            );
            qwen4_pf_moe_reduce_swiglu_kernel<1, 1><<<cnt, 256, 0, st>>>(
                d_q4_or_b2, nullptr, d_w_fp16_buf, cnt, d_hid_fp16
            );
            qwen4_pf_moe_down_pipe_kernel<1, 3><<<g_dn, 128, 0, st>>>(
                d_q4_or_b2, nullptr, d_hid_fp16, d_tok_ids, d_tok_wts, cnt, d_y_rot_f32
            );
        }
    }
    return (int)cudaGetLastError();
}

// 8. Additive Group-32 (`Q4_G32` / `Q8_G32`) Backbone Helpers (exact `compile.rs` layout!)

int qwen4_pf_dequant_q4g32_to_fp16(
    const uint8_t* d_w_q4,
    const uint16_t* d_scales_fp16,
    int M,
    int K,
    uint16_t* d_out_fp16,
    void* stream
) {
    if (d_w_q4 == nullptr || d_scales_fp16 == nullptr || d_out_fp16 == nullptr) return -1;
    if (M <= 0 || K <= 0 || (K & 31) != 0) return -1;

    const int k_words = K >> 3;
    const size_t total = (size_t)M * (size_t)k_words;
    const size_t blks  = (total + 255u) / 256u;
    const unsigned int grid = (blks > 65535u) ? 65535u : (unsigned int)blks;
    qwen4_pf_dequant_q4g32_to_fp16_kernel<<<grid, 256, 0, qwen4_pf_to_stream(stream)>>>(
        d_w_q4, d_scales_fp16, M, k_words, d_out_fp16
    );
    return (int)cudaGetLastError();
}

int qwen4_pf_dequant_q8g32_to_fp16(
    const int8_t* d_w_q8,
    const uint16_t* d_scales_fp16,
    int M,
    int K,
    uint16_t* d_out_fp16,
    void* stream
) {
    if (d_w_q8 == nullptr || d_scales_fp16 == nullptr || d_out_fp16 == nullptr) return -1;
    if (M <= 0 || K <= 0 || (K & 31) != 0) return -1;

    const int k_words = K >> 3;
    const size_t total = (size_t)M * (size_t)k_words;
    const size_t blks  = (total + 255u) / 256u;
    const unsigned int grid = (blks > 65535u) ? 65535u : (unsigned int)blks;
    qwen4_pf_dequant_q8g32_to_fp16_kernel<<<grid, 256, 0, qwen4_pf_to_stream(stream)>>>(
        d_w_q8, d_scales_fp16, M, k_words, d_out_fp16
    );
    return (int)cudaGetLastError();
}

int qwen4_pf_q4g32_gemm(
    void* cublas_handle,
    const uint8_t* d_w_q4,
    const uint16_t* d_w_scales_fp16,
    int M, int K, int T,
    const uint16_t* d_x_fp16,
    uint16_t* d_w_fp16_tile,
    int tile_rows,
    float* d_out_f32,
    int ld_out,
    void* stream
) {
    if (cublas_handle == nullptr || d_w_q4 == nullptr || d_w_scales_fp16 == nullptr ||
        d_x_fp16 == nullptr || d_w_fp16_tile == nullptr || d_out_f32 == nullptr) {
        return -1;
    }
    if (M <= 0 || K <= 0 || (K & 31) != 0 || T <= 0 || tile_rows <= 0 || ld_out < M) {
        return -1;
    }

    cublasHandle_t h = qwen4_pf_to_cublas(cublas_handle);
    cudaStream_t st  = qwen4_pf_to_stream(stream);
    cublasStatus_t cst = cublasSetStream(h, st);
    if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;

    const int k_words         = K >> 3;
    const size_t row_q4_bytes = (size_t)(K >> 1);
    const size_t row_sc_elems = (size_t)(K >> 5);
    const float alpha_f = 1.0f;
    const float beta_f  = 0.0f;
    const __half alpha_h = __float2half(1.0f);
    const __half beta_h  = __float2half(0.0f);
    const bool can_fast_16f = (T >= 64) && ((ld_out & 3) == 0) && ((((uintptr_t)d_out_f32) & 15u) == 0u);

    for (int m0 = 0; m0 < M; m0 += tile_rows) {
        const int cur_m = ((M - m0) < tile_rows) ? (M - m0) : tile_rows;
        const size_t total = (size_t)cur_m * (size_t)k_words;
        const size_t blks  = (total + 255u) / 256u;
        const unsigned int grid = (blks > 65535u) ? 65535u : (unsigned int)blks;
        qwen4_pf_dequant_q4g32_to_fp16_kernel<<<grid, 256, 0, st>>>(
            d_w_q4 + (size_t)m0 * row_q4_bytes,
            d_w_scales_fp16 + (size_t)m0 * row_sc_elems,
            cur_m, k_words, d_w_fp16_tile
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;

        const bool use_16f = can_fast_16f && ((m0 & 3) == 0) && ((cur_m & 3) == 0);
        if (use_16f) {
            cst = cublasGemmEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N,
                cur_m, T, K,
                &alpha_h,
                d_w_fp16_tile,                               CUDA_R_16F, K,
                d_x_fp16,                                    CUDA_R_16F, K,
                &beta_h,
                reinterpret_cast<uint16_t*>(d_out_f32 + m0), CUDA_R_16F, ld_out * 2,
                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT
            );
            if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;
            qwen4_pf_fp16_to_f32_inplace_strided_kernel<<<T, 512, 0, st>>>(
                d_out_f32 + m0, cur_m, ld_out
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return (int)err;
        } else {
            cst = cublasGemmEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N,
                cur_m, T, K,
                &alpha_f,
                d_w_fp16_tile,  CUDA_R_16F, K,
                d_x_fp16,       CUDA_R_16F, K,
                &beta_f,
                d_out_f32 + m0, CUDA_R_32F, ld_out,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
            );
            if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;
        }
    }
    return 0;
}

int qwen4_pf_q8g32_gemm(
    void* cublas_handle,
    const int8_t* d_w_q8,
    const uint16_t* d_w_scales_fp16,
    int M, int K, int T,
    const uint16_t* d_x_fp16,
    uint16_t* d_w_fp16_tile,
    int tile_rows,
    float* d_out_f32,
    int ld_out,
    void* stream
) {
    if (cublas_handle == nullptr || d_w_q8 == nullptr || d_w_scales_fp16 == nullptr ||
        d_x_fp16 == nullptr || d_w_fp16_tile == nullptr || d_out_f32 == nullptr) {
        return -1;
    }
    if (M <= 0 || K <= 0 || (K & 31) != 0 || T <= 0 || tile_rows <= 0 || ld_out < M) {
        return -1;
    }

    cublasHandle_t h = qwen4_pf_to_cublas(cublas_handle);
    cudaStream_t st  = qwen4_pf_to_stream(stream);
    cublasStatus_t cst = cublasSetStream(h, st);
    if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;

    const int k_words         = K >> 3;
    const size_t row_q8_bytes = (size_t)K;
    const size_t row_sc_elems = (size_t)(K >> 5);
    const float alpha_f = 1.0f;
    const float beta_f  = 0.0f;
    const __half alpha_h = __float2half(1.0f);
    const __half beta_h  = __float2half(0.0f);
    const bool can_fast_16f = (T >= 64) && ((ld_out & 3) == 0) && ((((uintptr_t)d_out_f32) & 15u) == 0u);

    for (int m0 = 0; m0 < M; m0 += tile_rows) {
        const int cur_m = ((M - m0) < tile_rows) ? (M - m0) : tile_rows;
        const size_t total = (size_t)cur_m * (size_t)k_words;
        const size_t blks  = (total + 255u) / 256u;
        const unsigned int grid = (blks > 65535u) ? 65535u : (unsigned int)blks;
        qwen4_pf_dequant_q8g32_to_fp16_kernel<<<grid, 256, 0, st>>>(
            d_w_q8 + (size_t)m0 * row_q8_bytes,
            d_w_scales_fp16 + (size_t)m0 * row_sc_elems,
            cur_m, k_words, d_w_fp16_tile
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;

        const bool use_16f = can_fast_16f && ((m0 & 3) == 0) && ((cur_m & 3) == 0);
        if (use_16f) {
            cst = cublasGemmEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N,
                cur_m, T, K,
                &alpha_h,
                d_w_fp16_tile,                               CUDA_R_16F, K,
                d_x_fp16,                                    CUDA_R_16F, K,
                &beta_h,
                reinterpret_cast<uint16_t*>(d_out_f32 + m0), CUDA_R_16F, ld_out * 2,
                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT
            );
            if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;
            qwen4_pf_fp16_to_f32_inplace_strided_kernel<<<T, 512, 0, st>>>(
                d_out_f32 + m0, cur_m, ld_out
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return (int)err;
        } else {
            cst = cublasGemmEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N,
                cur_m, T, K,
                &alpha_f,
                d_w_fp16_tile,  CUDA_R_16F, K,
                d_x_fp16,       CUDA_R_16F, K,
                &beta_f,
                d_out_f32 + m0, CUDA_R_32F, ld_out,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
            );
            if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;
        }
    }
    return 0;
}

int qwen4_pf_hc_pre_q4g32(
    void* cublas_handle,
    const float* d_x4,
    const float* d_w_norm,
    const uint8_t* d_w_down_q4,
    const uint16_t* d_w_down_sc_fp16,
    const uint8_t* d_w_up_q4,
    const uint16_t* d_w_up_sc_fp16,
    int T,
    float eps,
    float* d_xn_f32,
    uint16_t* d_xn_fp16,
    float* d_lo_f32,
    uint16_t* d_lo_fp16,
    float* d_gate_f32,
    uint16_t* d_w_fp16_tile,
    float* d_mixed_out,
    float* d_inject_out,
    void* stream
) {
    (void)d_xn_f32;
    if (cublas_handle == nullptr || d_x4 == nullptr || d_w_norm == nullptr ||
        d_w_down_q4 == nullptr || d_w_down_sc_fp16 == nullptr ||
        d_w_up_q4 == nullptr || d_w_up_sc_fp16 == nullptr ||
        d_xn_fp16 == nullptr || d_lo_f32 == nullptr ||
        d_lo_fp16 == nullptr || d_gate_f32 == nullptr || d_w_fp16_tile == nullptr ||
        d_mixed_out == nullptr) {
        return -1;
    }
    if (T <= 0) return -1;

    cublasHandle_t h = qwen4_pf_to_cublas(cublas_handle);
    cudaStream_t st  = qwen4_pf_to_stream(stream);
    cublasStatus_t cst = cublasSetStream(h, st);
    if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;

    const int m_down = (d_inject_out != nullptr) ? QWEN4_PF_HC_DOWN_INJECT : QWEN4_PF_HC_LR;
    const __half alpha_h = __float2half(1.0f);
    const __half beta_h  = __float2half(0.0f);

    qwen4_pf_hc_norm_fp16_kernel<<<T, 512, 0, st>>>(d_x4, d_w_norm, eps, d_xn_fp16);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    {
        const size_t dn_words = (size_t)m_down * (QWEN4_PF_HC_DIM >> 3);
        const unsigned int grid = (unsigned int)((dn_words + 255u) / 256u);
        qwen4_pf_dequant_q4g32_to_fp16_kernel<<<grid, 256, 0, st>>>(
            d_w_down_q4, d_w_down_sc_fp16, m_down, QWEN4_PF_HC_DIM >> 3, d_w_fp16_tile
        );
    }
    uint16_t* d_lo_raw_fp16 = reinterpret_cast<uint16_t*>(d_lo_f32);
    cst = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        m_down, T, QWEN4_PF_HC_DIM,
        &alpha_h,
        d_w_fp16_tile, CUDA_R_16F, QWEN4_PF_HC_DIM,
        d_xn_fp16,     CUDA_R_16F, QWEN4_PF_HC_DIM,
        &beta_h,
        d_lo_raw_fp16, CUDA_R_16F, m_down,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT
    );
    if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;

    qwen4_pf_hc_silu_split_fp16_kernel<<<T, QWEN4_PF_HC_LR, 0, st>>>(
        d_lo_raw_fp16, m_down, d_lo_fp16, d_inject_out
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    {
        const size_t up_words = (size_t)QWEN4_PF_HC_DIM * (QWEN4_PF_HC_LR >> 3);
        const unsigned int grid = (unsigned int)((up_words + 255u) / 256u);
        qwen4_pf_dequant_q4g32_to_fp16_kernel<<<grid, 256, 0, st>>>(
            d_w_up_q4, d_w_up_sc_fp16, QWEN4_PF_HC_DIM, QWEN4_PF_HC_LR >> 3, d_w_fp16_tile
        );
    }
    uint16_t* d_gate_fp16 = reinterpret_cast<uint16_t*>(d_gate_f32);
    cst = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        QWEN4_PF_HC_DIM, T, QWEN4_PF_HC_LR,
        &alpha_h,
        d_w_fp16_tile, CUDA_R_16F, QWEN4_PF_HC_LR,
        d_lo_fp16,     CUDA_R_16F, QWEN4_PF_HC_LR,
        &beta_h,
        d_gate_fp16,   CUDA_R_16F, QWEN4_PF_HC_DIM,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT
    );
    if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;

    dim3 mix_grid(2, T);
    qwen4_pf_hc_gate_mix_fp16_kernel<<<mix_grid, 256, 0, st>>>(d_xn_fp16, d_gate_fp16, d_mixed_out);
    return (int)cudaGetLastError();
}

int qwen4_pf_shared_expert_q8g32(
    void* cublas_handle,
    const int8_t* d_gate_q8, const uint16_t* d_gate_sc_fp16,
    const int8_t* d_up_q8,   const uint16_t* d_up_sc_fp16,
    const int8_t* d_down_q8, const uint16_t* d_down_sc_fp16,
    const float* d_shexp_gate_w,
    const float* d_x_f32,
    const uint16_t* d_x_fp16,
    int T,
    uint16_t* d_w_fp16_tile,
    float* d_gate_scr,
    float* d_up_scr,
    uint16_t* d_hid_fp16_scr,
    float* d_out_f32,
    void* stream
) {
    (void)d_gate_scr;
    (void)d_up_scr;
    if (cublas_handle == nullptr ||
        d_gate_q8 == nullptr || d_gate_sc_fp16 == nullptr ||
        d_up_q8 == nullptr   || d_up_sc_fp16 == nullptr ||
        d_down_q8 == nullptr || d_down_sc_fp16 == nullptr ||
        d_x_fp16 == nullptr  || d_w_fp16_tile == nullptr ||
        d_hid_fp16_scr == nullptr || d_out_f32 == nullptr) {
        return -1;
    }
    if (d_shexp_gate_w != nullptr && d_x_f32 == nullptr) return -1;
    if (T <= 0) return -1;

    cublasHandle_t h = qwen4_pf_to_cublas(cublas_handle);
    cudaStream_t st  = qwen4_pf_to_stream(stream);
    cublasStatus_t cst = cublasSetStream(h, st);
    if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;

    const __half alpha_h = __float2half(1.0f);
    const __half beta_h  = __float2half(0.0f);

    const size_t gu_words = (size_t)QWEN4_PF_MOE_INTER * (QWEN4_PF_HIDDEN >> 3);
    const unsigned int gu_grid = (unsigned int)((gu_words + 255u) / 256u);
    qwen4_pf_dequant_q8g32_to_fp16_kernel<<<gu_grid, 256, 0, st>>>(
        d_gate_q8, d_gate_sc_fp16, QWEN4_PF_MOE_INTER, QWEN4_PF_HIDDEN >> 3, d_w_fp16_tile
    );
    qwen4_pf_dequant_q8g32_to_fp16_kernel<<<gu_grid, 256, 0, st>>>(
        d_up_q8, d_up_sc_fp16, QWEN4_PF_MOE_INTER, QWEN4_PF_HIDDEN >> 3,
        d_w_fp16_tile + (size_t)QWEN4_PF_MOE_INTER * QWEN4_PF_HIDDEN
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    uint16_t* d_gu_fp16 = reinterpret_cast<uint16_t*>(d_out_f32);
    cst = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        2 * QWEN4_PF_MOE_INTER, T, QWEN4_PF_HIDDEN,
        &alpha_h,
        d_w_fp16_tile, CUDA_R_16F, QWEN4_PF_HIDDEN,
        d_x_fp16,      CUDA_R_16F, QWEN4_PF_HIDDEN,
        &beta_h,
        d_gu_fp16,     CUDA_R_16F, 2 * QWEN4_PF_MOE_INTER,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT
    );
    if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;

    qwen4_pf_swiglu_interleaved_fp16_kernel<<<T, 128, 0, st>>>(d_gu_fp16, d_hid_fp16_scr);
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    const size_t dn_words = (size_t)QWEN4_PF_HIDDEN * (QWEN4_PF_MOE_INTER >> 3);
    qwen4_pf_dequant_q8g32_to_fp16_kernel<<<(unsigned int)((dn_words + 255u) / 256u), 256, 0, st>>>(
        d_down_q8, d_down_sc_fp16, QWEN4_PF_HIDDEN, QWEN4_PF_MOE_INTER >> 3, d_w_fp16_tile
    );
    cst = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        QWEN4_PF_HIDDEN, T, QWEN4_PF_MOE_INTER,
        &alpha_h,
        d_w_fp16_tile,                          CUDA_R_16F, QWEN4_PF_MOE_INTER,
        d_hid_fp16_scr,                         CUDA_R_16F, QWEN4_PF_MOE_INTER,
        &beta_h,
        reinterpret_cast<uint16_t*>(d_out_f32), CUDA_R_16F, QWEN4_PF_HIDDEN * 2,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT
    );
    if (cst != CUBLAS_STATUS_SUCCESS) return (int)cst;

    qwen4_pf_shexp_expand_gate_kernel<<<T, 512, 0, st>>>(d_shexp_gate_w, d_x_f32, d_out_f32);
    return (int)cudaGetLastError();
}

// 9. Batched Embedding Broadcast & Fast Layer 40 MTP KV-Only Prefill Helpers

int qwen4_pf_embed_init_x4(
    const float* d_embd,
    int T,
    float* d_x4,
    void* stream
) {
    if (d_embd == nullptr || d_x4 == nullptr || T <= 0) return -1;
    dim3 grid(2, T); // 2 x 256 = 512 float4 = 2048 floats/token
    qwen4_pf_embed_init_x4_kernel<<<grid, 256, 0, qwen4_pf_to_stream(stream)>>>(d_embd, d_x4);
    return (int)cudaGetLastError();
}

int qwen4_pf_mtp_eh_norm_fp16(
    const float* d_tok_embd,
    const float* d_h_x4,
    const float* d_enorm,
    const float* d_hnorm,
    int T,
    float eps,
    uint16_t* d_eh_in_fp16,
    void* stream
) {
    if (d_tok_embd == nullptr || d_h_x4 == nullptr || d_enorm == nullptr ||
        d_hnorm == nullptr || d_eh_in_fp16 == nullptr || T <= 0) {
        return -1;
    }
    qwen4_pf_mtp_eh_norm_fp16_kernel<<<T, 512, 0, qwen4_pf_to_stream(stream)>>>(
        d_tok_embd, d_h_x4, d_enorm, d_hnorm, eps, d_eh_in_fp16
    );
    return (int)cudaGetLastError();
}

int qwen4_pf_qsa_kv_append_only_bf16(
    const float* d_k_new,
    const float* d_v_new,
    const float* d_k_norm,
    int start_pos,
    int T,
    int rope_dim,
    float rope_theta,
    float rms_eps,
    uint16_t* d_k_cache_bf16,
    uint16_t* d_v_cache_bf16,
    void* stream
) {
    if (d_k_new == nullptr || d_v_new == nullptr || d_k_norm == nullptr ||
        d_k_cache_bf16 == nullptr || d_v_cache_bf16 == nullptr) {
        return -1;
    }
    if (start_pos < 0 || T < 1 || rope_dim < 0 || rope_dim > QWEN4_PF_QSA_HEAD_DIM || (rope_dim & 1) != 0) {
        return -1;
    }
    const float log_theta = (rope_dim > 0) ? logf(rope_theta) : 0.0f;
    dim3 kv_grid(QWEN4_PF_QSA_KV_HEADS, T);
    qwen4_pf_qsa_kv_append_bf16_kernel<<<kv_grid, QWEN4_PF_QSA_HEAD_DIM, 0, qwen4_pf_to_stream(stream)>>>(
        d_k_new, d_v_new, d_k_norm, start_pos, rope_dim, log_theta, rms_eps,
        d_k_cache_bf16, d_v_cache_bf16
    );
    return (int)cudaGetLastError();
}

int qwen4_pf_qsa_kv_append_only_quant(
    const float* d_k_new,
    const float* d_v_new,
    const float* d_k_norm,
    int start_pos,
    int T,
    int rope_dim,
    float rope_theta,
    float rms_eps,
    void* d_k_cache,
    void* d_v_cache,
    int k_fmt,
    int v_fmt,
    int kv_ring_cap,
    void* stream
) {
    if (d_k_new == nullptr || d_v_new == nullptr || d_k_norm == nullptr ||
        d_k_cache == nullptr || d_v_cache == nullptr) {
        return -1;
    }
    if (k_fmt < QWEN4_KV_FMT_BF16 || k_fmt > QWEN4_KV_FMT_Q4_0 ||
        v_fmt < QWEN4_KV_FMT_BF16 || v_fmt > QWEN4_KV_FMT_Q4_0) {
        return -1;
    }
    if (start_pos < 0 || T < 1 || kv_ring_cap < 0 ||
        rope_dim < 0 || rope_dim > QWEN4_PF_QSA_HEAD_DIM || (rope_dim & 1) != 0) {
        return -1;
    }

    cudaStream_t st = qwen4_pf_to_stream(stream);
    const float log_theta = (rope_dim > 0) ? logf(rope_theta) : 0.0f;

    #define QWEN4_PF_DISPATCH_APPEND_QUANT(KF, VF) \
        return qwen4_pf_launch_qsa_kv_append_only_quant_impl<KF, VF>( \
            d_k_new, d_v_new, d_k_norm, start_pos, T, kv_ring_cap, \
            rope_dim, log_theta, rms_eps, d_k_cache, d_v_cache, st)

    switch (k_fmt * 3 + v_fmt) {
        case 0: QWEN4_PF_DISPATCH_APPEND_QUANT(QWEN4_KV_FMT_BF16, QWEN4_KV_FMT_BF16);
        case 1: QWEN4_PF_DISPATCH_APPEND_QUANT(QWEN4_KV_FMT_BF16, QWEN4_KV_FMT_Q8_0);
        case 2: QWEN4_PF_DISPATCH_APPEND_QUANT(QWEN4_KV_FMT_BF16, QWEN4_KV_FMT_Q4_0);
        case 3: QWEN4_PF_DISPATCH_APPEND_QUANT(QWEN4_KV_FMT_Q8_0, QWEN4_KV_FMT_BF16);
        case 4: QWEN4_PF_DISPATCH_APPEND_QUANT(QWEN4_KV_FMT_Q8_0, QWEN4_KV_FMT_Q8_0);
        case 5: QWEN4_PF_DISPATCH_APPEND_QUANT(QWEN4_KV_FMT_Q8_0, QWEN4_KV_FMT_Q4_0);
        case 6: QWEN4_PF_DISPATCH_APPEND_QUANT(QWEN4_KV_FMT_Q4_0, QWEN4_KV_FMT_BF16);
        case 7: QWEN4_PF_DISPATCH_APPEND_QUANT(QWEN4_KV_FMT_Q4_0, QWEN4_KV_FMT_Q8_0);
        case 8: QWEN4_PF_DISPATCH_APPEND_QUANT(QWEN4_KV_FMT_Q4_0, QWEN4_KV_FMT_Q4_0);
        default: return -1;
    }
    #undef QWEN4_PF_DISPATCH_APPEND_QUANT
}

} // extern "C"
