#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>

// ============================================================================
// FLACT RTX 4060 (SM 8.9, 24 SMs, 32 MB L2, 218.6 GB/s) High-Occupancy MoE
// Target Model: Qwen4-35B-A3B (`qwen4exp`: H=2048, I=512, E=256, Top-8)
//
// Drop-in CUDA-Graph-capturable replacement for `qwen4_gpu_moe_indirect_b`:
//   - Path A (B = 1): 4-Stage Multi-CTA Split across all 24 SMs
//       * Stage 1 (`grid=(8,8)=64`, 256t): Gate(512) split 8-way (8 rows/warp),
//         fuses `d_y_rot` float4 zeroing in block (0,0) (zero memset node!)
//       * Stage 2 (`grid=8`, 256t): Parallel reverse-scan 256-bin sqrt Top-K
//       * Stage 3 (`grid=(8,8)=64`, 256t): Sparse Up over active neurons -> L2
//       * Stage 4 (`grid=(8,8)=64`, 256t): 8-Output-Tile 128B-coalesced Down
//         with zero-I2F magic-float unpack (`0x4B000000 | u8 - 8388736.0f`)
//         and coalesced stride-1 warp-reduced `atomicAdd`
//   - Path B (B = 2..4): Warp-Dedup + Dynamic Work-Stealing + NT-Token Reuse
//       * Stage 0 (`grid=1`, 256t): Single-warp `__match_any_sync` parallel
//         dedup + cold-mask + `d_y_rot` float4 zero + compact `(u_ntok, u_toks, u_cwts)`
//       * Stage 1 (`grid=72`, 256t): Persistent work-stealing over `u_count * 8`
//         Gate tiles (loads `s_x[0..B-1]` ONCE, zero dead blocks, zero stragglers)
//       * Stage 2 (`grid=8*B`, 256t): Parallel reverse-scan 256-bin sqrt Top-K
//       * Stage 3 (`grid=72`, 256t): Persistent work-stealing over `u_count * 8`
//         Sparse Up tiles (in-place coeff overwrite in L2, zero stragglers)
//       * Stage 4 (`grid=72`, 256t): Persistent work-stealing over `u_count * 8`
//         Output-Tile 128B-coalesced Down tiles (zero-I2F magic-float unpack)
//
// All internal symbols use `qwen4_mf_` / `QWEN4_MF_` / `Qwen4Mf` prefixes so
// zero symbols collide with `qwen4_gpu.cu` under `+whole-archive`.
// ============================================================================

static constexpr int QWEN4_MF_HIDDEN      = 2048;
static constexpr int QWEN4_MF_MOE_INTER   = 512;
static constexpr int QWEN4_MF_NUM_EXPERTS = 256;
static constexpr int QWEN4_MF_TOP_K       = 8;
static constexpr int QWEN4_MF_MAX_BATCH   = 4;
static constexpr int QWEN4_MF_MAX_UNIQUE  = QWEN4_MF_TOP_K * QWEN4_MF_MAX_BATCH; // 32

// Exact `.fqe` binary layout for H=2048, I=512 (bit-exact with qwen4_gpu.cu & compile.rs):
static constexpr size_t QWEN4_MF_FQE_HDR_BYTES      = 8192; // 512 * 4 * 4 B
static constexpr size_t QWEN4_MF_FQE_B2_NEURONS_OFF = QWEN4_MF_FQE_HDR_BYTES + (size_t)QWEN4_MF_MOE_INTER * 512;  // 270,336
static constexpr size_t QWEN4_MF_FQE_L1_NEURONS_OFF = QWEN4_MF_FQE_HDR_BYTES + (size_t)QWEN4_MF_MOE_INTER * 256;  // 139,264
static constexpr size_t QWEN4_MF_FQE_Q4_NEURONS_OFF = QWEN4_MF_FQE_HDR_BYTES + (size_t)QWEN4_MF_MOE_INTER * 1024; // 532,480

// Zero-LUT 16-level Lloyd-Max Q4 int8 levels (bit-exact with qwen4_gpu.cu):
static constexpr uint32_t QWEN4_MF_Q4_0 = 0xF2EFEBE5u;
static constexpr uint32_t QWEN4_MF_Q4_1 = 0xFEFBF8F5u;
static constexpr uint32_t QWEN4_MF_Q4_2 = 0x0B080502u;
static constexpr uint32_t QWEN4_MF_Q4_3 = 0x1B15110Eu;

// Zero-LUT Progressive 2+1 bit Lloyd-Gaussian int8 levels (bit-exact with qwen4_gpu.cu):
static constexpr uint32_t QWEN4_MF_BASE2_I8 = 0x0D04FCF3u;
static constexpr uint32_t QWEN4_MF_Q3_I8_LO = 0xFEFAF5EEu;
static constexpr uint32_t QWEN4_MF_Q3_I8_HI = 0x120B0602u;

// +128 unsigned-biased levels (`signed_byte ^ 0x80`) for zero-I2F exact float unpack:
// `uint_as_float(0x4B000000u | u8) - 8388736.0f == (float)signed_level` (0 ULP exact!).
static constexpr uint32_t QWEN4_MF_Q4U_0    = QWEN4_MF_Q4_0 ^ 0x80808080u;     // 0x726F6B65u
static constexpr uint32_t QWEN4_MF_Q4U_1    = QWEN4_MF_Q4_1 ^ 0x80808080u;     // 0x7E7B7875u
static constexpr uint32_t QWEN4_MF_Q4U_2    = QWEN4_MF_Q4_2 ^ 0x80808080u;     // 0x8B888582u
static constexpr uint32_t QWEN4_MF_Q4U_3    = QWEN4_MF_Q4_3 ^ 0x80808080u;     // 0x9B95918Eu
static constexpr uint32_t QWEN4_MF_BASE2_U8 = QWEN4_MF_BASE2_I8 ^ 0x80808080u; // 0x8D847C73u
static constexpr uint32_t QWEN4_MF_Q3_U8_LO = QWEN4_MF_Q3_I8_LO ^ 0x80808080u; // 0x7E7A756Eu
static constexpr uint32_t QWEN4_MF_Q3_U8_HI = QWEN4_MF_Q3_I8_HI ^ 0x80808080u; // 0x928B8682u

static constexpr uint32_t QWEN4_MF_F32_MAGIC = 0x4B000000u; // 2^23 = 8388608.0f
static constexpr float    QWEN4_MF_F32_BIAS  = 8388736.0f;  // 2^23 + 128.0f

// ============================================================================
// L2-Resident Scratch Layout (<= 600 KB, 256-byte aligned)
// Path A (B=1) and Path B (B=2..4) execute mutually exclusively on the stream
// and share the same union in `d_scratch`.
// ============================================================================

struct alignas(256) Qwen4MfScratchB1 {
    alignas(128) float          gate[QWEN4_MF_TOP_K][QWEN4_MF_MOE_INTER];       // 16,384 B
    alignas(128) float          score[QWEN4_MF_TOP_K][QWEN4_MF_MOE_INTER];      // 16,384 B
    alignas(128) float          coeff[QWEN4_MF_TOP_K][QWEN4_MF_MOE_INTER];      // 16,384 B (compact by slot!)
    alignas(128) uint16_t       active_idx[QWEN4_MF_TOP_K][QWEN4_MF_MOE_INTER]; //  8,192 B
    alignas(128) const uint8_t* ptr_a[QWEN4_MF_TOP_K];                          //     64 B
    alignas(64)  const uint8_t* ptr_b[QWEN4_MF_TOP_K];                          //     64 B
    alignas(64)  float          w_mul[QWEN4_MF_TOP_K];                          //     32 B
    alignas(32)  int            tier[QWEN4_MF_TOP_K];                           //     32 B
    alignas(32)  int            active_cnt[QWEN4_MF_TOP_K];                     //     32 B
};

struct alignas(256) Qwen4MfScratchBatch {
    // `gate_b[u][c][j]` stores Gate output after Stage 1, and is overwritten IN-PLACE
    // at distinct active indices `j` with `coeff` during Stage 3 (`c = 0..u_ntok[u]-1`).
    alignas(128) float          gate_b[QWEN4_MF_MAX_UNIQUE][QWEN4_MF_MAX_BATCH][QWEN4_MF_MOE_INTER]; // 262,144 B
    alignas(128) float          score_b[QWEN4_MF_MAX_UNIQUE][QWEN4_MF_MOE_INTER];                    //  65,536 B
    alignas(128) uint16_t       active_idx_b[QWEN4_MF_MAX_UNIQUE][QWEN4_MF_MOE_INTER];               //  32,768 B
    alignas(128) const uint8_t* u_ptr_a[QWEN4_MF_MAX_UNIQUE];                                        //     256 B
    alignas(128) const uint8_t* u_ptr_b[QWEN4_MF_MAX_UNIQUE];                                        //     256 B
    alignas(128) float          u_cwts[QWEN4_MF_MAX_UNIQUE][QWEN4_MF_MAX_BATCH];                     //     512 B
    alignas(128) int            u_eid[QWEN4_MF_MAX_UNIQUE];                                          //     128 B
    alignas(128) int            u_tier[QWEN4_MF_MAX_UNIQUE];                                         //     128 B
    alignas(128) uint32_t       u_mask[QWEN4_MF_MAX_UNIQUE];                                         //     128 B
    alignas(128) int            active_cnt[QWEN4_MF_MAX_UNIQUE];                                     //     128 B
    alignas(128) uint8_t        u_ntok[QWEN4_MF_MAX_UNIQUE];                                         //      32 B
    alignas(128) uint8_t        u_toks[QWEN4_MF_MAX_UNIQUE][QWEN4_MF_MAX_BATCH];                     //     128 B
    alignas(128) int            u_count;                                                             //       4 B
    int                         work_gate;                                                           //       4 B
    int                         work_up;                                                             //       4 B
    int                         work_down;                                                           //       4 B
};

union alignas(256) Qwen4MfScratch {
    Qwen4MfScratchB1    b1;
    Qwen4MfScratchBatch b;
};

static_assert(sizeof(Qwen4MfScratch) <= 600u * 1024u, "Qwen4MfScratch must be <= 600 KB");
static_assert((sizeof(Qwen4MfScratch) % 256u) == 0u, "Qwen4MfScratch size must be 256-byte aligned");

// ============================================================================
// Device Primitives & Zero-LUT Unpackers (bit-exact with qwen4_gpu.cu)
// ============================================================================

static inline cudaStream_t qwen4_mf_to_stream(void* s) {
    return reinterpret_cast<cudaStream_t>(s);
}

__device__ __forceinline__ float qwen4_mf_silu_f(float x) {
    return __fdiv_rn(x, 1.0f + expf(-x));
}

__device__ __forceinline__ int qwen4_mf_warp_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float qwen4_mf_warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ int qwen4_mf_unpack_q4(uint32_t sel) {
    const uint32_t s7 = sel & 0x7777u;
    const int lo8 = (int)__byte_perm(QWEN4_MF_Q4_0, QWEN4_MF_Q4_1, s7);
    const int hi8 = (int)__byte_perm(QWEN4_MF_Q4_2, QWEN4_MF_Q4_3, s7);
    return (int)__byte_perm(lo8, hi8, 0x3210u | ((sel & 0x8888u) >> 1));
}

__device__ __forceinline__ int qwen4_mf_unpack_q2(uint32_t sel2) {
    return (int)__byte_perm(QWEN4_MF_BASE2_I8, 0u, sel2);
}

__device__ __forceinline__ int qwen4_mf_unpack_q3(uint32_t sel3) {
    return (int)__byte_perm(QWEN4_MF_Q3_I8_LO, QWEN4_MF_Q3_I8_HI, sel3);
}

// Unsigned (+128 biased) unpackers for zero-I2F Down projection
__device__ __forceinline__ uint32_t qwen4_mf_unpack_q4_u8(uint32_t sel) {
    const uint32_t s7 = sel & 0x7777u;
    const uint32_t lo8 = __byte_perm(QWEN4_MF_Q4U_0, QWEN4_MF_Q4U_1, s7);
    const uint32_t hi8 = __byte_perm(QWEN4_MF_Q4U_2, QWEN4_MF_Q4U_3, s7);
    return __byte_perm(lo8, hi8, 0x3210u | ((sel & 0x8888u) >> 1));
}

__device__ __forceinline__ uint32_t qwen4_mf_unpack_q2_u8(uint32_t sel2) {
    return __byte_perm(QWEN4_MF_BASE2_U8, 0u, sel2);
}

__device__ __forceinline__ uint32_t qwen4_mf_unpack_q3_u8(uint32_t sel3) {
    return __byte_perm(QWEN4_MF_Q3_U8_LO, QWEN4_MF_Q3_U8_HI, sel3);
}

__device__ __forceinline__ void qwen4_mf_load_x_vec(
    const int* __restrict__ d_x_row,
    int* __restrict__ s_x_dst,
    int tid
) {
    if (tid < 128) {
        reinterpret_cast<int4*>(s_x_dst)[tid] = reinterpret_cast<const int4*>(d_x_row)[tid];
    }
}

__device__ __forceinline__ int qwen4_mf_resolve_expert(
    int e,
    const uint8_t* const* __restrict__ d_vram_q4_ptrs,
    const uint8_t* const* __restrict__ d_vram_b2_ptrs,
    const uint8_t* const* __restrict__ d_vram_l1_ptrs,
    const uint8_t*& ptr_a,
    const uint8_t*& ptr_b
) {
    const uint8_t* q4_base = nullptr;
    const uint8_t* b2_base = nullptr;
    const uint8_t* l1_base = nullptr;
    if (e >= 0 && e < QWEN4_MF_NUM_EXPERTS) {
        if (d_vram_q4_ptrs != nullptr) q4_base = d_vram_q4_ptrs[e];
        if (d_vram_b2_ptrs != nullptr) b2_base = d_vram_b2_ptrs[e];
        if (d_vram_l1_ptrs != nullptr) l1_base = d_vram_l1_ptrs[e];
    }
    if (q4_base != nullptr) {
        ptr_a = q4_base;
        ptr_b = nullptr;
        return 3; // Q4
    }
    if (b2_base != nullptr && l1_base != nullptr) {
        ptr_a = b2_base;
        ptr_b = l1_base;
        return 2; // Q3
    }
    if (b2_base != nullptr) {
        ptr_a = b2_base;
        ptr_b = nullptr;
        return 1; // Q2
    }
    ptr_a = nullptr;
    ptr_b = nullptr;
    return 0; // Cold
}

// ============================================================================
// Branch-Free NT-Token Dot-Product Primitives (`NT = 1..4`, LDS.64 / LDS.128)
// Indexes `s_x[toks[c]]` directly in shared memory (zero reload across work loop).
// ============================================================================

template <int NT>
__device__ __forceinline__ void qwen4_mf_dot_row_q4_2048_nt(
    const uint4* __restrict__ row_v4,
    const int s_x[][QWEN4_MF_HIDDEN / 4],
    const int toks[NT],
    int lane,
    int out_dot[NT]
) {
    const uint4 c0 = row_v4[lane];
    const uint4 c1 = row_v4[lane + 32];
    const uint32_t w0[4] = {c0.x, c0.y, c0.z, c0.w};
    const uint32_t w1[4] = {c1.x, c1.y, c1.z, c1.w};
    int acc[NT];
    #pragma unroll
    for (int c = 0; c < NT; ++c) acc[c] = 0;

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int q0 = qwen4_mf_unpack_q4(w0[u] & 0xFFFFu);
        const int q1 = qwen4_mf_unpack_q4(w0[u] >> 16);
        const int idx2 = lane * 4 + u;
        #pragma unroll
        for (int c = 0; c < NT; ++c) {
            const int2 xv = reinterpret_cast<const int2*>(s_x[toks[c]])[idx2];
            acc[c] = __dp4a(q0, xv.x, acc[c]);
            acc[c] = __dp4a(q1, xv.y, acc[c]);
        }
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int q0 = qwen4_mf_unpack_q4(w1[u] & 0xFFFFu);
        const int q1 = qwen4_mf_unpack_q4(w1[u] >> 16);
        const int idx2 = (lane + 32) * 4 + u;
        #pragma unroll
        for (int c = 0; c < NT; ++c) {
            const int2 xv = reinterpret_cast<const int2*>(s_x[toks[c]])[idx2];
            acc[c] = __dp4a(q0, xv.x, acc[c]);
            acc[c] = __dp4a(q1, xv.y, acc[c]);
        }
    }
    #pragma unroll
    for (int c = 0; c < NT; ++c) {
        out_dot[c] = qwen4_mf_warp_sum_i32(acc[c]);
    }
}

template <int NT>
__device__ __forceinline__ void qwen4_mf_dot_row_q3_2048_nt(
    const uint4* __restrict__ row_b2,
    const uint2* __restrict__ row_l1,
    const int s_x[][QWEN4_MF_HIDDEN / 4],
    const int toks[NT],
    int lane,
    int out_dot[NT]
) {
    const uint4 cb = row_b2[lane];
    const uint2 cl = row_l1[lane];
    const uint32_t wb[4] = {cb.x, cb.y, cb.z, cb.w};
    const uint32_t rl[4] = {cl.x & 0xFFFFu, cl.x >> 16, cl.y & 0xFFFFu, cl.y >> 16};
    int acc[NT];
    #pragma unroll
    for (int c = 0; c < NT; ++c) acc[c] = 0;

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t w = wb[u];
        const uint32_t r = rl[u];
        const int q0 = qwen4_mf_unpack_q3(((w & 0x3333u) << 1) | (r & 0x1111u));
        const int q1 = qwen4_mf_unpack_q3((((w >> 2) & 0x3333u) << 1) | ((r >> 1) & 0x1111u));
        const int q2 = qwen4_mf_unpack_q3((((w >> 16) & 0x3333u) << 1) | ((r >> 2) & 0x1111u));
        const int q3 = qwen4_mf_unpack_q3((((w >> 18) & 0x3333u) << 1) | ((r >> 3) & 0x1111u));
        const int idx4 = lane * 4 + u;
        #pragma unroll
        for (int c = 0; c < NT; ++c) {
            const int4 xv = reinterpret_cast<const int4*>(s_x[toks[c]])[idx4];
            acc[c] = __dp4a(q0, xv.x, acc[c]);
            acc[c] = __dp4a(q1, xv.y, acc[c]);
            acc[c] = __dp4a(q2, xv.z, acc[c]);
            acc[c] = __dp4a(q3, xv.w, acc[c]);
        }
    }
    #pragma unroll
    for (int c = 0; c < NT; ++c) {
        out_dot[c] = qwen4_mf_warp_sum_i32(acc[c]);
    }
}

template <int NT>
__device__ __forceinline__ void qwen4_mf_dot_row_q2_2048_nt(
    const uint4* __restrict__ row_b2,
    const int s_x[][QWEN4_MF_HIDDEN / 4],
    const int toks[NT],
    int lane,
    int out_dot[NT]
) {
    const uint4 cb = row_b2[lane];
    const uint32_t wb[4] = {cb.x, cb.y, cb.z, cb.w};
    int acc[NT];
    #pragma unroll
    for (int c = 0; c < NT; ++c) acc[c] = 0;

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t w = wb[u];
        const int q0 = qwen4_mf_unpack_q2(w & 0x3333u);
        const int q1 = qwen4_mf_unpack_q2((w >> 2) & 0x3333u);
        const int q2 = qwen4_mf_unpack_q2((w >> 16) & 0x3333u);
        const int q3 = qwen4_mf_unpack_q2((w >> 18) & 0x3333u);
        const int idx4 = lane * 4 + u;
        #pragma unroll
        for (int c = 0; c < NT; ++c) {
            const int4 xv = reinterpret_cast<const int4*>(s_x[toks[c]])[idx4];
            acc[c] = __dp4a(q0, xv.x, acc[c]);
            acc[c] = __dp4a(q1, xv.y, acc[c]);
            acc[c] = __dp4a(q2, xv.z, acc[c]);
            acc[c] = __dp4a(q3, xv.w, acc[c]);
        }
    }
    #pragma unroll
    for (int c = 0; c < NT; ++c) {
        out_dot[c] = qwen4_mf_warp_sum_i32(acc[c]);
    }
}

// ============================================================================
// Zero-I2F Magic-Float Down Accumulate Helpers (8 weights -> float r[NT][8])
// ============================================================================

__device__ __forceinline__ void qwen4_mf_u8x8_to_f8(uint32_t qa, uint32_t qb, float f[8]) {
    f[0] = __uint_as_float(__byte_perm(qa, QWEN4_MF_F32_MAGIC, 0x7650u)) - QWEN4_MF_F32_BIAS;
    f[1] = __uint_as_float(__byte_perm(qa, QWEN4_MF_F32_MAGIC, 0x7651u)) - QWEN4_MF_F32_BIAS;
    f[2] = __uint_as_float(__byte_perm(qa, QWEN4_MF_F32_MAGIC, 0x7652u)) - QWEN4_MF_F32_BIAS;
    f[3] = __uint_as_float(__byte_perm(qa, QWEN4_MF_F32_MAGIC, 0x7653u)) - QWEN4_MF_F32_BIAS;
    f[4] = __uint_as_float(__byte_perm(qb, QWEN4_MF_F32_MAGIC, 0x7650u)) - QWEN4_MF_F32_BIAS;
    f[5] = __uint_as_float(__byte_perm(qb, QWEN4_MF_F32_MAGIC, 0x7651u)) - QWEN4_MF_F32_BIAS;
    f[6] = __uint_as_float(__byte_perm(qb, QWEN4_MF_F32_MAGIC, 0x7652u)) - QWEN4_MF_F32_BIAS;
    f[7] = __uint_as_float(__byte_perm(qb, QWEN4_MF_F32_MAGIC, 0x7653u)) - QWEN4_MF_F32_BIAS;
}

__device__ __forceinline__ void qwen4_mf_fma8_u8x8(float c, uint32_t qa, uint32_t qb, float r[8]) {
    float f[8];
    qwen4_mf_u8x8_to_f8(qa, qb, f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        r[i] = __fmaf_rn(c, f[i], r[i]);
    }
}

template <int NT>
__device__ __forceinline__ void qwen4_mf_fma8_u8x8_nt(
    uint32_t qa,
    uint32_t qb,
    const float gate_b_u[QWEN4_MF_MAX_BATCH][QWEN4_MF_MOE_INTER],
    int j,
    float r[NT][8]
) {
    float f[8];
    qwen4_mf_u8x8_to_f8(qa, qb, f);
    #pragma unroll
    for (int c = 0; c < NT; ++c) {
        const float cf = gate_b_u[c][j];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            r[c][i] = __fmaf_rn(cf, f[i], r[c][i]);
        }
    }
}

// ============================================================================
// Parallel Reverse-Scan 256-Bin Sqrt Top-K Helper (256 threads over 512 scores)
// Zero serial 256-iter loop (~2.5 us/layer in CUDA Graph!).
// ============================================================================

struct alignas(16) Qwen4MfTopkSmem {
    uint32_t hist[256]; // 1024 B
    int      wsum[8];   //   32 B
    float    wmax[8];   //   32 B
    float    max_val;
    int      cut_bin;
    int      count;
};

__device__ __forceinline__ void qwen4_mf_topk_512_device(
    const float* __restrict__ score_512,
    int keep_k,
    uint16_t* __restrict__ out_idx,
    int* __restrict__ out_cnt,
    Qwen4MfTopkSmem& s
) {
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int eff_k = (keep_k < QWEN4_MF_MOE_INTER) ? keep_k : QWEN4_MF_MOE_INTER;
    if (eff_k >= QWEN4_MF_MOE_INTER) {
        out_idx[tid]       = (uint16_t)tid;
        out_idx[tid + 256] = (uint16_t)(tid + 256);
        if (tid == 0) *out_cnt = QWEN4_MF_MOE_INTER;
        return;
    }

    float my_sc[2];
    my_sc[0] = fmaxf(score_512[tid],       0.0f);
    my_sc[1] = fmaxf(score_512[tid + 256], 0.0f);
    const float lm = qwen4_mf_warp_max_f32(fmaxf(my_sc[0], my_sc[1]));
    if (lane == 0) s.wmax[wid] = lm;
    s.hist[tid] = 0u;
    __syncthreads();

    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            m = fmaxf(m, s.wmax[w]);
        }
        s.max_val = fmaxf(m, 1e-12f);
        s.count = 0;
    }
    __syncthreads();

    const float inv_max = __fdiv_rn(1.0f, s.max_val);
    uint8_t my_bin[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int bi = (int)(sqrtf(fmaxf(my_sc[r] * inv_max, 0.0f)) * 255.0f);
        if (bi > 255) bi = 255;
        if (bi < 0) bi = 0;
        my_bin[r] = (uint8_t)bi;
        atomicAdd(&s.hist[bi], 1u);
    }
    __syncthreads();

    // Parallel reverse inclusive prefix sum over hist[255..0]:
    // Thread `tid` owns bin `255 - tid`. Exactly ONE thread satisfies `suf_exc < eff_k <= suf_inc`.
    const int h = (int)s.hist[255 - tid];
    int v = h;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += n;
    }
    if (lane == 31) s.wsum[wid] = v;
    __syncthreads();

    if (wid == 0) {
        int ws = (lane < 8) ? s.wsum[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int n = __shfl_up_sync(0xFFFFFFFFu, ws, off);
            if (lane >= off) ws += n;
        }
        if (lane < 8) s.wsum[lane] = ws;
    }
    __syncthreads();

    const int prev_warp = (wid > 0) ? s.wsum[wid - 1] : 0;
    const int suf_inc   = prev_warp + v;
    const int suf_exc   = suf_inc - h;
    if (suf_exc < eff_k && suf_inc >= eff_k) {
        s.cut_bin = 255 - tid;
    }
    __syncthreads();

    const uint8_t cut = (uint8_t)s.cut_bin;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const bool take = my_bin[r] > cut;
        const uint32_t m = __ballot_sync(0xFFFFFFFFu, take);
        if (m != 0u) {
            int base = 0;
            if (lane == 0) base = atomicAdd(&s.count, __popc(m));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (take) {
                const int pos = base + __popc(m & ((1u << lane) - 1u));
                if (pos < eff_k) {
                    out_idx[pos] = (uint16_t)(r * 256 + tid);
                }
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const bool take = my_bin[r] == cut;
        const uint32_t m = __ballot_sync(0xFFFFFFFFu, take);
        if (m != 0u) {
            int base = 0;
            if (lane == 0) base = atomicAdd(&s.count, __popc(m));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (take) {
                const int pos = base + __popc(m & ((1u << lane) - 1u));
                if (pos < eff_k) {
                    out_idx[pos] = (uint16_t)(r * 256 + tid);
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        *out_cnt = (s.count > eff_k) ? eff_k : s.count;
    }
}

// ============================================================================
// PATH A (B = 1): 4-Stage Multi-CTA Pipeline Across All 24 SMs
// ============================================================================

// Stage 1: grid=(8, 8), block=256 (64 Gate rows/block -> 8 rows/warp)
// Fuses `d_y_rot[0..2047]` float4 zeroing in block (0, 0) before early exit!
__global__ void __launch_bounds__(256, 4)
qwen4_mf_gate_b1_split_kernel(
    const int* __restrict__ d_top8_ids,
    const float* __restrict__ d_top8_wts,
    const uint8_t* const* __restrict__ d_vram_q4_ptrs,
    const uint8_t* const* __restrict__ d_vram_b2_ptrs,
    const uint8_t* const* __restrict__ d_vram_l1_ptrs,
    const int* __restrict__ d_x_i8,
    const float* __restrict__ d_x_inv_sc,
    int keep_k,
    Qwen4MfScratch* __restrict__ scr,
    float* __restrict__ d_y_rot,
    int* __restrict__ d_cold_mask
) {
    __shared__ alignas(16) int s_x[1][QWEN4_MF_HIDDEN / 4]; // 2048 B

    const int k_slot = (int)blockIdx.x; // 0..7
    const int sp     = (int)blockIdx.y; // 0..7
    const int tid    = (int)threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;

    if (k_slot == 0 && sp == 0) {
        float4* y4 = reinterpret_cast<float4*>(d_y_rot);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        y4[tid]       = z4;
        y4[tid + 256] = z4;
    }

    const int e = d_top8_ids[k_slot];
    const float w_mul = d_top8_wts[k_slot];
    const uint8_t* ptr_a = nullptr;
    const uint8_t* ptr_b = nullptr;
    const int tier = qwen4_mf_resolve_expert(
        e, d_vram_q4_ptrs, d_vram_b2_ptrs, d_vram_l1_ptrs, ptr_a, ptr_b
    );

    const bool active = (tier != 0 && keep_k > 0 && w_mul != 0.0f);
    if (sp == 0 && tid == 0) {
        if (d_cold_mask != nullptr) {
            d_cold_mask[k_slot] = (tier == 0) ? 1 : 0;
        }
        scr->b1.tier[k_slot]       = active ? tier : 0;
        scr->b1.w_mul[k_slot]      = w_mul;
        scr->b1.ptr_a[k_slot]      = ptr_a;
        scr->b1.ptr_b[k_slot]      = ptr_b;
        scr->b1.active_cnt[k_slot] = 0;
    }
    if (!active) {
        return;
    }

    qwen4_mf_load_x_vec(d_x_i8, s_x[0], tid);
    const float x_inv_sc = d_x_inv_sc[0];
    __syncthreads();

    const int row_start = sp * 64;
    const int row_end   = row_start + 64;
    const int tok0[1]   = {0};

    if (tier == 3) {
        const float* imp       = reinterpret_cast<const float*>(ptr_a);
        const float* gate_sc   = reinterpret_cast<const float*>(ptr_a + (size_t)QWEN4_MF_MOE_INTER * 4);
        const uint8_t* gate_q4 = ptr_a + QWEN4_MF_FQE_HDR_BYTES;
        for (int row = row_start + wid; row < row_end; row += 8) {
            const uint4* row_v4 = reinterpret_cast<const uint4*>(gate_q4 + (size_t)row * 1024);
            int dot[1];
            qwen4_mf_dot_row_q4_2048_nt<1>(row_v4, s_x, tok0, lane, dot);
            if (lane == 0) {
                const float gs = qwen4_mf_silu_f((float)dot[0] * (gate_sc[row] * x_inv_sc));
                scr->b1.gate[k_slot][row]  = gs;
                scr->b1.score[k_slot][row] = fabsf(gs) * imp[row];
            }
        }
    } else if (tier == 2) {
        const float* imp       = reinterpret_cast<const float*>(ptr_a);
        const float* gate_sc   = reinterpret_cast<const float*>(ptr_b);
        const uint8_t* gate_b2 = ptr_a + QWEN4_MF_FQE_HDR_BYTES;
        const uint8_t* gate_l1 = ptr_b + QWEN4_MF_FQE_HDR_BYTES;
        for (int row = row_start + wid; row < row_end; row += 8) {
            const uint4* row_b2 = reinterpret_cast<const uint4*>(gate_b2 + (size_t)row * 512);
            const uint2* row_l1 = reinterpret_cast<const uint2*>(gate_l1 + (size_t)row * 256);
            int dot[1];
            qwen4_mf_dot_row_q3_2048_nt<1>(row_b2, row_l1, s_x, tok0, lane, dot);
            if (lane == 0) {
                const float gs = qwen4_mf_silu_f((float)dot[0] * (gate_sc[row] * x_inv_sc));
                scr->b1.gate[k_slot][row]  = gs;
                scr->b1.score[k_slot][row] = fabsf(gs) * imp[row];
            }
        }
    } else {
        const float* imp       = reinterpret_cast<const float*>(ptr_a);
        const float* gate_sc   = reinterpret_cast<const float*>(ptr_a + (size_t)QWEN4_MF_MOE_INTER * 4);
        const uint8_t* gate_b2 = ptr_a + QWEN4_MF_FQE_HDR_BYTES;
        for (int row = row_start + wid; row < row_end; row += 8) {
            const uint4* row_b2 = reinterpret_cast<const uint4*>(gate_b2 + (size_t)row * 512);
            int dot[1];
            qwen4_mf_dot_row_q2_2048_nt<1>(row_b2, s_x, tok0, lane, dot);
            if (lane == 0) {
                const float gs = qwen4_mf_silu_f((float)dot[0] * (gate_sc[row] * x_inv_sc));
                scr->b1.gate[k_slot][row]  = gs;
                scr->b1.score[k_slot][row] = fabsf(gs) * imp[row];
            }
        }
    }
}

// Stage 2: grid=8, block=256 (~2.4 us/layer in CUDA Graph!)
__global__ void __launch_bounds__(256, 6)
qwen4_mf_topk_b1_kernel(
    int keep_k,
    Qwen4MfScratch* __restrict__ scr
) {
    __shared__ Qwen4MfTopkSmem s_topk;

    const int k_slot = (int)blockIdx.x;
    if (scr->b1.tier[k_slot] == 0 || keep_k <= 0) {
        return;
    }
    qwen4_mf_topk_512_device(
        scr->b1.score[k_slot],
        keep_k,
        scr->b1.active_idx[k_slot],
        &scr->b1.active_cnt[k_slot],
        s_topk
    );
}

// Stage 3: grid=(8, 8), block=256 (Sparse Up -> compact `scr->b1.coeff[k_slot][slot]`)
__global__ void __launch_bounds__(256, 4)
qwen4_mf_up_b1_split_kernel(
    const int* __restrict__ d_x_i8,
    const float* __restrict__ d_x_inv_sc,
    Qwen4MfScratch* __restrict__ scr
) {
    __shared__ alignas(16) int s_x[1][QWEN4_MF_HIDDEN / 4]; // 2048 B

    const int k_slot = (int)blockIdx.x; // 0..7
    const int sp     = (int)blockIdx.y; // 0..7
    const int tid    = (int)threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;

    const int tier = scr->b1.tier[k_slot];
    if (tier == 0) return;

    const int cnt   = scr->b1.active_cnt[k_slot];
    const int start = (cnt * sp) >> 3;
    const int end   = (cnt * (sp + 1)) >> 3;
    if (start >= end) return;

    qwen4_mf_load_x_vec(d_x_i8, s_x[0], tid);
    const float x_inv_sc = d_x_inv_sc[0];
    const float w_mul    = scr->b1.w_mul[k_slot];
    const uint8_t* ptr_a = scr->b1.ptr_a[k_slot];
    const uint8_t* ptr_b = scr->b1.ptr_b[k_slot];
    __syncthreads();

    const int tok0[1] = {0};

    if (tier == 3) {
        const float* up_sc = reinterpret_cast<const float*>(ptr_a + (size_t)QWEN4_MF_MOE_INTER * 8);
        const float* dn_sc = reinterpret_cast<const float*>(ptr_a + (size_t)QWEN4_MF_MOE_INTER * 12);
        for (int slot = start + wid; slot < end; slot += 8) {
            const int j = (int)scr->b1.active_idx[k_slot][slot];
            const uint4* up_v4 = reinterpret_cast<const uint4*>(
                ptr_a + QWEN4_MF_FQE_Q4_NEURONS_OFF + ((size_t)j << 11)
            );
            int dot[1];
            qwen4_mf_dot_row_q4_2048_nt<1>(up_v4, s_x, tok0, lane, dot);
            if (lane == 0) {
                const float uval = (float)dot[0] * (up_sc[j] * x_inv_sc);
                scr->b1.coeff[k_slot][slot] = scr->b1.gate[k_slot][j] * uval * dn_sc[j] * w_mul;
            }
        }
    } else if (tier == 2) {
        const float* up_sc = reinterpret_cast<const float*>(ptr_b + (size_t)QWEN4_MF_MOE_INTER * 4);
        const float* dn_sc = reinterpret_cast<const float*>(ptr_b + (size_t)QWEN4_MF_MOE_INTER * 8);
        for (int slot = start + wid; slot < end; slot += 8) {
            const int j = (int)scr->b1.active_idx[k_slot][slot];
            const uint4* up_b2 = reinterpret_cast<const uint4*>(
                ptr_a + QWEN4_MF_FQE_B2_NEURONS_OFF + ((size_t)j << 10)
            );
            const uint2* up_l1 = reinterpret_cast<const uint2*>(
                ptr_b + QWEN4_MF_FQE_L1_NEURONS_OFF + ((size_t)j << 9)
            );
            int dot[1];
            qwen4_mf_dot_row_q3_2048_nt<1>(up_b2, up_l1, s_x, tok0, lane, dot);
            if (lane == 0) {
                const float uval = (float)dot[0] * (up_sc[j] * x_inv_sc);
                scr->b1.coeff[k_slot][slot] = scr->b1.gate[k_slot][j] * uval * dn_sc[j] * w_mul;
            }
        }
    } else {
        const float* up_sc = reinterpret_cast<const float*>(ptr_a + (size_t)QWEN4_MF_MOE_INTER * 8);
        const float* dn_sc = reinterpret_cast<const float*>(ptr_a + (size_t)QWEN4_MF_MOE_INTER * 12);
        for (int slot = start + wid; slot < end; slot += 8) {
            const int j = (int)scr->b1.active_idx[k_slot][slot];
            const uint4* up_b2 = reinterpret_cast<const uint4*>(
                ptr_a + QWEN4_MF_FQE_B2_NEURONS_OFF + ((size_t)j << 10)
            );
            int dot[1];
            qwen4_mf_dot_row_q2_2048_nt<1>(up_b2, s_x, tok0, lane, dot);
            if (lane == 0) {
                const float uval = (float)dot[0] * (up_sc[j] * x_inv_sc);
                scr->b1.coeff[k_slot][slot] = scr->b1.gate[k_slot][j] * uval * dn_sc[j] * w_mul;
            }
        }
    }
}

// Stage 4: grid=(8, 8), block=256 (8 output tiles x 256 floats; 128B/warp coalesced!)
__global__ void __launch_bounds__(256, 4)
qwen4_mf_down_b1_otile8_kernel(
    const Qwen4MfScratch* __restrict__ scr,
    float* __restrict__ d_y_rot
) {
    __shared__ alignas(16) float s_red[8][256]; // 8 KB

    const int k_slot = (int)blockIdx.x; // 0..7
    const int tile   = (int)blockIdx.y; // 0..7 -> outputs [tile*256 .. tile*256+255]
    const int tid    = (int)threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;

    const int tier = scr->b1.tier[k_slot];
    if (tier == 0) return;

    const int cnt = scr->b1.active_cnt[k_slot];
    if (cnt <= 0) return;

    const uint8_t* ptr_a = scr->b1.ptr_a[k_slot];
    const uint8_t* ptr_b = scr->b1.ptr_b[k_slot];
    const uint16_t* e_idx  = scr->b1.active_idx[k_slot];
    const float*    e_coef = scr->b1.coeff[k_slot];

    float r[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = 0.0f;

    const int col = tile * 32 + lane; // 0..255 (128B Q4 / 64B Q2-b2 per warp!)

    if (tier == 3) {
        const uint8_t* dn_base = ptr_a + QWEN4_MF_FQE_Q4_NEURONS_OFF + 1024;
        #pragma unroll 2
        for (int s = wid; s < cnt; s += 8) {
            const int j = (int)e_idx[s];
            const float c = e_coef[s];
            const uint32_t w = reinterpret_cast<const uint32_t*>(dn_base + ((size_t)j << 11))[col];
            const uint32_t qa = qwen4_mf_unpack_q4_u8(w & 0xFFFFu);
            const uint32_t qb = qwen4_mf_unpack_q4_u8(w >> 16);
            qwen4_mf_fma8_u8x8(c, qa, qb, r);
        }
    } else if (tier == 2) {
        const uint8_t* dn_b2_base = ptr_a + QWEN4_MF_FQE_B2_NEURONS_OFF + 512;
        const uint8_t* dn_l1_base = ptr_b + QWEN4_MF_FQE_L1_NEURONS_OFF + 256;
        const int word_idx   = col >> 1;      // 0..127 (32 contiguous bytes/warp!)
        const int half_shift = (lane & 1) << 1;
        #pragma unroll 2
        for (int s = wid; s < cnt; s += 8) {
            const int j = (int)e_idx[s];
            const float c = e_coef[s];
            const uint32_t wh  = (uint32_t)reinterpret_cast<const uint16_t*>(dn_b2_base + ((size_t)j << 10))[col];
            const uint32_t rlh = ((uint32_t)reinterpret_cast<const uint16_t*>(dn_l1_base + ((size_t)j << 9))[word_idx]) >> half_shift;
            const uint32_t qa = qwen4_mf_unpack_q3_u8(((wh & 0x3333u) << 1) | (rlh & 0x1111u));
            const uint32_t qb = qwen4_mf_unpack_q3_u8((((wh >> 2) & 0x3333u) << 1) | ((rlh >> 1) & 0x1111u));
            qwen4_mf_fma8_u8x8(c, qa, qb, r);
        }
    } else {
        const uint8_t* dn_b2_base = ptr_a + QWEN4_MF_FQE_B2_NEURONS_OFF + 512;
        #pragma unroll 2
        for (int s = wid; s < cnt; s += 8) {
            const int j = (int)e_idx[s];
            const float c = e_coef[s];
            const uint32_t wh = (uint32_t)reinterpret_cast<const uint16_t*>(dn_b2_base + ((size_t)j << 10))[col];
            const uint32_t qa = qwen4_mf_unpack_q2_u8(wh & 0x3333u);
            const uint32_t qb = qwen4_mf_unpack_q2_u8((wh >> 2) & 0x3333u);
            qwen4_mf_fma8_u8x8(c, qa, qb, r);
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red[wid][lane * 8 + i] = r[i];
    }
    __syncthreads();

    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_red[w][tid];
    atomicAdd(&d_y_rot[tile * 256 + tid], sum);
}

// ============================================================================
// PATH B (B = 2..4): Warp-Dedup + Dynamic Work-Stealing + NT-Token Reuse
// ============================================================================

// Stage 0: grid=1, block=256 (~2.5 us/layer, 100% CUDA-Graph-capturable!)
// Warp 0 deduplicates all <=32 slots in parallel using SM 8.9 `__match_any_sync`,
// while all 256 threads zero `d_y_rot[0 .. B * 2048)` via `float4`.
__global__ void __launch_bounds__(256, 1)
qwen4_mf_dedup_b_kernel(
    const int* __restrict__ d_top8_ids,
    const float* __restrict__ d_top8_wts,
    const uint8_t* const* __restrict__ d_vram_q4_ptrs,
    const uint8_t* const* __restrict__ d_vram_b2_ptrs,
    const uint8_t* const* __restrict__ d_vram_l1_ptrs,
    int keep_k,
    int batch,
    Qwen4MfScratch* __restrict__ scr,
    float* __restrict__ d_y_rot,
    int* __restrict__ d_cold_mask
) {
    __shared__ alignas(16) float s_w[QWEN4_MF_MAX_UNIQUE];

    const int tid     = (int)threadIdx.x;
    const int n_slots = batch * QWEN4_MF_TOP_K; // 16, 24, or 32

    // 1. Zero `d_y_rot[0 .. batch * 2048)` via float4 across all 256 threads
    float4* y4 = reinterpret_cast<float4*>(d_y_rot);
    const int n_f4 = batch * (QWEN4_MF_HIDDEN / 4);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int idx = tid; idx < n_f4; idx += 256) {
        y4[idx] = z4;
    }

    // 2. Single-warp parallel deduplication across all <= 32 slots (0 stack frame!)
    if (tid < QWEN4_MF_MAX_UNIQUE) {
        const bool in_range = (tid < n_slots);
        const int e   = in_range ? d_top8_ids[tid] : -1;
        const float w = in_range ? d_top8_wts[tid] : 0.0f;

        const uint8_t* ptr_a = nullptr;
        const uint8_t* ptr_b = nullptr;
        int tier = 0;
        if (in_range) {
            tier = qwen4_mf_resolve_expert(
                e, d_vram_q4_ptrs, d_vram_b2_ptrs, d_vram_l1_ptrs, ptr_a, ptr_b
            );
            if (d_cold_mask != nullptr) {
                d_cold_mask[tid] = (tier == 0) ? 1 : 0;
            }
        }

        s_w[tid] = w;
        const bool active = (in_range && keep_k > 0 && tier > 0 && w != 0.0f);
        const uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, active);

        const int key = active ? e : (-2 - tid);
        const uint32_t same = __match_any_sync(0xFFFFFFFFu, key) & active_mask;
        const bool is_leader = active && ((__ffs((int)same) - 1) == tid);
        const uint32_t leaders = __ballot_sync(0xFFFFFFFFu, is_leader);
        const int u_cnt = __popc(leaders);
        const int u     = __popc(leaders & ((1u << tid) - 1u));

        if (tid >= u_cnt) {
            scr->b.u_tier[tid] = 0;
            scr->b.u_mask[tid] = 0u;
            scr->b.u_ntok[tid] = 0u;
        }
        scr->b.active_cnt[tid] = 0;
        if (tid == 0) {
            scr->b.u_count   = u_cnt;
            scr->b.work_gate = 0;
            scr->b.work_up   = 0;
            scr->b.work_down = 0;
        }

        __syncwarp();

        if (is_leader) {
            float tw0 = 0.0f, tw1 = 0.0f, tw2 = 0.0f, tw3 = 0.0f;
            uint32_t m = same;
            while (m != 0u) {
                const int k = __ffs((int)m) - 1;
                m &= (m - 1u);
                const float wk = s_w[k];
                const int tok = k >> 3;
                if (tok == 0)      tw0 += wk;
                else if (tok == 1) tw1 += wk;
                else if (tok == 2) tw2 += wk;
                else               tw3 += wk;
            }
            uint32_t tmask = 0u;
            int nt = 0;
            if (tw0 != 0.0f) { tmask |= 1u; scr->b.u_toks[u][nt] = 0u; scr->b.u_cwts[u][nt] = tw0; ++nt; }
            if (tw1 != 0.0f) { tmask |= 2u; scr->b.u_toks[u][nt] = 1u; scr->b.u_cwts[u][nt] = tw1; ++nt; }
            if (tw2 != 0.0f) { tmask |= 4u; scr->b.u_toks[u][nt] = 2u; scr->b.u_cwts[u][nt] = tw2; ++nt; }
            if (tw3 != 0.0f) { tmask |= 8u; scr->b.u_toks[u][nt] = 3u; scr->b.u_cwts[u][nt] = tw3; ++nt; }

            scr->b.u_eid[u]   = e;
            scr->b.u_tier[u]  = (nt > 0) ? tier : 0;
            scr->b.u_mask[u]  = tmask;
            scr->b.u_ntok[u]  = (uint8_t)nt;
            scr->b.u_ptr_a[u] = ptr_a;
            scr->b.u_ptr_b[u] = ptr_b;
        }
    }
}

// Branch-free Gate body specialized on active token count `NT` (`1..4`)
template <int NT>
__device__ __forceinline__ void qwen4_mf_gate_dedup_nt(
    int u,
    int sp,
    int tier,
    const uint8_t* __restrict__ ptr_a,
    const uint8_t* __restrict__ ptr_b,
    const int s_x[][QWEN4_MF_HIDDEN / 4],
    const int toks[NT],
    const float x_inv[NT],
    Qwen4MfScratch* __restrict__ scr
) {
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row_start = sp * 64;
    const int row_end   = row_start + 64;

    if (tier == 3) {
        const float* imp       = reinterpret_cast<const float*>(ptr_a);
        const float* gate_sc   = reinterpret_cast<const float*>(ptr_a + (size_t)QWEN4_MF_MOE_INTER * 4);
        const uint8_t* gate_q4 = ptr_a + QWEN4_MF_FQE_HDR_BYTES;
        for (int row = row_start + wid; row < row_end; row += 8) {
            const uint4* row_v4 = reinterpret_cast<const uint4*>(gate_q4 + (size_t)row * 1024);
            int dots[NT];
            qwen4_mf_dot_row_q4_2048_nt<NT>(row_v4, s_x, toks, lane, dots);
            if (lane == 0) {
                const float gsc = gate_sc[row];
                float max_abs_gs = 0.0f;
                #pragma unroll
                for (int c = 0; c < NT; ++c) {
                    const float gs = qwen4_mf_silu_f((float)dots[c] * (gsc * x_inv[c]));
                    scr->b.gate_b[u][c][row] = gs;
                    max_abs_gs = fmaxf(max_abs_gs, fabsf(gs));
                }
                scr->b.score_b[u][row] = max_abs_gs * imp[row];
            }
        }
    } else if (tier == 2) {
        const float* imp       = reinterpret_cast<const float*>(ptr_a);
        const float* gate_sc   = reinterpret_cast<const float*>(ptr_b);
        const uint8_t* gate_b2 = ptr_a + QWEN4_MF_FQE_HDR_BYTES;
        const uint8_t* gate_l1 = ptr_b + QWEN4_MF_FQE_HDR_BYTES;
        for (int row = row_start + wid; row < row_end; row += 8) {
            const uint4* row_b2 = reinterpret_cast<const uint4*>(gate_b2 + (size_t)row * 512);
            const uint2* row_l1 = reinterpret_cast<const uint2*>(gate_l1 + (size_t)row * 256);
            int dots[NT];
            qwen4_mf_dot_row_q3_2048_nt<NT>(row_b2, row_l1, s_x, toks, lane, dots);
            if (lane == 0) {
                const float gsc = gate_sc[row];
                float max_abs_gs = 0.0f;
                #pragma unroll
                for (int c = 0; c < NT; ++c) {
                    const float gs = qwen4_mf_silu_f((float)dots[c] * (gsc * x_inv[c]));
                    scr->b.gate_b[u][c][row] = gs;
                    max_abs_gs = fmaxf(max_abs_gs, fabsf(gs));
                }
                scr->b.score_b[u][row] = max_abs_gs * imp[row];
            }
        }
    } else {
        const float* imp       = reinterpret_cast<const float*>(ptr_a);
        const float* gate_sc   = reinterpret_cast<const float*>(ptr_a + (size_t)QWEN4_MF_MOE_INTER * 4);
        const uint8_t* gate_b2 = ptr_a + QWEN4_MF_FQE_HDR_BYTES;
        for (int row = row_start + wid; row < row_end; row += 8) {
            const uint4* row_b2 = reinterpret_cast<const uint4*>(gate_b2 + (size_t)row * 512);
            int dots[NT];
            qwen4_mf_dot_row_q2_2048_nt<NT>(row_b2, s_x, toks, lane, dots);
            if (lane == 0) {
                const float gsc = gate_sc[row];
                float max_abs_gs = 0.0f;
                #pragma unroll
                for (int c = 0; c < NT; ++c) {
                    const float gs = qwen4_mf_silu_f((float)dots[c] * (gsc * x_inv[c]));
                    scr->b.gate_b[u][c][row] = gs;
                    max_abs_gs = fmaxf(max_abs_gs, fabsf(gs));
                }
                scr->b.score_b[u][row] = max_abs_gs * imp[row];
            }
        }
    }
}

// Stage 1: grid=72 (3 blocks/SM x 24 SMs), block=256 (dynamic work-stealing over `u_count * 8` tiles!)
// Loads all `B` activation rows + `s_x_inv[B]` into SMEM ONCE -> zero stack frame, zero spills, zero stragglers!
template <int B>
__global__ void __launch_bounds__(256, 3)
qwen4_mf_gate_dedup_kernel(
    const int* __restrict__ d_x_i8,
    const float* __restrict__ d_x_inv_sc,
    Qwen4MfScratch* __restrict__ scr
) {
    __shared__ alignas(16) int   s_x[B][QWEN4_MF_HIDDEN / 4]; // B * 2048 B (max 8 KB)
    __shared__ alignas(16) float s_x_inv[B];                  // 16 B (avoids register-indexed stack!)
    __shared__ int               s_work;

    const int total_work = scr->b.u_count * 8;
    const int tid = (int)threadIdx.x;

    // First tile assigned directly by `blockIdx.x` (zero initial atomic!), subsequent tiles stolen dynamically!
    if ((int)blockIdx.x >= total_work) return;

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        qwen4_mf_load_x_vec(d_x_i8 + (size_t)t * (QWEN4_MF_HIDDEN / 4), s_x[t], tid);
    }
    if (tid < B) s_x_inv[tid] = d_x_inv_sc[tid];
    __syncthreads();

    int work = (int)blockIdx.x;
    while (work < total_work) {
        const int u  = work >> 3;
        const int sp = work & 7;

        const int tier = scr->b.u_tier[u];
        const int ntok = (int)scr->b.u_ntok[u];
        if (tier != 0 && ntok > 0) {
            const uint8_t* ptr_a = scr->b.u_ptr_a[u];
            const uint8_t* ptr_b = scr->b.u_ptr_b[u];

            if (ntok == 1) {
                const int toks[1]    = {(int)scr->b.u_toks[u][0]};
                const float x_inv[1] = {s_x_inv[toks[0]]};
                qwen4_mf_gate_dedup_nt<1>(u, sp, tier, ptr_a, ptr_b, s_x, toks, x_inv, scr);
            } else if (ntok == 2) {
                const int toks[2]    = {(int)scr->b.u_toks[u][0], (int)scr->b.u_toks[u][1]};
                const float x_inv[2] = {s_x_inv[toks[0]], s_x_inv[toks[1]]};
                qwen4_mf_gate_dedup_nt<2>(u, sp, tier, ptr_a, ptr_b, s_x, toks, x_inv, scr);
            } else if constexpr (B >= 3) {
                if (ntok == 3) {
                    const int toks[3] = {
                        (int)scr->b.u_toks[u][0], (int)scr->b.u_toks[u][1], (int)scr->b.u_toks[u][2]
                    };
                    const float x_inv[3] = {s_x_inv[toks[0]], s_x_inv[toks[1]], s_x_inv[toks[2]]};
                    qwen4_mf_gate_dedup_nt<3>(u, sp, tier, ptr_a, ptr_b, s_x, toks, x_inv, scr);
                } else if constexpr (B >= 4) {
                    const int toks[4] = {
                        (int)scr->b.u_toks[u][0], (int)scr->b.u_toks[u][1],
                        (int)scr->b.u_toks[u][2], (int)scr->b.u_toks[u][3]
                    };
                    const float x_inv[4] = {
                        s_x_inv[toks[0]], s_x_inv[toks[1]], s_x_inv[toks[2]], s_x_inv[toks[3]]
                    };
                    qwen4_mf_gate_dedup_nt<4>(u, sp, tier, ptr_a, ptr_b, s_x, toks, x_inv, scr);
                }
            }
        }

        if (total_work <= (int)gridDim.x) break;
        __syncthreads();
        if (tid == 0) {
            s_work = (int)gridDim.x + atomicAdd(&scr->b.work_gate, 1);
        }
        __syncthreads();
        work = s_work;
    }
}

// Stage 2: grid=8*B, block=256 (Parallel reverse-scan 256-bin sqrt Top-K, ~2.6 us/layer!)
__global__ void __launch_bounds__(256, 6)
qwen4_mf_topk_dedup_kernel(
    int keep_k,
    Qwen4MfScratch* __restrict__ scr
) {
    __shared__ Qwen4MfTopkSmem s_topk;

    const int u = (int)blockIdx.x;
    if (u >= scr->b.u_count || scr->b.u_tier[u] == 0 || keep_k <= 0) {
        return;
    }
    qwen4_mf_topk_512_device(
        scr->b.score_b[u],
        keep_k,
        scr->b.active_idx_b[u],
        &scr->b.active_cnt[u],
        s_topk
    );
}

// Branch-free Up body specialized on active token count `NT` (`1..4`)
// Overwrites `scr->b.gate_b[u][c][j]` in-place with `coeff` (distinct active `j`).
template <int NT>
__device__ __forceinline__ void qwen4_mf_up_dedup_nt(
    int u,
    int start,
    int end,
    int tier,
    const uint8_t* __restrict__ ptr_a,
    const uint8_t* __restrict__ ptr_b,
    const int s_x[][QWEN4_MF_HIDDEN / 4],
    const int toks[NT],
    const float x_inv[NT],
    const float w_mul[NT],
    Qwen4MfScratch* __restrict__ scr
) {
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    if (tier == 3) {
        const float* up_sc = reinterpret_cast<const float*>(ptr_a + (size_t)QWEN4_MF_MOE_INTER * 8);
        const float* dn_sc = reinterpret_cast<const float*>(ptr_a + (size_t)QWEN4_MF_MOE_INTER * 12);
        for (int slot = start + wid; slot < end; slot += 8) {
            const int j = (int)scr->b.active_idx_b[u][slot];
            const uint4* up_v4 = reinterpret_cast<const uint4*>(
                ptr_a + QWEN4_MF_FQE_Q4_NEURONS_OFF + ((size_t)j << 11)
            );
            int dots[NT];
            qwen4_mf_dot_row_q4_2048_nt<NT>(up_v4, s_x, toks, lane, dots);
            if (lane == 0) {
                const float usc = up_sc[j];
                const float dsc = dn_sc[j];
                #pragma unroll
                for (int c = 0; c < NT; ++c) {
                    const float uval = (float)dots[c] * (usc * x_inv[c]);
                    scr->b.gate_b[u][c][j] = scr->b.gate_b[u][c][j] * uval * dsc * w_mul[c];
                }
            }
        }
    } else if (tier == 2) {
        const float* up_sc = reinterpret_cast<const float*>(ptr_b + (size_t)QWEN4_MF_MOE_INTER * 4);
        const float* dn_sc = reinterpret_cast<const float*>(ptr_b + (size_t)QWEN4_MF_MOE_INTER * 8);
        for (int slot = start + wid; slot < end; slot += 8) {
            const int j = (int)scr->b.active_idx_b[u][slot];
            const uint4* up_b2 = reinterpret_cast<const uint4*>(
                ptr_a + QWEN4_MF_FQE_B2_NEURONS_OFF + ((size_t)j << 10)
            );
            const uint2* up_l1 = reinterpret_cast<const uint2*>(
                ptr_b + QWEN4_MF_FQE_L1_NEURONS_OFF + ((size_t)j << 9)
            );
            int dots[NT];
            qwen4_mf_dot_row_q3_2048_nt<NT>(up_b2, up_l1, s_x, toks, lane, dots);
            if (lane == 0) {
                const float usc = up_sc[j];
                const float dsc = dn_sc[j];
                #pragma unroll
                for (int c = 0; c < NT; ++c) {
                    const float uval = (float)dots[c] * (usc * x_inv[c]);
                    scr->b.gate_b[u][c][j] = scr->b.gate_b[u][c][j] * uval * dsc * w_mul[c];
                }
            }
        }
    } else {
        const float* up_sc = reinterpret_cast<const float*>(ptr_a + (size_t)QWEN4_MF_MOE_INTER * 8);
        const float* dn_sc = reinterpret_cast<const float*>(ptr_a + (size_t)QWEN4_MF_MOE_INTER * 12);
        for (int slot = start + wid; slot < end; slot += 8) {
            const int j = (int)scr->b.active_idx_b[u][slot];
            const uint4* up_b2 = reinterpret_cast<const uint4*>(
                ptr_a + QWEN4_MF_FQE_B2_NEURONS_OFF + ((size_t)j << 10)
            );
            int dots[NT];
            qwen4_mf_dot_row_q2_2048_nt<NT>(up_b2, s_x, toks, lane, dots);
            if (lane == 0) {
                const float usc = up_sc[j];
                const float dsc = dn_sc[j];
                #pragma unroll
                for (int c = 0; c < NT; ++c) {
                    const float uval = (float)dots[c] * (usc * x_inv[c]);
                    scr->b.gate_b[u][c][j] = scr->b.gate_b[u][c][j] * uval * dsc * w_mul[c];
                }
            }
        }
    }
}

// Stage 3: grid=72 (3 blocks/SM x 24 SMs), block=256 (dynamic work-stealing over `u_count * 8` Up tiles!)
template <int B>
__global__ void __launch_bounds__(256, 3)
qwen4_mf_up_dedup_kernel(
    const int* __restrict__ d_x_i8,
    const float* __restrict__ d_x_inv_sc,
    Qwen4MfScratch* __restrict__ scr
) {
    __shared__ alignas(16) int   s_x[B][QWEN4_MF_HIDDEN / 4]; // B * 2048 B (max 8 KB)
    __shared__ alignas(16) float s_x_inv[B];                  // 16 B
    __shared__ int               s_work;

    const int total_work = scr->b.u_count * 8;
    const int tid = (int)threadIdx.x;
    if ((int)blockIdx.x >= total_work) return;

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        qwen4_mf_load_x_vec(d_x_i8 + (size_t)t * (QWEN4_MF_HIDDEN / 4), s_x[t], tid);
    }
    if (tid < B) s_x_inv[tid] = d_x_inv_sc[tid];
    __syncthreads();

    int work = (int)blockIdx.x;
    while (work < total_work) {
        const int u  = work >> 3;
        const int sp = work & 7;

        const int tier = scr->b.u_tier[u];
        const int ntok = (int)scr->b.u_ntok[u];
        const int cnt  = (tier != 0 && ntok > 0) ? scr->b.active_cnt[u] : 0;
        const int start = (cnt * sp) >> 3;
        const int end   = (cnt * (sp + 1)) >> 3;

        if (start < end) {
            const uint8_t* ptr_a = scr->b.u_ptr_a[u];
            const uint8_t* ptr_b = scr->b.u_ptr_b[u];

            if (ntok == 1) {
                const int toks[1]    = {(int)scr->b.u_toks[u][0]};
                const float x_inv[1] = {s_x_inv[toks[0]]};
                const float w_mul[1] = {scr->b.u_cwts[u][0]};
                qwen4_mf_up_dedup_nt<1>(u, start, end, tier, ptr_a, ptr_b, s_x, toks, x_inv, w_mul, scr);
            } else if (ntok == 2) {
                const int toks[2]    = {(int)scr->b.u_toks[u][0], (int)scr->b.u_toks[u][1]};
                const float x_inv[2] = {s_x_inv[toks[0]], s_x_inv[toks[1]]};
                const float w_mul[2] = {scr->b.u_cwts[u][0], scr->b.u_cwts[u][1]};
                qwen4_mf_up_dedup_nt<2>(u, start, end, tier, ptr_a, ptr_b, s_x, toks, x_inv, w_mul, scr);
            } else if constexpr (B >= 3) {
                if (ntok == 3) {
                    const int toks[3] = {
                        (int)scr->b.u_toks[u][0], (int)scr->b.u_toks[u][1], (int)scr->b.u_toks[u][2]
                    };
                    const float x_inv[3] = {s_x_inv[toks[0]], s_x_inv[toks[1]], s_x_inv[toks[2]]};
                    const float w_mul[3] = {scr->b.u_cwts[u][0], scr->b.u_cwts[u][1], scr->b.u_cwts[u][2]};
                    qwen4_mf_up_dedup_nt<3>(u, start, end, tier, ptr_a, ptr_b, s_x, toks, x_inv, w_mul, scr);
                } else if constexpr (B >= 4) {
                    const int toks[4] = {
                        (int)scr->b.u_toks[u][0], (int)scr->b.u_toks[u][1],
                        (int)scr->b.u_toks[u][2], (int)scr->b.u_toks[u][3]
                    };
                    const float x_inv[4] = {
                        s_x_inv[toks[0]], s_x_inv[toks[1]], s_x_inv[toks[2]], s_x_inv[toks[3]]
                    };
                    const float w_mul[4] = {
                        scr->b.u_cwts[u][0], scr->b.u_cwts[u][1], scr->b.u_cwts[u][2], scr->b.u_cwts[u][3]
                    };
                    qwen4_mf_up_dedup_nt<4>(u, start, end, tier, ptr_a, ptr_b, s_x, toks, x_inv, w_mul, scr);
                }
            }
        }

        if (total_work <= (int)gridDim.x) break;
        __syncthreads();
        if (tid == 0) {
            s_work = (int)gridDim.x + atomicAdd(&scr->b.work_up, 1);
        }
        __syncthreads();
        work = s_work;
    }
}

// Branch-free 8-Output-Tile 128B-coalesced Down body specialized on `NT` (`1..4`)
template <int NT>
__device__ __forceinline__ void qwen4_mf_down_dedup_nt(
    int u,
    int tile,
    int tier,
    int cnt,
    const uint8_t* __restrict__ ptr_a,
    const uint8_t* __restrict__ ptr_b,
    const Qwen4MfScratch* __restrict__ scr,
    float s_red[8][256],
    float* __restrict__ d_y_rot
) {
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int col  = tile * 32 + lane;

    const uint16_t* e_idx = scr->b.active_idx_b[u];

    float r[NT][8];
    #pragma unroll
    for (int c = 0; c < NT; ++c) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) r[c][i] = 0.0f;
    }

    if (tier == 3) {
        const uint8_t* dn_base = ptr_a + QWEN4_MF_FQE_Q4_NEURONS_OFF + 1024;
        for (int s = wid; s < cnt; s += 8) {
            const int j = (int)e_idx[s];
            const uint32_t w = reinterpret_cast<const uint32_t*>(dn_base + ((size_t)j << 11))[col];
            const uint32_t qa = qwen4_mf_unpack_q4_u8(w & 0xFFFFu);
            const uint32_t qb = qwen4_mf_unpack_q4_u8(w >> 16);
            qwen4_mf_fma8_u8x8_nt<NT>(qa, qb, scr->b.gate_b[u], j, r);
        }
    } else if (tier == 2) {
        const uint8_t* dn_b2_base = ptr_a + QWEN4_MF_FQE_B2_NEURONS_OFF + 512;
        const uint8_t* dn_l1_base = ptr_b + QWEN4_MF_FQE_L1_NEURONS_OFF + 256;
        const int word_idx   = col >> 1;
        const int half_shift = (lane & 1) << 1;
        for (int s = wid; s < cnt; s += 8) {
            const int j = (int)e_idx[s];
            const uint32_t wh  = (uint32_t)reinterpret_cast<const uint16_t*>(dn_b2_base + ((size_t)j << 10))[col];
            const uint32_t rlh = ((uint32_t)reinterpret_cast<const uint16_t*>(dn_l1_base + ((size_t)j << 9))[word_idx]) >> half_shift;
            const uint32_t qa = qwen4_mf_unpack_q3_u8(((wh & 0x3333u) << 1) | (rlh & 0x1111u));
            const uint32_t qb = qwen4_mf_unpack_q3_u8((((wh >> 2) & 0x3333u) << 1) | ((rlh >> 1) & 0x1111u));
            qwen4_mf_fma8_u8x8_nt<NT>(qa, qb, scr->b.gate_b[u], j, r);
        }
    } else {
        const uint8_t* dn_b2_base = ptr_a + QWEN4_MF_FQE_B2_NEURONS_OFF + 512;
        for (int s = wid; s < cnt; s += 8) {
            const int j = (int)e_idx[s];
            const uint32_t wh = (uint32_t)reinterpret_cast<const uint16_t*>(dn_b2_base + ((size_t)j << 10))[col];
            const uint32_t qa = qwen4_mf_unpack_q2_u8(wh & 0x3333u);
            const uint32_t qb = qwen4_mf_unpack_q2_u8((wh >> 2) & 0x3333u);
            qwen4_mf_fma8_u8x8_nt<NT>(qa, qb, scr->b.gate_b[u], j, r);
        }
    }

    #pragma unroll
    for (int c = 0; c < NT; ++c) {
        const int tok = (int)scr->b.u_toks[u][c];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_red[wid][lane * 8 + i] = r[c][i];
        }
        __syncthreads();
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_red[w][tid];
        atomicAdd(&d_y_rot[(size_t)tok * QWEN4_MF_HIDDEN + tile * 256 + tid], sum);
        if constexpr (NT > 1) {
            if (c + 1 < NT) __syncthreads();
        }
    }
}

// Stage 4: grid=72 (3 blocks/SM x 24 SMs), block=256 (dynamic work-stealing over `u_count * 8` Down tiles!)
template <int B>
__global__ void __launch_bounds__(256, 3)
qwen4_mf_down_dedup_otile8_kernel(
    Qwen4MfScratch* __restrict__ scr,
    float* __restrict__ d_y_rot
) {
    __shared__ alignas(16) float s_red[8][256]; // 8 KB
    __shared__ int               s_work;

    const int total_work = scr->b.u_count * 8;
    const int tid = (int)threadIdx.x;
    if ((int)blockIdx.x >= total_work) return;

    int work = (int)blockIdx.x;
    while (work < total_work) {
        const int u    = work >> 3;
        const int tile = work & 7;

        const int tier = scr->b.u_tier[u];
        const int ntok = (int)scr->b.u_ntok[u];
        const int cnt  = (tier != 0 && ntok > 0) ? scr->b.active_cnt[u] : 0;

        if (cnt > 0) {
            const uint8_t* ptr_a = scr->b.u_ptr_a[u];
            const uint8_t* ptr_b = scr->b.u_ptr_b[u];

            if (ntok == 1) {
                qwen4_mf_down_dedup_nt<1>(u, tile, tier, cnt, ptr_a, ptr_b, scr, s_red, d_y_rot);
            } else if (ntok == 2) {
                qwen4_mf_down_dedup_nt<2>(u, tile, tier, cnt, ptr_a, ptr_b, scr, s_red, d_y_rot);
            } else if constexpr (B >= 3) {
                if (ntok == 3) {
                    qwen4_mf_down_dedup_nt<3>(u, tile, tier, cnt, ptr_a, ptr_b, scr, s_red, d_y_rot);
                } else if constexpr (B >= 4) {
                    qwen4_mf_down_dedup_nt<4>(u, tile, tier, cnt, ptr_a, ptr_b, scr, s_red, d_y_rot);
                }
            }
        }

        if (total_work <= (int)gridDim.x) break;
        __syncthreads();
        if (tid == 0) {
            s_work = (int)gridDim.x + atomicAdd(&scr->b.work_down, 1);
        }
        __syncthreads();
        work = s_work;
    }
}

// ============================================================================
// C FFI Entrypoints (`extern "C"`)
// ============================================================================

extern "C" {

size_t qwen4_gpu_moe_fast_scratch_bytes(void) {
    return sizeof(Qwen4MfScratch);
}

int qwen4_gpu_moe_fast_b(
    const int* d_top8_ids,
    const float* d_top8_wts,
    const uint8_t* const* d_vram_q4_ptrs,
    const uint8_t* const* d_vram_b2_ptrs,
    const uint8_t* const* d_vram_l1_ptrs,
    const int* d_x_i8,
    const float* d_x_inv_sc,
    int keep_k,
    int batch,
    void* d_scratch,
    float* d_y_rot,
    int* d_cold_mask,
    void* stream
) {
    if (d_top8_ids == nullptr || d_top8_wts == nullptr || d_x_i8 == nullptr ||
        d_x_inv_sc == nullptr || d_scratch == nullptr || d_y_rot == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > QWEN4_MF_MAX_BATCH || keep_k < 0) {
        return -1;
    }

    cudaStream_t st = qwen4_mf_to_stream(stream);
    Qwen4MfScratch* scr = static_cast<Qwen4MfScratch*>(d_scratch);

    if (batch == 1) {
        dim3 grid8(QWEN4_MF_TOP_K, 8); // 64 blocks across 24 SMs
        qwen4_mf_gate_b1_split_kernel<<<grid8, 256, 0, st>>>(
            d_top8_ids, d_top8_wts, d_vram_q4_ptrs, d_vram_b2_ptrs, d_vram_l1_ptrs,
            d_x_i8, d_x_inv_sc, keep_k, scr, d_y_rot, d_cold_mask
        );
        if (keep_k > 0) {
            qwen4_mf_topk_b1_kernel<<<QWEN4_MF_TOP_K, 256, 0, st>>>(keep_k, scr);
            qwen4_mf_up_b1_split_kernel<<<grid8, 256, 0, st>>>(d_x_i8, d_x_inv_sc, scr);
            qwen4_mf_down_b1_otile8_kernel<<<grid8, 256, 0, st>>>(scr, d_y_rot);
        }
        return (int)cudaGetLastError();
    }

    // Path B (B = 2..4): Warp-Dedup + Dynamic Work-Stealing + NT-Token Reuse
    qwen4_mf_dedup_b_kernel<<<1, 256, 0, st>>>(
        d_top8_ids, d_top8_wts, d_vram_q4_ptrs, d_vram_b2_ptrs, d_vram_l1_ptrs,
        keep_k, batch, scr, d_y_rot, d_cold_mask
    );

    if (keep_k > 0) {
        const int max_u = batch * QWEN4_MF_TOP_K; // 16, 24, or 32
        constexpr int GRID_PERSIST = 72;          // 3 blocks/SM x 24 SMs on RTX 4060

        if (batch == 2) {
            qwen4_mf_gate_dedup_kernel<2><<<GRID_PERSIST, 256, 0, st>>>(d_x_i8, d_x_inv_sc, scr);
            qwen4_mf_topk_dedup_kernel<<<max_u, 256, 0, st>>>(keep_k, scr);
            qwen4_mf_up_dedup_kernel<2><<<GRID_PERSIST, 256, 0, st>>>(d_x_i8, d_x_inv_sc, scr);
            qwen4_mf_down_dedup_otile8_kernel<2><<<GRID_PERSIST, 256, 0, st>>>(scr, d_y_rot);
        } else if (batch == 3) {
            qwen4_mf_gate_dedup_kernel<3><<<GRID_PERSIST, 256, 0, st>>>(d_x_i8, d_x_inv_sc, scr);
            qwen4_mf_topk_dedup_kernel<<<max_u, 256, 0, st>>>(keep_k, scr);
            qwen4_mf_up_dedup_kernel<3><<<GRID_PERSIST, 256, 0, st>>>(d_x_i8, d_x_inv_sc, scr);
            qwen4_mf_down_dedup_otile8_kernel<3><<<GRID_PERSIST, 256, 0, st>>>(scr, d_y_rot);
        } else {
            qwen4_mf_gate_dedup_kernel<4><<<GRID_PERSIST, 256, 0, st>>>(d_x_i8, d_x_inv_sc, scr);
            qwen4_mf_topk_dedup_kernel<<<max_u, 256, 0, st>>>(keep_k, scr);
            qwen4_mf_up_dedup_kernel<4><<<GRID_PERSIST, 256, 0, st>>>(d_x_i8, d_x_inv_sc, scr);
            qwen4_mf_down_dedup_otile8_kernel<4><<<GRID_PERSIST, 256, 0, st>>>(scr, d_y_rot);
        }
    }

    return (int)cudaGetLastError();
}

} // extern "C"
