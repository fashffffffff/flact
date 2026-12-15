#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>

// ============================================================================
// FLACT RTX 4060 (SM 8.9, 24 SMs, 32 MB L2, 218.6 GB/s) Unified Indirect MoE
// Target Model: GLM-5.3-Flash (`Glm5Next`: H=4096, I=2048, E=288, Top-8, B=1..8)
//
// Zero-host-sync, 100% CUDA-Graph-capturable multi-tier VRAM MoE (`Q4 + Q2`):
//   - Exact `.flact4` (Q4, 12,615,680 B) & `.flact2` Base-2b (Q2, 6,324,224 B)
//   - Official `Glm5Next` SwiGLU clamp: `silu(min(g, 10.0)) * clamp(u, -10.0, 10.0)`
//   - Compact pair-indexed workspace (`~1.26 MiB`, fits 25x inside 32 MB L2!)
//   - Zero-bank-conflict XOR-swizzled `int4` SMEM (`idx4 ^ ((idx4 >> 3) & 3)`) for
//     STS.128 cooperative loads, Q4 LDS.128 (2x fewer LDS ops), and Q2 LDS.128!
//   - Path A (B = 1):
//       * Full-width (`keep_k >= 2048`): 2-Stage Fused Gate+Up -> coeff + Direct-Indexed Down
//       * Sparse (`keep_k < 2048`): 4-Stage Multi-CTA Split (Gate -> Top-K -> Sparse Up -> Down)
//   - Path B (B = 2..8): 64-Slot Dedup + Dynamic Work-Stealing + NT-Token Reuse
//       * Stage 0 (`grid=1`, 256t): Dedup `<= 64` slots + `d_y_rot_out` float4 zero
//         + compact `u_pair_off[u]` (`sum u_ntok <= 64`)
//       * Full-width (`keep_k >= 2048`): Fused `glm5_mf_gate_up_full_b_kernel` (shared `s_x`,
//         writes final `coeff` directly into `gate_b`, skips `score_b`/`active_idx_b`/`topk`)
//         + direct-indexed Down (`j = s`, zero `active_idx_b` indirection!)
//       * Sparse (`keep_k < 2048`): Stage 1 Gate -> Stage 2 Top-K union -> Stage 3 Sparse Up
//         -> Stage 4 Down over `active_cnt[u]` union neurons
//
// All internal symbols use `glm5_mf_` / `GLM5_MF_` / `Glm5Mf` prefixes so ZERO
// symbols collide with `backbone_gpu.cu` or `tier4_gpu.cu` under `+whole-archive`.
// ============================================================================

static constexpr int   GLM5_MF_HIDDEN       = 4096;
static constexpr int   GLM5_MF_MOE_INTER    = 2048;
static constexpr int   GLM5_MF_NUM_EXPERTS  = 288;
static constexpr int   GLM5_MF_TOP_K        = 8;
static constexpr int   GLM5_MF_MAX_BATCH    = 8;
static constexpr int   GLM5_MF_MAX_UNIQUE   = GLM5_MF_TOP_K * GLM5_MF_MAX_BATCH; // 64
static constexpr float GLM5_MF_SWIGLU_LIMIT = 10.0f;

// Exact `.flact4` & `.flact2` binary layout for H=4096, I=2048 (bit-exact with format_v2.rs & tier4_gpu.cu):
//   Header (32,768 B): imp[2048], gate_sc[2048], up_sc[2048], dn_sc[2048] (f32 each)
//   Q4 (12,615,680 B): gate_q4[2048 * 2048 B] + neurons_q4[2048 * 4096 B] (up: 2048 B, dn: 2048 B -> j << 12)
//   Q2 ( 6,324,224 B): gate_b2[2048 * 1024 B] + neurons_b2[2048 * 2048 B] (up: 1024 B, dn: 1024 B -> j << 11)
static constexpr size_t GLM5_MF_HDR_BYTES      = 32768u;
static constexpr size_t GLM5_MF_B2_NEURONS_OFF = GLM5_MF_HDR_BYTES + (size_t)GLM5_MF_MOE_INTER * 1024u; // 2,129,920
static constexpr size_t GLM5_MF_Q4_NEURONS_OFF = GLM5_MF_HDR_BYTES + (size_t)GLM5_MF_MOE_INTER * 2048u; // 4,227,072

// Zero-LUT 16-level Lloyd-Max Q4 int8 levels (bit-exact with flact_core::q4):
//   {-27,-21,-17,-14}, {-11,-8,-5,-2}, {+2,+5,+8,+11}, {+14,+17,+21,+27}
static constexpr uint32_t GLM5_MF_Q4_0     = 0xF2EFEBE5u;
static constexpr uint32_t GLM5_MF_Q4_1     = 0xFEFBF8F5u;
static constexpr uint32_t GLM5_MF_Q4_2     = 0x0B080502u;
static constexpr uint32_t GLM5_MF_Q4_3     = 0x1B15110Eu;

// Zero-LUT Base-2b Lloyd-Gaussian int8 levels (bit-exact with flact_core::q23):
//   {-13, -4, +4, +13} = 0x0D04FCF3
static constexpr uint32_t GLM5_MF_BASE2_I8 = 0x0D04FCF3u;

// +128 unsigned-biased levels (`signed_byte ^ 0x80`) for zero-I2F exact float unpack:
//   `__uint_as_float(0x4B000000u | u8) - 8388736.0f == (float)signed_level` (0 ULP exact!)
static constexpr uint32_t GLM5_MF_Q4U_0    = GLM5_MF_Q4_0 ^ 0x80808080u;
static constexpr uint32_t GLM5_MF_Q4U_1    = GLM5_MF_Q4_1 ^ 0x80808080u;
static constexpr uint32_t GLM5_MF_Q4U_2    = GLM5_MF_Q4_2 ^ 0x80808080u;
static constexpr uint32_t GLM5_MF_Q4U_3    = GLM5_MF_Q4_3 ^ 0x80808080u;
static constexpr uint32_t GLM5_MF_BASE2_U8 = GLM5_MF_BASE2_I8 ^ 0x80808080u;

static constexpr uint32_t GLM5_MF_F32_MAGIC = 0x4B000000u; // 2^23 = 8388608.0f
static constexpr float    GLM5_MF_F32_BIAS  = 8388736.0f;  // 2^23 + 128.0f

// ============================================================================
// L2-Resident Workspace Layout (~1.26 MiB, 256-byte aligned)
// Path A (B=1) and Path B (B=2..8) share the same union in `d_workspace`.
// In Path B, total (unique_expert, active_token) pairs <= batch * 8 <= 64,
// so `gate_b[64][2048]` indexed via `u_pair_off[u] + c` uses only 512 KiB!
// ============================================================================

struct alignas(256) Glm5MfScratchB1 {
    alignas(128) float          gate[GLM5_MF_TOP_K][GLM5_MF_MOE_INTER];       // 65,536 B
    alignas(128) float          score[GLM5_MF_TOP_K][GLM5_MF_MOE_INTER];      // 65,536 B
    alignas(128) float          coeff[GLM5_MF_TOP_K][GLM5_MF_MOE_INTER];      // 65,536 B (compact by slot)
    alignas(128) uint16_t       active_idx[GLM5_MF_TOP_K][GLM5_MF_MOE_INTER]; // 32,768 B
    alignas(128) const uint8_t* ptr[GLM5_MF_TOP_K];                           //     64 B
    alignas(64)  float          w_mul[GLM5_MF_TOP_K];                         //     32 B
    alignas(32)  int            tier[GLM5_MF_TOP_K];                          //     32 B (2=Q4, 1=Q2, 0=Cold)
    alignas(32)  int            active_cnt[GLM5_MF_TOP_K];                    //     32 B
};

struct alignas(256) Glm5MfScratchBatch {
    // `gate_b[u_pair_off[u] + c][j]` stores Gate output after Stage 1, has non-selected
    // union entries zeroed in Stage 2 (when `ntok > 1 && keep_k < 2048`), and is overwritten
    // IN-PLACE at distinct active union indices `j` with `coeff` during Stage 3!
    // `score_b[u_pair_off[u] + c][j]` stores exact per-(expert, token) scores (`sum u_ntok <= 64`).
    alignas(128) float          gate_b[GLM5_MF_MAX_UNIQUE][GLM5_MF_MOE_INTER];       // 524,288 B
    alignas(128) float          score_b[GLM5_MF_MAX_UNIQUE][GLM5_MF_MOE_INTER];      // 524,288 B
    alignas(128) uint16_t       active_idx_b[GLM5_MF_MAX_UNIQUE][GLM5_MF_MOE_INTER]; // 262,144 B
    alignas(128) const uint8_t* u_ptr[GLM5_MF_MAX_UNIQUE];                           //     512 B
    alignas(128) float          u_cwts[GLM5_MF_MAX_UNIQUE][GLM5_MF_MAX_BATCH];       //   2,048 B
    alignas(128) int            u_eid[GLM5_MF_MAX_UNIQUE];                           //     256 B
    alignas(128) int            u_tier[GLM5_MF_MAX_UNIQUE];                          //     256 B
    alignas(128) int            u_pair_off[GLM5_MF_MAX_UNIQUE];                      //     256 B
    alignas(128) int            active_cnt[GLM5_MF_MAX_UNIQUE];                      //     256 B
    alignas(128) uint8_t        u_ntok[GLM5_MF_MAX_UNIQUE];                          //      64 B
    alignas(128) uint8_t        u_toks[GLM5_MF_MAX_UNIQUE][GLM5_MF_MAX_BATCH];       //     512 B
    alignas(128) int            u_count;                                             //       4 B
    int                         work_gate;                                           //       4 B
    int                         work_up;                                             //       4 B
    int                         work_down;                                           //       4 B
};

union alignas(256) Glm5MfScratch {
    Glm5MfScratchB1    b1;
    Glm5MfScratchBatch b;
};

static_assert(sizeof(Glm5MfScratch) <= 2u * 1024u * 1024u, "Glm5MfScratch must be <= 2 MiB");
static_assert((sizeof(Glm5MfScratch) % 256u) == 0u, "Glm5MfScratch size must be 256-byte aligned");

// ============================================================================
// Device Primitives & Zero-LUT Unpackers
// ============================================================================

static inline cudaStream_t glm5_mf_to_stream(void* s) {
    return reinterpret_cast<cudaStream_t>(s);
}

// Official Glm5Next clamped SiLU: `g = min(x, 10.0); g / (1 + exp(-g))`
__device__ __forceinline__ float glm5_mf_silu_clamped_f(float x) {
    const float g = fminf(x, GLM5_MF_SWIGLU_LIMIT);
    return __fdiv_rn(g, 1.0f + expf(-g));
}

__device__ __forceinline__ float glm5_mf_clamp_up_f(float x) {
    return fminf(fmaxf(x, -GLM5_MF_SWIGLU_LIMIT), GLM5_MF_SWIGLU_LIMIT);
}

__device__ __forceinline__ int glm5_mf_warp_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float glm5_mf_warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ int glm5_mf_unpack_q4(uint32_t sel) {
    const uint32_t s7 = sel & 0x7777u;
    const int lo8 = (int)__byte_perm(GLM5_MF_Q4_0, GLM5_MF_Q4_1, s7);
    const int hi8 = (int)__byte_perm(GLM5_MF_Q4_2, GLM5_MF_Q4_3, s7);
    return (int)__byte_perm(lo8, hi8, 0x3210u | ((sel & 0x8888u) >> 1));
}

__device__ __forceinline__ int glm5_mf_unpack_q2(uint32_t sel2) {
    return (int)__byte_perm(GLM5_MF_BASE2_I8, 0u, sel2);
}

__device__ __forceinline__ uint32_t glm5_mf_unpack_q4_u8(uint32_t sel) {
    const uint32_t s7 = sel & 0x7777u;
    const uint32_t lo8 = __byte_perm(GLM5_MF_Q4U_0, GLM5_MF_Q4U_1, s7);
    const uint32_t hi8 = __byte_perm(GLM5_MF_Q4U_2, GLM5_MF_Q4U_3, s7);
    return __byte_perm(lo8, hi8, 0x3210u | ((sel & 0x8888u) >> 1));
}

__device__ __forceinline__ uint32_t glm5_mf_unpack_q2_u8(uint32_t sel2) {
    return __byte_perm(GLM5_MF_BASE2_U8, 0u, sel2);
}

// XOR swizzle on 8-bit `int4` index (0..255): bijection on 0..255 yielding 0 SMEM bank
// conflicts simultaneously for STS.128 cooperative loads (stride 1), Q4 LDS.128 (stride 2),
// and Q2 LDS.128 (stride 4) across every 8-lane quarter!
__device__ __forceinline__ int glm5_mf_swizzle_idx4(int idx4) {
    return idx4 ^ ((idx4 >> 3) & 3);
}

// Exact 256 threads loading 256 int4s = 1024 ints = 4096 int8s per token into XOR-swizzled SMEM!
__device__ __forceinline__ void glm5_mf_load_x_vec_4096(
    const int* __restrict__ d_x_row,
    int4* __restrict__ s_x_dst,
    int tid
) {
    s_x_dst[glm5_mf_swizzle_idx4(tid)] = reinterpret_cast<const int4*>(d_x_row)[tid];
}

__device__ __forceinline__ int glm5_mf_resolve_expert(
    int e,
    const uint8_t* const* __restrict__ d_vram_q4_ptrs,
    const uint8_t* const* __restrict__ d_vram_q2_ptrs,
    const uint8_t*& ptr_out
) {
    const uint8_t* q4_base = nullptr;
    const uint8_t* q2_base = nullptr;
    if (e >= 0 && e < GLM5_MF_NUM_EXPERTS) {
        if (d_vram_q4_ptrs != nullptr) q4_base = d_vram_q4_ptrs[e];
        if (d_vram_q2_ptrs != nullptr) q2_base = d_vram_q2_ptrs[e];
    }
    if (q4_base != nullptr) {
        ptr_out = q4_base;
        return 2; // VramQ4
    }
    if (q2_base != nullptr) {
        ptr_out = q2_base;
        return 1; // VramQ2
    }
    ptr_out = nullptr;
    return 0; // Cold (CPU RAM / NVMe)
}

// ============================================================================
// Dot-Product Primitives over H = 4096 (canonical WHT-rotated int8 in SMEM)
// Bit-exact with `flact_core::q4`, `flact_core::q23`, and `tier4_gpu.cu`!
// ============================================================================

template <int NT>
__device__ __forceinline__ void glm5_mf_dot_row_q4_4096_nt(
    const uint4* __restrict__ row_v4,
    const int4 s_x[][GLM5_MF_HIDDEN / 16],
    const int toks[NT],
    int lane,
    int out_dot[NT]
) {
    // 2048 B = 128 uint4 -> 4 uint4s/lane (128 weights/lane); 2x LDS.128 per uint4 (0 bank conflicts!)
    int acc[NT];
    #pragma unroll
    for (int c = 0; c < NT; ++c) acc[c] = 0;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int v4_idx = lane + k * 32;
        const uint4 chunk = row_v4[v4_idx];
        {
            const int q0 = glm5_mf_unpack_q4(chunk.x & 0xFFFFu);
            const int q1 = glm5_mf_unpack_q4(chunk.x >> 16);
            const int q2 = glm5_mf_unpack_q4(chunk.y & 0xFFFFu);
            const int q3 = glm5_mf_unpack_q4(chunk.y >> 16);
            const int sw_idx = glm5_mf_swizzle_idx4(v4_idx * 2 + 0);
            #pragma unroll
            for (int c = 0; c < NT; ++c) {
                const int4 xv = s_x[toks[c]][sw_idx];
                acc[c] = __dp4a(q0, xv.x, acc[c]);
                acc[c] = __dp4a(q1, xv.y, acc[c]);
                acc[c] = __dp4a(q2, xv.z, acc[c]);
                acc[c] = __dp4a(q3, xv.w, acc[c]);
            }
        }
        {
            const int q0 = glm5_mf_unpack_q4(chunk.z & 0xFFFFu);
            const int q1 = glm5_mf_unpack_q4(chunk.z >> 16);
            const int q2 = glm5_mf_unpack_q4(chunk.w & 0xFFFFu);
            const int q3 = glm5_mf_unpack_q4(chunk.w >> 16);
            const int sw_idx = glm5_mf_swizzle_idx4(v4_idx * 2 + 1);
            #pragma unroll
            for (int c = 0; c < NT; ++c) {
                const int4 xv = s_x[toks[c]][sw_idx];
                acc[c] = __dp4a(q0, xv.x, acc[c]);
                acc[c] = __dp4a(q1, xv.y, acc[c]);
                acc[c] = __dp4a(q2, xv.z, acc[c]);
                acc[c] = __dp4a(q3, xv.w, acc[c]);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < NT; ++c) {
        out_dot[c] = glm5_mf_warp_sum_i32(acc[c]);
    }
}

__device__ __forceinline__ void glm5_mf_dot_row_q4_4096_dyn(
    const uint4* __restrict__ row_v4,
    const int4 s_x[][GLM5_MF_HIDDEN / 16],
    const int toks[GLM5_MF_MAX_BATCH],
    int ntok,
    int lane,
    int out_dot[GLM5_MF_MAX_BATCH]
) {
    int acc[GLM5_MF_MAX_BATCH];
    #pragma unroll
    for (int c = 0; c < GLM5_MF_MAX_BATCH; ++c) acc[c] = 0;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int v4_idx = lane + k * 32;
        const uint4 chunk = row_v4[v4_idx];
        {
            const int q0 = glm5_mf_unpack_q4(chunk.x & 0xFFFFu);
            const int q1 = glm5_mf_unpack_q4(chunk.x >> 16);
            const int q2 = glm5_mf_unpack_q4(chunk.y & 0xFFFFu);
            const int q3 = glm5_mf_unpack_q4(chunk.y >> 16);
            const int sw_idx = glm5_mf_swizzle_idx4(v4_idx * 2 + 0);
            for (int c = 0; c < ntok; ++c) {
                const int4 xv = s_x[toks[c]][sw_idx];
                acc[c] = __dp4a(q0, xv.x, acc[c]);
                acc[c] = __dp4a(q1, xv.y, acc[c]);
                acc[c] = __dp4a(q2, xv.z, acc[c]);
                acc[c] = __dp4a(q3, xv.w, acc[c]);
            }
        }
        {
            const int q0 = glm5_mf_unpack_q4(chunk.z & 0xFFFFu);
            const int q1 = glm5_mf_unpack_q4(chunk.z >> 16);
            const int q2 = glm5_mf_unpack_q4(chunk.w & 0xFFFFu);
            const int q3 = glm5_mf_unpack_q4(chunk.w >> 16);
            const int sw_idx = glm5_mf_swizzle_idx4(v4_idx * 2 + 1);
            for (int c = 0; c < ntok; ++c) {
                const int4 xv = s_x[toks[c]][sw_idx];
                acc[c] = __dp4a(q0, xv.x, acc[c]);
                acc[c] = __dp4a(q1, xv.y, acc[c]);
                acc[c] = __dp4a(q2, xv.z, acc[c]);
                acc[c] = __dp4a(q3, xv.w, acc[c]);
            }
        }
    }
    for (int c = 0; c < ntok; ++c) {
        out_dot[c] = glm5_mf_warp_sum_i32(acc[c]);
    }
}

template <int NT>
__device__ __forceinline__ void glm5_mf_dot_row_q2_4096_nt(
    const uint4* __restrict__ row_b2,
    const int4 s_x[][GLM5_MF_HIDDEN / 16],
    const int toks[NT],
    int lane,
    int out_dot[NT]
) {
    // 1024 B = 64 uint4 -> 2 uint4s/lane (128 weights/lane); XOR-swizzled LDS.128 (0 bank conflicts!)
    // Exact q23.rs bit-order: (w >> {0, 2, 16, 18}) & 0x3333u unpacks directly into canonical order!
    int acc[NT];
    #pragma unroll
    for (int c = 0; c < NT; ++c) acc[c] = 0;

    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int v4_idx = lane + k * 32;
        const uint4 cb = row_b2[v4_idx];
        const uint32_t wb[4] = {cb.x, cb.y, cb.z, cb.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t w = wb[u];
            const int q0 = glm5_mf_unpack_q2(w & 0x3333u);
            const int q1 = glm5_mf_unpack_q2((w >> 2) & 0x3333u);
            const int q2 = glm5_mf_unpack_q2((w >> 16) & 0x3333u);
            const int q3 = glm5_mf_unpack_q2((w >> 18) & 0x3333u);
            const int sw_idx = glm5_mf_swizzle_idx4(v4_idx * 4 + u);
            #pragma unroll
            for (int c = 0; c < NT; ++c) {
                const int4 xv = s_x[toks[c]][sw_idx];
                acc[c] = __dp4a(q0, xv.x, acc[c]);
                acc[c] = __dp4a(q1, xv.y, acc[c]);
                acc[c] = __dp4a(q2, xv.z, acc[c]);
                acc[c] = __dp4a(q3, xv.w, acc[c]);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < NT; ++c) {
        out_dot[c] = glm5_mf_warp_sum_i32(acc[c]);
    }
}

__device__ __forceinline__ void glm5_mf_dot_row_q2_4096_dyn(
    const uint4* __restrict__ row_b2,
    const int4 s_x[][GLM5_MF_HIDDEN / 16],
    const int toks[GLM5_MF_MAX_BATCH],
    int ntok,
    int lane,
    int out_dot[GLM5_MF_MAX_BATCH]
) {
    int acc[GLM5_MF_MAX_BATCH];
    #pragma unroll
    for (int c = 0; c < GLM5_MF_MAX_BATCH; ++c) acc[c] = 0;

    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int v4_idx = lane + k * 32;
        const uint4 cb = row_b2[v4_idx];
        const uint32_t wb[4] = {cb.x, cb.y, cb.z, cb.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t w = wb[u];
            const int q0 = glm5_mf_unpack_q2(w & 0x3333u);
            const int q1 = glm5_mf_unpack_q2((w >> 2) & 0x3333u);
            const int q2 = glm5_mf_unpack_q2((w >> 16) & 0x3333u);
            const int q3 = glm5_mf_unpack_q2((w >> 18) & 0x3333u);
            const int sw_idx = glm5_mf_swizzle_idx4(v4_idx * 4 + u);
            for (int c = 0; c < ntok; ++c) {
                const int4 xv = s_x[toks[c]][sw_idx];
                acc[c] = __dp4a(q0, xv.x, acc[c]);
                acc[c] = __dp4a(q1, xv.y, acc[c]);
                acc[c] = __dp4a(q2, xv.z, acc[c]);
                acc[c] = __dp4a(q3, xv.w, acc[c]);
            }
        }
    }
    for (int c = 0; c < ntok; ++c) {
        out_dot[c] = glm5_mf_warp_sum_i32(acc[c]);
    }
}

// ============================================================================
// Zero-I2F Magic-Float Down Accumulate Helpers (8 canonical weights -> float[8])
// ============================================================================

__device__ __forceinline__ void glm5_mf_u8x8_to_f8(uint32_t qa, uint32_t qb, float f[8]) {
    f[0] = __uint_as_float(__byte_perm(qa, GLM5_MF_F32_MAGIC, 0x7650u)) - GLM5_MF_F32_BIAS;
    f[1] = __uint_as_float(__byte_perm(qa, GLM5_MF_F32_MAGIC, 0x7651u)) - GLM5_MF_F32_BIAS;
    f[2] = __uint_as_float(__byte_perm(qa, GLM5_MF_F32_MAGIC, 0x7652u)) - GLM5_MF_F32_BIAS;
    f[3] = __uint_as_float(__byte_perm(qa, GLM5_MF_F32_MAGIC, 0x7653u)) - GLM5_MF_F32_BIAS;
    f[4] = __uint_as_float(__byte_perm(qb, GLM5_MF_F32_MAGIC, 0x7650u)) - GLM5_MF_F32_BIAS;
    f[5] = __uint_as_float(__byte_perm(qb, GLM5_MF_F32_MAGIC, 0x7651u)) - GLM5_MF_F32_BIAS;
    f[6] = __uint_as_float(__byte_perm(qb, GLM5_MF_F32_MAGIC, 0x7652u)) - GLM5_MF_F32_BIAS;
    f[7] = __uint_as_float(__byte_perm(qb, GLM5_MF_F32_MAGIC, 0x7653u)) - GLM5_MF_F32_BIAS;
}

__device__ __forceinline__ void glm5_mf_fma8_u8x8(float c, uint32_t qa, uint32_t qb, float r[8]) {
    float f[8];
    glm5_mf_u8x8_to_f8(qa, qb, f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        r[i] = __fmaf_rn(c, f[i], r[i]);
    }
}

template <int NT>
__device__ __forceinline__ void glm5_mf_fma8_u8x8_nt(
    uint32_t qa,
    uint32_t qb,
    const float gate_b[][GLM5_MF_MOE_INTER],
    int pair_base,
    int j,
    float r[NT][8]
) {
    float f[8];
    glm5_mf_u8x8_to_f8(qa, qb, f);
    #pragma unroll
    for (int c = 0; c < NT; ++c) {
        const float cf = gate_b[pair_base + c][j];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            r[c][i] = __fmaf_rn(cf, f[i], r[c][i]);
        }
    }
}

// ============================================================================
// Parallel Reverse-Scan 256-Bin Sqrt Top-K Helper (256 threads over 2048 scores)
// ============================================================================

struct alignas(16) Glm5MfTopkSmem {
    uint32_t hist[256]; // 1024 B
    int      wsum[8];   //   32 B
    float    wmax[8];   //   32 B
    float    max_val;
    int      cut_bin;
    int      count;
};

__device__ __forceinline__ void glm5_mf_topk_2048_device(
    const float* __restrict__ score_2048,
    int keep_k,
    uint16_t* __restrict__ out_idx,
    int* __restrict__ out_cnt,
    Glm5MfTopkSmem& s
) {
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int eff_k = (keep_k < GLM5_MF_MOE_INTER) ? keep_k : GLM5_MF_MOE_INTER;
    if (eff_k >= GLM5_MF_MOE_INTER) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            out_idx[r * 256 + tid] = (uint16_t)(r * 256 + tid);
        }
        if (tid == 0) *out_cnt = GLM5_MF_MOE_INTER;
        return;
    }

    float my_sc[8];
    float lm = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float v = fmaxf(score_2048[r * 256 + tid], 0.0f);
        my_sc[r] = v;
        lm = fmaxf(lm, v);
    }
    lm = glm5_mf_warp_max_f32(lm);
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
    uint8_t my_bin[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int bi = (int)(sqrtf(fmaxf(my_sc[r] * inv_max, 0.0f)) * 255.0f);
        if (bi > 255) bi = 255;
        if (bi < 0) bi = 0;
        my_bin[r] = (uint8_t)bi;
        const uint32_t peers = __match_any_sync(0xFFFFFFFFu, bi);
        if (lane == (__ffs((int)peers) - 1)) {
            atomicAdd(&s.hist[bi], (uint32_t)__popc(peers));
        }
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
    for (int r = 0; r < 8; ++r) {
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
    for (int r = 0; r < 8; ++r) {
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

// Stage 1: grid=(8, 16) = 128 blocks, block=256 (128 Gate rows/block -> 16 rows/warp)
// Fuses `d_y_rot_out[0..4095]` float4 zeroing in block (0, 0) BEFORE early exit!
__global__ void __launch_bounds__(256, 4)
glm5_mf_gate_b1_split_kernel(
    const int* __restrict__ d_top8_ids,
    const float* __restrict__ d_top8_wts,
    const uint8_t* const* __restrict__ d_vram_q4_ptrs,
    const uint8_t* const* __restrict__ d_vram_q2_ptrs,
    const int* __restrict__ d_x_i8,
    const float* __restrict__ d_x_inv_sc,
    int keep_k,
    Glm5MfScratch* __restrict__ scr,
    float* __restrict__ d_y_rot_out
) {
    __shared__ alignas(16) int4 s_x[1][GLM5_MF_HIDDEN / 16]; // 4096 B

    const int k_slot = (int)blockIdx.x; // 0..7
    const int sp     = (int)blockIdx.y; // 0..15
    const int tid    = (int)threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;

    if (k_slot == 0 && sp == 0) {
        float4* y4 = reinterpret_cast<float4*>(d_y_rot_out);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        y4[tid +   0] = z4;
        y4[tid + 256] = z4;
        y4[tid + 512] = z4;
        y4[tid + 768] = z4;
    }

    const int e = d_top8_ids[k_slot];
    const float w_mul = d_top8_wts[k_slot];
    const uint8_t* ptr = nullptr;
    const int tier = glm5_mf_resolve_expert(e, d_vram_q4_ptrs, d_vram_q2_ptrs, ptr);

    const bool active = (tier != 0 && keep_k > 0 && w_mul != 0.0f);
    if (sp == 0 && tid == 0) {
        scr->b1.tier[k_slot]       = active ? tier : 0;
        scr->b1.w_mul[k_slot]      = w_mul;
        scr->b1.ptr[k_slot]        = ptr;
        scr->b1.active_cnt[k_slot] = 0;
    }
    if (!active) {
        return;
    }

    glm5_mf_load_x_vec_4096(d_x_i8, s_x[0], tid);
    const float x_inv_sc = d_x_inv_sc[0];
    __syncthreads();

    const int row_start = sp * 128;
    const int row_end   = row_start + 128;
    const int tok0[1]   = {0};

    const float* imp     = reinterpret_cast<const float*>(ptr);
    const float* gate_sc = reinterpret_cast<const float*>(ptr + (size_t)GLM5_MF_MOE_INTER * 4u);

    if (tier == 2) {
        const uint8_t* gate_q4 = ptr + GLM5_MF_HDR_BYTES;
        for (int row = row_start + wid; row < row_end; row += 8) {
            const uint4* row_v4 = reinterpret_cast<const uint4*>(gate_q4 + (size_t)row * 2048u);
            int dot[1];
            glm5_mf_dot_row_q4_4096_nt<1>(row_v4, s_x, tok0, lane, dot);
            if (lane == 0) {
                const float gs = glm5_mf_silu_clamped_f((float)dot[0] * (gate_sc[row] * x_inv_sc));
                scr->b1.gate[k_slot][row]  = gs;
                scr->b1.score[k_slot][row] = fabsf(gs) * imp[row];
            }
        }
    } else {
        const uint8_t* gate_b2 = ptr + GLM5_MF_HDR_BYTES;
        for (int row = row_start + wid; row < row_end; row += 8) {
            const uint4* row_b2 = reinterpret_cast<const uint4*>(gate_b2 + (size_t)row * 1024u);
            int dot[1];
            glm5_mf_dot_row_q2_4096_nt<1>(row_b2, s_x, tok0, lane, dot);
            if (lane == 0) {
                const float gs = glm5_mf_silu_clamped_f((float)dot[0] * (gate_sc[row] * x_inv_sc));
                scr->b1.gate[k_slot][row]  = gs;
                scr->b1.score[k_slot][row] = fabsf(gs) * imp[row];
            }
        }
    }
}

// Stage 2: grid=8, block=256
__global__ void __launch_bounds__(256, 6)
glm5_mf_topk_b1_kernel(
    int keep_k,
    Glm5MfScratch* __restrict__ scr
) {
    __shared__ Glm5MfTopkSmem s_topk;

    const int k_slot = (int)blockIdx.x;
    if (scr->b1.tier[k_slot] == 0 || keep_k <= 0) {
        return;
    }
    glm5_mf_topk_2048_device(
        scr->b1.score[k_slot],
        keep_k,
        scr->b1.active_idx[k_slot],
        &scr->b1.active_cnt[k_slot],
        s_topk
    );
}

// Stage 3: grid=(8, 8) = 64 blocks, block=256 (Sparse Up -> compact `scr->b1.coeff[k_slot][slot]`)
__global__ void __launch_bounds__(256, 4)
glm5_mf_up_b1_split_kernel(
    const int* __restrict__ d_x_i8,
    const float* __restrict__ d_x_inv_sc,
    Glm5MfScratch* __restrict__ scr
) {
    __shared__ alignas(16) int4 s_x[1][GLM5_MF_HIDDEN / 16]; // 4096 B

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

    glm5_mf_load_x_vec_4096(d_x_i8, s_x[0], tid);
    const float x_inv_sc = d_x_inv_sc[0];
    const float w_mul    = scr->b1.w_mul[k_slot];
    const uint8_t* ptr   = scr->b1.ptr[k_slot];
    __syncthreads();

    const int tok0[1] = {0};
    const float* up_sc = reinterpret_cast<const float*>(ptr + (size_t)GLM5_MF_MOE_INTER * 8u);
    const float* dn_sc = reinterpret_cast<const float*>(ptr + (size_t)GLM5_MF_MOE_INTER * 12u);

    if (tier == 2) {
        for (int slot = start + wid; slot < end; slot += 8) {
            const int j = (int)scr->b1.active_idx[k_slot][slot];
            const uint4* up_v4 = reinterpret_cast<const uint4*>(
                ptr + GLM5_MF_Q4_NEURONS_OFF + ((size_t)j << 12)
            );
            int dot[1];
            glm5_mf_dot_row_q4_4096_nt<1>(up_v4, s_x, tok0, lane, dot);
            if (lane == 0) {
                const float uval = glm5_mf_clamp_up_f((float)dot[0] * (up_sc[j] * x_inv_sc));
                scr->b1.coeff[k_slot][slot] = scr->b1.gate[k_slot][j] * uval * dn_sc[j] * w_mul;
            }
        }
    } else {
        for (int slot = start + wid; slot < end; slot += 8) {
            const int j = (int)scr->b1.active_idx[k_slot][slot];
            const uint4* up_b2 = reinterpret_cast<const uint4*>(
                ptr + GLM5_MF_B2_NEURONS_OFF + ((size_t)j << 11)
            );
            int dot[1];
            glm5_mf_dot_row_q2_4096_nt<1>(up_b2, s_x, tok0, lane, dot);
            if (lane == 0) {
                const float uval = glm5_mf_clamp_up_f((float)dot[0] * (up_sc[j] * x_inv_sc));
                scr->b1.coeff[k_slot][slot] = scr->b1.gate[k_slot][j] * uval * dn_sc[j] * w_mul;
            }
        }
    }
}

// Fused full-width (keep_k >= 2048) Gate+Up -> coeff for Path A (B = 1):
// grid=(8, 16) = 128 blocks, block=256 (128 neurons/block -> 16 neurons/warp).
// Loads `s_x[0]` ONCE, fuses `d_y_rot_out` float4 zeroing in block (0, 0),
// and skips `score`/`active_idx` writes + `topk_b1` + `up_b1` kernel launches!
__global__ void __launch_bounds__(256, 4)
glm5_mf_gate_up_b1_full_kernel(
    const int* __restrict__ d_top8_ids,
    const float* __restrict__ d_top8_wts,
    const uint8_t* const* __restrict__ d_vram_q4_ptrs,
    const uint8_t* const* __restrict__ d_vram_q2_ptrs,
    const int* __restrict__ d_x_i8,
    const float* __restrict__ d_x_inv_sc,
    Glm5MfScratch* __restrict__ scr,
    float* __restrict__ d_y_rot_out
) {
    __shared__ alignas(16) int4 s_x[1][GLM5_MF_HIDDEN / 16]; // 4096 B

    const int k_slot = (int)blockIdx.x; // 0..7
    const int sp     = (int)blockIdx.y; // 0..15
    const int tid    = (int)threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;

    if (k_slot == 0 && sp == 0) {
        float4* y4 = reinterpret_cast<float4*>(d_y_rot_out);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        y4[tid +   0] = z4;
        y4[tid + 256] = z4;
        y4[tid + 512] = z4;
        y4[tid + 768] = z4;
    }

    const int e = d_top8_ids[k_slot];
    const float w_mul = d_top8_wts[k_slot];
    const uint8_t* ptr = nullptr;
    const int tier = glm5_mf_resolve_expert(e, d_vram_q4_ptrs, d_vram_q2_ptrs, ptr);

    const bool active = (tier != 0 && w_mul != 0.0f);
    if (sp == 0 && tid == 0) {
        scr->b1.tier[k_slot]       = active ? tier : 0;
        scr->b1.w_mul[k_slot]      = w_mul;
        scr->b1.ptr[k_slot]        = ptr;
        scr->b1.active_cnt[k_slot] = active ? GLM5_MF_MOE_INTER : 0;
    }
    if (!active) {
        return;
    }

    glm5_mf_load_x_vec_4096(d_x_i8, s_x[0], tid);
    const float x_inv_sc = d_x_inv_sc[0];
    __syncthreads();

    const int row_start = sp * 128;
    const int row_end   = row_start + 128;
    const int tok0[1]   = {0};

    const float* gate_sc = reinterpret_cast<const float*>(ptr + (size_t)GLM5_MF_MOE_INTER * 4u);
    const float* up_sc   = reinterpret_cast<const float*>(ptr + (size_t)GLM5_MF_MOE_INTER * 8u);
    const float* dn_sc   = reinterpret_cast<const float*>(ptr + (size_t)GLM5_MF_MOE_INTER * 12u);

    if (tier == 2) {
        const uint8_t* gate_q4 = ptr + GLM5_MF_HDR_BYTES;
        for (int row = row_start + wid; row < row_end; row += 8) {
            const uint4* g_v4 = reinterpret_cast<const uint4*>(gate_q4 + (size_t)row * 2048u);
            int g_dot[1];
            glm5_mf_dot_row_q4_4096_nt<1>(g_v4, s_x, tok0, lane, g_dot);
            const uint4* u_v4 = reinterpret_cast<const uint4*>(
                ptr + GLM5_MF_Q4_NEURONS_OFF + ((size_t)row << 12)
            );
            int u_dot[1];
            glm5_mf_dot_row_q4_4096_nt<1>(u_v4, s_x, tok0, lane, u_dot);
            if (lane == 0) {
                const float gs   = glm5_mf_silu_clamped_f((float)g_dot[0] * (gate_sc[row] * x_inv_sc));
                const float uval = glm5_mf_clamp_up_f((float)u_dot[0] * (up_sc[row] * x_inv_sc));
                scr->b1.coeff[k_slot][row] = gs * uval * dn_sc[row] * w_mul;
            }
        }
    } else {
        const uint8_t* gate_b2 = ptr + GLM5_MF_HDR_BYTES;
        for (int row = row_start + wid; row < row_end; row += 8) {
            const uint4* g_b2 = reinterpret_cast<const uint4*>(gate_b2 + (size_t)row * 1024u);
            int g_dot[1];
            glm5_mf_dot_row_q2_4096_nt<1>(g_b2, s_x, tok0, lane, g_dot);
            const uint4* u_b2 = reinterpret_cast<const uint4*>(
                ptr + GLM5_MF_B2_NEURONS_OFF + ((size_t)row << 11)
            );
            int u_dot[1];
            glm5_mf_dot_row_q2_4096_nt<1>(u_b2, s_x, tok0, lane, u_dot);
            if (lane == 0) {
                const float gs   = glm5_mf_silu_clamped_f((float)g_dot[0] * (gate_sc[row] * x_inv_sc));
                const float uval = glm5_mf_clamp_up_f((float)u_dot[0] * (up_sc[row] * x_inv_sc));
                scr->b1.coeff[k_slot][row] = gs * uval * dn_sc[row] * w_mul;
            }
        }
    }
}

// Stage 4: grid=(8, 16) = 128 blocks, block=256 (16 output tiles x 256 floats = 4096 floats!)
template <bool FULL_WIDTH = false>
__global__ void __launch_bounds__(256, 4)
glm5_mf_down_b1_otile16_kernel(
    const Glm5MfScratch* __restrict__ scr,
    float* __restrict__ d_y_rot_out
) {
    __shared__ alignas(16) float s_red[8][256]; // 8 KB

    const int k_slot = (int)blockIdx.x; // 0..7
    const int tile   = (int)blockIdx.y; // 0..15 -> outputs [tile*256 .. tile*256+255]
    const int tid    = (int)threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;

    const int tier = scr->b1.tier[k_slot];
    if (tier == 0) return;

    const int cnt = FULL_WIDTH ? GLM5_MF_MOE_INTER : scr->b1.active_cnt[k_slot];
    if (!FULL_WIDTH && cnt <= 0) return;

    const uint8_t*  ptr    = scr->b1.ptr[k_slot];
    const uint16_t* e_idx  = scr->b1.active_idx[k_slot];
    const float*    e_coef = scr->b1.coeff[k_slot];

    float r[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = 0.0f;

    const int col = tile * 32 + lane; // 0..511 (128B Q4 / 64B Q2 per warp!)

    if (tier == 2) {
        const uint8_t* dn_base = ptr + GLM5_MF_Q4_NEURONS_OFF + 2048u;
        #pragma unroll 2
        for (int s = wid; s < cnt; s += 8) {
            const int j = FULL_WIDTH ? s : (int)e_idx[s];
            const float c = e_coef[s];
            const uint32_t w = reinterpret_cast<const uint32_t*>(dn_base + ((size_t)j << 12))[col];
            const uint32_t qa = glm5_mf_unpack_q4_u8(w & 0xFFFFu);
            const uint32_t qb = glm5_mf_unpack_q4_u8(w >> 16);
            glm5_mf_fma8_u8x8(c, qa, qb, r);
        }
    } else {
        // Exact q23.rs symmetric 16-bit chunk: uint16_t[col] -> 8 canonical floats [col*8 .. col*8+7]!
        const uint8_t* dn_b2_base = ptr + GLM5_MF_B2_NEURONS_OFF + 1024u;
        #pragma unroll 2
        for (int s = wid; s < cnt; s += 8) {
            const int j = FULL_WIDTH ? s : (int)e_idx[s];
            const float c = e_coef[s];
            const uint32_t wh = (uint32_t)reinterpret_cast<const uint16_t*>(dn_b2_base + ((size_t)j << 11))[col];
            const uint32_t qa = glm5_mf_unpack_q2_u8(wh & 0x3333u);
            const uint32_t qb = glm5_mf_unpack_q2_u8((wh >> 2) & 0x3333u);
            glm5_mf_fma8_u8x8(c, qa, qb, r);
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
    atomicAdd(&d_y_rot_out[tile * 256 + tid], sum);
}

// ============================================================================
// PATH B (B = 2..8): 64-Slot Dedup + Dynamic Work-Stealing + NT-Token Reuse
// ============================================================================

// Stage 0: grid=1, block=256 (100% CUDA-Graph-capturable, handles up to 64 slots = B*8!)
__global__ void __launch_bounds__(256, 1)
glm5_mf_dedup_b_kernel(
    const int* __restrict__ d_top8_ids,
    const float* __restrict__ d_top8_wts,
    const uint8_t* const* __restrict__ d_vram_q4_ptrs,
    const uint8_t* const* __restrict__ d_vram_q2_ptrs,
    int keep_k,
    int batch,
    Glm5MfScratch* __restrict__ scr,
    float* __restrict__ d_y_rot_out
) {
    __shared__ int            s_e[GLM5_MF_MAX_UNIQUE];
    __shared__ float          s_w[GLM5_MF_MAX_UNIQUE];
    __shared__ int            s_tier[GLM5_MF_MAX_UNIQUE];
    __shared__ const uint8_t* s_ptr[GLM5_MF_MAX_UNIQUE];
    __shared__ uint8_t        s_active[GLM5_MF_MAX_UNIQUE];
    __shared__ uint8_t        s_is_leader[GLM5_MF_MAX_UNIQUE];
    __shared__ uint8_t        s_leader_nt[GLM5_MF_MAX_UNIQUE];
    __shared__ int            s_u_idx[GLM5_MF_MAX_UNIQUE];
    __shared__ int            s_pair_off[GLM5_MF_MAX_UNIQUE];
    __shared__ int            s_u_count;

    const int tid     = (int)threadIdx.x;
    const int n_slots = batch * GLM5_MF_TOP_K; // 16..64

    // 1. Zero `d_y_rot_out[0 .. batch * 4096)` via float4 across all 256 threads
    float4* y4 = reinterpret_cast<float4*>(d_y_rot_out);
    const int n_f4 = batch * (GLM5_MF_HIDDEN / 4);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int idx = tid; idx < n_f4; idx += 256) {
        y4[idx] = z4;
    }

    // 2. Resolve all <= 64 slots in parallel
    if (tid < GLM5_MF_MAX_UNIQUE) {
        const bool in_range = (tid < n_slots);
        const int e   = in_range ? d_top8_ids[tid] : -1;
        const float w = in_range ? d_top8_wts[tid] : 0.0f;
        const uint8_t* ptr = nullptr;
        const int tier = in_range
            ? glm5_mf_resolve_expert(e, d_vram_q4_ptrs, d_vram_q2_ptrs, ptr)
            : 0;
        s_e[tid]         = e;
        s_w[tid]         = w;
        s_tier[tid]      = tier;
        s_ptr[tid]       = ptr;
        s_active[tid]    = (in_range && keep_k > 0 && tier > 0 && w != 0.0f) ? 1u : 0u;
        s_is_leader[tid] = 0u;
        s_leader_nt[tid] = 0u;
    }
    __syncthreads();

    // 3. Identify unique active experts & aggregate per-token weights in registers
    int my_nt = 0;
    uint8_t my_toks[GLM5_MF_MAX_BATCH];
    float   my_cwts[GLM5_MF_MAX_BATCH];
    bool    is_leader = false;

    if (tid < n_slots && s_active[tid] != 0u) {
        const int my_e = s_e[tid];
        is_leader = true;
        float tw[GLM5_MF_MAX_BATCH];
        #pragma unroll
        for (int t = 0; t < GLM5_MF_MAX_BATCH; ++t) tw[t] = 0.0f;

        for (int k = 0; k < n_slots; ++k) {
            if (s_active[k] != 0u && s_e[k] == my_e) {
                if (k < tid) {
                    is_leader = false;
                    break;
                }
                tw[k >> 3] += s_w[k];
            }
        }
        if (is_leader) {
            #pragma unroll
            for (int t = 0; t < GLM5_MF_MAX_BATCH; ++t) {
                if (t < batch && tw[t] != 0.0f) {
                    my_toks[my_nt] = (uint8_t)t;
                    my_cwts[my_nt] = tw[t];
                    ++my_nt;
                }
            }
            if (my_nt > 0) {
                s_is_leader[tid] = 1u;
                s_leader_nt[tid] = (uint8_t)my_nt;
            } else {
                is_leader = false;
            }
        }
    }
    __syncthreads();

    // 4. Compact prefix sums for `u` index and `u_pair_off[u]` (`sum my_nt <= 64`)
    if (tid == 0) {
        int u_cnt = 0;
        int p_off = 0;
        for (int k = 0; k < n_slots; ++k) {
            if (s_is_leader[k] != 0u) {
                s_u_idx[k]    = u_cnt;
                s_pair_off[k] = p_off;
                ++u_cnt;
                p_off += (int)s_leader_nt[k];
            }
        }
        s_u_count        = u_cnt;
        scr->b.u_count   = u_cnt;
        scr->b.work_gate = 0;
        scr->b.work_up   = 0;
        scr->b.work_down = 0;
    }
    __syncthreads();

    if (tid < GLM5_MF_MAX_UNIQUE) {
        scr->b.active_cnt[tid] = 0;
        if (tid >= s_u_count) {
            scr->b.u_tier[tid]     = 0;
            scr->b.u_ntok[tid]     = 0u;
            scr->b.u_pair_off[tid] = 0;
        }
        if (is_leader) {
            const int u    = s_u_idx[tid];
            const int poff = s_pair_off[tid];
            scr->b.u_eid[u]      = s_e[tid];
            scr->b.u_tier[u]     = s_tier[tid];
            scr->b.u_ptr[u]      = s_ptr[tid];
            scr->b.u_ntok[u]     = (uint8_t)my_nt;
            scr->b.u_pair_off[u] = poff;
            for (int c = 0; c < my_nt; ++c) {
                scr->b.u_toks[u][c] = my_toks[c];
                scr->b.u_cwts[u][c] = my_cwts[c];
            }
        }
    }
}

// Branch-free Gate body specialized on active token count `NT` (`1..4`)
template <int NT>
__device__ __forceinline__ void glm5_mf_gate_dedup_nt(
    int sp,
    int tier,
    int pair_off,
    const uint8_t* __restrict__ ptr,
    const int4 s_x[][GLM5_MF_HIDDEN / 16],
    const int toks[NT],
    const float x_inv[NT],
    Glm5MfScratch* __restrict__ scr
) {
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row_start = sp * 128;
    const int row_end   = row_start + 128;

    const float* imp     = reinterpret_cast<const float*>(ptr);
    const float* gate_sc = reinterpret_cast<const float*>(ptr + (size_t)GLM5_MF_MOE_INTER * 4u);

    if (tier == 2) {
        const uint8_t* gate_q4 = ptr + GLM5_MF_HDR_BYTES;
        for (int row = row_start + wid; row < row_end; row += 8) {
            const uint4* row_v4 = reinterpret_cast<const uint4*>(gate_q4 + (size_t)row * 2048u);
            int dots[NT];
            glm5_mf_dot_row_q4_4096_nt<NT>(row_v4, s_x, toks, lane, dots);
            if (lane == 0) {
                const float gsc   = gate_sc[row];
                const float imp_r = imp[row];
                #pragma unroll
                for (int c = 0; c < NT; ++c) {
                    const float gs = glm5_mf_silu_clamped_f((float)dots[c] * (gsc * x_inv[c]));
                    scr->b.gate_b[pair_off + c][row]  = gs;
                    scr->b.score_b[pair_off + c][row] = fabsf(gs) * imp_r;
                }
            }
        }
    } else {
        const uint8_t* gate_b2 = ptr + GLM5_MF_HDR_BYTES;
        for (int row = row_start + wid; row < row_end; row += 8) {
            const uint4* row_b2 = reinterpret_cast<const uint4*>(gate_b2 + (size_t)row * 1024u);
            int dots[NT];
            glm5_mf_dot_row_q2_4096_nt<NT>(row_b2, s_x, toks, lane, dots);
            if (lane == 0) {
                const float gsc   = gate_sc[row];
                const float imp_r = imp[row];
                #pragma unroll
                for (int c = 0; c < NT; ++c) {
                    const float gs = glm5_mf_silu_clamped_f((float)dots[c] * (gsc * x_inv[c]));
                    scr->b.gate_b[pair_off + c][row]  = gs;
                    scr->b.score_b[pair_off + c][row] = fabsf(gs) * imp_r;
                }
            }
        }
    }
}

// Single-pass Gate body for rare hot experts shared by 5..8 tokens in the same batch
__device__ __forceinline__ void glm5_mf_gate_dedup_5to8(
    int sp,
    int tier,
    int pair_off,
    int ntok,
    const uint8_t* __restrict__ ptr,
    const int4 s_x[][GLM5_MF_HIDDEN / 16],
    const int toks[GLM5_MF_MAX_BATCH],
    const float x_inv[GLM5_MF_MAX_BATCH],
    Glm5MfScratch* __restrict__ scr
) {
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row_start = sp * 128;
    const int row_end   = row_start + 128;

    const float* imp     = reinterpret_cast<const float*>(ptr);
    const float* gate_sc = reinterpret_cast<const float*>(ptr + (size_t)GLM5_MF_MOE_INTER * 4u);

    if (tier == 2) {
        const uint8_t* gate_q4 = ptr + GLM5_MF_HDR_BYTES;
        for (int row = row_start + wid; row < row_end; row += 8) {
            const uint4* row_v4 = reinterpret_cast<const uint4*>(gate_q4 + (size_t)row * 2048u);
            int dots[GLM5_MF_MAX_BATCH];
            glm5_mf_dot_row_q4_4096_dyn(row_v4, s_x, toks, ntok, lane, dots);
            if (lane == 0) {
                const float gsc   = gate_sc[row];
                const float imp_r = imp[row];
                for (int c = 0; c < ntok; ++c) {
                    const float gs = glm5_mf_silu_clamped_f((float)dots[c] * (gsc * x_inv[c]));
                    scr->b.gate_b[pair_off + c][row]  = gs;
                    scr->b.score_b[pair_off + c][row] = fabsf(gs) * imp_r;
                }
            }
        }
    } else {
        const uint8_t* gate_b2 = ptr + GLM5_MF_HDR_BYTES;
        for (int row = row_start + wid; row < row_end; row += 8) {
            const uint4* row_b2 = reinterpret_cast<const uint4*>(gate_b2 + (size_t)row * 1024u);
            int dots[GLM5_MF_MAX_BATCH];
            glm5_mf_dot_row_q2_4096_dyn(row_b2, s_x, toks, ntok, lane, dots);
            if (lane == 0) {
                const float gsc   = gate_sc[row];
                const float imp_r = imp[row];
                for (int c = 0; c < ntok; ++c) {
                    const float gs = glm5_mf_silu_clamped_f((float)dots[c] * (gsc * x_inv[c]));
                    scr->b.gate_b[pair_off + c][row]  = gs;
                    scr->b.score_b[pair_off + c][row] = fabsf(gs) * imp_r;
                }
            }
        }
    }
}

// Stage 1: Persistent work-stealing over `u_count * 16` Gate tiles (128 rows/tile)
template <int B>
__global__ void __launch_bounds__(256, (B <= 4) ? 3 : 2)
glm5_mf_gate_dedup_kernel(
    const int* __restrict__ d_x_i8,
    const float* __restrict__ d_x_inv_sc,
    Glm5MfScratch* __restrict__ scr
) {
    __shared__ alignas(16) int4  s_x[B][GLM5_MF_HIDDEN / 16]; // B * 4 KB (8..32 KB)
    __shared__ alignas(16) float s_x_inv[B];
    __shared__ int               s_work;

    const int total_work = scr->b.u_count * 16;
    const int tid = (int)threadIdx.x;
    if ((int)blockIdx.x >= total_work) return;

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        glm5_mf_load_x_vec_4096(d_x_i8 + (size_t)t * (GLM5_MF_HIDDEN / 4), s_x[t], tid);
    }
    if (tid < B) s_x_inv[tid] = d_x_inv_sc[tid];
    __syncthreads();

    int work = (int)blockIdx.x;
    while (work < total_work) {
        const int u  = work >> 4;
        const int sp = work & 15;

        const int tier     = scr->b.u_tier[u];
        const int ntok     = (int)scr->b.u_ntok[u];
        const int pair_off = scr->b.u_pair_off[u];
        if (tier != 0 && ntok > 0) {
            const uint8_t* ptr = scr->b.u_ptr[u];
            if (ntok == 1) {
                const int toks[1]    = {(int)scr->b.u_toks[u][0]};
                const float x_inv[1] = {s_x_inv[toks[0]]};
                glm5_mf_gate_dedup_nt<1>(sp, tier, pair_off, ptr, s_x, toks, x_inv, scr);
            } else if (ntok == 2) {
                const int toks[2]    = {(int)scr->b.u_toks[u][0], (int)scr->b.u_toks[u][1]};
                const float x_inv[2] = {s_x_inv[toks[0]], s_x_inv[toks[1]]};
                glm5_mf_gate_dedup_nt<2>(sp, tier, pair_off, ptr, s_x, toks, x_inv, scr);
            } else if constexpr (B >= 3) {
                if (ntok == 3) {
                    const int toks[3] = {
                        (int)scr->b.u_toks[u][0], (int)scr->b.u_toks[u][1], (int)scr->b.u_toks[u][2]
                    };
                    const float x_inv[3] = {s_x_inv[toks[0]], s_x_inv[toks[1]], s_x_inv[toks[2]]};
                    glm5_mf_gate_dedup_nt<3>(sp, tier, pair_off, ptr, s_x, toks, x_inv, scr);
                } else if constexpr (B >= 4) {
                    if (ntok == 4) {
                        const int toks[4] = {
                            (int)scr->b.u_toks[u][0], (int)scr->b.u_toks[u][1],
                            (int)scr->b.u_toks[u][2], (int)scr->b.u_toks[u][3]
                        };
                        const float x_inv[4] = {
                            s_x_inv[toks[0]], s_x_inv[toks[1]], s_x_inv[toks[2]], s_x_inv[toks[3]]
                        };
                        glm5_mf_gate_dedup_nt<4>(sp, tier, pair_off, ptr, s_x, toks, x_inv, scr);
                    } else if constexpr (B >= 5) {
                        int toks[GLM5_MF_MAX_BATCH];
                        float x_inv[GLM5_MF_MAX_BATCH];
                        for (int c = 0; c < ntok; ++c) {
                            toks[c]  = (int)scr->b.u_toks[u][c];
                            x_inv[c] = s_x_inv[toks[c]];
                        }
                        glm5_mf_gate_dedup_5to8(sp, tier, pair_off, ntok, ptr, s_x, toks, x_inv, scr);
                    }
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

// Stage 2: grid=8*B, block=256 (Exact per-token Top-K union + per-neuron bitmask)
// SMEM: 1104 B (s_topk) + 2048 B (s_mask) + 4096 B (s_tmp_idx) + 4 B (s_tmp_cnt) = 7252 B
// -> 6 blocks/SM = 43.5 KB <= 48 KB SMEM (keeps full 100% occupancy on SM 8.9!)
__global__ void __launch_bounds__(256, 6)
glm5_mf_topk_dedup_kernel(
    int keep_k,
    Glm5MfScratch* __restrict__ scr
) {
    __shared__ Glm5MfTopkSmem s_topk;
    __shared__ uint8_t        s_mask[GLM5_MF_MOE_INTER];
    __shared__ uint16_t       s_tmp_idx[GLM5_MF_MOE_INTER];
    __shared__ int            s_tmp_cnt;

    const int u = (int)blockIdx.x;
    if (u >= scr->b.u_count || scr->b.u_tier[u] == 0 || keep_k <= 0) {
        return;
    }

    const int ntok     = (int)scr->b.u_ntok[u];
    const int pair_off = scr->b.u_pair_off[u];
    if (ntok <= 0) {
        return;
    }

    // Fast path: single-token expert or full-width (keep_k >= 2048) -> zero overhead!
    if (ntok == 1 || keep_k >= GLM5_MF_MOE_INTER) {
        glm5_mf_topk_2048_device(
            scr->b.score_b[pair_off],
            keep_k,
            scr->b.active_idx_b[u],
            &scr->b.active_cnt[u],
            s_topk
        );
        return;
    }

    // Shared expert (ntok in 2..8, keep_k < 2048): exact per-token Top-keep_k union!
    // Each token keeps its EXACT B=1 neuron set; Stage 3/4 load each union weight ONCE.
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_mask[r * 256 + tid] = 0u;
    }
    __syncthreads();

    for (int c = 0; c < ntok; ++c) {
        glm5_mf_topk_2048_device(
            scr->b.score_b[pair_off + c],
            keep_k,
            s_tmp_idx,
            &s_tmp_cnt,
            s_topk
        );
        __syncthreads();
        const int k_cnt   = s_tmp_cnt;
        const uint8_t bit = (uint8_t)(1u << c);
        for (int i = tid; i < k_cnt; i += 256) {
            s_mask[s_tmp_idx[i]] |= bit;
        }
        __syncthreads();
    }

    // Zero non-selected gate_b entries for neurons in the union (100% coalesced L2 writes)
    const uint8_t all_mask = (uint8_t)((1u << ntok) - 1u);
    for (int j = tid; j < GLM5_MF_MOE_INTER; j += 256) {
        const uint8_t m = s_mask[j];
        if (m != 0u && m != all_mask) {
            for (int c = 0; c < ntok; ++c) {
                if ((m & (1u << c)) == 0u) {
                    scr->b.gate_b[pair_off + c][j] = 0.0f;
                }
            }
        }
    }

    // Compact union indices in ascending order into active_idx_b[u][0..union_cnt-1]
    const int base_j = tid * 8;
    int my_cnt = 0;
    uint8_t my_bits = 0u;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (s_mask[base_j + r] != 0u) {
            my_bits |= (uint8_t)(1u << r);
            ++my_cnt;
        }
    }

    int v = my_cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += n;
    }
    if (lane == 31) s_topk.wsum[wid] = v;
    __syncthreads();

    if (wid == 0) {
        int ws = (lane < 8) ? s_topk.wsum[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int n = __shfl_up_sync(0xFFFFFFFFu, ws, off);
            if (lane >= off) ws += n;
        }
        if (lane < 8) s_topk.wsum[lane] = ws;
    }
    __syncthreads();

    const int prev_warp = (wid > 0) ? s_topk.wsum[wid - 1] : 0;
    int out_pos = prev_warp + v - my_cnt;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if ((my_bits & (1u << r)) != 0u) {
            scr->b.active_idx_b[u][out_pos++] = (uint16_t)(base_j + r);
        }
    }
    if (tid == 255) {
        scr->b.active_cnt[u] = prev_warp + v;
    }
}

// Branch-free Up body specialized on active token count `NT` (`1..4`)
// Overwrites `scr->b.gate_b[pair_off + c][j]` in-place with `coeff` (distinct active `j`).
template <int NT>
__device__ __forceinline__ void glm5_mf_up_dedup_nt(
    int u,
    int start,
    int end,
    int tier,
    int pair_off,
    const uint8_t* __restrict__ ptr,
    const int4 s_x[][GLM5_MF_HIDDEN / 16],
    const int toks[NT],
    const float x_inv[NT],
    const float w_mul[NT],
    Glm5MfScratch* __restrict__ scr
) {
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* up_sc = reinterpret_cast<const float*>(ptr + (size_t)GLM5_MF_MOE_INTER * 8u);
    const float* dn_sc = reinterpret_cast<const float*>(ptr + (size_t)GLM5_MF_MOE_INTER * 12u);

    if (tier == 2) {
        for (int slot = start + wid; slot < end; slot += 8) {
            const int j = (int)scr->b.active_idx_b[u][slot];
            const uint4* up_v4 = reinterpret_cast<const uint4*>(
                ptr + GLM5_MF_Q4_NEURONS_OFF + ((size_t)j << 12)
            );
            int dots[NT];
            glm5_mf_dot_row_q4_4096_nt<NT>(up_v4, s_x, toks, lane, dots);
            if (lane == 0) {
                const float usc = up_sc[j];
                const float dsc = dn_sc[j];
                #pragma unroll
                for (int c = 0; c < NT; ++c) {
                    const float uval = glm5_mf_clamp_up_f((float)dots[c] * (usc * x_inv[c]));
                    scr->b.gate_b[pair_off + c][j] = scr->b.gate_b[pair_off + c][j] * uval * dsc * w_mul[c];
                }
            }
        }
    } else {
        for (int slot = start + wid; slot < end; slot += 8) {
            const int j = (int)scr->b.active_idx_b[u][slot];
            const uint4* up_b2 = reinterpret_cast<const uint4*>(
                ptr + GLM5_MF_B2_NEURONS_OFF + ((size_t)j << 11)
            );
            int dots[NT];
            glm5_mf_dot_row_q2_4096_nt<NT>(up_b2, s_x, toks, lane, dots);
            if (lane == 0) {
                const float usc = up_sc[j];
                const float dsc = dn_sc[j];
                #pragma unroll
                for (int c = 0; c < NT; ++c) {
                    const float uval = glm5_mf_clamp_up_f((float)dots[c] * (usc * x_inv[c]));
                    scr->b.gate_b[pair_off + c][j] = scr->b.gate_b[pair_off + c][j] * uval * dsc * w_mul[c];
                }
            }
        }
    }
}

__device__ __forceinline__ void glm5_mf_up_dedup_5to8(
    int u,
    int start,
    int end,
    int tier,
    int pair_off,
    int ntok,
    const uint8_t* __restrict__ ptr,
    const int4 s_x[][GLM5_MF_HIDDEN / 16],
    const int toks[GLM5_MF_MAX_BATCH],
    const float x_inv[GLM5_MF_MAX_BATCH],
    const float w_mul[GLM5_MF_MAX_BATCH],
    Glm5MfScratch* __restrict__ scr
) {
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* up_sc = reinterpret_cast<const float*>(ptr + (size_t)GLM5_MF_MOE_INTER * 8u);
    const float* dn_sc = reinterpret_cast<const float*>(ptr + (size_t)GLM5_MF_MOE_INTER * 12u);

    if (tier == 2) {
        for (int slot = start + wid; slot < end; slot += 8) {
            const int j = (int)scr->b.active_idx_b[u][slot];
            const uint4* up_v4 = reinterpret_cast<const uint4*>(
                ptr + GLM5_MF_Q4_NEURONS_OFF + ((size_t)j << 12)
            );
            int dots[GLM5_MF_MAX_BATCH];
            glm5_mf_dot_row_q4_4096_dyn(up_v4, s_x, toks, ntok, lane, dots);
            if (lane == 0) {
                const float usc = up_sc[j];
                const float dsc = dn_sc[j];
                for (int c = 0; c < ntok; ++c) {
                    const float uval = glm5_mf_clamp_up_f((float)dots[c] * (usc * x_inv[c]));
                    scr->b.gate_b[pair_off + c][j] = scr->b.gate_b[pair_off + c][j] * uval * dsc * w_mul[c];
                }
            }
        }
    } else {
        for (int slot = start + wid; slot < end; slot += 8) {
            const int j = (int)scr->b.active_idx_b[u][slot];
            const uint4* up_b2 = reinterpret_cast<const uint4*>(
                ptr + GLM5_MF_B2_NEURONS_OFF + ((size_t)j << 11)
            );
            int dots[GLM5_MF_MAX_BATCH];
            glm5_mf_dot_row_q2_4096_dyn(up_b2, s_x, toks, ntok, lane, dots);
            if (lane == 0) {
                const float usc = up_sc[j];
                const float dsc = dn_sc[j];
                for (int c = 0; c < ntok; ++c) {
                    const float uval = glm5_mf_clamp_up_f((float)dots[c] * (usc * x_inv[c]));
                    scr->b.gate_b[pair_off + c][j] = scr->b.gate_b[pair_off + c][j] * uval * dsc * w_mul[c];
                }
            }
        }
    }
}

// Stage 3: Persistent work-stealing over `u_count * 8` Sparse Up tiles
template <int B>
__global__ void __launch_bounds__(256, (B <= 4) ? 3 : 2)
glm5_mf_up_dedup_kernel(
    const int* __restrict__ d_x_i8,
    const float* __restrict__ d_x_inv_sc,
    Glm5MfScratch* __restrict__ scr
) {
    __shared__ alignas(16) int4  s_x[B][GLM5_MF_HIDDEN / 16];
    __shared__ alignas(16) float s_x_inv[B];
    __shared__ int               s_work;

    const int total_work = scr->b.u_count * 8;
    const int tid = (int)threadIdx.x;
    if ((int)blockIdx.x >= total_work) return;

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        glm5_mf_load_x_vec_4096(d_x_i8 + (size_t)t * (GLM5_MF_HIDDEN / 4), s_x[t], tid);
    }
    if (tid < B) s_x_inv[tid] = d_x_inv_sc[tid];
    __syncthreads();

    int work = (int)blockIdx.x;
    while (work < total_work) {
        const int u  = work >> 3;
        const int sp = work & 7;

        const int tier     = scr->b.u_tier[u];
        const int ntok     = (int)scr->b.u_ntok[u];
        const int pair_off = scr->b.u_pair_off[u];
        const int cnt      = (tier != 0 && ntok > 0) ? scr->b.active_cnt[u] : 0;
        const int start    = (cnt * sp) >> 3;
        const int end      = (cnt * (sp + 1)) >> 3;

        if (start < end) {
            const uint8_t* ptr = scr->b.u_ptr[u];
            if (ntok == 1) {
                const int toks[1]    = {(int)scr->b.u_toks[u][0]};
                const float x_inv[1] = {s_x_inv[toks[0]]};
                const float w_mul[1] = {scr->b.u_cwts[u][0]};
                glm5_mf_up_dedup_nt<1>(u, start, end, tier, pair_off, ptr, s_x, toks, x_inv, w_mul, scr);
            } else if (ntok == 2) {
                const int toks[2]    = {(int)scr->b.u_toks[u][0], (int)scr->b.u_toks[u][1]};
                const float x_inv[2] = {s_x_inv[toks[0]], s_x_inv[toks[1]]};
                const float w_mul[2] = {scr->b.u_cwts[u][0], scr->b.u_cwts[u][1]};
                glm5_mf_up_dedup_nt<2>(u, start, end, tier, pair_off, ptr, s_x, toks, x_inv, w_mul, scr);
            } else if constexpr (B >= 3) {
                if (ntok == 3) {
                    const int toks[3] = {
                        (int)scr->b.u_toks[u][0], (int)scr->b.u_toks[u][1], (int)scr->b.u_toks[u][2]
                    };
                    const float x_inv[3] = {s_x_inv[toks[0]], s_x_inv[toks[1]], s_x_inv[toks[2]]};
                    const float w_mul[3] = {scr->b.u_cwts[u][0], scr->b.u_cwts[u][1], scr->b.u_cwts[u][2]};
                    glm5_mf_up_dedup_nt<3>(u, start, end, tier, pair_off, ptr, s_x, toks, x_inv, w_mul, scr);
                } else if constexpr (B >= 4) {
                    if (ntok == 4) {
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
                        glm5_mf_up_dedup_nt<4>(u, start, end, tier, pair_off, ptr, s_x, toks, x_inv, w_mul, scr);
                    } else if constexpr (B >= 5) {
                        int toks[GLM5_MF_MAX_BATCH];
                        float x_inv[GLM5_MF_MAX_BATCH];
                        float w_mul[GLM5_MF_MAX_BATCH];
                        for (int c = 0; c < ntok; ++c) {
                            toks[c]  = (int)scr->b.u_toks[u][c];
                            x_inv[c] = s_x_inv[toks[c]];
                            w_mul[c] = scr->b.u_cwts[u][c];
                        }
                        glm5_mf_up_dedup_5to8(u, start, end, tier, pair_off, ntok, ptr, s_x, toks, x_inv, w_mul, scr);
                    }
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

// ============================================================================
// Path B Full-Width (`keep_k >= 2048`) Fused Gate+Up -> Coeff (Skip Top-K!)
// ============================================================================

template <int NT>
__device__ __forceinline__ void glm5_mf_gate_up_full_nt(
    int u,
    int sp,
    int tier,
    int pair_off,
    const uint8_t* __restrict__ ptr,
    const int4 s_x[][GLM5_MF_HIDDEN / 16],
    const float s_x_inv[],
    const int toks[NT],
    Glm5MfScratch* __restrict__ scr
) {
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row_start = sp * 128;
    const int row_end   = row_start + 128;

    const float* gate_sc = reinterpret_cast<const float*>(ptr + (size_t)GLM5_MF_MOE_INTER * 4u);
    const float* up_sc   = reinterpret_cast<const float*>(ptr + (size_t)GLM5_MF_MOE_INTER * 8u);
    const float* dn_sc   = reinterpret_cast<const float*>(ptr + (size_t)GLM5_MF_MOE_INTER * 12u);

    if (tier == 2) {
        const uint8_t* gate_q4 = ptr + GLM5_MF_HDR_BYTES;
        for (int row = row_start + wid; row < row_end; row += 8) {
            const uint4* g_v4 = reinterpret_cast<const uint4*>(gate_q4 + (size_t)row * 2048u);
            int g_dots[NT];
            glm5_mf_dot_row_q4_4096_nt<NT>(g_v4, s_x, toks, lane, g_dots);
            const uint4* u_v4 = reinterpret_cast<const uint4*>(
                ptr + GLM5_MF_Q4_NEURONS_OFF + ((size_t)row << 12)
            );
            int u_dots[NT];
            glm5_mf_dot_row_q4_4096_nt<NT>(u_v4, s_x, toks, lane, u_dots);
            if (lane == 0) {
                const float gsc = gate_sc[row];
                const float usc = up_sc[row];
                const float dsc = dn_sc[row];
                #pragma unroll
                for (int c = 0; c < NT; ++c) {
                    const float x_inv = s_x_inv[toks[c]];
                    const float gs    = glm5_mf_silu_clamped_f((float)g_dots[c] * (gsc * x_inv));
                    const float uval  = glm5_mf_clamp_up_f((float)u_dots[c] * (usc * x_inv));
                    scr->b.gate_b[pair_off + c][row] = gs * uval * dsc * scr->b.u_cwts[u][c];
                }
            }
        }
    } else {
        const uint8_t* gate_b2 = ptr + GLM5_MF_HDR_BYTES;
        for (int row = row_start + wid; row < row_end; row += 8) {
            const uint4* g_b2 = reinterpret_cast<const uint4*>(gate_b2 + (size_t)row * 1024u);
            int g_dots[NT];
            glm5_mf_dot_row_q2_4096_nt<NT>(g_b2, s_x, toks, lane, g_dots);
            const uint4* u_b2 = reinterpret_cast<const uint4*>(
                ptr + GLM5_MF_B2_NEURONS_OFF + ((size_t)row << 11)
            );
            int u_dots[NT];
            glm5_mf_dot_row_q2_4096_nt<NT>(u_b2, s_x, toks, lane, u_dots);
            if (lane == 0) {
                const float gsc = gate_sc[row];
                const float usc = up_sc[row];
                const float dsc = dn_sc[row];
                #pragma unroll
                for (int c = 0; c < NT; ++c) {
                    const float x_inv = s_x_inv[toks[c]];
                    const float gs    = glm5_mf_silu_clamped_f((float)g_dots[c] * (gsc * x_inv));
                    const float uval  = glm5_mf_clamp_up_f((float)u_dots[c] * (usc * x_inv));
                    scr->b.gate_b[pair_off + c][row] = gs * uval * dsc * scr->b.u_cwts[u][c];
                }
            }
        }
    }
}

__device__ __forceinline__ void glm5_mf_gate_up_full_5to8(
    int u,
    int sp,
    int tier,
    int pair_off,
    int ntok,
    const uint8_t* __restrict__ ptr,
    const int4 s_x[][GLM5_MF_HIDDEN / 16],
    const float s_x_inv[],
    const int toks[GLM5_MF_MAX_BATCH],
    Glm5MfScratch* __restrict__ scr
) {
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row_start = sp * 128;
    const int row_end   = row_start + 128;

    const float* gate_sc = reinterpret_cast<const float*>(ptr + (size_t)GLM5_MF_MOE_INTER * 4u);
    const float* up_sc   = reinterpret_cast<const float*>(ptr + (size_t)GLM5_MF_MOE_INTER * 8u);
    const float* dn_sc   = reinterpret_cast<const float*>(ptr + (size_t)GLM5_MF_MOE_INTER * 12u);

    if (tier == 2) {
        const uint8_t* gate_q4 = ptr + GLM5_MF_HDR_BYTES;
        for (int row = row_start + wid; row < row_end; row += 8) {
            const uint4* g_v4 = reinterpret_cast<const uint4*>(gate_q4 + (size_t)row * 2048u);
            int g_dots[GLM5_MF_MAX_BATCH];
            glm5_mf_dot_row_q4_4096_dyn(g_v4, s_x, toks, ntok, lane, g_dots);
            const uint4* u_v4 = reinterpret_cast<const uint4*>(
                ptr + GLM5_MF_Q4_NEURONS_OFF + ((size_t)row << 12)
            );
            int u_dots[GLM5_MF_MAX_BATCH];
            glm5_mf_dot_row_q4_4096_dyn(u_v4, s_x, toks, ntok, lane, u_dots);
            if (lane == 0) {
                const float gsc = gate_sc[row];
                const float usc = up_sc[row];
                const float dsc = dn_sc[row];
                for (int c = 0; c < ntok; ++c) {
                    const float x_inv = s_x_inv[toks[c]];
                    const float gs    = glm5_mf_silu_clamped_f((float)g_dots[c] * (gsc * x_inv));
                    const float uval  = glm5_mf_clamp_up_f((float)u_dots[c] * (usc * x_inv));
                    scr->b.gate_b[pair_off + c][row] = gs * uval * dsc * scr->b.u_cwts[u][c];
                }
            }
        }
    } else {
        const uint8_t* gate_b2 = ptr + GLM5_MF_HDR_BYTES;
        for (int row = row_start + wid; row < row_end; row += 8) {
            const uint4* g_b2 = reinterpret_cast<const uint4*>(gate_b2 + (size_t)row * 1024u);
            int g_dots[GLM5_MF_MAX_BATCH];
            glm5_mf_dot_row_q2_4096_dyn(g_b2, s_x, toks, ntok, lane, g_dots);
            const uint4* u_b2 = reinterpret_cast<const uint4*>(
                ptr + GLM5_MF_B2_NEURONS_OFF + ((size_t)row << 11)
            );
            int u_dots[GLM5_MF_MAX_BATCH];
            glm5_mf_dot_row_q2_4096_dyn(u_b2, s_x, toks, ntok, lane, u_dots);
            if (lane == 0) {
                const float gsc = gate_sc[row];
                const float usc = up_sc[row];
                const float dsc = dn_sc[row];
                for (int c = 0; c < ntok; ++c) {
                    const float x_inv = s_x_inv[toks[c]];
                    const float gs    = glm5_mf_silu_clamped_f((float)g_dots[c] * (gsc * x_inv));
                    const float uval  = glm5_mf_clamp_up_f((float)u_dots[c] * (usc * x_inv));
                    scr->b.gate_b[pair_off + c][row] = gs * uval * dsc * scr->b.u_cwts[u][c];
                }
            }
        }
    }
}

// Persistent work-stealing fused Gate+Up -> coeff over `u_count * 16` full-width tiles (B = 2..8)
template <int B>
__global__ void __launch_bounds__(256, (B <= 4) ? 3 : 2)
glm5_mf_gate_up_full_b_kernel(
    const int* __restrict__ d_x_i8,
    const float* __restrict__ d_x_inv_sc,
    Glm5MfScratch* __restrict__ scr
) {
    __shared__ alignas(16) int4  s_x[B][GLM5_MF_HIDDEN / 16]; // B * 4 KB (8..32 KB)
    __shared__ alignas(16) float s_x_inv[B];
    __shared__ int               s_work;

    const int total_work = scr->b.u_count * 16;
    const int tid = (int)threadIdx.x;
    if ((int)blockIdx.x >= total_work) return;

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        glm5_mf_load_x_vec_4096(d_x_i8 + (size_t)t * (GLM5_MF_HIDDEN / 4), s_x[t], tid);
    }
    if (tid < B) s_x_inv[tid] = d_x_inv_sc[tid];
    __syncthreads();

    int work = (int)blockIdx.x;
    while (work < total_work) {
        const int u  = work >> 4;
        const int sp = work & 15;

        const int tier     = scr->b.u_tier[u];
        const int ntok     = (int)scr->b.u_ntok[u];
        const int pair_off = scr->b.u_pair_off[u];
        if (tier != 0 && ntok > 0) {
            const uint8_t* ptr = scr->b.u_ptr[u];
            if (ntok == 1) {
                const int toks[1] = {(int)scr->b.u_toks[u][0]};
                glm5_mf_gate_up_full_nt<1>(u, sp, tier, pair_off, ptr, s_x, s_x_inv, toks, scr);
            } else if (ntok == 2) {
                const int toks[2] = {(int)scr->b.u_toks[u][0], (int)scr->b.u_toks[u][1]};
                glm5_mf_gate_up_full_nt<2>(u, sp, tier, pair_off, ptr, s_x, s_x_inv, toks, scr);
            } else if constexpr (B >= 3) {
                if (ntok == 3) {
                    const int toks[3] = {
                        (int)scr->b.u_toks[u][0], (int)scr->b.u_toks[u][1], (int)scr->b.u_toks[u][2]
                    };
                    glm5_mf_gate_up_full_nt<3>(u, sp, tier, pair_off, ptr, s_x, s_x_inv, toks, scr);
                } else if constexpr (B >= 4) {
                    if (ntok == 4) {
                        const int toks[4] = {
                            (int)scr->b.u_toks[u][0], (int)scr->b.u_toks[u][1],
                            (int)scr->b.u_toks[u][2], (int)scr->b.u_toks[u][3]
                        };
                        glm5_mf_gate_up_full_nt<4>(u, sp, tier, pair_off, ptr, s_x, s_x_inv, toks, scr);
                    } else if constexpr (B >= 5) {
                        int toks[GLM5_MF_MAX_BATCH];
                        for (int c = 0; c < ntok; ++c) {
                            toks[c] = (int)scr->b.u_toks[u][c];
                        }
                        glm5_mf_gate_up_full_5to8(u, sp, tier, pair_off, ntok, ptr, s_x, s_x_inv, toks, scr);
                    }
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

// Branch-free 16-Output-Tile 128B-coalesced Down body specialized on `NT` (`1..4`) and `FULL_WIDTH`
template <int NT, bool FULL_WIDTH = false>
__device__ __forceinline__ void glm5_mf_down_dedup_nt(
    int u,
    int tile,
    int tier,
    int cnt,
    int pair_base,
    int c_off,
    const uint8_t* __restrict__ ptr,
    const Glm5MfScratch* __restrict__ scr,
    float s_red[8][256],
    float* __restrict__ d_y_rot_out
) {
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int col  = tile * 32 + lane; // 0..511

    const uint16_t* e_idx = scr->b.active_idx_b[u];
    const int loop_cnt    = FULL_WIDTH ? GLM5_MF_MOE_INTER : cnt;

    float r[NT][8];
    #pragma unroll
    for (int c = 0; c < NT; ++c) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) r[c][i] = 0.0f;
    }

    if (tier == 2) {
        const uint8_t* dn_base = ptr + GLM5_MF_Q4_NEURONS_OFF + 2048u;
        for (int s = wid; s < loop_cnt; s += 8) {
            const int j = FULL_WIDTH ? s : (int)e_idx[s];
            const uint32_t w = reinterpret_cast<const uint32_t*>(dn_base + ((size_t)j << 12))[col];
            const uint32_t qa = glm5_mf_unpack_q4_u8(w & 0xFFFFu);
            const uint32_t qb = glm5_mf_unpack_q4_u8(w >> 16);
            glm5_mf_fma8_u8x8_nt<NT>(qa, qb, scr->b.gate_b, pair_base, j, r);
        }
    } else {
        const uint8_t* dn_b2_base = ptr + GLM5_MF_B2_NEURONS_OFF + 1024u;
        for (int s = wid; s < loop_cnt; s += 8) {
            const int j = FULL_WIDTH ? s : (int)e_idx[s];
            const uint32_t wh = (uint32_t)reinterpret_cast<const uint16_t*>(dn_b2_base + ((size_t)j << 11))[col];
            const uint32_t qa = glm5_mf_unpack_q2_u8(wh & 0x3333u);
            const uint32_t qb = glm5_mf_unpack_q2_u8((wh >> 2) & 0x3333u);
            glm5_mf_fma8_u8x8_nt<NT>(qa, qb, scr->b.gate_b, pair_base, j, r);
        }
    }

    #pragma unroll
    for (int c = 0; c < NT; ++c) {
        const int tok = (int)scr->b.u_toks[u][c_off + c];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_red[wid][lane * 8 + i] = r[c][i];
        }
        __syncthreads();
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_red[w][tid];
        atomicAdd(&d_y_rot_out[(size_t)tok * GLM5_MF_HIDDEN + tile * 256 + tid], sum);
        if constexpr (NT > 1) {
            if (c + 1 < NT) __syncthreads();
        }
    }
}

// Stage 4: grid=72 (3 blocks/SM x 24 SMs), block=256 (dynamic work-stealing over `u_count * 16` Down tiles!)
template <int B, bool FULL_WIDTH = false>
__global__ void __launch_bounds__(256, 3)
glm5_mf_down_dedup_otile16_kernel(
    Glm5MfScratch* __restrict__ scr,
    float* __restrict__ d_y_rot_out
) {
    __shared__ alignas(16) float s_red[8][256]; // 8 KB
    __shared__ int               s_work;

    const int total_work = scr->b.u_count * 16;
    const int tid = (int)threadIdx.x;
    if ((int)blockIdx.x >= total_work) return;

    int work = (int)blockIdx.x;
    while (work < total_work) {
        const int u    = work >> 4;
        const int tile = work & 15;

        const int tier     = scr->b.u_tier[u];
        const int ntok     = (int)scr->b.u_ntok[u];
        const int pair_off = scr->b.u_pair_off[u];
        const int cnt      = (tier != 0 && ntok > 0)
            ? (FULL_WIDTH ? GLM5_MF_MOE_INTER : scr->b.active_cnt[u])
            : 0;

        if (cnt > 0) {
            const uint8_t* ptr = scr->b.u_ptr[u];
            if (ntok == 1) {
                glm5_mf_down_dedup_nt<1, FULL_WIDTH>(u, tile, tier, cnt, pair_off, 0, ptr, scr, s_red, d_y_rot_out);
            } else if (ntok == 2) {
                glm5_mf_down_dedup_nt<2, FULL_WIDTH>(u, tile, tier, cnt, pair_off, 0, ptr, scr, s_red, d_y_rot_out);
            } else if constexpr (B >= 3) {
                if (ntok == 3) {
                    glm5_mf_down_dedup_nt<3, FULL_WIDTH>(u, tile, tier, cnt, pair_off, 0, ptr, scr, s_red, d_y_rot_out);
                } else if constexpr (B >= 4) {
                    if (ntok == 4) {
                        glm5_mf_down_dedup_nt<4, FULL_WIDTH>(u, tile, tier, cnt, pair_off, 0, ptr, scr, s_red, d_y_rot_out);
                    } else if constexpr (B >= 5) {
                        // Rare hot expert with 5..8 tokens: 2 chunks of <= 4 keeps <= 32 float acc regs -> 0 spills!
                        glm5_mf_down_dedup_nt<4, FULL_WIDTH>(u, tile, tier, cnt, pair_off, 0, ptr, scr, s_red, d_y_rot_out);
                        __syncthreads();
                        const int rem = ntok - 4;
                        if (rem == 1) {
                            glm5_mf_down_dedup_nt<1, FULL_WIDTH>(u, tile, tier, cnt, pair_off + 4, 4, ptr, scr, s_red, d_y_rot_out);
                        } else if (rem == 2) {
                            glm5_mf_down_dedup_nt<2, FULL_WIDTH>(u, tile, tier, cnt, pair_off + 4, 4, ptr, scr, s_red, d_y_rot_out);
                        } else if (rem == 3) {
                            glm5_mf_down_dedup_nt<3, FULL_WIDTH>(u, tile, tier, cnt, pair_off + 4, 4, ptr, scr, s_red, d_y_rot_out);
                        } else {
                            glm5_mf_down_dedup_nt<4, FULL_WIDTH>(u, tile, tier, cnt, pair_off + 4, 4, ptr, scr, s_red, d_y_rot_out);
                        }
                    }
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

size_t flact_gpu_moe_indirect_workspace_bytes(void) {
    return sizeof(Glm5MfScratch);
}

int flact_gpu_moe_indirect_b(
    const uint8_t* const* d_vram_q4_ptrs, // [288] device array (nullable; NULL entry if not VramQ4)
    const uint8_t* const* d_vram_q2_ptrs, // [288] device array (nullable; NULL entry if not VramQ2)
    const int* d_top8_ids,                // [batch * 8]
    const float* d_top8_wts,              // [batch * 8]
    const int* d_x_i8,                    // [batch * 1024] canonical WHT-rotated int8
    const float* d_x_inv_sc,              // [batch]
    int batch,                            // 1..=8
    int keep_k,                           // e.g. 717 or 512 or 2048
    void* d_workspace,                    // reusable scratch (>= flact_gpu_moe_indirect_workspace_bytes())
    size_t workspace_bytes,
    float* d_y_rot_out,                   // [batch * 4096] (zeroed in-kernel!)
    void* stream
) {
    if (d_top8_ids == nullptr || d_top8_wts == nullptr || d_x_i8 == nullptr ||
        d_x_inv_sc == nullptr || d_workspace == nullptr || d_y_rot_out == nullptr) {
        return -1;
    }
    if (batch < 1 || batch > GLM5_MF_MAX_BATCH || keep_k < 0) {
        return -1;
    }
    if (workspace_bytes < sizeof(Glm5MfScratch)) {
        return -1;
    }

    cudaStream_t st = glm5_mf_to_stream(stream);
    Glm5MfScratch* scr = static_cast<Glm5MfScratch*>(d_workspace);

    if (batch == 1) {
        dim3 grid16(GLM5_MF_TOP_K, 16); // 128 blocks across 24 SMs
        if (keep_k >= GLM5_MF_MOE_INTER) {
            glm5_mf_gate_up_b1_full_kernel<<<grid16, 256, 0, st>>>(
                d_top8_ids, d_top8_wts, d_vram_q4_ptrs, d_vram_q2_ptrs,
                d_x_i8, d_x_inv_sc, scr, d_y_rot_out
            );
            glm5_mf_down_b1_otile16_kernel<true><<<grid16, 256, 0, st>>>(scr, d_y_rot_out);
        } else {
            dim3 grid8(GLM5_MF_TOP_K, 8); // 64 blocks across 24 SMs
            glm5_mf_gate_b1_split_kernel<<<grid16, 256, 0, st>>>(
                d_top8_ids, d_top8_wts, d_vram_q4_ptrs, d_vram_q2_ptrs,
                d_x_i8, d_x_inv_sc, keep_k, scr, d_y_rot_out
            );
            if (keep_k > 0) {
                glm5_mf_topk_b1_kernel<<<GLM5_MF_TOP_K, 256, 0, st>>>(keep_k, scr);
                glm5_mf_up_b1_split_kernel<<<grid8, 256, 0, st>>>(d_x_i8, d_x_inv_sc, scr);
                glm5_mf_down_b1_otile16_kernel<false><<<grid16, 256, 0, st>>>(scr, d_y_rot_out);
            }
        }
        return (int)cudaGetLastError();
    }

    // Path B (B = 2..8): 64-Slot Dedup + Dynamic Work-Stealing + NT-Token Reuse
    glm5_mf_dedup_b_kernel<<<1, 256, 0, st>>>(
        d_top8_ids, d_top8_wts, d_vram_q4_ptrs, d_vram_q2_ptrs,
        keep_k, batch, scr, d_y_rot_out
    );

    if (keep_k > 0) {
        const int grid_gx = (batch <= 4) ? 72 : 48; // 3 blocks/SM (B<=4) or 2 blocks/SM (B=5..8) x 24 SMs
        constexpr int GRID_DN = 72;                 // 3 blocks/SM x 24 SMs (only 8 KB SMEM!)

        if (keep_k >= GLM5_MF_MOE_INTER) {
            // Full-width (zero neuron pruning): fused Gate+Up -> coeff + direct-indexed Down (skip Top-K!)
            #define LAUNCH_MOE_BATCH_FULL(BVAL) \
                do { \
                    glm5_mf_gate_up_full_b_kernel<BVAL><<<grid_gx, 256, 0, st>>>(d_x_i8, d_x_inv_sc, scr); \
                    glm5_mf_down_dedup_otile16_kernel<BVAL, true><<<GRID_DN, 256, 0, st>>>(scr, d_y_rot_out); \
                } while (0)

            switch (batch) {
                case 2: LAUNCH_MOE_BATCH_FULL(2); break;
                case 3: LAUNCH_MOE_BATCH_FULL(3); break;
                case 4: LAUNCH_MOE_BATCH_FULL(4); break;
                case 5: LAUNCH_MOE_BATCH_FULL(5); break;
                case 6: LAUNCH_MOE_BATCH_FULL(6); break;
                case 7: LAUNCH_MOE_BATCH_FULL(7); break;
                case 8: LAUNCH_MOE_BATCH_FULL(8); break;
                default: return -1;
            }
            #undef LAUNCH_MOE_BATCH_FULL
        } else {
            const int max_u = batch * GLM5_MF_TOP_K; // 16..64
            #define LAUNCH_MOE_BATCH(BVAL) \
                do { \
                    glm5_mf_gate_dedup_kernel<BVAL><<<grid_gx, 256, 0, st>>>(d_x_i8, d_x_inv_sc, scr); \
                    glm5_mf_topk_dedup_kernel<<<max_u, 256, 0, st>>>(keep_k, scr); \
                    glm5_mf_up_dedup_kernel<BVAL><<<grid_gx, 256, 0, st>>>(d_x_i8, d_x_inv_sc, scr); \
                    glm5_mf_down_dedup_otile16_kernel<BVAL, false><<<GRID_DN, 256, 0, st>>>(scr, d_y_rot_out); \
                } while (0)

            switch (batch) {
                case 2: LAUNCH_MOE_BATCH(2); break;
                case 3: LAUNCH_MOE_BATCH(3); break;
                case 4: LAUNCH_MOE_BATCH(4); break;
                case 5: LAUNCH_MOE_BATCH(5); break;
                case 6: LAUNCH_MOE_BATCH(6); break;
                case 7: LAUNCH_MOE_BATCH(7); break;
                case 8: LAUNCH_MOE_BATCH(8); break;
                default: return -1;
            }
            #undef LAUNCH_MOE_BATCH
        }
    }

    return (int)cudaGetLastError();
}

} // extern "C"
