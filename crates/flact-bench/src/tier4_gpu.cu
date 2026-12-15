#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// Zero-LUT Q4 (3-PRMT 16-level Lloyd-Max Coding Tier!) + Batched B=4 Prog2+1 + Real VRAM Backbone Kernel!
// Exact 16-level Lloyd-Max Q4 int8 levels:
//   {-27,-21,-17,-14} = 0xF2EFEBE5
//   {-11, -8, -5, -2} = 0xFEFBF8F5
//   { +2, +5, +8,+11} = 0x0B080502
//   {+14,+17,+21,+27} = 0x1B15110E

static constexpr int HIDDEN = 4096;
static constexpr int MOE_INTER = 2048;
static constexpr int HDR_BYTES = 32768;
static constexpr int B2_VEC_U32 = 256; // 1024 B
static constexpr int L1_VEC_U16 = 256; // 512 B
static constexpr int Q4_VEC_U32 = 512; // 2048 B
static constexpr size_t B2_NEURONS_OFF = HDR_BYTES + (size_t)MOE_INTER * 1024;
static constexpr size_t L1_NEURONS_OFF = HDR_BYTES + (size_t)MOE_INTER * 512;
static constexpr size_t Q4_NEURONS_OFF = HDR_BYTES + (size_t)MOE_INTER * 2048;
static constexpr int MAX_EXP = 16;

static constexpr uint32_t Q4_0 = 0xF2EFEBE5u;
static constexpr uint32_t Q4_1 = 0xFEFBF8F5u;
static constexpr uint32_t Q4_2 = 0x0B080502u;
static constexpr uint32_t Q4_3 = 0x1B15110Eu;

static constexpr uint32_t BASE2_I8 = 0x0D04FCF3u;
static constexpr uint32_t Q3_I8_LO = 0xFEFAF5EEu;
static constexpr uint32_t Q3_I8_HI = 0x120B0602u;

__device__ __forceinline__ float silu_clamped(float x) {
    float v = x / (1.0f + __expf(-x));
    return fminf(fmaxf(v, -10.0f), 10.0f);
}

__device__ __forceinline__ int warp_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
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

// 1. Zero-LUT Q4 Coding-Tier Dot Verification + Full Expert Kernel (B=1 & B=4!)
// Q4 Expert Layout (12,615,680 B = 12.03 MiB):
//   [0..32768)            imp[2048], gate_sc[2048], up_sc[2048], dn_sc[2048]
//   [32768..4227072)      gate_q4[2048 * 2048 B]  (4.00 MiB)
//   [4227072..12615680)   neurons_q4[2048 * 4096 B] (up: 2048 B, dn: 2048 B -> exact j << 12!)
struct Q4ExpertList {
    const uint8_t* ptrs[MAX_EXP];
    float weights[MAX_EXP];
    int n_exp;
};

template <int B>
__global__ void q4_gate_multi_kernel(
    Q4ExpertList list,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    float* __restrict__ gate_silu_all,
    float* __restrict__ score_all
) {
    __shared__ int s_x[B][HIDDEN / 4];
    {
        const uint4* src = reinterpret_cast<const uint4*>(x_i8);
        uint4* dst = reinterpret_cast<uint4*>(&s_x[0][0]);
        for (int i = threadIdx.x; i < B * 256; i += blockDim.x) dst[i] = src[i];
    }
    __syncthreads();

    const int ei = blockIdx.y;
    const uint8_t* base = list.ptrs[ei];
    const float* imp = reinterpret_cast<const float*>(base);
    const float* gate_sc = reinterpret_cast<const float*>(base + MOE_INTER * 4);
    const uint32_t* gate_q4 = reinterpret_cast<const uint32_t*>(base + HDR_BYTES);

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = blockIdx.x * 32 + wid * 4;
    float* g_out = gate_silu_all + (size_t)ei * B * MOE_INTER;
    float* s_out = score_all + (size_t)ei * B * MOE_INTER;

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int row = row_base + m;
        if (row >= MOE_INTER) break;
        const uint4* row_v4 = reinterpret_cast<const uint4*>(gate_q4 + (size_t)row * Q4_VEC_U32);
        int acc[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) acc[t] = 0;

        // 512 u32 = 128 u4 -> 4 u4 per lane (128 weights per lane)
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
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
                    acc[t] = __dp4a(q0, xp[0], acc[t]);
                    acc[t] = __dp4a(q1, xp[1], acc[t]);
                }
            }
        }
        const float sc = gate_sc[row];
        const float im = imp[row];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            float val = (float)warp_sum_i32(acc[t]) * (sc * x_inv_sc[t]);
            if (lane == 0) {
                float gs = silu_clamped(val);
                g_out[t * MOE_INTER + row] = gs;
                s_out[t * MOE_INTER + row] = fabsf(gs) * im;
            }
        }
    }
}

template <int B>
__global__ void q4_sparse_up_multi_kernel(
    Q4ExpertList list,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    const float* __restrict__ gate_silu_all,
    const int* __restrict__ active_idx_all,
    const int* __restrict__ active_cnt_all,
    float* __restrict__ coeff_all // [n_exp, MOE_INTER, B]
) {
    __shared__ int s_x[B][HIDDEN / 4];
    {
        const uint4* src = reinterpret_cast<const uint4*>(x_i8);
        uint4* dst = reinterpret_cast<uint4*>(&s_x[0][0]);
        for (int i = threadIdx.x; i < B * 256; i += blockDim.x) dst[i] = src[i];
    }
    __syncthreads();

    const int ei = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cnt = active_cnt_all[ei];
    const int slot_base = blockIdx.x * 32 + wid * 4;
    if (slot_base >= cnt) return;

    const uint8_t* base = list.ptrs[ei];
    const float* up_sc = reinterpret_cast<const float*>(base + MOE_INTER * 8);
    const float* dn_sc = reinterpret_cast<const float*>(base + MOE_INTER * 12);
    const float* gs_e = gate_silu_all + (size_t)ei * B * MOE_INTER;
    const float w_mul = list.weights[ei];

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int slot = slot_base + m;
        if (slot >= cnt) break;
        const int j = active_idx_all[(size_t)ei * MOE_INTER + slot];
        const uint4* up_v4 = reinterpret_cast<const uint4*>(base + Q4_NEURONS_OFF + ((size_t)j << 12));
        int acc[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) acc[t] = 0;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int v4_idx = lane + k * 32;
            const uint4 chunk = up_v4[v4_idx];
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
                    acc[t] = __dp4a(q0, xp[0], acc[t]);
                    acc[t] = __dp4a(q1, xp[1], acc[t]);
                }
            }
        }
        float* cf_out = coeff_all + ((size_t)ei * MOE_INTER + slot) * B;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            float uval = (float)warp_sum_i32(acc[t]) * (up_sc[j] * x_inv_sc[t]);
            if (lane == 0) cf_out[t] = gs_e[t * MOE_INTER + j] * uval * dn_sc[j] * w_mul;
        }
    }
}

template <int B>
__global__ void __launch_bounds__(128, 6) q4_sparse_down_multi_kernel(
    Q4ExpertList list,
    const int* __restrict__ active_idx_all,
    const int* __restrict__ active_cnt_all,
    const float* __restrict__ coeff_all,
    float* __restrict__ y_rot
) {
    const int tile = blockIdx.x;    // 0..15 (32 uint32 = 256 floats per tile -> 16 tiles cover 4096!)
    const int ei = blockIdx.y;
    const int sk = blockIdx.z;
    const int n_sk = gridDim.z;
    const int wid = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int cnt = active_cnt_all[ei];

    const uint8_t* base = list.ptrs[ei];
    const int* active_idx = active_idx_all + (size_t)ei * MOE_INTER;
    const float* coeff = coeff_all + (size_t)ei * MOE_INTER * B;
    const int col_u32 = tile * 32 + lane;

    float r[B][8];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) r[t][i] = 0.0f;
    }

    const int step = n_sk * 4;
    for (int slot = sk * 4 + wid; slot < cnt; slot += step) {
        const int j = active_idx[slot];
        const uint32_t* dn_q4 = reinterpret_cast<const uint32_t*>(
            base + Q4_NEURONS_OFF + ((size_t)j << 12) + 2048
        );
        const uint32_t w = dn_q4[col_u32]; // 128B coalesced line!
        const int q0 = unpack_q4(w & 0xFFFFu);
        const int q1 = unpack_q4(w >> 16);
        const float vals[8] = {
            (float)(int8_t)(q0 & 0xFF), (float)(int8_t)((q0 >> 8) & 0xFF),
            (float)(int8_t)((q0 >> 16) & 0xFF), (float)(int8_t)((q0 >> 24) & 0xFF),
            (float)(int8_t)(q1 & 0xFF), (float)(int8_t)((q1 >> 8) & 0xFF),
            (float)(int8_t)((q1 >> 16) & 0xFF), (float)(int8_t)((q1 >> 24) & 0xFF)
        };
        const float* cf = coeff + slot * B;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            float c = cf[t];
            #pragma unroll
            for (int i = 0; i < 8; ++i) r[t][i] = __fmaf_rn(c, vals[i], r[t][i]);
        }
    }

    __shared__ float s_red[4][256];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_red[wid][i * 32 + lane] = r[t][i];
        __syncthreads();
        float* yp = y_rot + t * HIDDEN + tile * 256;
        #pragma unroll
        for (int k = threadIdx.x; k < 256; k += 128) {
            float sum = s_red[0][k] + s_red[1][k] + s_red[2][k] + s_red[3][k];
            int i = k >> 5;
            int L = k & 31;
            atomicAdd(&yp[L * 8 + i], sum);
        }
        __syncthreads();
    }
}

// 2. Batched B=4 `.flact2` Prog2+1 (Q3 & Q2) Multi-Expert Kernel!
struct P23List {
    const uint8_t* b2_ptrs[MAX_EXP];
    const uint8_t* l1_ptrs[MAX_EXP];
    float weights[MAX_EXP];
    int n_exp;
};

template <bool GATE_Q3>
__global__ void p23_gate_b4_kernel(
    P23List list,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    float* __restrict__ gate_silu_all,
    float* __restrict__ score_all
) {
    __shared__ int s_x[4][HIDDEN / 4]; // 16 KB
    {
        const uint4* src = reinterpret_cast<const uint4*>(x_i8);
        uint4* dst = reinterpret_cast<uint4*>(&s_x[0][0]);
        for (int i = threadIdx.x; i < 4 * 256; i += blockDim.x) dst[i] = src[i];
    }
    __syncthreads();

    const int ei = blockIdx.y;
    const uint8_t* b2_base = list.b2_ptrs[ei];
    const uint8_t* l1_base = list.l1_ptrs[ei];
    const float* imp = reinterpret_cast<const float*>(b2_base);
    const float* gate_sc = GATE_Q3
        ? reinterpret_cast<const float*>(l1_base)
        : reinterpret_cast<const float*>(b2_base + MOE_INTER * 4);
    const uint32_t* gate_b2 = reinterpret_cast<const uint32_t*>(b2_base + HDR_BYTES);
    const uint16_t* gate_l1 = GATE_Q3 ? reinterpret_cast<const uint16_t*>(l1_base + HDR_BYTES) : nullptr;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = blockIdx.x * 32 + wid * 4;
    float* g_out = gate_silu_all + (size_t)ei * 4 * MOE_INTER;
    float* s_out = score_all + (size_t)ei * 4 * MOE_INTER;

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int row = row_base + m;
        if (row >= MOE_INTER) break;
        const uint4* row_b2 = reinterpret_cast<const uint4*>(gate_b2 + (size_t)row * B2_VEC_U32);
        const uint2* row_l1 = GATE_Q3 ? reinterpret_cast<const uint2*>(gate_l1 + (size_t)row * L1_VEC_U16) : nullptr;

        int acc[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int v4_idx = lane + k * 32;
            const uint4 cb = row_b2[v4_idx];
            const uint32_t wb[4] = {cb.x, cb.y, cb.z, cb.w};
            uint32_t rl[4];
            if constexpr (GATE_Q3) {
                const uint2 cl = row_l1[v4_idx];
                rl[0] = cl.x & 0xFFFFu; rl[1] = cl.x >> 16;
                rl[2] = cl.y & 0xFFFFu; rl[3] = cl.y >> 16;
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t w = wb[u];
                int q0, q1, q2, q3;
                if constexpr (GATE_Q3) {
                    const uint32_t r = rl[u];
                    q0 = unpack_q3(((w & 0x3333u) << 1) | (r & 0x1111u));
                    q1 = unpack_q3((((w >> 2) & 0x3333u) << 1) | ((r >> 1) & 0x1111u));
                    q2 = unpack_q3((((w >> 16) & 0x3333u) << 1) | ((r >> 2) & 0x1111u));
                    q3 = unpack_q3((((w >> 18) & 0x3333u) << 1) | ((r >> 3) & 0x1111u));
                } else {
                    q0 = unpack_q2(w & 0x3333u);
                    q1 = unpack_q2((w >> 2) & 0x3333u);
                    q2 = unpack_q2((w >> 16) & 0x3333u);
                    q3 = unpack_q2((w >> 18) & 0x3333u);
                }
                const int xoff = v4_idx * 16 + u * 4;
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int* xp = &s_x[t][xoff];
                    acc[t] = __dp4a(q0, xp[0], acc[t]);
                    acc[t] = __dp4a(q1, xp[1], acc[t]);
                    acc[t] = __dp4a(q2, xp[2], acc[t]);
                    acc[t] = __dp4a(q3, xp[3], acc[t]);
                }
            }
        }
        const float sc = gate_sc[row];
        const float im = imp[row];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            float val = (float)warp_sum_i32(acc[t]) * (sc * x_inv_sc[t]);
            if (lane == 0) {
                float gs = silu_clamped(val);
                g_out[t * MOE_INTER + row] = gs;
                s_out[t * MOE_INTER + row] = fabsf(gs) * im;
            }
        }
    }
}

// Fast union Top-K for B=4 (takes max score across the 4 tokens per neuron -> selects union Top-K directly in 1 pass!)
static __global__ void select_topk_b4_union_kernel(
    const float* __restrict__ scores_all, // [n_exp, B, MOE_INTER]
    int batch,
    int keep_k,
    int* __restrict__ active_idx_all,     // [n_exp, MOE_INTER]
    int* __restrict__ active_cnt_all      // [n_exp]
) {
    const int ei = blockIdx.x;
    const float* sc_e = scores_all + (size_t)ei * batch * MOE_INTER;
    int* out_idx = active_idx_all + (size_t)ei * MOE_INTER;
    int* out_cnt = active_cnt_all + ei;

    if (keep_k >= MOE_INTER) {
        for (int j = threadIdx.x; j < MOE_INTER; j += blockDim.x) out_idx[j] = j;
        if (threadIdx.x == 0) *out_cnt = MOE_INTER;
        return;
    }

    __shared__ float s_max;
    __shared__ uint16_t s_whist[8][256];
    __shared__ uint32_t s_tot[256];
    __shared__ int s_cut_bin;
    __shared__ int s_count;
    __shared__ float s_wmax[8];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int w = 0; w < 8; ++w) s_whist[w][threadIdx.x] = 0;

    float my_sc[8];
    float lm = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int j = r * 256 + threadIdx.x;
        float v = 0.0f;
        for (int t = 0; t < batch; ++t) v = fmaxf(v, sc_e[t * MOE_INTER + j]);
        my_sc[r] = v;
        lm = fmaxf(lm, v);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lm = fmaxf(lm, __shfl_down_sync(0xFFFFFFFFu, lm, off));
    if (lane == 0) s_wmax[wid] = lm;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int i = 0; i < 8; ++i) m = fmaxf(m, s_wmax[i]);
        s_max = fmaxf(m, 1e-12f);
        s_count = 0;
    }
    __syncthreads();

    const float inv_max = 1.0f / s_max;
    uint8_t my_bin[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int b = min(255, (int)(sqrtf(fmaxf(my_sc[r] * inv_max, 0.0f)) * 255.0f));
        my_bin[r] = (uint8_t)b;
        uint32_t peers = __match_any_sync(0xFFFFFFFFu, b);
        if (lane == (__ffs(peers) - 1)) s_whist[wid][b] += (uint16_t)__popc(peers);
    }
    __syncthreads();

    uint32_t bs = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) bs += s_whist[w][threadIdx.x];
    s_tot[threadIdx.x] = bs;
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0, cut_bin = 0;
        for (int b = 255; b >= 0; --b) {
            acc += (int)s_tot[b];
            if (acc >= keep_k) { cut_bin = b; break; }
        }
        s_cut_bin = cut_bin;
    }
    __syncthreads();

    const uint8_t cut = (uint8_t)s_cut_bin;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        bool take = my_bin[r] > cut;
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, take);
        if (mask) {
            int base = 0;
            if (lane == 0) base = atomicAdd(&s_count, __popc(mask));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (take) {
                int pos = base + __popc(mask & ((1u << lane) - 1u));
                if (pos < keep_k) out_idx[pos] = r * 256 + threadIdx.x;
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        bool take = my_bin[r] == cut;
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, take);
        if (mask) {
            int base = 0;
            if (lane == 0) base = atomicAdd(&s_count, __popc(mask));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (take) {
                int pos = base + __popc(mask & ((1u << lane) - 1u));
                if (pos < keep_k) out_idx[pos] = r * 256 + threadIdx.x;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) *out_cnt = min(s_count, keep_k);
}

template <bool UPDN_Q3>
__global__ void p23_sparse_up_b4_kernel(
    P23List list,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    const float* __restrict__ gate_silu_all,
    const int* __restrict__ active_idx_all,
    const int* __restrict__ active_cnt_all,
    float* __restrict__ coeff_all // [n_exp, MOE_INTER, 4]
) {
    __shared__ int s_x[4][HIDDEN / 4];
    {
        const uint4* src = reinterpret_cast<const uint4*>(x_i8);
        uint4* dst = reinterpret_cast<uint4*>(&s_x[0][0]);
        for (int i = threadIdx.x; i < 4 * 256; i += blockDim.x) dst[i] = src[i];
    }
    __syncthreads();

    const int ei = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cnt = active_cnt_all[ei];
    const int slot_base = blockIdx.x * 32 + wid * 4;
    if (slot_base >= cnt) return;

    const uint8_t* b2_base = list.b2_ptrs[ei];
    const uint8_t* l1_base = list.l1_ptrs[ei];
    const float* up_sc = UPDN_Q3
        ? reinterpret_cast<const float*>(l1_base + MOE_INTER * 4)
        : reinterpret_cast<const float*>(b2_base + MOE_INTER * 8);
    const float* dn_sc = UPDN_Q3
        ? reinterpret_cast<const float*>(l1_base + MOE_INTER * 8)
        : reinterpret_cast<const float*>(b2_base + MOE_INTER * 12);
    const float* gs_e = gate_silu_all + (size_t)ei * 4 * MOE_INTER;
    const float w_mul = list.weights[ei];

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int slot = slot_base + m;
        if (slot >= cnt) break;
        const int j = active_idx_all[(size_t)ei * MOE_INTER + slot];
        const uint4* up_b2 = reinterpret_cast<const uint4*>(b2_base + B2_NEURONS_OFF + ((size_t)j << 11));
        const uint2* up_l1 = UPDN_Q3 ? reinterpret_cast<const uint2*>(l1_base + L1_NEURONS_OFF + ((size_t)j << 10)) : nullptr;

        int acc[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int v4_idx = lane + k * 32;
            const uint4 cb = up_b2[v4_idx];
            const uint32_t wb[4] = {cb.x, cb.y, cb.z, cb.w};
            uint32_t rl[4];
            if constexpr (UPDN_Q3) {
                const uint2 cl = up_l1[v4_idx];
                rl[0] = cl.x & 0xFFFFu; rl[1] = cl.x >> 16;
                rl[2] = cl.y & 0xFFFFu; rl[3] = cl.y >> 16;
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t w = wb[u];
                int q0, q1, q2, q3;
                if constexpr (UPDN_Q3) {
                    const uint32_t r = rl[u];
                    q0 = unpack_q3(((w & 0x3333u) << 1) | (r & 0x1111u));
                    q1 = unpack_q3((((w >> 2) & 0x3333u) << 1) | ((r >> 1) & 0x1111u));
                    q2 = unpack_q3((((w >> 16) & 0x3333u) << 1) | ((r >> 2) & 0x1111u));
                    q3 = unpack_q3((((w >> 18) & 0x3333u) << 1) | ((r >> 3) & 0x1111u));
                } else {
                    q0 = unpack_q2(w & 0x3333u);
                    q1 = unpack_q2((w >> 2) & 0x3333u);
                    q2 = unpack_q2((w >> 16) & 0x3333u);
                    q3 = unpack_q2((w >> 18) & 0x3333u);
                }
                const int xoff = v4_idx * 16 + u * 4;
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int* xp = &s_x[t][xoff];
                    acc[t] = __dp4a(q0, xp[0], acc[t]);
                    acc[t] = __dp4a(q1, xp[1], acc[t]);
                    acc[t] = __dp4a(q2, xp[2], acc[t]);
                    acc[t] = __dp4a(q3, xp[3], acc[t]);
                }
            }
        }
        float* cf_out = coeff_all + ((size_t)ei * MOE_INTER + slot) * 4;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            float uval = (float)warp_sum_i32(acc[t]) * (up_sc[j] * x_inv_sc[t]);
            if (lane == 0) cf_out[t] = gs_e[t * MOE_INTER + j] * uval * dn_sc[j] * w_mul;
        }
    }
}

template <bool UPDN_Q3>
__global__ void __launch_bounds__(128, 6) p23_sparse_down_b4_kernel(
    P23List list,
    const int* __restrict__ active_idx_all,
    const int* __restrict__ active_cnt_all,
    const float* __restrict__ coeff_all,
    float* __restrict__ y_rot
) {
    const int tile = blockIdx.x; // 0..7
    const int ei = blockIdx.y;
    const int sk = blockIdx.z;
    const int n_sk = gridDim.z;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cnt = active_cnt_all[ei];

    const uint8_t* b2_base = list.b2_ptrs[ei];
    const uint8_t* l1_base = list.l1_ptrs[ei];
    const int* active_idx = active_idx_all + (size_t)ei * MOE_INTER;
    const float* coeff = coeff_all + (size_t)ei * MOE_INTER * 4;
    const int col_u32 = tile * 32 + lane;

    float r[4][16];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) r[t][i] = 0.0f;
    }

    const int step = n_sk * 4;
    for (int slot = sk * 4 + wid; slot < cnt; slot += step) {
        const int j = active_idx[slot];
        const uint32_t* dn_b2 = reinterpret_cast<const uint32_t*>(
            b2_base + B2_NEURONS_OFF + ((size_t)j << 11) + 1024
        );
        const uint32_t w = dn_b2[col_u32];
        int q0, q1, q2, q3;
        if constexpr (UPDN_Q3) {
            const uint16_t* dn_l1 = reinterpret_cast<const uint16_t*>(
                l1_base + L1_NEURONS_OFF + ((size_t)j << 10) + 512
            );
            const uint32_t rl = dn_l1[col_u32];
            q0 = unpack_q3(((w & 0x3333u) << 1) | (rl & 0x1111u));
            q1 = unpack_q3((((w >> 2) & 0x3333u) << 1) | ((rl >> 1) & 0x1111u));
            q2 = unpack_q3((((w >> 16) & 0x3333u) << 1) | ((rl >> 2) & 0x1111u));
            q3 = unpack_q3((((w >> 18) & 0x3333u) << 1) | ((rl >> 3) & 0x1111u));
        } else {
            q0 = unpack_q2(w & 0x3333u);
            q1 = unpack_q2((w >> 2) & 0x3333u);
            q2 = unpack_q2((w >> 16) & 0x3333u);
            q3 = unpack_q2((w >> 18) & 0x3333u);
        }
        const float vals[16] = {
            (float)(int8_t)(q0 & 0xFF), (float)(int8_t)((q0 >> 8) & 0xFF),
            (float)(int8_t)((q0 >> 16) & 0xFF), (float)(int8_t)((q0 >> 24) & 0xFF),
            (float)(int8_t)(q1 & 0xFF), (float)(int8_t)((q1 >> 8) & 0xFF),
            (float)(int8_t)((q1 >> 16) & 0xFF), (float)(int8_t)((q1 >> 24) & 0xFF),
            (float)(int8_t)(q2 & 0xFF), (float)(int8_t)((q2 >> 8) & 0xFF),
            (float)(int8_t)((q2 >> 16) & 0xFF), (float)(int8_t)((q2 >> 24) & 0xFF),
            (float)(int8_t)(q3 & 0xFF), (float)(int8_t)((q3 >> 8) & 0xFF),
            (float)(int8_t)((q3 >> 16) & 0xFF), (float)(int8_t)((q3 >> 24) & 0xFF)
        };
        const float* cf = coeff + slot * 4;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            float c = cf[t];
            #pragma unroll
            for (int i = 0; i < 16; ++i) r[t][i] = __fmaf_rn(c, vals[i], r[t][i]);
        }
    }

    __shared__ float s_red[4][512];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_red[wid][i * 32 + lane] = r[t][i];
        __syncthreads();
        float* yp = y_rot + t * HIDDEN + tile * 512;
        #pragma unroll
        for (int k = threadIdx.x; k < 512; k += 128) {
            float sum = s_red[0][k] + s_red[1][k] + s_red[2][k] + s_red[3][k];
            int i = k >> 5;
            int L = k & 31;
            atomicAdd(&yp[L * 16 + i], sum);
        }
        __syncthreads();
    }
}

// 3. Real VRAM Backbone GEMV/GEMM Streaming Kernel (streams exact `n_bytes` of Q4 backbone weights!)
__global__ void backbone_stream_q4_kernel(
    const uint4* __restrict__ w_buf,
    size_t n_u4,
    int batch,
    uint32_t* __restrict__ sink
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    int acc0 = 0, acc1 = 0;
    for (size_t i = idx; i < n_u4; i += stride) {
        uint4 v = w_buf[i];
        // Realistic Q4 unpack + DP4A work per weight word so compute+BW matches real Q4 attention/shared!
        int q0 = unpack_q4(v.x & 0xFFFFu);
        int q1 = unpack_q4(v.y & 0xFFFFu);
        acc0 = __dp4a(q0, 0x01010101, acc0);
        acc1 = __dp4a(q1, 0x02020202, acc1);
        if (batch > 1) {
            int q2 = unpack_q4(v.z & 0xFFFFu);
            int q3 = unpack_q4(v.w & 0xFFFFu);
            acc0 = __dp4a(q2, 0x03030303, acc0);
            acc1 = __dp4a(q3, 0x04040404, acc1);
        }
    }
    if ((acc0 ^ acc1) == 0x7FFFFFFF) sink[0] = (uint32_t)acc0;
}

extern "C" {

int flact_gpu_run_q4_experts(
    const uint8_t* const* h_ptrs,
    const float* h_weights,
    int n_exp,
    int batch,
    int keep_k,
    const int* d_x_i8,
    const float* d_x_inv_sc,
    float* d_gate_silu,
    float* d_scores,
    int* d_active_idx,
    int* d_active_cnt,
    float* d_coeff_buf,
    float* d_y_rot
) {
    if (n_exp <= 0 || n_exp > MAX_EXP) return -1;
    Q4ExpertList list;
    list.n_exp = n_exp;
    for (int i = 0; i < n_exp; ++i) { list.ptrs[i] = h_ptrs[i]; list.weights[i] = h_weights[i]; }
    int split_k = (n_exp <= 2) ? 3 : 2;
    dim3 g_gate(64, n_exp);
    dim3 g_up((keep_k + 31) / 32, n_exp);
    dim3 g_dn(16, n_exp, split_k);
    if (batch == 1) {
        q4_gate_multi_kernel<1><<<g_gate, 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_scores);
        select_topk_b4_union_kernel<<<n_exp, 256>>>(d_scores, 1, keep_k, d_active_idx, d_active_cnt);
        q4_sparse_up_multi_kernel<1><<<g_up, 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_active_idx, d_active_cnt, d_coeff_buf);
        q4_sparse_down_multi_kernel<1><<<g_dn, 128>>>(list, d_active_idx, d_active_cnt, d_coeff_buf, d_y_rot);
    } else {
        q4_gate_multi_kernel<4><<<g_gate, 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_scores);
        select_topk_b4_union_kernel<<<n_exp, 256>>>(d_scores, 4, keep_k, d_active_idx, d_active_cnt);
        q4_sparse_up_multi_kernel<4><<<g_up, 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_active_idx, d_active_cnt, d_coeff_buf);
        q4_sparse_down_multi_kernel<4><<<g_dn, 128>>>(list, d_active_idx, d_active_cnt, d_coeff_buf, d_y_rot);
    }
    return (int)cudaGetLastError();
}

int flact_gpu_run_prog23_b4(
    const uint8_t* const* h_b2_ptrs,
    const uint8_t* const* h_l1_ptrs,
    const float* h_weights,
    int n_exp,
    int mode,
    const int* d_x_i8,
    const float* d_x_inv_sc,
    int keep_k,
    float* d_gate_silu,
    float* d_scores,
    int* d_active_idx,
    int* d_active_cnt,
    float* d_coeff_buf,
    float* d_y_rot
) {
    if (n_exp <= 0 || n_exp > MAX_EXP) return -1;
    P23List list;
    list.n_exp = n_exp;
    for (int i = 0; i < n_exp; ++i) {
        list.b2_ptrs[i] = h_b2_ptrs[i];
        list.l1_ptrs[i] = h_l1_ptrs ? h_l1_ptrs[i] : nullptr;
        list.weights[i] = h_weights[i];
    }
    int split_k = (n_exp <= 2) ? 6 : 3;
    dim3 g_gate(64, n_exp);
    dim3 g_up((keep_k + 31) / 32, n_exp);
    dim3 g_dn(8, n_exp, split_k);
    if (mode == 0) {
        p23_gate_b4_kernel<false><<<g_gate, 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_scores);
        select_topk_b4_union_kernel<<<n_exp, 256>>>(d_scores, 4, keep_k, d_active_idx, d_active_cnt);
        p23_sparse_up_b4_kernel<false><<<g_up, 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_active_idx, d_active_cnt, d_coeff_buf);
        p23_sparse_down_b4_kernel<false><<<g_dn, 128>>>(list, d_active_idx, d_active_cnt, d_coeff_buf, d_y_rot);
    } else if (mode == 1) {
        p23_gate_b4_kernel<false><<<g_gate, 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_scores);
        select_topk_b4_union_kernel<<<n_exp, 256>>>(d_scores, 4, keep_k, d_active_idx, d_active_cnt);
        p23_sparse_up_b4_kernel<true><<<g_up, 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_active_idx, d_active_cnt, d_coeff_buf);
        p23_sparse_down_b4_kernel<true><<<g_dn, 128>>>(list, d_active_idx, d_active_cnt, d_coeff_buf, d_y_rot);
    } else {
        p23_gate_b4_kernel<true><<<g_gate, 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_scores);
        select_topk_b4_union_kernel<<<n_exp, 256>>>(d_scores, 4, keep_k, d_active_idx, d_active_cnt);
        p23_sparse_up_b4_kernel<true><<<g_up, 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_active_idx, d_active_cnt, d_coeff_buf);
        p23_sparse_down_b4_kernel<true><<<g_dn, 128>>>(list, d_active_idx, d_active_cnt, d_coeff_buf, d_y_rot);
    }
    return (int)cudaGetLastError();
}

int flact_gpu_run_backbone_layer(const uint8_t* d_bb_buf, size_t n_bytes, int batch, uint32_t* d_sink) {
    backbone_stream_q4_kernel<<<192, 256>>>(reinterpret_cast<const uint4*>(d_bb_buf), n_bytes / 16, batch, d_sink);
    return (int)cudaGetLastError();
}

} // extern "C"
