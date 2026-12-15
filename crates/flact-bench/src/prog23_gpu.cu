#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// `.flact2` (FLCT0002) ZERO-LUT Progressive `2+1 bit` CUDA SM 8.9 Engine!
// Runs ALL THREE precision modes from ONE single `.flact2` artifact with ZERO recompilation:
//   Mode 0: Base-2b only (`Q2` Gate + `Q2` Up/Dn, 3.40 MB/exp @ Top-35%)
//   Mode 1: Asymmetric   (`Q2` Gate + `Q3` Up/Dn, 4.10 MB/exp @ Top-35%, Out Cos = 0.892!)
//   Mode 2: Full Q3      (`Q3` Gate + `Q3` Up/Dn, 5.10 MB/exp @ Top-35%, Out Cos = 0.931!)
//
// Exact power-of-2 neuron bundles in FLCT0002:
//   Base-2b expert record (6,324,224 B):
//     [0..32768)              imp[2048], gate_sc2[2048], up_sc2[2048], dn_sc2[2048]
//     [32768..2129920)        gate_base2[2048 * 1024 B]
//     [2129920..6324224)      neurons_base2[2048 * 2048 B]  (up: 1024 B, dn: 1024 B -> exact j << 11!)
//   LSB-1b expert record (3,178,496 B):
//     [0..32768)              gate_sc3[2048], up_sc3[2048], dn_sc3[2048], pad[2048]
//     [32768..1081344)        gate_lsb1[2048 * 512 B]
//     [1081344..3178496)      neurons_lsb1[2048 * 1024 B]   (up: 512 B, dn: 512 B -> exact j << 10!)

static constexpr int HIDDEN = 4096;
static constexpr int MOE_INTER = 2048;
static constexpr int HDR_BYTES = 32768;
static constexpr int B2_VEC_U32 = 256; // 1024 B
static constexpr int L1_VEC_U16 = 256; // 512 B
static constexpr size_t B2_NEURONS_OFF = HDR_BYTES + (size_t)MOE_INTER * 1024;
static constexpr size_t L1_NEURONS_OFF = HDR_BYTES + (size_t)MOE_INTER * 512;
static constexpr int MAX_EXP = 16;

// PROG_BASE2 = {-13, -4, +4, +13} -> 0x0D04FCF3
static constexpr uint32_t BASE2_I8 = 0x0D04FCF3u;
// LLOYD_Q3 = {-18, -11, -6, -2, +2, +6, +11, +18} -> LO=0xFEFAF5EE, HI=0x120B0602
static constexpr uint32_t Q3_I8_LO = 0xFEFAF5EEu;
static constexpr uint32_t Q3_I8_HI = 0x120B0602u;

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ int warp_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ int unpack_q2(uint32_t sel2) {
    return (int)__byte_perm(BASE2_I8, 0u, sel2);
}

__device__ __forceinline__ int unpack_q3(uint32_t sel3) {
    return (int)__byte_perm(Q3_I8_LO, Q3_I8_HI, sel3);
}

struct ExpertV2List {
    const uint8_t* b2_ptrs[MAX_EXP];
    const uint8_t* l1_ptrs[MAX_EXP];
    float weights[MAX_EXP];
    int n_exp;
};

// Stage 1 (Templated <bool GATE_Q3>): 4 rows/warp = 32 rows/block, grid = (64, n_exp)!
template <bool GATE_Q3>
__global__ void p23_gate_b1_kernel(
    ExpertV2List list,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    float* __restrict__ gate_silu_all,
    float* __restrict__ score_all
) {
    __shared__ int s_x[HIDDEN / 4];
    const uint4* src = reinterpret_cast<const uint4*>(x_i8);
    uint4* dst = reinterpret_cast<uint4*>(s_x);
    if (threadIdx.x < 256) dst[threadIdx.x] = src[threadIdx.x];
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
    const float x_sc = x_inv_sc[0];
    float* g_out = gate_silu_all + (size_t)ei * MOE_INTER;
    float* s_out = score_all + (size_t)ei * MOE_INTER;

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int row = row_base + m;
        if (row >= MOE_INTER) break;
        const uint4* row_b2 = reinterpret_cast<const uint4*>(gate_b2 + (size_t)row * B2_VEC_U32);
        const uint2* row_l1 = GATE_Q3 ? reinterpret_cast<const uint2*>(gate_l1 + (size_t)row * L1_VEC_U16) : nullptr;

        int acc = 0;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int v4_idx = lane + k * 32;
            const uint4 cb = row_b2[v4_idx];
            const uint32_t wb[4] = {cb.x, cb.y, cb.z, cb.w};
            const int* xp = s_x + v4_idx * 16;

            if constexpr (GATE_Q3) {
                const uint2 cl = row_l1[v4_idx];
                const uint32_t rl[4] = {
                    cl.x & 0xFFFFu, cl.x >> 16,
                    cl.y & 0xFFFFu, cl.y >> 16
                };
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint32_t w = wb[u];
                    const uint32_t r = rl[u];
                    acc = __dp4a(unpack_q3(((w & 0x3333u) << 1) | (r & 0x1111u)), xp[u * 4 + 0], acc);
                    acc = __dp4a(unpack_q3((((w >> 2) & 0x3333u) << 1) | ((r >> 1) & 0x1111u)), xp[u * 4 + 1], acc);
                    acc = __dp4a(unpack_q3((((w >> 16) & 0x3333u) << 1) | ((r >> 2) & 0x1111u)), xp[u * 4 + 2], acc);
                    acc = __dp4a(unpack_q3((((w >> 18) & 0x3333u) << 1) | ((r >> 3) & 0x1111u)), xp[u * 4 + 3], acc);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint32_t w = wb[u];
                    acc = __dp4a(unpack_q2(w & 0x3333u), xp[u * 4 + 0], acc);
                    acc = __dp4a(unpack_q2((w >> 2) & 0x3333u), xp[u * 4 + 1], acc);
                    acc = __dp4a(unpack_q2((w >> 16) & 0x3333u), xp[u * 4 + 2], acc);
                    acc = __dp4a(unpack_q2((w >> 18) & 0x3333u), xp[u * 4 + 3], acc);
                }
            }
        }
        float val = (float)warp_sum_i32(acc) * (gate_sc[row] * x_sc);
        if (lane == 0) {
            float gs = silu_f(val);
            g_out[row] = gs;
            s_out[row] = fabsf(gs) * imp[row];
        }
    }
}

// Reuse zero-atomic per-warp histogram Top-K from q2_gpu.cu (external symbol? Let's keep self-contained static!)
static __global__ void p23_select_topk_kernel(
    const float* __restrict__ scores_all,
    int keep_k,
    int* __restrict__ active_idx_all,
    int* __restrict__ active_cnt_all
) {
    const int ei = blockIdx.y;
    const float* sc = scores_all + (size_t)ei * MOE_INTER;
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
        float v = sc[r * 256 + threadIdx.x];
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

    uint32_t bin_sum = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) bin_sum += s_whist[w][threadIdx.x];
    s_tot[threadIdx.x] = bin_sum;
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

// Stage 2a (Templated <bool UPDN_Q3>): Power-of-2 neuron bundles (j << 11 / j << 10)!
template <bool UPDN_Q3>
__global__ void p23_sparse_up_b1_kernel(
    ExpertV2List list,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    const float* __restrict__ gate_silu_all,
    const int* __restrict__ active_idx_all,
    const int* __restrict__ active_cnt_all,
    float* __restrict__ coeff_all
) {
    __shared__ int s_x[HIDDEN / 4];
    const uint4* src = reinterpret_cast<const uint4*>(x_i8);
    uint4* dst = reinterpret_cast<uint4*>(s_x);
    if (threadIdx.x < 256) dst[threadIdx.x] = src[threadIdx.x];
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
    const float x_sc = x_inv_sc[0];
    const float w_mul = list.weights[ei];

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int slot = slot_base + m;
        if (slot >= cnt) break;
        const int j = active_idx_all[(size_t)ei * MOE_INTER + slot];
        const uint4* up_b2 = reinterpret_cast<const uint4*>(b2_base + B2_NEURONS_OFF + ((size_t)j << 11));
        const uint2* up_l1 = UPDN_Q3
            ? reinterpret_cast<const uint2*>(l1_base + L1_NEURONS_OFF + ((size_t)j << 10))
            : nullptr;

        int acc = 0;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int v4_idx = lane + k * 32;
            const uint4 cb = up_b2[v4_idx];
            const uint32_t wb[4] = {cb.x, cb.y, cb.z, cb.w};
            const int* xp = s_x + v4_idx * 16;

            if constexpr (UPDN_Q3) {
                const uint2 cl = up_l1[v4_idx];
                const uint32_t rl[4] = {cl.x & 0xFFFFu, cl.x >> 16, cl.y & 0xFFFFu, cl.y >> 16};
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint32_t w = wb[u];
                    const uint32_t r = rl[u];
                    acc = __dp4a(unpack_q3(((w & 0x3333u) << 1) | (r & 0x1111u)), xp[u * 4 + 0], acc);
                    acc = __dp4a(unpack_q3((((w >> 2) & 0x3333u) << 1) | ((r >> 1) & 0x1111u)), xp[u * 4 + 1], acc);
                    acc = __dp4a(unpack_q3((((w >> 16) & 0x3333u) << 1) | ((r >> 2) & 0x1111u)), xp[u * 4 + 2], acc);
                    acc = __dp4a(unpack_q3((((w >> 18) & 0x3333u) << 1) | ((r >> 3) & 0x1111u)), xp[u * 4 + 3], acc);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint32_t w = wb[u];
                    acc = __dp4a(unpack_q2(w & 0x3333u), xp[u * 4 + 0], acc);
                    acc = __dp4a(unpack_q2((w >> 2) & 0x3333u), xp[u * 4 + 1], acc);
                    acc = __dp4a(unpack_q2((w >> 16) & 0x3333u), xp[u * 4 + 2], acc);
                    acc = __dp4a(unpack_q2((w >> 18) & 0x3333u), xp[u * 4 + 3], acc);
                }
            }
        }
        float uval = (float)warp_sum_i32(acc) * (up_sc[j] * x_sc);
        if (lane == 0) {
            coeff_all[(size_t)ei * MOE_INTER + slot] =
                gate_silu_all[(size_t)ei * MOE_INTER + j] * uval * dn_sc[j] * w_mul;
        }
    }
}

// Stage 2b (Templated <bool UPDN_Q3>): Output-tiled + split-K wave-balanced down_proj!
template <bool UPDN_Q3>
__global__ void __launch_bounds__(128, 6) p23_sparse_down_b1_kernel(
    ExpertV2List list,
    const int* __restrict__ active_idx_all,
    const int* __restrict__ active_cnt_all,
    const float* __restrict__ coeff_all,
    float* __restrict__ y_rot
) {
    const int tile = blockIdx.x;
    const int ei = blockIdx.y;
    const int sk = blockIdx.z;
    const int n_sk = gridDim.z;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cnt = active_cnt_all[ei];

    const uint8_t* b2_base = list.b2_ptrs[ei];
    const uint8_t* l1_base = list.l1_ptrs[ei];
    const int* active_idx = active_idx_all + (size_t)ei * MOE_INTER;
    const float* coeff = coeff_all + (size_t)ei * MOE_INTER;
    const int col_u32 = tile * 32 + lane;

    float r[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) r[i] = 0.0f;

    const int step = n_sk * 4;
    for (int slot = sk * 4 + wid; slot < cnt; slot += step) {
        const int j = active_idx[slot];
        const float cf = coeff[slot];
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

        r[0]  = __fmaf_rn(cf, (float)(int8_t)(q0 & 0xFF), r[0]);
        r[1]  = __fmaf_rn(cf, (float)(int8_t)((q0 >> 8) & 0xFF), r[1]);
        r[2]  = __fmaf_rn(cf, (float)(int8_t)((q0 >> 16) & 0xFF), r[2]);
        r[3]  = __fmaf_rn(cf, (float)(int8_t)((q0 >> 24) & 0xFF), r[3]);
        r[4]  = __fmaf_rn(cf, (float)(int8_t)(q1 & 0xFF), r[4]);
        r[5]  = __fmaf_rn(cf, (float)(int8_t)((q1 >> 8) & 0xFF), r[5]);
        r[6]  = __fmaf_rn(cf, (float)(int8_t)((q1 >> 16) & 0xFF), r[6]);
        r[7]  = __fmaf_rn(cf, (float)(int8_t)((q1 >> 24) & 0xFF), r[7]);
        r[8]  = __fmaf_rn(cf, (float)(int8_t)(q2 & 0xFF), r[8]);
        r[9]  = __fmaf_rn(cf, (float)(int8_t)((q2 >> 8) & 0xFF), r[9]);
        r[10] = __fmaf_rn(cf, (float)(int8_t)((q2 >> 16) & 0xFF), r[10]);
        r[11] = __fmaf_rn(cf, (float)(int8_t)((q2 >> 24) & 0xFF), r[11]);
        r[12] = __fmaf_rn(cf, (float)(int8_t)(q3 & 0xFF), r[12]);
        r[13] = __fmaf_rn(cf, (float)(int8_t)((q3 >> 8) & 0xFF), r[13]);
        r[14] = __fmaf_rn(cf, (float)(int8_t)((q3 >> 16) & 0xFF), r[14]);
        r[15] = __fmaf_rn(cf, (float)(int8_t)((q3 >> 24) & 0xFF), r[15]);
    }

    __shared__ float s_red[4][512];
    #pragma unroll
    for (int i = 0; i < 16; ++i) s_red[wid][i * 32 + lane] = r[i];
    __syncthreads();

    #pragma unroll
    for (int k = threadIdx.x; k < 512; k += 128) {
        float sum = s_red[0][k] + s_red[1][k] + s_red[2][k] + s_red[3][k];
        int i = k >> 5;
        int L = k & 31;
        atomicAdd(&y_rot[tile * 512 + L * 16 + i], sum);
    }
}

extern "C" {

// `mode`: 0 = Q2+Q2, 1 = Q2 Gate + Q3 Up/Dn, 2 = Q3 Gate + Q3 Up/Dn
int flact_gpu_run_prog23_b1(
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
    ExpertV2List list;
    list.n_exp = n_exp;
    for (int i = 0; i < n_exp; ++i) {
        list.b2_ptrs[i] = h_b2_ptrs[i];
        list.l1_ptrs[i] = h_l1_ptrs ? h_l1_ptrs[i] : nullptr;
        list.weights[i] = h_weights[i];
    }
    int split_k = (n_exp <= 2) ? 6 : 3;
    dim3 g_gate(64, n_exp);
    dim3 g_topk(1, n_exp);
    dim3 g_up((keep_k + 31) / 32, n_exp);
    dim3 g_dn(8, n_exp, split_k);

    if (mode == 0) {
        p23_gate_b1_kernel<false><<<g_gate, 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_scores);
        p23_select_topk_kernel<<<g_topk, 256>>>(d_scores, keep_k, d_active_idx, d_active_cnt);
        p23_sparse_up_b1_kernel<false><<<g_up, 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_active_idx, d_active_cnt, d_coeff_buf);
        p23_sparse_down_b1_kernel<false><<<g_dn, 128>>>(list, d_active_idx, d_active_cnt, d_coeff_buf, d_y_rot);
    } else if (mode == 1) {
        p23_gate_b1_kernel<false><<<g_gate, 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_scores);
        p23_select_topk_kernel<<<g_topk, 256>>>(d_scores, keep_k, d_active_idx, d_active_cnt);
        p23_sparse_up_b1_kernel<true><<<g_up, 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_active_idx, d_active_cnt, d_coeff_buf);
        p23_sparse_down_b1_kernel<true><<<g_dn, 128>>>(list, d_active_idx, d_active_cnt, d_coeff_buf, d_y_rot);
    } else {
        p23_gate_b1_kernel<true><<<g_gate, 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_scores);
        p23_select_topk_kernel<<<g_topk, 256>>>(d_scores, keep_k, d_active_idx, d_active_cnt);
        p23_sparse_up_b1_kernel<true><<<g_up, 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_active_idx, d_active_cnt, d_coeff_buf);
        p23_sparse_down_b1_kernel<true><<<g_dn, 128>>>(list, d_active_idx, d_active_cnt, d_coeff_buf, d_y_rot);
    }
    return (int)cudaGetLastError();
}

} // extern "C"
