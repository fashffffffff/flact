#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// ZERO-LUT, ZERO-ATOMIC-HISTOGRAM, OUTPUT-TILED Q2 CUDA SM 8.9 ENGINE!
// Optimizations v2:
//  1. Gate & Sparse-Up: 4 rows/warp (32 rows/block) -> 4x fewer s_x loads & block startups!
//  2. Top-K Select: Per-warp private histogram + hardware __match_any_sync -> ZERO shared atomics!
//  3. Sparse-Down (B=1): Output-tiled grid=(8, n_exp), 8 warps split slots & reduce in 16KB bank-free SMEM
//     -> 100% coalesced 128B warp reads + 24x fewer global atomics!
//  4. Batched B=16: K-half-tiled s_x[16][512] (32KB static SMEM) -> 100% SMEM hits even at B=16!
//  5. Built-in cudaEvent stage profiler (gate / topk / up / down in microseconds)!

static constexpr int HIDDEN = 4096;
static constexpr int U32_PER_VEC = 256;
static constexpr int MOE_INTER = 2048;
static constexpr int NEURON_HDR_BYTES = 64;
static constexpr int NEURON_BUNDLE_BYTES = NEURON_HDR_BYTES + 2 * U32_PER_VEC * 4; // 2112 B
static constexpr int MAX_EXPERTS_PER_LAUNCH = 16;

// Packed 4 signed int8 Lloyd-optimal Gaussian levels: {-10, -3, +3, +10}
static constexpr uint32_t LLOYD_I8_PACKED = 0x0A03FDF6u;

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

__device__ __forceinline__ int unpack_nibble4(uint32_t sel) {
    return (int)__byte_perm(LLOYD_I8_PACKED, 0u, sel);
}

__global__ void vram_read_bw_kernel(const uint4* __restrict__ src, size_t n_u4, uint32_t* __restrict__ sink) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = idx; i < n_u4; i += stride) {
        uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) sink[0] = acc;
}

__global__ void quant_x_i8_kernel(
    const float* __restrict__ x_rot,
    int batch,
    int* __restrict__ x_i8_packed,
    float* __restrict__ x_inv_scale
) {
    const int t = blockIdx.x;
    if (t >= batch) return;
    const float* xt = x_rot + t * HIDDEN;
    __shared__ float s_max;
    __shared__ float s_wmax[8];
    float lm = 0.0f;
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) lm = fmaxf(lm, fabsf(xt[i]));
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lm = fmaxf(lm, __shfl_down_sync(0xFFFFFFFFu, lm, off));
    if (lane == 0) s_wmax[wid] = lm;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int i = 0; i < 8; ++i) m = fmaxf(m, s_wmax[i]);
        s_max = fmaxf(m, 1e-12f);
        x_inv_scale[t] = s_max / 127.0f;
    }
    __syncthreads();
    float sc = 127.0f / s_max;
    int* out = x_i8_packed + t * (HIDDEN / 4);
    for (int i = threadIdx.x; i < HIDDEN / 4; i += blockDim.x) {
        float4 v = reinterpret_cast<const float4*>(xt)[i];
        uint32_t b0 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.x * sc, -127.0f), 127.0f));
        uint32_t b1 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.y * sc, -127.0f), 127.0f));
        uint32_t b2 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.z * sc, -127.0f), 127.0f));
        uint32_t b3 = (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(v.w * sc, -127.0f), 127.0f));
        out[i] = (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
}

struct ExpertPtrList {
    const uint8_t* ptrs[MAX_EXPERTS_PER_LAUNCH];
    float weights[MAX_EXPERTS_PER_LAUNCH];
    int n_exp;
};

// Stage 1 (B <= 8): 4 rows/warp = 32 rows/block, grid = (64, n_exp)!
template <int B>
__global__ void q2_gate_dp4a_multi_kernel(
    ExpertPtrList list,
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
    const uint8_t* expert_base = list.ptrs[ei];
    const float* imp = reinterpret_cast<const float*>(expert_base);
    const float* gate_scales = reinterpret_cast<const float*>(expert_base + MOE_INTER * 4);
    const uint32_t* gate_q2 = reinterpret_cast<const uint32_t*>(expert_base + MOE_INTER * 8);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = blockIdx.x * 32 + warp_id * 4;
    float* g_out = gate_silu_all + (size_t)ei * B * MOE_INTER;
    float* s_out = score_all + (size_t)ei * B * MOE_INTER;

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int row = row_base + m;
        if (row >= MOE_INTER) break;
        const uint4* row_v4 = reinterpret_cast<const uint4*>(gate_q2 + row * U32_PER_VEC);
        const float scale = gate_scales[row];
        const float imp_j = imp[row];

        int acc[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) acc[t] = 0;

        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int v4_idx = lane + k * 32;
            const uint4 chunk = row_v4[v4_idx];
            const uint32_t words[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t w = words[u];
                const int q0 = unpack_nibble4(w & 0x3333u);
                const int q1 = unpack_nibble4((w >> 2) & 0x3333u);
                const int q2 = unpack_nibble4((w >> 16) & 0x3333u);
                const int q3 = unpack_nibble4((w >> 18) & 0x3333u);
                const int xoff = v4_idx * 16 + u * 4;
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    const int* xp = &s_x[t][xoff];
                    acc[t] = __dp4a(q0, xp[0], acc[t]);
                    acc[t] = __dp4a(q1, xp[1], acc[t]);
                    acc[t] = __dp4a(q2, xp[2], acc[t]);
                    acc[t] = __dp4a(q3, xp[3], acc[t]);
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            float val = (float)warp_sum_i32(acc[t]) * (scale * x_inv_sc[t]);
            if (lane == 0) {
                float gs = silu_f(val);
                g_out[t * MOE_INTER + row] = gs;
                s_out[t * MOE_INTER + row] = fabsf(gs) * imp_j;
            }
        }
    }
}

// Stage 1 (B == 16): K-half-tiled 32KB SMEM so ALL 16 tokens hit SMEM with ZERO DRAM thrashing!
__global__ void q2_gate_dp4a_b16_multi_kernel(
    ExpertPtrList list,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    float* __restrict__ gate_silu_all,
    float* __restrict__ score_all
) {
    __shared__ int s_x[16][512]; // Exact 32 KB!

    const int ei = blockIdx.y;
    const uint8_t* expert_base = list.ptrs[ei];
    const float* imp = reinterpret_cast<const float*>(expert_base);
    const float* gate_scales = reinterpret_cast<const float*>(expert_base + MOE_INTER * 4);
    const uint32_t* gate_q2 = reinterpret_cast<const uint32_t*>(expert_base + MOE_INTER * 8);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = blockIdx.x * 16 + warp_id * 2; // 2 rows/warp = 16 rows/block, grid=(128, n_exp)

    int acc[2][16];
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) acc[m][t] = 0;
    }

    // Two K-halves: k=0 loads elements 0..2047 (512 int32/token), k=1 loads 2048..4095
    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        for (int i = threadIdx.x; i < 16 * 128; i += blockDim.x) {
            int t = i >> 7;
            int idx_u4 = i & 127;
            reinterpret_cast<uint4*>(&s_x[t][0])[idx_u4] =
                reinterpret_cast<const uint4*>(x_i8 + t * 1024 + kh * 512)[idx_u4];
        }
        __syncthreads();

        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int row = row_base + m;
            if (row < MOE_INTER) {
                const uint4* row_v4 = reinterpret_cast<const uint4*>(gate_q2 + row * U32_PER_VEC);
                const uint4 chunk = row_v4[lane + kh * 32];
                const uint32_t words[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint32_t w = words[u];
                    const int q0 = unpack_nibble4(w & 0x3333u);
                    const int q1 = unpack_nibble4((w >> 2) & 0x3333u);
                    const int q2 = unpack_nibble4((w >> 16) & 0x3333u);
                    const int q3 = unpack_nibble4((w >> 18) & 0x3333u);
                    const int xoff = lane * 16 + u * 4;
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) {
                        const int* xp = &s_x[t][xoff];
                        acc[m][t] = __dp4a(q0, xp[0], acc[m][t]);
                        acc[m][t] = __dp4a(q1, xp[1], acc[m][t]);
                        acc[m][t] = __dp4a(q2, xp[2], acc[m][t]);
                        acc[m][t] = __dp4a(q3, xp[3], acc[m][t]);
                    }
                }
            }
        }
        __syncthreads();
    }

    float* g_out = gate_silu_all + (size_t)ei * 16 * MOE_INTER;
    float* s_out = score_all + (size_t)ei * 16 * MOE_INTER;
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int row = row_base + m;
        if (row >= MOE_INTER) break;
        const float scale = gate_scales[row];
        const float imp_j = imp[row];
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            float val = (float)warp_sum_i32(acc[m][t]) * (scale * x_inv_sc[t]);
            if (lane == 0) {
                float gs = silu_f(val);
                g_out[t * MOE_INTER + row] = gs;
                s_out[t * MOE_INTER + row] = fabsf(gs) * imp_j;
            }
        }
    }
}

// Stage 1b: ZERO-ATOMIC per-warp histogram + warp-ballot compaction Top-K!
__global__ void q2_select_topk_multi_kernel(
    const float* __restrict__ scores_all,
    int batch,
    int keep_k,
    int* __restrict__ active_idx_all,
    int* __restrict__ active_cnt_all
) {
    const int t = blockIdx.x;
    const int ei = blockIdx.y;
    const float* sc = scores_all + ((size_t)ei * batch + t) * MOE_INTER;
    int* out_idx = active_idx_all + ((size_t)ei * batch + t) * MOE_INTER;
    int* out_cnt = active_cnt_all + (size_t)ei * batch + t;

    if (keep_k >= MOE_INTER) {
        for (int j = threadIdx.x; j < MOE_INTER; j += blockDim.x) out_idx[j] = j;
        if (threadIdx.x == 0) *out_cnt = MOE_INTER;
        return;
    }

    __shared__ float s_max;
    __shared__ uint16_t s_whist[8][256]; // 4 KB: private histogram per warp -> ZERO shared atomics!
    __shared__ uint32_t s_tot[256];
    __shared__ int s_cut_bin;
    __shared__ int s_count;
    __shared__ float s_wmax[8];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // Clear per-warp histogram (8 iterations per thread)
    #pragma unroll
    for (int w = 0; w < 8; ++w) s_whist[w][threadIdx.x] = 0;

    // Load 8 scores into registers ONCE (saves global reloads!)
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

    // Compute bins in registers + ZERO-ATOMIC warp-private histogram via __match_any_sync!
    const float inv_max = 1.0f / s_max;
    uint8_t my_bin[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int b = min(255, (int)(sqrtf(fmaxf(my_sc[r] * inv_max, 0.0f)) * 255.0f));
        my_bin[r] = (uint8_t)b;
        uint32_t peers = __match_any_sync(0xFFFFFFFFu, b);
        if (lane == (__ffs(peers) - 1)) {
            s_whist[wid][b] += (uint16_t)__popc(peers);
        }
    }
    __syncthreads();

    // Sum 8 warp histograms in parallel (256 threads, 1 bin/thread)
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
    // Warp-aggregated compaction Pass 1 (bin > cut): 1 atomicAdd per warp instead of 32!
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

    // Pass 2 (bin == cut): fill remainder up to keep_k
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

// Stage 2a (B==1, multi-expert): 4 neurons/warp = 32 neurons/block -> 4x fewer s_x loads!
__global__ void q2_sparse_up_b1_multi_kernel(
    ExpertPtrList list,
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
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cnt = active_cnt_all[ei];
    const int slot_base = blockIdx.x * 32 + warp_id * 4;
    if (slot_base >= cnt) return;

    const uint8_t* expert_base = list.ptrs[ei];
    const size_t neurons_off = (size_t)MOE_INTER * 8 + (size_t)MOE_INTER * U32_PER_VEC * 4;
    const float w_mul = list.weights[ei];
    const float x_sc = x_inv_sc[0];

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int slot = slot_base + m;
        if (slot >= cnt) break;
        const int j = active_idx_all[(size_t)ei * MOE_INTER + slot];
        const uint8_t* bundle = expert_base + neurons_off + (size_t)j * NEURON_BUNDLE_BYTES;
        const float up_scale = *reinterpret_cast<const float*>(bundle);
        const float dn_scale = *reinterpret_cast<const float*>(bundle + 4);
        const uint4* up_v4 = reinterpret_cast<const uint4*>(bundle + NEURON_HDR_BYTES);

        int acc = 0;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int v4_idx = lane + k * 32;
            const uint4 chunk = up_v4[v4_idx];
            const uint32_t words[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
            const int* xp = s_x + v4_idx * 16;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t w = words[u];
                acc = __dp4a(unpack_nibble4(w & 0x3333u), xp[u * 4 + 0], acc);
                acc = __dp4a(unpack_nibble4((w >> 2) & 0x3333u), xp[u * 4 + 1], acc);
                acc = __dp4a(unpack_nibble4((w >> 16) & 0x3333u), xp[u * 4 + 2], acc);
                acc = __dp4a(unpack_nibble4((w >> 18) & 0x3333u), xp[u * 4 + 3], acc);
            }
        }
        float uval = (float)warp_sum_i32(acc) * (up_scale * x_sc);
        if (lane == 0) {
            coeff_all[(size_t)ei * MOE_INTER + slot] =
                gate_silu_all[(size_t)ei * MOE_INTER + j] * uval * dn_scale * w_mul;
        }
    }
}

// Stage 2b (B==1, multi-expert): OUTPUT-TILED + SPLIT-K wave-balanced for 24 SMs!
// grid=(8, n_exp, split_k), block=128 (4 warps, 8KB SMEM -> 6 blocks/SM, ZERO wave tail!)
__global__ void __launch_bounds__(128, 6) q2_sparse_down_b1_multi_kernel(
    ExpertPtrList list,
    const int* __restrict__ active_idx_all,
    const int* __restrict__ active_cnt_all,
    const float* __restrict__ coeff_all,
    float* __restrict__ y_rot
) {
    const int tile = blockIdx.x;    // 0..7 (each tile = 32 uint32 = 512 output floats)
    const int ei = blockIdx.y;
    const int sk = blockIdx.z;
    const int n_sk = gridDim.z;
    const int wid = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int cnt = active_cnt_all[ei];

    const uint8_t* expert_base = list.ptrs[ei];
    const int* active_idx = active_idx_all + (size_t)ei * MOE_INTER;
    const float* coeff = coeff_all + (size_t)ei * MOE_INTER;
    const size_t neurons_off = (size_t)MOE_INTER * 8 + (size_t)MOE_INTER * U32_PER_VEC * 4;
    const size_t dn_off_in_bundle = NEURON_HDR_BYTES + U32_PER_VEC * 4;
    const int col_u32 = tile * 32 + lane;

    float r[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) r[i] = 0.0f;

    const int step = n_sk * 4;
    for (int slot = sk * 4 + wid; slot < cnt; slot += step) {
        const int j = active_idx[slot];
        const float cf = coeff[slot];
        const uint32_t* dn_q2 = reinterpret_cast<const uint32_t*>(
            expert_base + neurons_off + (size_t)j * NEURON_BUNDLE_BYTES + dn_off_in_bundle
        );
        const uint32_t w = dn_q2[col_u32]; // 32 lanes -> 128B coalesced line!
        const int q0 = unpack_nibble4(w & 0x3333u);
        const int q1 = unpack_nibble4((w >> 2) & 0x3333u);
        const int q2 = unpack_nibble4((w >> 16) & 0x3333u);
        const int q3 = unpack_nibble4((w >> 18) & 0x3333u);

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

    // Bank-free SMEM reduction across the 4 warps (only 8 KB SMEM!)
    __shared__ float s_red[4][512];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        s_red[wid][i * 32 + lane] = r[i];
    }
    __syncthreads();

    #pragma unroll
    for (int k = threadIdx.x; k < 512; k += 128) {
        float sum = s_red[0][k] + s_red[1][k] + s_red[2][k] + s_red[3][k];
        int i = k >> 5;
        int L = k & 31;
        atomicAdd(&y_rot[tile * 512 + L * 16 + i], sum);
    }
}

// Batched (B > 1) union-mask builder + 4-rows/warp up + output-tiled down!
__global__ void q2_build_union_multi_kernel(
    const int* __restrict__ active_idx_all,
    const int* __restrict__ active_cnt_all,
    int batch,
    uint32_t* __restrict__ neuron_mask_all,
    int* __restrict__ union_idx_all,
    int* __restrict__ union_cnt_all
) {
    const int ei = blockIdx.x;
    uint32_t* mask = neuron_mask_all + (size_t)ei * MOE_INTER;
    int* u_idx = union_idx_all + (size_t)ei * MOE_INTER;
    for (int j = threadIdx.x; j < MOE_INTER; j += blockDim.x) mask[j] = 0u;
    __syncthreads();
    for (int t = 0; t < batch; ++t) {
        const int cnt = active_cnt_all[(size_t)ei * batch + t];
        const int* aidx = active_idx_all + ((size_t)ei * batch + t) * MOE_INTER;
        for (int s = threadIdx.x; s < cnt; s += blockDim.x) atomicOr(&mask[aidx[s]], 1u << t);
    }
    __syncthreads();
    __shared__ int s_cnt;
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    for (int j = threadIdx.x; j < MOE_INTER; j += blockDim.x) {
        bool nz = mask[j] != 0u;
        uint32_t bmask = __ballot_sync(0xFFFFFFFFu, nz);
        if (bmask) {
            int base = 0;
            if (lane == 0) base = atomicAdd(&s_cnt, __popc(bmask));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (nz) u_idx[base + __popc(bmask & ((1u << lane) - 1u))] = j;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) union_cnt_all[ei] = s_cnt;
}

template <int B>
__global__ void q2_batched_up_multi_kernel(
    ExpertPtrList list,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    const float* __restrict__ gate_silu_all,
    const uint32_t* __restrict__ neuron_mask_all,
    const int* __restrict__ union_idx_all,
    const int* __restrict__ union_cnt_all,
    float* __restrict__ coeff_mat_all
) {
    __shared__ int s_x[B][HIDDEN / 4];
    {
        const uint4* src = reinterpret_cast<const uint4*>(x_i8);
        uint4* dst = reinterpret_cast<uint4*>(&s_x[0][0]);
        for (int i = threadIdx.x; i < B * 256; i += blockDim.x) dst[i] = src[i];
    }
    __syncthreads();

    const int ei = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cnt = union_cnt_all[ei];
    const int slot_base = blockIdx.x * 32 + warp_id * 4;
    if (slot_base >= cnt) return;

    const uint8_t* expert_base = list.ptrs[ei];
    const size_t neurons_off = (size_t)MOE_INTER * 8 + (size_t)MOE_INTER * U32_PER_VEC * 4;
    const float* gs_e = gate_silu_all + (size_t)ei * B * MOE_INTER;

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int slot = slot_base + m;
        if (slot >= cnt) break;
        const int j = union_idx_all[(size_t)ei * MOE_INTER + slot];
        const uint32_t mask = neuron_mask_all[(size_t)ei * MOE_INTER + j];
        const uint8_t* bundle = expert_base + neurons_off + (size_t)j * NEURON_BUNDLE_BYTES;
        const float up_scale = *reinterpret_cast<const float*>(bundle);
        const float dn_scale = *reinterpret_cast<const float*>(bundle + 4);
        const uint4* up_v4 = reinterpret_cast<const uint4*>(bundle + NEURON_HDR_BYTES);

        int acc[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) acc[t] = 0;

        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int v4_idx = lane + k * 32;
            const uint4 chunk = up_v4[v4_idx];
            const uint32_t words[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t w = words[u];
                const int q0 = unpack_nibble4(w & 0x3333u);
                const int q1 = unpack_nibble4((w >> 2) & 0x3333u);
                const int q2 = unpack_nibble4((w >> 16) & 0x3333u);
                const int q3 = unpack_nibble4((w >> 18) & 0x3333u);
                const int xoff = v4_idx * 16 + u * 4;
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    const int* xp = &s_x[t][xoff];
                    acc[t] = __dp4a(q0, xp[0], acc[t]);
                    acc[t] = __dp4a(q1, xp[1], acc[t]);
                    acc[t] = __dp4a(q2, xp[2], acc[t]);
                    acc[t] = __dp4a(q3, xp[3], acc[t]);
                }
            }
        }
        float* cf_out = coeff_mat_all + ((size_t)ei * MOE_INTER + slot) * 16;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            if (mask & (1u << t)) {
                float uval = (float)warp_sum_i32(acc[t]) * (up_scale * x_inv_sc[t]);
                if (lane == 0) cf_out[t] = gs_e[t * MOE_INTER + j] * uval * dn_scale * list.weights[ei];
            } else if (lane == 0) {
                cf_out[t] = 0.0f;
            }
        }
    }
}

__global__ void q2_batched_up_b16_multi_kernel(
    ExpertPtrList list,
    const int* __restrict__ x_i8,
    const float* __restrict__ x_inv_sc,
    const float* __restrict__ gate_silu_all,
    const uint32_t* __restrict__ neuron_mask_all,
    const int* __restrict__ union_idx_all,
    const int* __restrict__ union_cnt_all,
    float* __restrict__ coeff_mat_all
) {
    __shared__ int s_x[16][512];
    const int ei = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cnt = union_cnt_all[ei];
    const int slot_base = blockIdx.x * 16 + warp_id * 2;
    const uint8_t* expert_base = list.ptrs[ei];
    const size_t neurons_off = (size_t)MOE_INTER * 8 + (size_t)MOE_INTER * U32_PER_VEC * 4;

    int acc[2][16];
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) acc[m][t] = 0;
    }

    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        for (int i = threadIdx.x; i < 16 * 128; i += blockDim.x) {
            int t = i >> 7;
            int idx_u4 = i & 127;
            reinterpret_cast<uint4*>(&s_x[t][0])[idx_u4] =
                reinterpret_cast<const uint4*>(x_i8 + t * 1024 + kh * 512)[idx_u4];
        }
        __syncthreads();

        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int slot = slot_base + m;
            if (slot < cnt) {
                const int j = union_idx_all[(size_t)ei * MOE_INTER + slot];
                const uint8_t* bundle = expert_base + neurons_off + (size_t)j * NEURON_BUNDLE_BYTES;
                const uint4* up_v4 = reinterpret_cast<const uint4*>(bundle + NEURON_HDR_BYTES);
                const uint4 chunk = up_v4[lane + kh * 32];
                const uint32_t words[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint32_t w = words[u];
                    const int q0 = unpack_nibble4(w & 0x3333u);
                    const int q1 = unpack_nibble4((w >> 2) & 0x3333u);
                    const int q2 = unpack_nibble4((w >> 16) & 0x3333u);
                    const int q3 = unpack_nibble4((w >> 18) & 0x3333u);
                    const int xoff = lane * 16 + u * 4;
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) {
                        const int* xp = &s_x[t][xoff];
                        acc[m][t] = __dp4a(q0, xp[0], acc[m][t]);
                        acc[m][t] = __dp4a(q1, xp[1], acc[m][t]);
                        acc[m][t] = __dp4a(q2, xp[2], acc[m][t]);
                        acc[m][t] = __dp4a(q3, xp[3], acc[m][t]);
                    }
                }
            }
        }
        __syncthreads();
    }

    const float* gs_e = gate_silu_all + (size_t)ei * 16 * MOE_INTER;
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int slot = slot_base + m;
        if (slot >= cnt) break;
        const int j = union_idx_all[(size_t)ei * MOE_INTER + slot];
        const uint32_t mask = neuron_mask_all[(size_t)ei * MOE_INTER + j];
        const uint8_t* bundle = expert_base + neurons_off + (size_t)j * NEURON_BUNDLE_BYTES;
        const float up_scale = *reinterpret_cast<const float*>(bundle);
        const float dn_scale = *reinterpret_cast<const float*>(bundle + 4);
        float* cf_out = coeff_mat_all + ((size_t)ei * MOE_INTER + slot) * 16;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            if (mask & (1u << t)) {
                float uval = (float)warp_sum_i32(acc[m][t]) * (up_scale * x_inv_sc[t]);
                if (lane == 0) cf_out[t] = gs_e[t * MOE_INTER + j] * uval * dn_scale * list.weights[ei];
            } else if (lane == 0) {
                cf_out[t] = 0.0f;
            }
        }
    }
}

template <int B>
__global__ void q2_batched_down_multi_kernel(
    ExpertPtrList list,
    const int* __restrict__ union_idx_all,
    const int* __restrict__ union_cnt_all,
    const float* __restrict__ coeff_mat_all,
    float* __restrict__ y_rot
) {
    const int tile = blockIdx.x;      // 0..7 (32 uint32 = 512 floats)
    const int ei = blockIdx.y;
    const int t0 = blockIdx.z * 4;
    const int wid = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int cnt = union_cnt_all[ei];

    const uint8_t* expert_base = list.ptrs[ei];
    const int* u_idx = union_idx_all + (size_t)ei * MOE_INTER;
    const float* cf_base = coeff_mat_all + (size_t)ei * MOE_INTER * 16;
    const size_t neurons_off = (size_t)MOE_INTER * 8 + (size_t)MOE_INTER * U32_PER_VEC * 4;
    const size_t dn_off_in_bundle = NEURON_HDR_BYTES + U32_PER_VEC * 4;
    const int col_u32 = tile * 32 + lane;

    float r[4][16];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) r[dt][i] = 0.0f;
    }

    for (int slot = wid; slot < cnt; slot += 8) {
        const int j = u_idx[slot];
        const float* cf_row = cf_base + slot * 16 + t0;
        const float c0 = cf_row[0];
        const float c1 = (t0 + 1 < B) ? cf_row[1] : 0.0f;
        const float c2 = (t0 + 2 < B) ? cf_row[2] : 0.0f;
        const float c3 = (t0 + 3 < B) ? cf_row[3] : 0.0f;
        if (c0 == 0.0f && c1 == 0.0f && c2 == 0.0f && c3 == 0.0f) continue;

        const uint32_t* dn_q2 = reinterpret_cast<const uint32_t*>(
            expert_base + neurons_off + (size_t)j * NEURON_BUNDLE_BYTES + dn_off_in_bundle
        );
        const uint32_t w = dn_q2[col_u32];
        const int q0 = unpack_nibble4(w & 0x3333u);
        const int q1 = unpack_nibble4((w >> 2) & 0x3333u);
        const int q2 = unpack_nibble4((w >> 16) & 0x3333u);
        const int q3 = unpack_nibble4((w >> 18) & 0x3333u);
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
        if (c0 != 0.0f) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) r[0][i] = __fmaf_rn(c0, vals[i], r[0][i]);
        }
        if (c1 != 0.0f) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) r[1][i] = __fmaf_rn(c1, vals[i], r[1][i]);
        }
        if (c2 != 0.0f) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) r[2][i] = __fmaf_rn(c2, vals[i], r[2][i]);
        }
        if (c3 != 0.0f) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) r[3][i] = __fmaf_rn(c3, vals[i], r[3][i]);
        }
    }

    __shared__ float s_red[8][512];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        if (t0 + dt >= B) break;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_red[wid][i * 32 + lane] = r[dt][i];
        __syncthreads();
        float* yp = y_rot + (t0 + dt) * HIDDEN + tile * 512;
        #pragma unroll
        for (int k = threadIdx.x; k < 512; k += 256) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_red[w][k];
            int i = k >> 5;
            int L = k & 31;
            atomicAdd(&yp[L * 16 + i], sum);
        }
        __syncthreads();
    }
}

template <int B>
static void dispatch_q2_multi(
    const ExpertPtrList& list,
    const int* d_x_i8,
    const float* d_x_inv_sc,
    int keep_k,
    float* d_gate_silu,
    float* d_scores,
    int* d_active_idx,
    int* d_active_cnt,
    uint32_t* d_neuron_mask,
    float* d_coeff_buf,
    int* d_union_idx,
    int* d_union_cnt,
    float* d_y_rot
) {
    if constexpr (B <= 8) {
        dim3 g_gate(64, list.n_exp);
        q2_gate_dp4a_multi_kernel<B><<<g_gate, 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_scores);
    } else {
        dim3 g_gate(128, list.n_exp);
        q2_gate_dp4a_b16_multi_kernel<<<g_gate, 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_scores);
    }

    dim3 g_topk(B, list.n_exp);
    q2_select_topk_multi_kernel<<<g_topk, 256>>>(d_scores, B, keep_k, d_active_idx, d_active_cnt);

    if constexpr (B == 1) {
        dim3 g_up((keep_k + 31) / 32, list.n_exp);
        q2_sparse_up_b1_multi_kernel<<<g_up, 256>>>(
            list, d_x_i8, d_x_inv_sc, d_gate_silu, d_active_idx, d_active_cnt, d_coeff_buf
        );
        int split_k = (list.n_exp <= 2) ? 6 : (list.n_exp <= 4 ? 3 : 3);
        dim3 g_dn(8, list.n_exp, split_k);
        q2_sparse_down_b1_multi_kernel<<<g_dn, 128>>>(
            list, d_active_idx, d_active_cnt, d_coeff_buf, d_y_rot
        );
    } else {
        q2_build_union_multi_kernel<<<list.n_exp, 256>>>(
            d_active_idx, d_active_cnt, B, d_neuron_mask, d_union_idx, d_union_cnt
        );
        if constexpr (B <= 8) {
            dim3 g_up(64, list.n_exp);
            q2_batched_up_multi_kernel<B><<<g_up, 256>>>(
                list, d_x_i8, d_x_inv_sc, d_gate_silu, d_neuron_mask, d_union_idx, d_union_cnt, d_coeff_buf
            );
        } else {
            dim3 g_up(128, list.n_exp);
            q2_batched_up_b16_multi_kernel<<<g_up, 256>>>(
                list, d_x_i8, d_x_inv_sc, d_gate_silu, d_neuron_mask, d_union_idx, d_union_cnt, d_coeff_buf
            );
        }
        dim3 g_dn(8, list.n_exp, (B + 3) / 4);
        q2_batched_down_multi_kernel<B><<<g_dn, 256>>>(
            list, d_union_idx, d_union_cnt, d_coeff_buf, d_y_rot
        );
    }
}

extern "C" {

int flact_gpu_vram_read_bw(const uint8_t* d_buf, size_t n_bytes, uint32_t* d_sink) {
    vram_read_bw_kernel<<<256, 256>>>(reinterpret_cast<const uint4*>(d_buf), n_bytes / 16, d_sink);
    return (int)cudaGetLastError();
}

int flact_gpu_prepare_x_i8(const float* d_x_rot, int batch, int* d_x_i8, float* d_x_inv_sc) {
    quant_x_i8_kernel<<<batch, 256>>>(d_x_rot, batch, d_x_i8, d_x_inv_sc);
    return (int)cudaGetLastError();
}

int flact_gpu_run_q2_experts_multi(
    const uint8_t* const* h_expert_ptrs,
    const float* h_weights,
    int n_exp,
    const int* d_x_i8,
    const float* d_x_inv_sc,
    int batch,
    int keep_k,
    float* d_gate_silu,
    float* d_scores,
    int* d_active_idx,
    int* d_active_cnt,
    uint32_t* d_neuron_mask,
    float* d_coeff_buf,
    int* d_union_idx,
    int* d_union_cnt,
    float* d_y_rot
) {
    if (n_exp <= 0 || n_exp > MAX_EXPERTS_PER_LAUNCH) return -1;
    ExpertPtrList list;
    list.n_exp = n_exp;
    for (int i = 0; i < n_exp; ++i) {
        list.ptrs[i] = h_expert_ptrs[i];
        list.weights[i] = h_weights[i];
    }
    if (batch == 1) {
        dispatch_q2_multi<1>(list, d_x_i8, d_x_inv_sc, keep_k, d_gate_silu, d_scores, d_active_idx, d_active_cnt, d_neuron_mask, d_coeff_buf, d_union_idx, d_union_cnt, d_y_rot);
    } else if (batch == 4) {
        dispatch_q2_multi<4>(list, d_x_i8, d_x_inv_sc, keep_k, d_gate_silu, d_scores, d_active_idx, d_active_cnt, d_neuron_mask, d_coeff_buf, d_union_idx, d_union_cnt, d_y_rot);
    } else if (batch == 8) {
        dispatch_q2_multi<8>(list, d_x_i8, d_x_inv_sc, keep_k, d_gate_silu, d_scores, d_active_idx, d_active_cnt, d_neuron_mask, d_coeff_buf, d_union_idx, d_union_cnt, d_y_rot);
    } else if (batch == 16) {
        dispatch_q2_multi<16>(list, d_x_i8, d_x_inv_sc, keep_k, d_gate_silu, d_scores, d_active_idx, d_active_cnt, d_neuron_mask, d_coeff_buf, d_union_idx, d_union_cnt, d_y_rot);
    } else {
        return -2;
    }
    return (int)cudaGetLastError();
}

// Per-stage GPU microsecond profiler (B==1) using hardware CUDA events
int flact_gpu_profile_q2_b1(
    const uint8_t* const* h_expert_ptrs,
    const float* h_weights,
    int n_exp,
    const int* d_x_i8,
    const float* d_x_inv_sc,
    int keep_k,
    float* d_gate_silu,
    float* d_scores,
    int* d_active_idx,
    int* d_active_cnt,
    float* d_coeff_buf,
    float* d_y_rot,
    float* out_us_4 // [gate_us, topk_us, up_us, down_us]
) {
    ExpertPtrList list;
    list.n_exp = n_exp;
    for (int i = 0; i < n_exp; ++i) {
        list.ptrs[i] = h_expert_ptrs[i];
        list.weights[i] = h_weights[i];
    }
    cudaEvent_t e0, e1, e2, e3, e4;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    cudaEventCreate(&e3); cudaEventCreate(&e4);

    cudaEventRecord(e0);
    q2_gate_dp4a_multi_kernel<1><<<dim3(64, n_exp), 256>>>(list, d_x_i8, d_x_inv_sc, d_gate_silu, d_scores);
    cudaEventRecord(e1);
    q2_select_topk_multi_kernel<<<dim3(1, n_exp), 256>>>(d_scores, 1, keep_k, d_active_idx, d_active_cnt);
    cudaEventRecord(e2);
    q2_sparse_up_b1_multi_kernel<<<dim3((keep_k + 31) / 32, n_exp), 256>>>(
        list, d_x_i8, d_x_inv_sc, d_gate_silu, d_active_idx, d_active_cnt, d_coeff_buf
    );
    cudaEventRecord(e3);
    int split_k = (n_exp <= 2) ? 6 : 3;
    q2_sparse_down_b1_multi_kernel<<<dim3(8, n_exp, split_k), 128>>>(
        list, d_active_idx, d_active_cnt, d_coeff_buf, d_y_rot
    );
    cudaEventRecord(e4);
    cudaEventSynchronize(e4);

    float ms[4];
    cudaEventElapsedTime(&ms[0], e0, e1);
    cudaEventElapsedTime(&ms[1], e1, e2);
    cudaEventElapsedTime(&ms[2], e2, e3);
    cudaEventElapsedTime(&ms[3], e3, e4);
    for (int i = 0; i < 4; ++i) out_us_4[i] = ms[i] * 1000.0f;

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaEventDestroy(e3); cudaEventDestroy(e4);
    return (int)cudaGetLastError();
}

} // extern "C"
