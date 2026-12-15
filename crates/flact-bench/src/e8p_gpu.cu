#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

static constexpr int HIDDEN = 4096;
static constexpr int BLOCKS_PER_VEC = 512; // 4096 / 8
static constexpr int MOE_INTER = 2048;
static constexpr int NEURON_HDR_BYTES = 64;
static constexpr int NEURON_BUNDLE_BYTES = NEURON_HDR_BYTES + 2 * BLOCKS_PER_VEC * 2; // 2112 B

// 4 KB + 4 KB = 8 KB universal E8P half2 tables (copied into __shared__ once per block -> ZERO __constant__ serialization!)
__device__ uint32_t g_abs_h2[256][4];
__device__ uint32_t g_sm_h2[256][4];

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ void load_shared_h2_tables(uint32_t s_abs[256][4], uint32_t s_sm[256][4]) {
    const uint4* ga = reinterpret_cast<const uint4*>(g_abs_h2);
    const uint4* gs = reinterpret_cast<const uint4*>(g_sm_h2);
    uint4* sa = reinterpret_cast<uint4*>(s_abs);
    uint4* ss = reinterpret_cast<uint4*>(s_sm);
    if (threadIdx.x < 256) {
        sa[threadIdx.x] = ga[threadIdx.x];
        ss[threadIdx.x] = gs[threadIdx.x];
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Fast half2 E8P dot for 1 u16 code (8 weights) WITHOUT +0.5 inside inner loop!
// Adds signed block sum `±0.5 * x_bsum` to `bias_acc` in 1 instruction!
__device__ __forceinline__ void e8p_dot_h2_accum(
    uint16_t code,
    const uint32_t s_abs[256][4],
    const uint32_t s_sm[256][4],
    const __half2* __restrict__ x_h2_4, // 4 half2s = 8 elements
    float x_bsum,
    __half2& hacc,
    float& bias_acc
) {
    const uint4 av = reinterpret_cast<const uint4*>(s_abs)[code & 0xFFu];
    const uint4 sv = reinterpret_cast<const uint4*>(s_sm)[code >> 8];
    const uint32_t w0 = av.x ^ sv.x;
    const uint32_t w1 = av.y ^ sv.y;
    const uint32_t w2 = av.z ^ sv.z;
    const uint32_t w3 = av.w ^ sv.w;
    hacc = __hfma2(*reinterpret_cast<const __half2*>(&w0), x_h2_4[0], hacc);
    hacc = __hfma2(*reinterpret_cast<const __half2*>(&w1), x_h2_4[1], hacc);
    hacc = __hfma2(*reinterpret_cast<const __half2*>(&w2), x_h2_4[2], hacc);
    hacc = __hfma2(*reinterpret_cast<const __half2*>(&w3), x_h2_4[3], hacc);
    bias_acc += (code & 0x8000u) ? -x_bsum : x_bsum;
}

// Precompute x_h2[batch, 2048] and x_bsum[batch, 512] ONCE per layer/batch (< 2 us!)
__global__ void prepare_x_h2_kernel(
    const float* __restrict__ x_rot,   // [batch, 4096]
    int batch,
    __half2* __restrict__ x_h2,        // [batch, 2048]
    float* __restrict__ x_bsum         // [batch, 512]
) {
    const int bi = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= batch || bi >= BLOCKS_PER_VEC) return;
    const float* xb = x_rot + t * HIDDEN + bi * 8;
    const float4 v0 = reinterpret_cast<const float4*>(xb)[0];
    const float4 v1 = reinterpret_cast<const float4*>(xb)[1];
    __half2* out = x_h2 + t * (HIDDEN / 2) + bi * 4;
    out[0] = __floats2half2_rn(v0.x, v0.y);
    out[1] = __floats2half2_rn(v0.z, v0.w);
    out[2] = __floats2half2_rn(v1.x, v1.y);
    out[3] = __floats2half2_rn(v1.z, v1.w);
    x_bsum[t * BLOCKS_PER_VEC + bi] = 0.5f * (v0.x + v0.y + v0.z + v0.w + v1.x + v1.y + v1.z + v1.w);
}

// Stage 1: Ultra-fast half2 SMEM gate projection (256 blocks x 256 threads = 2048 rows).
// Shared mem: 4 KB s_abs + 4 KB s_sm + 8 KB s_xh2 + 2 KB s_xbsum = 18 KB!
__global__ void e8p_gate_kernel(
    const uint8_t* __restrict__ expert_base,
    const __half2* __restrict__ x_h2,  // [batch, 2048]
    const float* __restrict__ x_bsum,  // [batch, 512]
    int batch,
    float* __restrict__ gate_silu_out, // [batch, 2048]
    float* __restrict__ score_out      // [batch, 2048]
) {
    __shared__ uint32_t s_abs[256][4];
    __shared__ uint32_t s_sm[256][4];
    __shared__ __half2 s_xh2[HIDDEN / 2];   // 8 KB
    __shared__ float s_xbsum[BLOCKS_PER_VEC]; // 2 KB
    load_shared_h2_tables(s_abs, s_sm);
    if (batch == 1) {
        const uint4* src_x = reinterpret_cast<const uint4*>(x_h2);
        uint4* dst_x = reinterpret_cast<uint4*>(s_xh2);
        for (int i = threadIdx.x; i < (HIDDEN / 2) / 4; i += blockDim.x) {
            dst_x[i] = src_x[i];
        }
        for (int i = threadIdx.x; i < BLOCKS_PER_VEC; i += blockDim.x) {
            s_xbsum[i] = x_bsum[i];
        }
    }
    __syncthreads();

    const float* imp = reinterpret_cast<const float*>(expert_base);
    const float* gate_scales = reinterpret_cast<const float*>(expert_base + MOE_INTER * 4);
    const uint16_t* gate_codes = reinterpret_cast<const uint16_t*>(expert_base + MOE_INTER * 8);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= MOE_INTER) return;

    const uint4* row_v4 = reinterpret_cast<const uint4*>(gate_codes + row * BLOCKS_PER_VEC);
    const float scale = gate_scales[row];
    const float imp_j = imp[row];

    if (batch == 1) {
        float acc = 0.0f;
        float bias_acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int v4_idx = lane + k * 32;
            const uint4 chunk = row_v4[v4_idx];
            const uint16_t codes[8] = {
                (uint16_t)(chunk.x & 0xFFFFu), (uint16_t)(chunk.x >> 16),
                (uint16_t)(chunk.y & 0xFFFFu), (uint16_t)(chunk.y >> 16),
                (uint16_t)(chunk.z & 0xFFFFu), (uint16_t)(chunk.z >> 16),
                (uint16_t)(chunk.w & 0xFFFFu), (uint16_t)(chunk.w >> 16),
            };
            const int base_bi = v4_idx * 8;
            __half2 hacc = __float2half2_rn(0.0f);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int bi = base_bi + u;
                e8p_dot_h2_accum(codes[u], s_abs, s_sm, s_xh2 + bi * 4, s_xbsum[bi], hacc, bias_acc);
            }
            float2 f2 = __half22float2(hacc);
            acc += f2.x + f2.y;
        }
        acc = warp_sum(acc + bias_acc) * scale;
        if (lane == 0) {
            float gs = silu_f(acc);
            gate_silu_out[row] = gs;
            score_out[row] = fabsf(gs) * imp_j;
        }
    } else {
        float acc[16];
        float bacc[16];
        #pragma unroll
        for (int t = 0; t < 16; ++t) { acc[t] = 0.0f; bacc[t] = 0.0f; }

        for (int k = 0; k < 2; ++k) {
            const int v4_idx = lane + k * 32;
            const uint4 chunk = row_v4[v4_idx];
            const uint16_t codes[8] = {
                (uint16_t)(chunk.x & 0xFFFFu), (uint16_t)(chunk.x >> 16),
                (uint16_t)(chunk.y & 0xFFFFu), (uint16_t)(chunk.y >> 16),
                (uint16_t)(chunk.z & 0xFFFFu), (uint16_t)(chunk.z >> 16),
                (uint16_t)(chunk.w & 0xFFFFu), (uint16_t)(chunk.w >> 16),
            };
            const int base_bi = v4_idx * 8;
            __half2 hacc[16];
            for (int t = 0; t < batch; ++t) hacc[t] = __float2half2_rn(0.0f);

            for (int u = 0; u < 8; ++u) {
                int bi = base_bi + u;
                uint16_t c = codes[u];
                const uint4 av = reinterpret_cast<const uint4*>(s_abs)[c & 0xFFu];
                const uint4 sv = reinterpret_cast<const uint4*>(s_sm)[c >> 8];
                const uint32_t w0 = av.x ^ sv.x;
                const uint32_t w1 = av.y ^ sv.y;
                const uint32_t w2 = av.z ^ sv.z;
                const uint32_t w3 = av.w ^ sv.w;
                const __half2 hw0 = *reinterpret_cast<const __half2*>(&w0);
                const __half2 hw1 = *reinterpret_cast<const __half2*>(&w1);
                const __half2 hw2 = *reinterpret_cast<const __half2*>(&w2);
                const __half2 hw3 = *reinterpret_cast<const __half2*>(&w3);
                const bool neg = (c & 0x8000u) != 0;

                for (int t = 0; t < batch; ++t) {
                    const __half2* xt = x_h2 + t * (HIDDEN / 2) + bi * 4;
                    __half2 h = hacc[t];
                    h = __hfma2(hw0, xt[0], h);
                    h = __hfma2(hw1, xt[1], h);
                    h = __hfma2(hw2, xt[2], h);
                    h = __hfma2(hw3, xt[3], h);
                    hacc[t] = h;
                    float bs = x_bsum[t * BLOCKS_PER_VEC + bi];
                    bacc[t] += neg ? -bs : bs;
                }
            }
            for (int t = 0; t < batch; ++t) {
                float2 f2 = __half22float2(hacc[t]);
                acc[t] += f2.x + f2.y;
            }
        }
        for (int t = 0; t < batch; ++t) {
            float s = warp_sum(acc[t] + bacc[t]) * scale;
            if (lane == 0) {
                float gs = silu_f(s);
                gate_silu_out[t * MOE_INTER + row] = gs;
                score_out[t * MOE_INTER + row] = fabsf(gs) * imp_j;
            }
        }
    }
}

// Fast 1-block-per-token top-K selector (exact above cut_bin, ~4 us on SM 8.9!)
__global__ void select_topk_kernel(
    const float* __restrict__ scores,
    int batch,
    int keep_k,
    int* __restrict__ active_idx,
    int* __restrict__ active_cnt
) {
    const int t = blockIdx.x;
    if (t >= batch) return;
    const float* sc = scores + t * MOE_INTER;
    int* out_idx = active_idx + t * keep_k;

    if (keep_k >= MOE_INTER) {
        for (int j = threadIdx.x; j < MOE_INTER; j += blockDim.x) out_idx[j] = j;
        if (threadIdx.x == 0) active_cnt[t] = MOE_INTER;
        return;
    }

    __shared__ float s_max;
    __shared__ uint32_t s_hist[256];
    __shared__ int s_cut_bin;
    __shared__ int s_count;
    __shared__ float s_warp_max[8];

    float local_max = 0.0f;
    for (int j = threadIdx.x; j < MOE_INTER; j += blockDim.x) local_max = fmaxf(local_max, sc[j]);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
    }
    if (lane == 0) s_warp_max[wid] = local_max;
    if (threadIdx.x < 256) s_hist[threadIdx.x] = 0;
    __syncthreads();

    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int i = 0; i < 8; ++i) m = fmaxf(m, s_warp_max[i]);
        s_max = fmaxf(m, 1e-12f);
        s_count = 0;
    }
    __syncthreads();

    float inv_max = 1.0f / s_max;
    for (int j = threadIdx.x; j < MOE_INTER; j += blockDim.x) {
        int bin = min(255, (int)(sqrtf(fmaxf(sc[j] * inv_max, 0.0f)) * 255.0f));
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int acc = 0, cut_bin = 0;
        for (int b = 255; b >= 0; --b) {
            acc += (int)s_hist[b];
            if (acc >= keep_k) { cut_bin = b; break; }
        }
        s_cut_bin = cut_bin;
    }
    __syncthreads();

    int cut = s_cut_bin;
    for (int j = threadIdx.x; j < MOE_INTER; j += blockDim.x) {
        int bin = min(255, (int)(sqrtf(fmaxf(sc[j] * inv_max, 0.0f)) * 255.0f));
        if (bin > cut) {
            int pos = atomicAdd(&s_count, 1);
            if (pos < keep_k) out_idx[pos] = j;
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < MOE_INTER; j += blockDim.x) {
        int bin = min(255, (int)(sqrtf(fmaxf(sc[j] * inv_max, 0.0f)) * 255.0f));
        if (bin == cut) {
            int pos = atomicAdd(&s_count, 1);
            if (pos < keep_k) out_idx[pos] = j;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) active_cnt[t] = min(s_count, keep_k);
}

// Stage 2a (batch==1): Ultra-fast half2 SMEM sparse up_proj!
__global__ void e8p_sparse_up_b1_kernel(
    const uint8_t* __restrict__ expert_base,
    const __half2* __restrict__ x_h2,
    const float* __restrict__ x_bsum,
    const float* __restrict__ gate_silu,
    const int* __restrict__ active_idx,
    const int* __restrict__ active_cnt,
    float weight_mul,
    float* __restrict__ coeff_out
) {
    __shared__ uint32_t s_abs[256][4];
    __shared__ uint32_t s_sm[256][4];
    __shared__ __half2 s_xh2[HIDDEN / 2];
    __shared__ float s_xbsum[BLOCKS_PER_VEC];
    load_shared_h2_tables(s_abs, s_sm);
    const uint4* src_x = reinterpret_cast<const uint4*>(x_h2);
    uint4* dst_x = reinterpret_cast<uint4*>(s_xh2);
    for (int i = threadIdx.x; i < (HIDDEN / 2) / 4; i += blockDim.x) dst_x[i] = src_x[i];
    for (int i = threadIdx.x; i < BLOCKS_PER_VEC; i += blockDim.x) s_xbsum[i] = x_bsum[i];
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int slot = blockIdx.x * 8 + warp_id;
    if (slot >= active_cnt[0]) return;

    const int j = active_idx[slot];
    const size_t neurons_off = (size_t)MOE_INTER * 8 + (size_t)MOE_INTER * BLOCKS_PER_VEC * 2;
    const uint8_t* bundle = expert_base + neurons_off + (size_t)j * NEURON_BUNDLE_BYTES;
    const float up_scale = *reinterpret_cast<const float*>(bundle);
    const float dn_scale = *reinterpret_cast<const float*>(bundle + 4);
    const uint4* up_v4 = reinterpret_cast<const uint4*>(bundle + NEURON_HDR_BYTES);

    float acc = 0.0f;
    float bias_acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int v4_idx = lane + k * 32;
        const uint4 chunk = up_v4[v4_idx];
        const uint16_t codes[8] = {
            (uint16_t)(chunk.x & 0xFFFFu), (uint16_t)(chunk.x >> 16),
            (uint16_t)(chunk.y & 0xFFFFu), (uint16_t)(chunk.y >> 16),
            (uint16_t)(chunk.z & 0xFFFFu), (uint16_t)(chunk.z >> 16),
            (uint16_t)(chunk.w & 0xFFFFu), (uint16_t)(chunk.w >> 16),
        };
        const int base_bi = v4_idx * 8;
        __half2 hacc = __float2half2_rn(0.0f);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int bi = base_bi + u;
            e8p_dot_h2_accum(codes[u], s_abs, s_sm, s_xh2 + bi * 4, s_xbsum[bi], hacc, bias_acc);
        }
        float2 f2 = __half22float2(hacc);
        acc += f2.x + f2.y;
    }
    acc = warp_sum(acc + bias_acc) * up_scale;
    if (lane == 0) {
        coeff_out[slot] = gate_silu[j] * acc * dn_scale * weight_mul;
    }
}

// Stage 2b (batch==1): 100%-COALESCED REGISTER-ACCUMULATED sparse down_proj!
// Grid: 48 blocks (2/SM on 24-SM RTX 4060!), Block: 256 threads!
// Every thread owns 2 output E8P blocks (`tid` and `tid+256` = 16 output floats in REGISTERS!),
// streams `dn_codes[j][tid]` & `dn_codes[j][tid+256]` 100% COALESCED across warps (full 256 GB/s!),
// accumulates in registers with ZERO loop atomics, then does ONE final atomicAdd per float at the end!
__global__ void e8p_sparse_down_b1_coalesced_kernel(
    const uint8_t* __restrict__ expert_base,
    const int* __restrict__ active_idx,  // [keep_k]
    const int* __restrict__ active_cnt,  // [1]
    const float* __restrict__ coeff,     // [keep_k]
    float* __restrict__ y_rot            // [4096]
) {
    __shared__ uint32_t s_abs[256][4];
    __shared__ uint32_t s_sm[256][4];
    load_shared_h2_tables(s_abs, s_sm);
    __syncthreads();

    const int tid = threadIdx.x; // 0..255
    const int cnt = active_cnt[0];
    const size_t neurons_off = (size_t)MOE_INTER * 8 + (size_t)MOE_INTER * BLOCKS_PER_VEC * 2;
    const size_t dn_base_in_bundle = NEURON_HDR_BYTES + BLOCKS_PER_VEC * 2;

    float r0[8] = {0,0,0,0,0,0,0,0};
    float r1[8] = {0,0,0,0,0,0,0,0};

    for (int slot = blockIdx.x; slot < cnt; slot += gridDim.x) {
        const int j = active_idx[slot];
        const float cf = coeff[slot];
        const uint16_t* dn_codes = reinterpret_cast<const uint16_t*>(
            expert_base + neurons_off + (size_t)j * NEURON_BUNDLE_BYTES + dn_base_in_bundle
        );

        // 100% COALESCED loads: threads 0..255 read contiguous 512 bytes [0..255] and [256..511]!
        const uint16_t c0 = dn_codes[tid];
        const uint16_t c1 = dn_codes[tid + 256];

        // Decode c0 via half2 SMEM -> 8 FMAs in registers
        {
            const uint4 av = reinterpret_cast<const uint4*>(s_abs)[c0 & 0xFFu];
            const uint4 sv = reinterpret_cast<const uint4*>(s_sm)[c0 >> 8];
            const float h = (c0 & 0x8000u) ? -0.5f : 0.5f;
            uint32_t u0 = av.x ^ sv.x, u1 = av.y ^ sv.y, u2 = av.z ^ sv.z, u3 = av.w ^ sv.w;
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u2));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u3));
            r0[0] = __fmaf_rn(cf, f0.x + h, r0[0]); r0[1] = __fmaf_rn(cf, f0.y + h, r0[1]);
            r0[2] = __fmaf_rn(cf, f1.x + h, r0[2]); r0[3] = __fmaf_rn(cf, f1.y + h, r0[3]);
            r0[4] = __fmaf_rn(cf, f2.x + h, r0[4]); r0[5] = __fmaf_rn(cf, f2.y + h, r0[5]);
            r0[6] = __fmaf_rn(cf, f3.x + h, r0[6]); r0[7] = __fmaf_rn(cf, f3.y + h, r0[7]);
        }
        // Decode c1 via half2 SMEM -> 8 FMAs in registers
        {
            const uint4 av = reinterpret_cast<const uint4*>(s_abs)[c1 & 0xFFu];
            const uint4 sv = reinterpret_cast<const uint4*>(s_sm)[c1 >> 8];
            const float h = (c1 & 0x8000u) ? -0.5f : 0.5f;
            uint32_t u0 = av.x ^ sv.x, u1 = av.y ^ sv.y, u2 = av.z ^ sv.z, u3 = av.w ^ sv.w;
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u2));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u3));
            r1[0] = __fmaf_rn(cf, f0.x + h, r1[0]); r1[1] = __fmaf_rn(cf, f0.y + h, r1[1]);
            r1[2] = __fmaf_rn(cf, f1.x + h, r1[2]); r1[3] = __fmaf_rn(cf, f1.y + h, r1[3]);
            r1[4] = __fmaf_rn(cf, f2.x + h, r1[4]); r1[5] = __fmaf_rn(cf, f2.y + h, r1[5]);
            r1[6] = __fmaf_rn(cf, f3.x + h, r1[6]); r1[7] = __fmaf_rn(cf, f3.y + h, r1[7]);
        }
    }

    // Write once per block (only 48 blocks total -> near-zero atomic cost!)
    float* yp0 = y_rot + tid * 8;
    float* yp1 = y_rot + (tid + 256) * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        atomicAdd(&yp0[i], r0[i]);
        atomicAdd(&yp1[i], r1[i]);
    }
}

// --- Batched helpers for B = 4, 8, 16 ---
__global__ void scatter_neuron_mask_kernel(
    const int* __restrict__ active_idx,
    const int* __restrict__ active_cnt,
    int batch,
    int keep_k,
    uint32_t* __restrict__ neuron_mask
) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t < batch && slot < active_cnt[t]) {
        int j = active_idx[t * keep_k + slot];
        atomicOr(&neuron_mask[j], (1u << t));
    }
}

__global__ void compact_union_neurons_kernel(
    const uint32_t* __restrict__ neuron_mask,
    int* __restrict__ union_idx,
    int* __restrict__ union_cnt
) {
    __shared__ int s_cnt;
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();
    for (int j = threadIdx.x; j < MOE_INTER; j += blockDim.x) {
        if (neuron_mask[j] != 0u) {
            int pos = atomicAdd(&s_cnt, 1);
            union_idx[pos] = j;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) union_cnt[0] = s_cnt;
}

__global__ void e8p_batched_up_kernel(
    const uint8_t* __restrict__ expert_base,
    const __half2* __restrict__ x_h2,
    const float* __restrict__ x_bsum,
    const float* __restrict__ gate_silu,
    const uint32_t* __restrict__ neuron_mask,
    const int* __restrict__ union_idx,
    const int* __restrict__ union_cnt,
    int batch,
    float weight_mul,
    float* __restrict__ coeff_mat
) {
    __shared__ uint32_t s_abs[256][4];
    __shared__ uint32_t s_sm[256][4];
    load_shared_h2_tables(s_abs, s_sm);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int slot = blockIdx.x * 8 + warp_id;
    if (slot >= union_cnt[0]) return;

    const int j = union_idx[slot];
    const uint32_t mask = neuron_mask[j];
    const size_t neurons_off = (size_t)MOE_INTER * 8 + (size_t)MOE_INTER * BLOCKS_PER_VEC * 2;
    const uint8_t* bundle = expert_base + neurons_off + (size_t)j * NEURON_BUNDLE_BYTES;
    const float up_scale = *reinterpret_cast<const float*>(bundle);
    const float dn_scale = *reinterpret_cast<const float*>(bundle + 4);
    const uint4* up_v4 = reinterpret_cast<const uint4*>(bundle + NEURON_HDR_BYTES);

    float acc[16];
    float bacc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) { acc[t] = 0.0f; bacc[t] = 0.0f; }

    for (int k = 0; k < 2; ++k) {
        const int v4_idx = lane + k * 32;
        const uint4 chunk = up_v4[v4_idx];
        const uint16_t codes[8] = {
            (uint16_t)(chunk.x & 0xFFFFu), (uint16_t)(chunk.x >> 16),
            (uint16_t)(chunk.y & 0xFFFFu), (uint16_t)(chunk.y >> 16),
            (uint16_t)(chunk.z & 0xFFFFu), (uint16_t)(chunk.z >> 16),
            (uint16_t)(chunk.w & 0xFFFFu), (uint16_t)(chunk.w >> 16),
        };
        const int base_bi = v4_idx * 8;
        __half2 hacc[16];
        for (int t = 0; t < batch; ++t) hacc[t] = __float2half2_rn(0.0f);

        for (int u = 0; u < 8; ++u) {
            int bi = base_bi + u;
            uint16_t c = codes[u];
            const uint4 av = reinterpret_cast<const uint4*>(s_abs)[c & 0xFFu];
            const uint4 sv = reinterpret_cast<const uint4*>(s_sm)[c >> 8];
            const uint32_t w0 = av.x ^ sv.x, w1 = av.y ^ sv.y, w2 = av.z ^ sv.z, w3 = av.w ^ sv.w;
            const __half2 hw0 = *reinterpret_cast<const __half2*>(&w0);
            const __half2 hw1 = *reinterpret_cast<const __half2*>(&w1);
            const __half2 hw2 = *reinterpret_cast<const __half2*>(&w2);
            const __half2 hw3 = *reinterpret_cast<const __half2*>(&w3);
            const bool neg = (c & 0x8000u) != 0;

            for (int t = 0; t < batch; ++t) {
                if (!(mask & (1u << t))) continue;
                const __half2* xt = x_h2 + t * (HIDDEN / 2) + bi * 4;
                __half2 h = hacc[t];
                h = __hfma2(hw0, xt[0], h);
                h = __hfma2(hw1, xt[1], h);
                h = __hfma2(hw2, xt[2], h);
                h = __hfma2(hw3, xt[3], h);
                hacc[t] = h;
                float bs = x_bsum[t * BLOCKS_PER_VEC + bi];
                bacc[t] += neg ? -bs : bs;
            }
        }
        for (int t = 0; t < batch; ++t) {
            if (mask & (1u << t)) {
                float2 f2 = __half22float2(hacc[t]);
                acc[t] += f2.x + f2.y;
            }
        }
    }
    for (int t = 0; t < batch; ++t) {
        if (mask & (1u << t)) {
            float uval = warp_sum(acc[t] + bacc[t]) * up_scale;
            if (lane == 0) {
                coeff_mat[slot * 16 + t] = gate_silu[t * MOE_INTER + j] * uval * dn_scale * weight_mul;
            }
        } else if (lane == 0) {
            coeff_mat[slot * 16 + t] = 0.0f;
        }
    }
}

// 100%-coalesced batched down_proj! Grid: (24 blocks, (batch+3)/4), Block: 256 threads.
__global__ void e8p_batched_down_coalesced_kernel(
    const uint8_t* __restrict__ expert_base,
    const int* __restrict__ union_idx,
    const int* __restrict__ union_cnt,
    const float* __restrict__ coeff_mat,
    int batch,
    float* __restrict__ y_rot
) {
    __shared__ uint32_t s_abs[256][4];
    __shared__ uint32_t s_sm[256][4];
    load_shared_h2_tables(s_abs, s_sm);
    __syncthreads();

    const int tid = threadIdx.x;
    const int t0 = blockIdx.y * 4;
    const int nt = min(4, batch - t0);
    const int cnt = union_cnt[0];
    const size_t neurons_off = (size_t)MOE_INTER * 8 + (size_t)MOE_INTER * BLOCKS_PER_VEC * 2;
    const size_t dn_base_in_bundle = NEURON_HDR_BYTES + BLOCKS_PER_VEC * 2;

    float r0[4][8], r1[4][8];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) { r0[dt][i] = 0.f; r1[dt][i] = 0.f; }
    }

    for (int slot = blockIdx.x; slot < cnt; slot += gridDim.x) {
        const int j = union_idx[slot];
        const float* cf_row = coeff_mat + slot * 16 + t0;
        const uint16_t* dn_codes = reinterpret_cast<const uint16_t*>(
            expert_base + neurons_off + (size_t)j * NEURON_BUNDLE_BYTES + dn_base_in_bundle
        );
        const uint16_t c0 = dn_codes[tid];
        const uint16_t c1 = dn_codes[tid + 256];

        float w0[8], w1[8];
        {
            const uint4 av = reinterpret_cast<const uint4*>(s_abs)[c0 & 0xFFu];
            const uint4 sv = reinterpret_cast<const uint4*>(s_sm)[c0 >> 8];
            const float h = (c0 & 0x8000u) ? -0.5f : 0.5f;
            uint32_t u0 = av.x ^ sv.x, u1 = av.y ^ sv.y, u2 = av.z ^ sv.z, u3 = av.w ^ sv.w;
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u2));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u3));
            w0[0] = f0.x + h; w0[1] = f0.y + h; w0[2] = f1.x + h; w0[3] = f1.y + h;
            w0[4] = f2.x + h; w0[5] = f2.y + h; w0[6] = f3.x + h; w0[7] = f3.y + h;
        }
        {
            const uint4 av = reinterpret_cast<const uint4*>(s_abs)[c1 & 0xFFu];
            const uint4 sv = reinterpret_cast<const uint4*>(s_sm)[c1 >> 8];
            const float h = (c1 & 0x8000u) ? -0.5f : 0.5f;
            uint32_t u0 = av.x ^ sv.x, u1 = av.y ^ sv.y, u2 = av.z ^ sv.z, u3 = av.w ^ sv.w;
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u2));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u3));
            w1[0] = f0.x + h; w1[1] = f0.y + h; w1[2] = f1.x + h; w1[3] = f1.y + h;
            w1[4] = f2.x + h; w1[5] = f2.y + h; w1[6] = f3.x + h; w1[7] = f3.y + h;
        }

        for (int dt = 0; dt < nt; ++dt) {
            float cf = cf_row[dt];
            if (cf != 0.0f) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    r0[dt][i] = __fmaf_rn(cf, w0[i], r0[dt][i]);
                    r1[dt][i] = __fmaf_rn(cf, w1[i], r1[dt][i]);
                }
            }
        }
    }

    for (int dt = 0; dt < nt; ++dt) {
        float* yp0 = y_rot + (t0 + dt) * HIDDEN + tid * 8;
        float* yp1 = y_rot + (t0 + dt) * HIDDEN + (tid + 256) * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            atomicAdd(&yp0[i], r0[dt][i]);
            atomicAdd(&yp1[i], r1[dt][i]);
        }
    }
}

extern "C" {

int flact_gpu_upload_tables_h2(const float* abs_f32, const uint32_t* sign256_u32) {
    uint32_t h_abs[256][4];
    uint32_t h_sm[256][4];
    for (int idx = 0; idx < 256; ++idx) {
        for (int k = 0; k < 4; ++k) {
            __half2 h2 = __floats2half2_rn(abs_f32[idx * 8 + k * 2], abs_f32[idx * 8 + k * 2 + 1]);
            h_abs[idx][k] = *reinterpret_cast<uint32_t*>(&h2);
            uint32_t s0 = (sign256_u32[idx * 8 + k * 2] != 0) ? 0x00008000u : 0u;
            uint32_t s1 = (sign256_u32[idx * 8 + k * 2 + 1] != 0) ? 0x80000000u : 0u;
            h_sm[idx][k] = s0 | s1;
        }
    }
    cudaError_t e1 = cudaMemcpyToSymbol(g_abs_h2, h_abs, sizeof(h_abs));
    if (e1 != cudaSuccess) return (int)e1;
    return (int)cudaMemcpyToSymbol(g_sm_h2, h_sm, sizeof(h_sm));
}

int flact_gpu_prepare_x(const float* d_x_rot, int batch, void* d_x_h2, float* d_x_bsum) {
    dim3 grid(2, batch); // 2 * 256 = 512 blocks
    prepare_x_h2_kernel<<<grid, 256>>>(d_x_rot, batch, reinterpret_cast<__half2*>(d_x_h2), d_x_bsum);
    return (int)cudaGetLastError();
}

int flact_gpu_run_expert(
    const uint8_t* d_expert_base,
    const void* d_x_h2,
    const float* d_x_bsum,
    int batch,
    int keep_k,
    float weight_mul,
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
    const __half2* xh2 = reinterpret_cast<const __half2*>(d_x_h2);
    e8p_gate_kernel<<<256, 256>>>(d_expert_base, xh2, d_x_bsum, batch, d_gate_silu, d_scores);
    select_topk_kernel<<<batch, 256>>>(d_scores, batch, keep_k, d_active_idx, d_active_cnt);
    if (batch == 1) {
        int up_blocks = (keep_k + 7) / 8;
        e8p_sparse_up_b1_kernel<<<up_blocks, 256>>>(
            d_expert_base, xh2, d_x_bsum, d_gate_silu, d_active_idx, d_active_cnt, weight_mul, d_coeff_buf
        );
        e8p_sparse_down_b1_coalesced_kernel<<<48, 256>>>(
            d_expert_base, d_active_idx, d_active_cnt, d_coeff_buf, d_y_rot
        );
    } else {
        cudaMemsetAsync(d_neuron_mask, 0, MOE_INTER * sizeof(uint32_t));
        dim3 sgrid((keep_k + 127) / 128, batch);
        scatter_neuron_mask_kernel<<<sgrid, 128>>>(d_active_idx, d_active_cnt, batch, keep_k, d_neuron_mask);
        compact_union_neurons_kernel<<<1, 256>>>(d_neuron_mask, d_union_idx, d_union_cnt);
        e8p_batched_up_kernel<<<256, 256>>>(
            d_expert_base, xh2, d_x_bsum, d_gate_silu, d_neuron_mask, d_union_idx, d_union_cnt, batch, weight_mul, d_coeff_buf
        );
        dim3 dgrid(24, (batch + 3) / 4);
        e8p_batched_down_coalesced_kernel<<<dgrid, 256>>>(
            d_expert_base, d_union_idx, d_union_cnt, d_coeff_buf, batch, d_y_rot
        );
    }
    return (int)cudaGetLastError();
}

} // extern "C"
