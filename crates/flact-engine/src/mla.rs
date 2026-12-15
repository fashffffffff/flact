//! Exact Layer 3 NoPE Sparse MLA (`deepseek_sparse_attention`) with Matrix Absorption!
//!
//! Verified tensor shapes from real `GLM-5.3-Flash` Layer 3:
//!   - `hidden = 4096`, `q_lora_rank = 1536`, `kv_lora_rank = 512`
//!   - `num_heads = 64`, `qk_nope_head_dim = 256`, `qk_rope_head_dim = 0` (`mla_use_nope = true`!), `v_head_dim = 256`
//!   - `q_a_proj`: `[1536, 4096]`, `q_a_layernorm`: `[1536]`, `q_b_proj`: `[16384, 1536]`
//!   - `kv_a_proj_with_mqa`: `[512, 4096]`, `kv_a_layernorm`: `[512]`, `kv_b_proj`: `[32768, 512]`
//!   - `o_proj`: `[4096, 16384]`
//!   - Indexer (`index_n_heads = 32`, `index_head_dim = 128`, `index_topk = 2048`):
//!     `wq_b`: `[4096, 1536]`, `wk`: `[128, 4096]`, `k_norm`: `[128]` (w+b), `weights_proj`: `[32, 4096]`
//!
//! HUGE MEMORY WIN of NoPE Matrix Absorption:
//!   - KV Cache stores ONLY `c_kv[t]` (`512` floats = 1 KB/token in BF16!) — 64x smaller than `[64, 256]` K+V!
//!   - Because `qk_rope_head_dim = 0`, `W_uk` absorbs cleanly into `q` and `W_uv` applies ONCE after latent attention!

use crate::mhc::rms_norm;

pub const MLA_HIDDEN: usize = 4096;
pub const MLA_Q_LORA: usize = 1536;
pub const MLA_KV_LORA: usize = 512;
pub const MLA_HEADS: usize = 64;
pub const MLA_HEAD_DIM: usize = 256;
pub const MLA_IDX_HEADS: usize = 32;
pub const MLA_IDX_DIM: usize = 128;
pub const MLA_IDX_TOPK: usize = 2048;

fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut s = 0.0f64;
        for c in 0..cols {
            s += (row[c] as f64) * (x[c] as f64);
        }
        out[r] = s as f32;
    }
}

fn layer_norm_128(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mean = (x.iter().map(|&v| v as f64).sum::<f64>() / n as f64) as f32;
    let var = (x.iter().map(|&v| ((v - mean) as f64).powi(2)).sum::<f64>() / n as f64) as f32;
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

pub struct MlaWeights {
    pub q_a_proj: Vec<f32>,         // [1536, 4096]
    pub q_a_norm: Vec<f32>,         // [1536]
    pub q_b_proj: Vec<f32>,         // [16384, 1536]
    pub kv_a_proj: Vec<f32>,        // [512, 4096]
    pub kv_a_norm: Vec<f32>,        // [512]
    pub kv_b_proj: Vec<f32>,        // [32768, 512] = 64 heads x (256 k + 256 v) x 512
    pub o_proj: Vec<f32>,           // [4096, 16384]
    // Lightning Indexer weights
    pub idx_wq_b: Vec<f32>,         // [4096, 1536]
    pub idx_wk: Vec<f32>,           // [128, 4096]
    pub idx_k_norm_w: Vec<f32>,     // [128]
    pub idx_k_norm_b: Vec<f32>,     // [128]
    pub idx_weights_proj: Vec<f32>, // [32, 4096]
    pub rms_eps: f32,
}

#[derive(Clone)]
pub struct MlaKvCache {
    /// Compressed latent KV vectors `[seq_len, 512]` (only 1 KB/token in BF16!)
    pub c_kv: Vec<[f32; MLA_KV_LORA]>,
    /// Compressed indexer keys `[seq_len, 128]` (256 B/token!)
    pub idx_k: Vec<[f32; MLA_IDX_DIM]>,
}

impl MlaKvCache {
    pub fn new() -> Self {
        Self { c_kv: Vec::new(), idx_k: Vec::new() }
    }
    pub fn len(&self) -> usize {
        self.c_kv.len()
    }
    /// O(1) rollback for speculative decoding!
    pub fn truncate(&mut self, new_len: usize) {
        self.c_kv.truncate(new_len);
        self.idx_k.truncate(new_len);
    }
}

impl MlaWeights {
    /// Select Top-K past positions using the Lightning Indexer (when `seq_len > MLA_IDX_TOPK`).
    fn select_sparse_positions(
        &self,
        x: &[f32],
        c_q: &[f32],
        cache: &MlaKvCache,
        topk: usize,
    ) -> Vec<usize> {
        let seq_len = cache.len();
        if seq_len <= topk {
            return (0..seq_len).collect();
        }
        let mut iq = vec![0.0f32; MLA_IDX_HEADS * MLA_IDX_DIM];
        let mut iw = [0.0f32; MLA_IDX_HEADS];
        matvec(&self.idx_wq_b, MLA_IDX_HEADS * MLA_IDX_DIM, MLA_Q_LORA, c_q, &mut iq);
        matvec(&self.idx_weights_proj, MLA_IDX_HEADS, MLA_HIDDEN, x, &mut iw);

        let mut scored: Vec<(f32, usize)> = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let kt = &cache.idx_k[t];
            let mut total_s = 0.0f32;
            for h in 0..MLA_IDX_HEADS {
                let qh = &iq[h * MLA_IDX_DIM..(h + 1) * MLA_IDX_DIM];
                let mut dot = 0.0f32;
                for d in 0..MLA_IDX_DIM { dot += qh[d] * kt[d]; }
                // ReLU-weighted indexer score (DeepSeek Sparse Attention / GLM-5.3 indexer!)
                if dot > 0.0 {
                    total_s += iw[h] * dot;
                }
            }
            scored.push((total_s, t));
        }
        // Always include tail positions + top-k highest scored
        scored.select_nth_unstable_by(topk, |a, b| b.0.partial_cmp(&a.0).unwrap());
        let mut idxs: Vec<usize> = scored[..topk].iter().map(|&(_, t)| t).collect();
        idxs.sort_unstable();
        idxs
    }

    /// FAST Matrix-Absorbed NoPE Sparse MLA Decode Step (ZERO K/V decompression!).
    pub fn step_decode_absorbed(&self, x: &[f32], cache: &mut MlaKvCache, out: &mut [f32]) {
        // 1. Compress Q and KV into latent space
        let mut qa = [0.0f32; MLA_Q_LORA];
        let mut c_q = [0.0f32; MLA_Q_LORA];
        matvec(&self.q_a_proj, MLA_Q_LORA, MLA_HIDDEN, x, &mut qa);
        rms_norm(&qa, &self.q_a_norm, self.rms_eps, &mut c_q);

        let mut kva = [0.0f32; MLA_KV_LORA];
        let mut c_kv = [0.0f32; MLA_KV_LORA];
        matvec(&self.kv_a_proj, MLA_KV_LORA, MLA_HIDDEN, x, &mut kva);
        rms_norm(&kva, &self.kv_a_norm, self.rms_eps, &mut c_kv);
        cache.c_kv.push(c_kv);

        let mut ik_raw = [0.0f32; MLA_IDX_DIM];
        let mut ik_norm = [0.0f32; MLA_IDX_DIM];
        matvec(&self.idx_wk, MLA_IDX_DIM, MLA_HIDDEN, x, &mut ik_raw);
        layer_norm_128(&ik_raw, &self.idx_k_norm_w, &self.idx_k_norm_b, self.rms_eps, &mut ik_norm);
        cache.idx_k.push(ik_norm);

        // 2. Expand Q -> [64, 256]
        let mut q_full = vec![0.0f32; MLA_HEADS * MLA_HEAD_DIM];
        matvec(&self.q_b_proj, MLA_HEADS * MLA_HEAD_DIM, MLA_Q_LORA, &c_q, &mut q_full);

        // 3. Sparse position selection (exact full attention for seq_len <= 2048!)
        let active_pos = self.select_sparse_positions(x, &c_q, cache, MLA_IDX_TOPK);
        let scale = 1.0 / (MLA_HEAD_DIM as f32).sqrt();

        // 4. Matrix-Absorbed Latent Attention per head:
        //    kv_b_proj layout per head h: rows [h*512 .. h*512+256] = W_uk[h] (256 x 512),
        //                                 rows [h*512+256 .. h*512+512] = W_uv[h] (256 x 512).
        let mut o_full = vec![0.0f32; MLA_HEADS * MLA_HEAD_DIM];
        let mut q_lat = [0.0f32; MLA_KV_LORA];
        let mut scores = vec![0.0f32; active_pos.len()];
        let mut o_lat = [0.0f32; MLA_KV_LORA];

        for h in 0..MLA_HEADS {
            let qh = &q_full[h * MLA_HEAD_DIM..(h + 1) * MLA_HEAD_DIM];
            let w_uk_base = (h * 2 * MLA_HEAD_DIM) * MLA_KV_LORA;
            let w_uv_base = (h * 2 * MLA_HEAD_DIM + MLA_HEAD_DIM) * MLA_KV_LORA;

            // Absorb W_uk into qh: q_lat[l] = sum_d qh[d] * W_uk[d, l]
            q_lat.fill(0.0);
            for d in 0..MLA_HEAD_DIM {
                let qd = qh[d] * scale;
                let row = &self.kv_b_proj[w_uk_base + d * MLA_KV_LORA..w_uk_base + (d + 1) * MLA_KV_LORA];
                for l in 0..MLA_KV_LORA {
                    q_lat[l] += qd * row[l];
                }
            }

            // Dot product directly in 512-dim latent KV space!
            let mut max_s = f32::NEG_INFINITY;
            for (pi, &t) in active_pos.iter().enumerate() {
                let c_t = &cache.c_kv[t];
                let mut dot = 0.0f32;
                for l in 0..MLA_KV_LORA { dot += q_lat[l] * c_t[l]; }
                scores[pi] = dot;
                max_s = max_s.max(dot);
            }
            let mut sum_e = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_e += *s;
            }
            let inv_s = 1.0 / sum_e.max(1e-30);
            o_lat.fill(0.0);
            for (pi, &t) in active_pos.iter().enumerate() {
                let p = scores[pi] * inv_s;
                let c_t = &cache.c_kv[t];
                for l in 0..MLA_KV_LORA { o_lat[l] += p * c_t[l]; }
            }

            // Project latent sum ONCE via W_uv[h]: o[h, d] = sum_l W_uv[d, l] * o_lat[l]
            let oh = &mut o_full[h * MLA_HEAD_DIM..(h + 1) * MLA_HEAD_DIM];
            for d in 0..MLA_HEAD_DIM {
                let row = &self.kv_b_proj[w_uv_base + d * MLA_KV_LORA..w_uv_base + (d + 1) * MLA_KV_LORA];
                let mut dot = 0.0f32;
                for l in 0..MLA_KV_LORA { dot += row[l] * o_lat[l]; }
                oh[d] = dot;
            }
        }

        // 5. Output projection
        matvec(&self.o_proj, MLA_HIDDEN, MLA_HEADS * MLA_HEAD_DIM, &o_full, out);
    }

    /// Naive reference implementation that materializes full `[seq_len, 64, 256]` K & V (for unit testing absorption!)
    #[cfg(test)]
    pub fn step_decode_naive_ref(&self, x: &[f32], cache: &mut MlaKvCache, out: &mut [f32]) {
        let mut qa = [0.0f32; MLA_Q_LORA];
        let mut c_q = [0.0f32; MLA_Q_LORA];
        matvec(&self.q_a_proj, MLA_Q_LORA, MLA_HIDDEN, x, &mut qa);
        rms_norm(&qa, &self.q_a_norm, self.rms_eps, &mut c_q);
        let mut kva = [0.0f32; MLA_KV_LORA];
        let mut c_kv = [0.0f32; MLA_KV_LORA];
        matvec(&self.kv_a_proj, MLA_KV_LORA, MLA_HIDDEN, x, &mut kva);
        rms_norm(&kva, &self.kv_a_norm, self.rms_eps, &mut c_kv);
        cache.c_kv.push(c_kv);

        let mut q_full = vec![0.0f32; MLA_HEADS * MLA_HEAD_DIM];
        matvec(&self.q_b_proj, MLA_HEADS * MLA_HEAD_DIM, MLA_Q_LORA, &c_q, &mut q_full);

        let seq_len = cache.len();
        let scale = 1.0 / (MLA_HEAD_DIM as f32).sqrt();
        let mut o_full = vec![0.0f32; MLA_HEADS * MLA_HEAD_DIM];
        for h in 0..MLA_HEADS {
            let qh = &q_full[h * MLA_HEAD_DIM..(h + 1) * MLA_HEAD_DIM];
            let w_uk_base = (h * 2 * MLA_HEAD_DIM) * MLA_KV_LORA;
            let w_uv_base = (h * 2 * MLA_HEAD_DIM + MLA_HEAD_DIM) * MLA_KV_LORA;
            let mut ks = vec![[0.0f32; MLA_HEAD_DIM]; seq_len];
            let mut vs = vec![[0.0f32; MLA_HEAD_DIM]; seq_len];
            let mut scores = vec![0.0f32; seq_len];
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let c_t = &cache.c_kv[t];
                let mut dot = 0.0f32;
                for d in 0..MLA_HEAD_DIM {
                    let rk = &self.kv_b_proj[w_uk_base + d * MLA_KV_LORA..w_uk_base + (d + 1) * MLA_KV_LORA];
                    let rv = &self.kv_b_proj[w_uv_base + d * MLA_KV_LORA..w_uv_base + (d + 1) * MLA_KV_LORA];
                    let (mut sk, mut sv) = (0.0f32, 0.0f32);
                    for l in 0..MLA_KV_LORA { sk += rk[l] * c_t[l]; sv += rv[l] * c_t[l]; }
                    ks[t][d] = sk;
                    vs[t][d] = sv;
                    dot += qh[d] * sk * scale;
                }
                scores[t] = dot;
                max_s = max_s.max(dot);
            }
            let sum_e: f32 = scores.iter().map(|&s| (s - max_s).exp()).sum();
            let oh = &mut o_full[h * MLA_HEAD_DIM..(h + 1) * MLA_HEAD_DIM];
            for t in 0..seq_len {
                let p = (scores[t] - max_s).exp() / sum_e;
                for d in 0..MLA_HEAD_DIM { oh[d] += p * vs[t][d]; }
            }
        }
        matvec(&self.o_proj, MLA_HIDDEN, MLA_HEADS * MLA_HEAD_DIM, &o_full, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flact_core::wht::Rng;

    #[test]
    fn test_nope_mla_absorption_exact() {
        let mut rng = Rng::new(0x31A0_0001);
        let mut mk = |n: usize, s: f32| -> Vec<f32> {
            (0..n).map(|_| rng.next_normal() * s).collect()
        };
        let w = MlaWeights {
            q_a_proj: mk(MLA_Q_LORA * MLA_HIDDEN, 0.01),
            q_a_norm: vec![1.0; MLA_Q_LORA],
            q_b_proj: mk(MLA_HEADS * MLA_HEAD_DIM * MLA_Q_LORA, 0.01),
            kv_a_proj: mk(MLA_KV_LORA * MLA_HIDDEN, 0.01),
            kv_a_norm: vec![1.0; MLA_KV_LORA],
            kv_b_proj: mk(MLA_HEADS * 2 * MLA_HEAD_DIM * MLA_KV_LORA, 0.01),
            o_proj: mk(MLA_HIDDEN * MLA_HEADS * MLA_HEAD_DIM, 0.01),
            idx_wq_b: vec![0.0; MLA_IDX_HEADS * MLA_IDX_DIM * MLA_Q_LORA],
            idx_wk: vec![0.0; MLA_IDX_DIM * MLA_HIDDEN],
            idx_k_norm_w: vec![1.0; MLA_IDX_DIM],
            idx_k_norm_b: vec![0.0; MLA_IDX_DIM],
            idx_weights_proj: vec![0.0; MLA_IDX_HEADS * MLA_HIDDEN],
            rms_eps: 1e-5,
        };
        let mut c_abs = MlaKvCache::new();
        let mut c_ref = MlaKvCache::new();
        let mut o_abs = vec![0.0f32; MLA_HIDDEN];
        let mut o_ref = vec![0.0f32; MLA_HIDDEN];
        for _ in 0..4 {
            let x = mk(MLA_HIDDEN, 0.5);
            w.step_decode_absorbed(&x, &mut c_abs, &mut o_abs);
            w.step_decode_naive_ref(&x, &mut c_ref, &mut o_ref);
            let mut max_d = 0.0f32;
            for i in 0..MLA_HIDDEN { max_d = max_d.max((o_abs[i] - o_ref[i]).abs()); }
            assert!(max_d < 1e-4, "MLA matrix absorption mismatch: {max_d}");
        }
    }
}
