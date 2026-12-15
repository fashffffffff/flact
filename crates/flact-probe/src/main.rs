mod cuda;
mod exp2;
mod exp3;
mod math;
mod safetensors;

use cuda::{GpuBuf, GpuCtx};
use math::{
    dist_stats, inv_randomized_hadamard_rows, quant_scalar_group128, quant_ternary_group128,
    quant_vq_kmeans, rademacher_signs, randomized_hadamard_rows, rel_l2_and_cos, sigmoid, silu,
    Rng,
};
use safetensors::ShardedModel;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

const NUM_EXPERTS: usize = 288;
const HIDDEN: usize = 4096;
const MOE_INTER: usize = 2048;
const TOP_K: usize = 8;

struct ExpertMats {
    gate: Vec<f32>, // [2048, 4096]
    up: Vec<f32>,   // [2048, 4096]
    down: Vec<f32>, // [4096, 2048]
}

struct MethodMetrics {
    name: String,
    bpp: f32,
    w_rel_l2_sum: f64,
    w_cos_sum: f64,
    out_rel_l2_sum: f64,
    out_cos_sum: f64,
    count: usize,
}

impl MethodMetrics {
    fn new(name: &str, bpp: f32) -> Self {
        Self {
            name: name.to_string(),
            bpp,
            w_rel_l2_sum: 0.0,
            w_cos_sum: 0.0,
            out_rel_l2_sum: 0.0,
            out_cos_sum: 0.0,
            count: 0,
        }
    }
    fn add(&mut self, w_rel: f32, w_cos: f32, o_rel: f32, o_cos: f32) {
        self.w_rel_l2_sum += w_rel as f64;
        self.w_cos_sum += w_cos as f64;
        self.out_rel_l2_sum += o_rel as f64;
        self.out_cos_sum += o_cos as f64;
        self.count += 1;
    }
    fn avg(&self) -> (f32, f32, f32, f32) {
        let c = self.count.max(1) as f64;
        (
            (self.w_rel_l2_sum / c) as f32,
            (self.w_cos_sum / c) as f32,
            (self.out_rel_l2_sum / c) as f32,
            (self.out_cos_sum / c) as f32,
        )
    }
}

fn expert_tensor_names(layer: usize, e: usize, proj: &str) -> (String, String) {
    let w = format!("model.language_model.layers.{layer}.mlp.experts.{e}.{proj}.weight");
    let s = format!("model.language_model.layers.{layer}.mlp.experts.{e}.{proj}.weight_scale_inv");
    (w, s)
}

fn load_expert(model: &ShardedModel, layer: usize, e: usize) -> ExpertMats {
    let (gw, gs) = expert_tensor_names(layer, e, "gate_proj");
    let (uw, us) = expert_tensor_names(layer, e, "up_proj");
    let (dw, ds) = expert_tensor_names(layer, e, "down_proj");
    let (gr, gc, gate) = model.load_fp8_block128(&gw, &gs).expect("load gate");
    let (ur, uc, up) = model.load_fp8_block128(&uw, &us).expect("load up");
    let (dr, dc, down) = model.load_fp8_block128(&dw, &ds).expect("load down");
    assert_eq!((gr, gc), (MOE_INTER, HIDDEN));
    assert_eq!((ur, uc), (MOE_INTER, HIDDEN));
    assert_eq!((dr, dc), (HIDDEN, MOE_INTER));
    ExpertMats { gate, up, down }
}

/// Evaluate SwiGLU on GPU:
/// X[n x 4096], gate[2048 x 4096], up[2048 x 4096], down[4096 x 2048]
/// Returns (hidden[n x 2048], output[n x 4096]).
fn eval_swiglu_gpu(
    gpu: &GpuCtx,
    d_x: &GpuBuf<f32>,
    n_tok: usize,
    gate: &[f32],
    up: &[f32],
    down: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let d_gate = GpuBuf::from_slice(gate);
    let d_up = GpuBuf::from_slice(up);
    let d_down = GpuBuf::from_slice(down);
    let d_g = GpuBuf::<f32>::alloc(n_tok * MOE_INTER);
    let d_u = GpuBuf::<f32>::alloc(n_tok * MOE_INTER);

    // G = X @ gate^T [n x 2048], U = X @ up^T [n x 2048]
    gpu.sgemm_rm(false, true, n_tok, MOE_INTER, HIDDEN, 1.0, d_x, &d_gate, 0.0, &d_g);
    gpu.sgemm_rm(false, true, n_tok, MOE_INTER, HIDDEN, 1.0, d_x, &d_up, 0.0, &d_u);

    let mut g_h = vec![0.0f32; n_tok * MOE_INTER];
    let mut u_h = vec![0.0f32; n_tok * MOE_INTER];
    d_g.copy_to_host(&mut g_h);
    d_u.copy_to_host(&mut u_h);

    let mut hidden = vec![0.0f32; n_tok * MOE_INTER];
    for i in 0..hidden.len() {
        hidden[i] = silu(g_h[i]) * u_h[i];
    }

    let d_hid = GpuBuf::from_slice(&hidden);
    let d_out = GpuBuf::<f32>::alloc(n_tok * HIDDEN);
    // Out = hidden @ down^T [n x 4096]
    gpu.sgemm_rm(false, true, n_tok, HIDDEN, MOE_INTER, 1.0, &d_hid, &d_down, 0.0, &d_out);
    let mut out = vec![0.0f32; n_tok * HIDDEN];
    d_out.copy_to_host(&mut out);
    (hidden, out)
}

/// Compute exact 288x288 Gram matrix G[i,j] = <W_i, W_j>, global mean expert,
/// and shared input/output covariances C_in = sum W_e^T W_e, C_out = sum W_e W_e^T.
fn analyze_all_experts_proj(
    gpu: &GpuCtx,
    model: &ShardedModel,
    layer: usize,
    proj: &str,
    rows: usize,
    cols: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, f32, f32, f32, f32) {
    let t0 = Instant::now();
    let numel = rows * cols;
    let d_cin = GpuBuf::<f32>::alloc(cols * cols);
    let d_cout = GpuBuf::<f32>::alloc(rows * rows);
    d_cin.zero();
    d_cout.zero();

    let mut mean_w = vec![0.0f64; numel];
    let mut frobs = Vec::with_capacity(NUM_EXPERTS);
    let mut std_sum = 0.0f64;
    let mut kurt_sum = 0.0f64;
    let mut max_over_std_sum = 0.0f64;

    // Stream each expert once for C_in, C_out, mean_w, dist stats
    for e in 0..NUM_EXPERTS {
        let (wn, sn) = expert_tensor_names(layer, e, proj);
        let (_, _, w) = model.load_fp8_block128(&wn, &sn).expect("load expert");
        let st = dist_stats(&w);
        frobs.push(st.frob);
        std_sum += st.std as f64;
        kurt_sum += st.kurtosis as f64;
        max_over_std_sum += st.max_over_std as f64;
        for i in 0..numel {
            mean_w[i] += w[i] as f64;
        }
        let d_w = GpuBuf::from_slice(&w);
        // C_in += W^T @ W [cols x cols]
        gpu.sgemm_rm(true, false, cols, cols, rows, 1.0, &d_w, &d_w, 1.0, &d_cin);
        // C_out += W @ W^T [rows x rows]
        gpu.sgemm_rm(false, true, rows, rows, cols, 1.0, &d_w, &d_w, 1.0, &d_cout);
    }
    gpu.sync();

    let inv_e = 1.0 / (NUM_EXPERTS as f64);
    let mean_f32: Vec<f32> = mean_w.iter().map(|&v| (v * inv_e) as f32).collect();

    let mut cin_h = vec![0.0f32; cols * cols];
    let mut cout_h = vec![0.0f32; rows * rows];
    d_cin.copy_to_host(&mut cin_h);
    d_cout.copy_to_host(&mut cout_h);
    let (cin_evals, cin_evecs) = gpu.syevd_desc(&cin_h, cols);
    let (cout_evals, _cout_evecs) = gpu.syevd_desc(&cout_h, rows);

    // Exact 288x288 Gram matrix by streaming 16-row slabs across all 288 experts (<80 MB peak RAM/VRAM!)
    let slab_rows = 16usize;
    let n_slabs = rows / slab_rows;
    let slab_elems = slab_rows * cols; // 16 * 4096 = 65536 (or 16 * 2048 = 32768)
    let fp8_lut = safetensors::build_fp8_e4m3fn_lut();
    let sb_c = (cols + 127) / 128;

    // Pre-fetch raw byte slices & scales for all 288 experts (zero-copy mmap slices!)
    let mut raw_ptrs: Vec<(&[u8], Vec<f32>)> = Vec::with_capacity(NUM_EXPERTS);
    for e in 0..NUM_EXPERTS {
        let (wn, sn) = expert_tensor_names(layer, e, proj);
        let (_, w_raw) = model.raw_bytes(&wn).expect("raw weight");
        let (_, scales) = model.load_f32(&sn).expect("scale");
        raw_ptrs.push((w_raw, scales));
    }

    let d_gram = GpuBuf::<f32>::alloc(NUM_EXPERTS * NUM_EXPERTS);
    d_gram.zero();
    let d_slab = GpuBuf::<f32>::alloc(NUM_EXPERTS * slab_elems);
    let mut slab_host = vec![0.0f32; NUM_EXPERTS * slab_elems];

    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
    let exp_per_t = (NUM_EXPERTS + n_threads - 1) / n_threads;

    for s in 0..n_slabs {
        let r0 = s * slab_rows;
        thread::scope(|sc| {
            for (ti, out_chunk) in slab_host.chunks_mut(exp_per_t * slab_elems).enumerate() {
                let e0 = ti * exp_per_t;
                let e_cnt = out_chunk.len() / slab_elems;
                let rptrs = &raw_ptrs;
                let lut = &fp8_lut;
                sc.spawn(move || {
                    for local_e in 0..e_cnt {
                        let (w_raw, scales) = &rptrs[e0 + local_e];
                        let dst_e = &mut out_chunk[local_e * slab_elems..(local_e + 1) * slab_elems];
                        for dr in 0..slab_rows {
                            let r = r0 + dr;
                            let sr = r >> 7;
                            let scale_row = &scales[sr * sb_c..(sr + 1) * sb_c];
                            let src_row = &w_raw[r * cols..(r + 1) * cols];
                            let dst_row = &mut dst_e[dr * cols..(dr + 1) * cols];
                            for bc in 0..sb_c {
                                let sc_val = scale_row[bc];
                                let c0 = bc << 7;
                                let c1 = (c0 + 128).min(cols);
                                for c in c0..c1 {
                                    dst_row[c] = lut[src_row[c] as usize] * sc_val;
                                }
                            }
                        }
                    }
                });
            }
        });
        d_slab.copy_from_host(&slab_host);
        gpu.sgemm_rm(false, true, NUM_EXPERTS, NUM_EXPERTS, slab_elems, 1.0, &d_slab, &d_slab, 1.0, &d_gram);
    }
    gpu.sync();

    let mut gram_h = vec![0.0f32; NUM_EXPERTS * NUM_EXPERTS];
    d_gram.copy_to_host(&mut gram_h);
    let (gram_evals, _) = gpu.syevd_desc(&gram_h, NUM_EXPERTS);

    let frob_mean = frobs.iter().sum::<f32>() / NUM_EXPERTS as f32;
    let avg_std = (std_sum / NUM_EXPERTS as f64) as f32;
    let avg_kurt = (kurt_sum / NUM_EXPERTS as f64) as f32;
    let avg_mos = (max_over_std_sum / NUM_EXPERTS as f64) as f32;

    eprintln!(
        "  [L{layer} {proj}] analyzed 288 experts in {:.2}s (frob_mean={:.2}, std={:.5}, max/std={:.2}, kurt={:.2})",
        t0.elapsed().as_secs_f32(),
        frob_mean,
        avg_std,
        avg_mos,
        avg_kurt
    );

    (
        gram_h,
        gram_evals,
        cin_evals,
        cin_evecs,
        cout_evals,
        frob_mean,
        avg_std,
        avg_mos,
        avg_kurt,
    )
    .into_tuple_with_mean(mean_f32)
}

trait TupleExt {
    fn into_tuple_with_mean(
        self,
        mean: Vec<f32>,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, f32, f32, f32, f32);
}

impl TupleExt for (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, f32, f32, f32, f32) {
    fn into_tuple_with_mean(
        self,
        mean: Vec<f32>,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, f32, f32, f32, f32) {
        (self.0, self.1, self.2, self.3, self.4, mean, self.5, self.6, self.7, self.8)
    }
}

/// Spherical K-means clustering of 288 experts directly from exact Gram matrix G[288 x 288]!
/// Returns cluster assignment [288] in 0..k.
fn cluster_experts_from_gram(gram: &[f32], k: usize, seed: u64) -> Vec<usize> {
    let mut rng = Rng::new(seed);
    // Compute normalized cosine similarity matrix S[i,j]
    let norms: Vec<f64> = (0..NUM_EXPERTS)
        .map(|i| (gram[i * NUM_EXPERTS + i] as f64).max(1e-12).sqrt())
        .collect();
    let mut cos = vec![0.0f64; NUM_EXPERTS * NUM_EXPERTS];
    for i in 0..NUM_EXPERTS {
        for j in 0..NUM_EXPERTS {
            cos[i * NUM_EXPERTS + j] = (gram[i * NUM_EXPERTS + j] as f64) / (norms[i] * norms[j]);
        }
    }

    // K-medoids / farthest-first init
    let mut medoids = vec![(rng.next_u64() as usize) % NUM_EXPERTS];
    while medoids.len() < k {
        let mut best_i = 0;
        let mut best_dist = -1.0f64;
        for i in 0..NUM_EXPERTS {
            let max_sim = medoids
                .iter()
                .map(|&m| cos[i * NUM_EXPERTS + m])
                .fold(f64::NEG_INFINITY, f64::max);
            let dist = 1.0 - max_sim;
            if dist > best_dist {
                best_dist = dist;
                best_i = i;
            }
        }
        medoids.push(best_i);
    }

    let mut assign = vec![0usize; NUM_EXPERTS];
    for _ in 0..25 {
        let mut changed = false;
        for i in 0..NUM_EXPERTS {
            let mut best_c = 0;
            let mut best_sim = f64::NEG_INFINITY;
            for (c, &m) in medoids.iter().enumerate() {
                let s = cos[i * NUM_EXPERTS + m];
                if s > best_sim {
                    best_sim = s;
                    best_c = c;
                }
            }
            if assign[i] != best_c {
                assign[i] = best_c;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        // Update each cluster medoid to member maximizing avg cosine similarity to cluster
        for c in 0..k {
            let members: Vec<usize> = (0..NUM_EXPERTS).filter(|&i| assign[i] == c).collect();
            if members.is_empty() {
                continue;
            }
            let mut best_m = members[0];
            let mut best_score = f64::NEG_INFINITY;
            for &cand in &members {
                let sc: f64 = members.iter().map(|&o| cos[cand * NUM_EXPERTS + o]).sum();
                if sc > best_score {
                    best_score = sc;
                    best_m = cand;
                }
            }
            medoids[c] = best_m;
        }
    }
    assign
}

fn compute_cluster_centroid(
    model: &ShardedModel,
    layer: usize,
    proj: &str,
    members: &[usize],
) -> Vec<f32> {
    let mut acc: Vec<f64> = Vec::new();
    for &e in members {
        let (wn, sn) = expert_tensor_names(layer, e, proj);
        let (_, _, w) = model.load_fp8_block128(&wn, &sn).expect("centroid load");
        if acc.is_empty() {
            acc = vec![0.0f64; w.len()];
        }
        for i in 0..w.len() {
            acc[i] += w[i] as f64;
        }
    }
    let inv = 1.0 / (members.len().max(1) as f64);
    acc.into_iter().map(|v| (v * inv) as f32).collect()
}

/// Router-Cone or Activation-Weighted Rank-r SVD via exact covariance whitening on GPU:
/// Given W[m x n] and activation matrix X[n_tok x n],
/// computes C = (1/n_tok) X^T X + eps*I = Q diag(lam) Q^T,
/// S = Q diag(sqrt(lam)) Q^T, S_inv = Q diag(1/sqrt(lam)) Q^T,
/// SVD(W @ S) -> (U_r, Sigma_r, Vt_r), then maps back Vt_r_mapped = Vt_r @ S_inv.
fn weighted_svd_approx(
    gpu: &GpuCtx,
    w: &[f32],
    m: usize,
    n: usize,
    x_act: &[f32],
    n_tok: usize,
    rank: usize,
    quant_q4: bool,
) -> Vec<f32> {
    // C = (1/n_tok) X^T X + eps I [n x n]
    let d_x = GpuBuf::from_slice(x_act);
    let d_c = GpuBuf::<f32>::alloc(n * n);
    let scale = 1.0 / (n_tok.max(1) as f32);
    gpu.sgemm_rm(true, false, n, n, n_tok, scale, &d_x, &d_x, 0.0, &d_c);
    let mut c_h = vec![0.0f32; n * n];
    d_c.copy_to_host(&mut c_h);
    let trace: f64 = (0..n).map(|i| c_h[i * n + i] as f64).sum();
    let eps = ((trace / n as f64) * 1e-3).max(1e-5) as f32;
    for i in 0..n {
        c_h[i * n + i] += eps;
    }

    let (evals, qt) = gpu.syevd_desc(&c_h, n);
    // S = Q diag(sqrt(evals)) Q^T, S_inv = Q diag(1/sqrt(evals)) Q^T
    // Note qt rows are eigenvectors q_k^T. Let A_pos[k,:] = sqrt(lam_k) * qt[k,:]
    // Then S = qt^T @ A_pos!
    let mut a_pos = vec![0.0f32; n * n];
    let mut a_inv = vec![0.0f32; n * n];
    for k in 0..n {
        let lam = evals[k].max(eps);
        let sp = lam.sqrt();
        let si = 1.0 / sp;
        let row = &qt[k * n..(k + 1) * n];
        for j in 0..n {
            a_pos[k * n + j] = row[j] * sp;
            a_inv[k * n + j] = row[j] * si;
        }
    }
    let d_qt = GpuBuf::from_slice(&qt);
    let d_apos = GpuBuf::from_slice(&a_pos);
    let d_ainv = GpuBuf::from_slice(&a_inv);
    let d_s = GpuBuf::<f32>::alloc(n * n);
    let d_sinv = GpuBuf::<f32>::alloc(n * n);
    gpu.sgemm_rm(true, false, n, n, n, 1.0, &d_qt, &d_apos, 0.0, &d_s);
    gpu.sgemm_rm(true, false, n, n, n, 1.0, &d_qt, &d_ainv, 0.0, &d_sinv);

    // W_s = W @ S [m x n]
    let d_w = GpuBuf::from_slice(w);
    let d_ws = GpuBuf::<f32>::alloc(m * n);
    gpu.sgemm_rm(false, false, m, n, n, 1.0, &d_w, &d_s, 0.0, &d_ws);
    let mut ws_h = vec![0.0f32; m * n];
    d_ws.copy_to_host(&mut ws_h);

    let (u, s_vals, vt) = gpu.truncated_svd(&ws_h, m, n, rank);
    // Map Vt back: Vt_orig = Vt @ S_inv [r x n]
    let d_vt = GpuBuf::from_slice(&vt);
    let d_vt_orig = GpuBuf::<f32>::alloc(rank * n);
    gpu.sgemm_rm(false, false, rank, n, n, 1.0, &d_vt, &d_sinv, 0.0, &d_vt_orig);
    let mut vt_orig = vec![0.0f32; rank * n];
    d_vt_orig.copy_to_host(&mut vt_orig);

    if quant_q4 {
        // Absorb sqrt(S) into both factors and quantize both to Q4
        let mut u_sc = vec![0.0f32; m * rank];
        let mut vt_sc = vec![0.0f32; rank * n];
        for i in 0..m {
            for k in 0..rank {
                u_sc[i * rank + k] = u[i * rank + k] * s_vals[k].sqrt();
            }
        }
        for k in 0..rank {
            let sr = s_vals[k].sqrt();
            for j in 0..n {
                vt_sc[k * n + j] = vt_orig[k * n + j] * sr;
            }
        }
        let (uq, _) = quant_scalar_group128(&u_sc, 4);
        let (vq, _) = quant_scalar_group128(&vt_sc, 4);
        let ones = vec![1.0f32; rank];
        gpu.reconstruct_svd(&uq, &ones, &vq, m, n, rank)
    } else {
        gpu.reconstruct_svd(&u, &s_vals, &vt_orig, m, n, rank)
    }
}

/// Standard Frobenius rank-r SVD approximation (optionally Q4-quantized factors).
fn svd_approx(gpu: &GpuCtx, w: &[f32], m: usize, n: usize, rank: usize, quant_q4: bool) -> Vec<f32> {
    let (u, s_vals, vt) = gpu.truncated_svd(w, m, n, rank);
    if quant_q4 {
        let mut u_sc = vec![0.0f32; m * rank];
        let mut vt_sc = vec![0.0f32; rank * n];
        for i in 0..m {
            for k in 0..rank {
                u_sc[i * rank + k] = u[i * rank + k] * s_vals[k].sqrt();
            }
        }
        for k in 0..rank {
            let sr = s_vals[k].sqrt();
            for j in 0..n {
                vt_sc[k * n + j] = vt[k * n + j] * sr;
            }
        }
        let (uq, _) = quant_scalar_group128(&u_sc, 4);
        let (vq, _) = quant_scalar_group128(&vt_sc, 4);
        let ones = vec![1.0f32; rank];
        gpu.reconstruct_svd(&uq, &ones, &vq, m, n, rank)
    } else {
        gpu.reconstruct_svd(&u, &s_vals, &vt, m, n, rank)
    }
}

fn svd_bpp(m: usize, n: usize, rank: usize, factor_bpp: f32) -> f32 {
    ((m * rank + rank * n) as f32 * factor_bpp) / ((m * n) as f32)
}

fn variance_explained(evals: &[f32], ranks: &[usize]) -> Vec<(usize, f32)> {
    let total: f64 = evals.iter().map(|&v| v.max(0.0) as f64).sum::<f64>().max(1e-30);
    let mut out = Vec::with_capacity(ranks.len());
    for &r in ranks {
        let k = r.min(evals.len());
        let part: f64 = evals[..k].iter().map(|&v| v.max(0.0) as f64).sum();
        out.push((k, (100.0 * part / total) as f32));
    }
    out
}

fn add_vecs(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect()
}

fn sub_vecs(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect()
}

/// Project W[m x n] onto shared right-subspace V_sh[r x n] (orthonormal rows), quantize core[m x r] with WHT+Q2, reconstruct.
fn shared_v_approx(gpu: &GpuCtx, w: &[f32], m: usize, n: usize, v_sh_rows: &[f32], r: usize, signs_r: &[f32]) -> Vec<f32> {
    let d_w = GpuBuf::from_slice(w);
    let d_v = GpuBuf::from_slice(&v_sh_rows[..r * n]);
    let d_core = GpuBuf::<f32>::alloc(m * r);
    // core[m x r] = W[m x n] @ V^T[n x r]
    gpu.sgemm_rm(false, true, m, r, n, 1.0, &d_w, &d_v, 0.0, &d_core);
    let mut core_h = vec![0.0f32; m * r];
    d_core.copy_to_host(&mut core_h);

    let rot = randomized_hadamard_rows(&core_h, m, r, signs_r);
    let (q_rot, _) = quant_scalar_group128(&rot, 2);
    let core_q = inv_randomized_hadamard_rows(&q_rot, m, r, signs_r);

    let d_cq = GpuBuf::from_slice(&core_q);
    let d_out = GpuBuf::<f32>::alloc(m * n);
    // W_hat = core_q[m x r] @ V[r x n]
    gpu.sgemm_rm(false, false, m, n, r, 1.0, &d_cq, &d_v, 0.0, &d_out);
    let mut out = vec![0.0f32; m * n];
    d_out.copy_to_host(&mut out);
    out
}

fn run_layer_probe(gpu: &GpuCtx, model_dir: &Path, layer: usize) -> String {
    let t_layer = Instant::now();
    let shard_files: Vec<PathBuf> = match layer {
        3 => vec![
            model_dir.join("model-00031-of-00062.safetensors"),
            model_dir.join("model-00032-of-00062.safetensors"),
        ],
        4 => vec![
            model_dir.join("model-00046-of-00062.safetensors"),
            model_dir.join("model-00047-of-00062.safetensors"),
        ],
        _ => panic!("Only layers 3 and 4 are downloaded in sample"),
    };
    let shard_refs: Vec<&Path> = shard_files.iter().map(|p| p.as_path()).collect();
    let model = ShardedModel::open(&shard_refs).expect("open shards");

    println!("\n======================================================================");
    println!("  GLM-5.3-Flash LAYER {layer} SPECTRAL & COMPRESSION PROBE (288 experts)");
    println!("======================================================================");

    // --- PROBE 1 & 2: Cross-expert Gram, Shared Subspaces, Outliers ---
    let (g_gram, g_gevals, g_cinevals, g_cinevecs, g_coutevals, g_mean, g_frob, g_std, g_mos, g_kurt) =
        analyze_all_experts_proj(gpu, &model, layer, "gate_proj", MOE_INTER, HIDDEN);
    let (u_gram, _u_gevals, u_cinevals, u_cinevecs, _u_coutevals, u_mean, _u_frob, _u_std, _u_mos, _u_kurt) =
        analyze_all_experts_proj(gpu, &model, layer, "up_proj", MOE_INTER, HIDDEN);
    let (d_gram, d_gevals, d_cinevals, d_cinevecs, d_coutevals, d_mean, d_frob, d_std, d_mos, d_kurt) =
        analyze_all_experts_proj(gpu, &model, layer, "down_proj", HIDDEN, MOE_INTER);

    // Pairwise cosine similarity stats on gate_proj & down_proj
    let pairwise_cos_stats = |gram: &[f32]| -> (f32, f32, f32, f32) {
        let norms: Vec<f64> = (0..NUM_EXPERTS)
            .map(|i| (gram[i * NUM_EXPERTS + i] as f64).max(1e-12).sqrt())
            .collect();
        let mut vals = Vec::with_capacity(NUM_EXPERTS * (NUM_EXPERTS - 1) / 2);
        for i in 0..NUM_EXPERTS {
            for j in (i + 1)..NUM_EXPERTS {
                vals.push(((gram[i * NUM_EXPERTS + j] as f64) / (norms[i] * norms[j])) as f32);
            }
        }
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean = vals.iter().sum::<f32>() / vals.len() as f32;
        let med = vals[vals.len() / 2];
        let p95 = vals[(vals.len() * 95) / 100];
        let max_v = *vals.last().unwrap();
        (mean, med, p95, max_v)
    };
    let g_cos = pairwise_cos_stats(&g_gram);
    let d_cos = pairwise_cos_stats(&d_gram);

    // Hadamard outlier reduction check on expert 0
    let e0 = load_expert(&model, layer, 0);
    let signs_4096 = rademacher_signs(HIDDEN, 0xF1AC_4096);
    let signs_2048 = rademacher_signs(MOE_INTER, 0xF1AC_2048);
    let signs_1024 = rademacher_signs(1024, 0xF1AC_1024);
    let e0_g_st = dist_stats(&e0.gate);
    let e0_g_wht_st = dist_stats(&randomized_hadamard_rows(&e0.gate, MOE_INTER, HIDDEN, &signs_4096));
    let e0_d_st = dist_stats(&e0.down);
    let e0_d_wht_st = dist_stats(&randomized_hadamard_rows(&e0.down, HIDDEN, MOE_INTER, &signs_2048));

    let g_gram_ve = variance_explained(&g_gevals, &[1, 4, 8, 16, 32, 64, 128]);
    let d_gram_ve = variance_explained(&d_gevals, &[1, 4, 8, 16, 32, 64, 128]);
    let g_cin_ve = variance_explained(&g_cinevals, &[256, 512, 1024, 1536, 2048]);
    let g_cout_ve = variance_explained(&g_coutevals, &[256, 512, 1024, 1536]);
    let d_cin_ve = variance_explained(&d_cinevals, &[256, 512, 1024, 1536]);
    let d_cout_ve = variance_explained(&d_coutevals, &[256, 512, 1024, 1536, 2048]);

    println!("\n[Probe 1] Weight Distribution & Hadamard Outlier Suppression (288 experts):");
    println!("  gate_proj: frob_mean={g_frob:.2}, std={g_std:.5}, max/std={g_mos:.2}, kurt={g_kurt:.2}");
    println!("    Expert 0 max/std: {:.2} -> WHT -> {:.2} (kurt {:.2} -> {:.2})", e0_g_st.max_over_std, e0_g_wht_st.max_over_std, e0_g_st.kurtosis, e0_g_wht_st.kurtosis);
    println!("  down_proj: frob_mean={d_frob:.2}, std={d_std:.5}, max/std={d_mos:.2}, kurt={d_kurt:.2}");
    println!("    Expert 0 max/std: {:.2} -> WHT -> {:.2} (kurt {:.2} -> {:.2})", e0_d_st.max_over_std, e0_d_wht_st.max_over_std, e0_d_st.kurtosis, e0_d_wht_st.kurtosis);

    println!("\n[Probe 2] Cross-Expert Redundancy (All 288 Experts):");
    println!("  Pairwise cosine (gate_proj): mean={:.4}, med={:.4}, p95={:.4}, max={:.4}", g_cos.0, g_cos.1, g_cos.2, g_cos.3);
    println!("  Pairwise cosine (down_proj): mean={:.4}, med={:.4}, p95={:.4}, max={:.4}", d_cos.0, d_cos.1, d_cos.2, d_cos.3);
    println!("  Global Expert-Basis Variance Explained (of 288 experts):");
    println!("    gate_proj: {:?}", g_gram_ve);
    println!("    down_proj: {:?}", d_gram_ve);
    println!("  Shared Subspace Variance Explained (Tucker Input/Output across all 288 experts):");
    println!("    gate_proj Input (4096):  {:?}", g_cin_ve);
    println!("    gate_proj Output (2048): {:?}", g_cout_ve);
    println!("    down_proj Input (2048):  {:?}", d_cin_ve);
    println!("    down_proj Output (4096): {:?}", d_cout_ve);

    // --- PROBE 3: Real Router-Cone Geometry & 2D SwiGLU Neuron Sparsity ---
    let (r_shape, router_w) = model
        .load_f32(&format!("model.language_model.layers.{layer}.mlp.gate.weight"))
        .expect("router weight");
    let (_, router_bias) = model
        .load_f32(&format!("model.language_model.layers.{layer}.mlp.gate.e_score_correction_bias"))
        .expect("router bias");
    assert_eq!(r_shape, vec![NUM_EXPERTS, HIDDEN]);

    // Route 32,768 RMSNorm-normalized tokens first to measure full 288-expert router skew & select 6 active experts
    let target_per_exp = 256usize;
    let d_router = GpuBuf::from_slice(&router_w);
    let batch_n = 4096usize;
    let d_xbatch = GpuBuf::<f32>::alloc(batch_n * HIDDEN);
    let d_logits = GpuBuf::<f32>::alloc(batch_n * NUM_EXPERTS);
    let mut rng = Rng::new(0x53F1_0000 + layer as u64);
    let mut x_batch = vec![0.0f32; batch_n * HIDDEN];
    let mut logits_h = vec![0.0f32; batch_n * NUM_EXPERTS];

    let mut hit_counts = vec![0usize; NUM_EXPERTS];
    // First pass: 4 batches (16,384 tokens) to profile all 288 experts' routing frequency
    for _b in 0..4 {
        for row in x_batch.chunks_exact_mut(HIDDEN) {
            let mut ss = 0.0f32;
            for v in row.iter_mut() {
                let g = rng.next_normal();
                *v = g;
                ss += g * g;
            }
            let inv_rms = (HIDDEN as f32 / ss.max(1e-12)).sqrt();
            for v in row.iter_mut() {
                *v *= inv_rms;
            }
        }
        d_xbatch.copy_from_host(&x_batch);
        gpu.sgemm_rm(false, true, batch_n, NUM_EXPERTS, HIDDEN, 1.0, &d_xbatch, &d_router, 0.0, &d_logits);
        d_logits.copy_to_host(&mut logits_h);
        for t in 0..batch_n {
            let lrow = &logits_h[t * NUM_EXPERTS..(t + 1) * NUM_EXPERTS];
            let mut top8 = [(f32::NEG_INFINITY, 0usize); TOP_K];
            for e in 0..NUM_EXPERTS {
                let sc = sigmoid(lrow[e]) + router_bias[e];
                if sc > top8[TOP_K - 1].0 {
                    top8[TOP_K - 1] = (sc, e);
                    let mut p = TOP_K - 1;
                    while p > 0 && top8[p].0 > top8[p - 1].0 {
                        top8.swap(p, p - 1);
                        p -= 1;
                    }
                }
            }
            for &(_, e) in &top8 {
                hit_counts[e] += 1;
            }
        }
    }
    let mut by_freq: Vec<(usize, usize)> = hit_counts.iter().copied().enumerate().collect();
    by_freq.sort_by(|a, b| b.1.cmp(&a.1));
    let total_hits: usize = hit_counts.iter().sum();
    let top16_pct = 100.0 * by_freq[..16].iter().map(|x| x.1).sum::<usize>() as f32 / total_hits as f32;
    let top32_pct = 100.0 * by_freq[..32].iter().map(|x| x.1).sum::<usize>() as f32 / total_hits as f32;
    let top64_pct = 100.0 * by_freq[..64].iter().map(|x| x.1).sum::<usize>() as f32 / total_hits as f32;
    let dead_cnt = by_freq.iter().filter(|x| x.1 == 0).count();
    println!(
        "\n[Probe 3a] Router Frequency Skew (16,384 isotropic tokens): top-16={:.1}%, top-32={:.1}%, top-64={:.1}%, zero-hit experts={}/288 (max={}, median={})",
        top16_pct, top32_pct, top64_pct, dead_cnt, by_freq[0].1, by_freq[NUM_EXPERTS / 2].1
    );

    // Pick 6 active experts spanning ranks [2, 10, 25, 45, 70, 100] (falling back to highest-freq if sparse)
    let mut sample_experts = Vec::with_capacity(6);
    for &rank_idx in &[2usize, 10, 25, 45, 70, 100] {
        let cand = by_freq[rank_idx.min(NUM_EXPERTS - 1)];
        if cand.1 >= 24 {
            sample_experts.push(cand.0);
        }
    }
    for &(e, cnt) in &by_freq {
        if sample_experts.len() >= 6 {
            break;
        }
        if cnt > 0 && !sample_experts.contains(&e) {
            sample_experts.push(e);
        }
    }

    let mut cone_inputs: Vec<Vec<f32>> = vec![Vec::new(); sample_experts.len()];
    let mut cone_counts = vec![0usize; sample_experts.len()];

    // Collect up to 256 cone tokens per selected expert (up to 16 batches)
    for _b in 0..16 {
        if cone_counts.iter().all(|&c| c >= target_per_exp) {
            break;
        }
        for row in x_batch.chunks_exact_mut(HIDDEN) {
            let mut ss = 0.0f32;
            for v in row.iter_mut() {
                let g = rng.next_normal();
                *v = g;
                ss += g * g;
            }
            let inv_rms = (HIDDEN as f32 / ss.max(1e-12)).sqrt();
            for v in row.iter_mut() {
                *v *= inv_rms;
            }
        }
        d_xbatch.copy_from_host(&x_batch);
        gpu.sgemm_rm(false, true, batch_n, NUM_EXPERTS, HIDDEN, 1.0, &d_xbatch, &d_router, 0.0, &d_logits);
        d_logits.copy_to_host(&mut logits_h);

        for t in 0..batch_n {
            let lrow = &logits_h[t * NUM_EXPERTS..(t + 1) * NUM_EXPERTS];
            let mut top8 = [(f32::NEG_INFINITY, 0usize); TOP_K];
            for e in 0..NUM_EXPERTS {
                let sc = sigmoid(lrow[e]) + router_bias[e];
                if sc > top8[TOP_K - 1].0 {
                    top8[TOP_K - 1] = (sc, e);
                    let mut p = TOP_K - 1;
                    while p > 0 && top8[p].0 > top8[p - 1].0 {
                        top8.swap(p, p - 1);
                        p -= 1;
                    }
                }
            }
            for &(_, e) in &top8 {
                if let Some(si) = sample_experts.iter().position(|&se| se == e) {
                    if cone_counts[si] < target_per_exp {
                        cone_inputs[si].extend_from_slice(&x_batch[t * HIDDEN..(t + 1) * HIDDEN]);
                        cone_counts[si] += 1;
                    }
                }
            }
        }
    }

    // Load 6 sampled experts, evaluate baseline SwiGLU & measure 2D neuron sparsity + router-cone rank
    let mut sampled_mats = Vec::with_capacity(sample_experts.len());
    let mut ref_hiddens = Vec::with_capacity(sample_experts.len());
    let mut ref_outputs = Vec::with_capacity(sample_experts.len());
    let mut sp90_sum = 0.0f64;
    let mut sp95_sum = 0.0f64;
    let mut sp99_sum = 0.0f64;
    let mut cone_top128_ve_sum = 0.0f64;

    for (si, &e) in sample_experts.iter().enumerate() {
        let mats = load_expert(&model, layer, e);
        let n_tok = cone_counts[si];
        assert!(n_tok >= 32, "Expert {e} got too few cone tokens ({n_tok})");
        let d_xe = GpuBuf::from_slice(&cone_inputs[si]);
        let (hid, out) = eval_swiglu_gpu(gpu, &d_xe, n_tok, &mats.gate, &mats.up, &mats.down);

        // Measure 2D SwiGLU neuron sparsity per token
        let mut t90 = 0.0f64;
        let mut t95 = 0.0f64;
        let mut t99 = 0.0f64;
        for row in hid.chunks_exact(MOE_INTER) {
            let mut sq: Vec<f32> = row.iter().map(|&v| v * v).collect();
            sq.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let tot: f64 = sq.iter().map(|&v| v as f64).sum::<f64>().max(1e-30);
            let mut acc = 0.0f64;
            let (mut k90, mut k95, mut k99) = (MOE_INTER, MOE_INTER, MOE_INTER);
            for (idx, &v) in sq.iter().enumerate() {
                acc += v as f64;
                let frac = acc / tot;
                if k90 == MOE_INTER && frac >= 0.90 {
                    k90 = idx + 1;
                }
                if k95 == MOE_INTER && frac >= 0.95 {
                    k95 = idx + 1;
                }
                if k99 == MOE_INTER && frac >= 0.99 {
                    k99 = idx + 1;
                    break;
                }
            }
            t90 += k90 as f64 / MOE_INTER as f64;
            t95 += k95 as f64 / MOE_INTER as f64;
            t99 += k99 as f64 / MOE_INTER as f64;
        }
        sp90_sum += t90 / n_tok as f64;
        sp95_sum += t95 / n_tok as f64;
        sp99_sum += t99 / n_tok as f64;

        // Measure router-cone input energy in top-128 eigenmodes (vs isotropic 128/n_tok)
        let d_cov = GpuBuf::<f32>::alloc(n_tok * n_tok);
        gpu.sgemm_rm(false, true, n_tok, n_tok, HIDDEN, 1.0 / n_tok as f32, &d_xe, &d_xe, 0.0, &d_cov);
        let mut cov_h = vec![0.0f32; n_tok * n_tok];
        d_cov.copy_to_host(&mut cov_h);
        let (cevals, _) = gpu.syevd_desc(&cov_h, n_tok);
        let ve128 = variance_explained(&cevals, &[16, 64, 128.min(n_tok)]);
        cone_top128_ve_sum += ve128[2].1 as f64;

        sampled_mats.push(mats);
        ref_hiddens.push(hid);
        ref_outputs.push(out);
    }

    let n_s = sample_experts.len() as f64;
    let avg_sp90 = 100.0 * (sp90_sum / n_s) as f32;
    let avg_sp95 = 100.0 * (sp95_sum / n_s) as f32;
    let avg_sp99 = 100.0 * (sp99_sum / n_s) as f32;
    let avg_cone128 = (cone_top128_ve_sum / n_s) as f32;

    println!("\n[Probe 3] Real Router-Cone & 2D SwiGLU Sparsity (6 experts, {:?} cone tokens):", cone_counts);
    println!("  2D SwiGLU neurons needed for 90% / 95% / 99% hidden energy: {:.1}% / {:.1}% / {:.1}% of 2048", avg_sp90, avg_sp95, avg_sp99);
    println!("  Router-cone sample covariance top-128 energy (out of 256 samples): {:.1}%", avg_cone128);

    // --- Precompute K=16 Cluster Centroids for sampled experts ---
    let g_assign = cluster_experts_from_gram(&g_gram, 16, 0xC100 + layer as u64);
    let u_assign = cluster_experts_from_gram(&u_gram, 16, 0xC200 + layer as u64);
    let d_assign = cluster_experts_from_gram(&d_gram, 16, 0xC300 + layer as u64);

    let mut g_centroids = Vec::with_capacity(sample_experts.len());
    let mut u_centroids = Vec::with_capacity(sample_experts.len());
    let mut d_centroids = Vec::with_capacity(sample_experts.len());
    for &e in &sample_experts {
        let gm: Vec<usize> = (0..NUM_EXPERTS).filter(|&i| g_assign[i] == g_assign[e]).collect();
        let um: Vec<usize> = (0..NUM_EXPERTS).filter(|&i| u_assign[i] == u_assign[e]).collect();
        let dm: Vec<usize> = (0..NUM_EXPERTS).filter(|&i| d_assign[i] == d_assign[e]).collect();
        g_centroids.push(compute_cluster_centroid(&model, layer, "gate_proj", &gm));
        u_centroids.push(compute_cluster_centroid(&model, layer, "up_proj", &um));
        d_centroids.push(compute_cluster_centroid(&model, layer, "down_proj", &dm));
    }

    // --- PROBE 4: Head-to-Head Compression Shootout ---
    let bpp_svd64_q4 = svd_bpp(MOE_INTER, HIDDEN, 64, 4.125); // 0.193
    let bpp_svd128_q4 = svd_bpp(MOE_INTER, HIDDEN, 128, 4.125); // 0.387
    let bpp_svd256_q4 = svd_bpp(MOE_INTER, HIDDEN, 256, 4.125); // 0.773
    let bpp_mean_amort = 4.125 / NUM_EXPERTS as f32; // 0.014
    let bpp_k16_amort = 16.0 * 2.125 / NUM_EXPERTS as f32; // 0.118

    let mut metrics = vec![
        MethodMetrics::new("Scalar Q4 (g128)", 4.125),
        MethodMetrics::new("Scalar Q2 (Lloyd g128)", 2.125),
        MethodMetrics::new("Scalar Q1.58 (Ternary)", 1.710),
        MethodMetrics::new("Scalar Q1 (1-bit+scale)", 1.125),
        MethodMetrics::new("WHT + Q2 (g128)", 2.125),
        MethodMetrics::new("WHT + Q1.58 (Ternary)", 1.710),
        MethodMetrics::new("WHT + Q1 (1-bit+scale)", 1.125),
        MethodMetrics::new("WHT + VQ 8D-256", 1.004),
        MethodMetrics::new("WHT + VQ 8D-64", 0.751),
        MethodMetrics::new("WHT + VQ 16D-256", 0.508),
        MethodMetrics::new("Mean + SVD r=128 (Q4)", bpp_mean_amort + bpp_svd128_q4),
        MethodMetrics::new("Mean + SVD r=256 (Q4)", bpp_mean_amort + bpp_svd256_q4),
        MethodMetrics::new("Cluster16 + SVD r=128 (Q4)", bpp_k16_amort + bpp_svd128_q4),
        MethodMetrics::new("Cluster16 + SVD r=256 (Q4)", bpp_k16_amort + bpp_svd256_q4),
        MethodMetrics::new("Shared-V (R=1024) + WHT+Q2", 0.538),
        MethodMetrics::new("Frob-SVD r=128 (FP32 ref)", svd_bpp(MOE_INTER, HIDDEN, 128, 16.0)),
        MethodMetrics::new("Cone-SVD r=128 (FP32 ref)", svd_bpp(MOE_INTER, HIDDEN, 128, 16.0)),
        MethodMetrics::new("Hybrid: WHT+VQ16D + SVD64", 0.508 + bpp_svd64_q4),
        MethodMetrics::new("Hybrid: WHT+VQ8D-64 + SVD64", 0.751 + bpp_svd64_q4),
        MethodMetrics::new("Hybrid: WHT+VQ8D-256 + SVD64", 1.004 + bpp_svd64_q4),
        MethodMetrics::new("Hybrid: WHT+Q1 + SVD64", 1.125 + bpp_svd64_q4),
        MethodMetrics::new("Hybrid: WHT+VQ8D-256 + ConeSVD64", 1.004 + bpp_svd64_q4),
    ];

    let mut eval_and_record = |mi: usize,
                               si: usize,
                               g_hat: &[f32],
                               u_hat: &[f32],
                               d_hat: &[f32],
                               d_xe: &GpuBuf<f32>,
                               n_tok: usize| {
        let orig = &sampled_mats[si];
        let (gr, gc) = rel_l2_and_cos(&orig.gate, g_hat);
        let (ur, uc) = rel_l2_and_cos(&orig.up, u_hat);
        let (dr, dc) = rel_l2_and_cos(&orig.down, d_hat);
        let w_rel = (gr + ur + dr) / 3.0;
        let w_cos = (gc + uc + dc) / 3.0;
        let (_, out_hat) = eval_swiglu_gpu(gpu, d_xe, n_tok, g_hat, u_hat, d_hat);
        let (o_rel, o_cos) = rel_l2_and_cos(&ref_outputs[si], &out_hat);
        metrics[mi].add(w_rel, w_cos, o_rel, o_cos);
    };

    for (si, &e) in sample_experts.iter().enumerate() {
        let te = Instant::now();
        let orig = &sampled_mats[si];
        let n_tok = cone_counts[si];
        let d_xe = GpuBuf::from_slice(&cone_inputs[si]);

        // 0..3: Scalar baselines
        for &(mi, bits) in &[(0usize, 4u32), (1, 2), (3, 1)] {
            let (gh, _) = quant_scalar_group128(&orig.gate, bits);
            let (uh, _) = quant_scalar_group128(&orig.up, bits);
            let (dh, _) = quant_scalar_group128(&orig.down, bits);
            eval_and_record(mi, si, &gh, &uh, &dh, &d_xe, n_tok);
        }
        {
            let (gh, _) = quant_ternary_group128(&orig.gate);
            let (uh, _) = quant_ternary_group128(&orig.up);
            let (dh, _) = quant_ternary_group128(&orig.down);
            eval_and_record(2, si, &gh, &uh, &dh, &d_xe, n_tok);
        }

        // Precompute WHT-rotated weights
        let g_rot = randomized_hadamard_rows(&orig.gate, MOE_INTER, HIDDEN, &signs_4096);
        let u_rot = randomized_hadamard_rows(&orig.up, MOE_INTER, HIDDEN, &signs_4096);
        let d_rot = randomized_hadamard_rows(&orig.down, HIDDEN, MOE_INTER, &signs_2048);

        // 4..6: WHT + Scalar
        {
            let (gq, _) = quant_scalar_group128(&g_rot, 2);
            let (uq, _) = quant_scalar_group128(&u_rot, 2);
            let (dq, _) = quant_scalar_group128(&d_rot, 2);
            eval_and_record(
                4,
                si,
                &inv_randomized_hadamard_rows(&gq, MOE_INTER, HIDDEN, &signs_4096),
                &inv_randomized_hadamard_rows(&uq, MOE_INTER, HIDDEN, &signs_4096),
                &inv_randomized_hadamard_rows(&dq, HIDDEN, MOE_INTER, &signs_2048),
                &d_xe,
                n_tok,
            );
        }
        {
            let (gq, _) = quant_ternary_group128(&g_rot);
            let (uq, _) = quant_ternary_group128(&u_rot);
            let (dq, _) = quant_ternary_group128(&d_rot);
            eval_and_record(
                5,
                si,
                &inv_randomized_hadamard_rows(&gq, MOE_INTER, HIDDEN, &signs_4096),
                &inv_randomized_hadamard_rows(&uq, MOE_INTER, HIDDEN, &signs_4096),
                &inv_randomized_hadamard_rows(&dq, HIDDEN, MOE_INTER, &signs_2048),
                &d_xe,
                n_tok,
            );
        }
        let (wht_q1_g, wht_q1_u, wht_q1_d) = {
            let (gq, _) = quant_scalar_group128(&g_rot, 1);
            let (uq, _) = quant_scalar_group128(&u_rot, 1);
            let (dq, _) = quant_scalar_group128(&d_rot, 1);
            let g_rec = inv_randomized_hadamard_rows(&gq, MOE_INTER, HIDDEN, &signs_4096);
            let u_rec = inv_randomized_hadamard_rows(&uq, MOE_INTER, HIDDEN, &signs_4096);
            let d_rec = inv_randomized_hadamard_rows(&dq, HIDDEN, MOE_INTER, &signs_2048);
            eval_and_record(6, si, &g_rec, &u_rec, &d_rec, &d_xe, n_tok);
            (g_rec, u_rec, d_rec)
        };

        // 7..9: WHT + K-means VQ (1.00, 0.75, 0.50 bpp)
        let (vq8_256_g, vq8_256_u, vq8_256_d) = {
            let (gq, _) = quant_vq_kmeans(&g_rot, 8, 256, 12, 100 + e as u64);
            let (uq, _) = quant_vq_kmeans(&u_rot, 8, 256, 12, 200 + e as u64);
            let (dq, _) = quant_vq_kmeans(&d_rot, 8, 256, 12, 300 + e as u64);
            let gr = inv_randomized_hadamard_rows(&gq, MOE_INTER, HIDDEN, &signs_4096);
            let ur = inv_randomized_hadamard_rows(&uq, MOE_INTER, HIDDEN, &signs_4096);
            let dr = inv_randomized_hadamard_rows(&dq, HIDDEN, MOE_INTER, &signs_2048);
            eval_and_record(7, si, &gr, &ur, &dr, &d_xe, n_tok);
            (gr, ur, dr)
        };
        let (vq8_64_g, vq8_64_u, vq8_64_d) = {
            let (gq, _) = quant_vq_kmeans(&g_rot, 8, 64, 12, 400 + e as u64);
            let (uq, _) = quant_vq_kmeans(&u_rot, 8, 64, 12, 500 + e as u64);
            let (dq, _) = quant_vq_kmeans(&d_rot, 8, 64, 12, 600 + e as u64);
            let gr = inv_randomized_hadamard_rows(&gq, MOE_INTER, HIDDEN, &signs_4096);
            let ur = inv_randomized_hadamard_rows(&uq, MOE_INTER, HIDDEN, &signs_4096);
            let dr = inv_randomized_hadamard_rows(&dq, HIDDEN, MOE_INTER, &signs_2048);
            eval_and_record(8, si, &gr, &ur, &dr, &d_xe, n_tok);
            (gr, ur, dr)
        };
        let (vq16_256_g, vq16_256_u, vq16_256_d) = {
            let (gq, _) = quant_vq_kmeans(&g_rot, 16, 256, 12, 700 + e as u64);
            let (uq, _) = quant_vq_kmeans(&u_rot, 16, 256, 12, 800 + e as u64);
            let (dq, _) = quant_vq_kmeans(&d_rot, 16, 256, 12, 900 + e as u64);
            let gr = inv_randomized_hadamard_rows(&gq, MOE_INTER, HIDDEN, &signs_4096);
            let ur = inv_randomized_hadamard_rows(&uq, MOE_INTER, HIDDEN, &signs_4096);
            let dr = inv_randomized_hadamard_rows(&dq, HIDDEN, MOE_INTER, &signs_2048);
            eval_and_record(9, si, &gr, &ur, &dr, &d_xe, n_tok);
            (gr, ur, dr)
        };

        // 10..11: Mean + SVD (r=128, r=256)
        let dg_mean = sub_vecs(&orig.gate, &g_mean);
        let du_mean = sub_vecs(&orig.up, &u_mean);
        let dd_mean = sub_vecs(&orig.down, &d_mean);
        for &(mi, rank) in &[(10usize, 128usize), (11, 256)] {
            let gr = add_vecs(&g_mean, &svd_approx(gpu, &dg_mean, MOE_INTER, HIDDEN, rank, true));
            let ur = add_vecs(&u_mean, &svd_approx(gpu, &du_mean, MOE_INTER, HIDDEN, rank, true));
            let dr = add_vecs(&d_mean, &svd_approx(gpu, &dd_mean, HIDDEN, MOE_INTER, rank, true));
            eval_and_record(mi, si, &gr, &ur, &dr, &d_xe, n_tok);
        }

        // 12..13: Cluster(K=16) + SVD (r=128, r=256)
        let dg_cl = sub_vecs(&orig.gate, &g_centroids[si]);
        let du_cl = sub_vecs(&orig.up, &u_centroids[si]);
        let dd_cl = sub_vecs(&orig.down, &d_centroids[si]);
        for &(mi, rank) in &[(12usize, 128usize), (13, 256)] {
            let gr = add_vecs(&g_centroids[si], &svd_approx(gpu, &dg_cl, MOE_INTER, HIDDEN, rank, true));
            let ur = add_vecs(&u_centroids[si], &svd_approx(gpu, &du_cl, MOE_INTER, HIDDEN, rank, true));
            let dr = add_vecs(&d_centroids[si], &svd_approx(gpu, &dd_cl, HIDDEN, MOE_INTER, rank, true));
            eval_and_record(mi, si, &gr, &ur, &dr, &d_xe, n_tok);
        }

        // 14: Shared-V (R=1024 for gate/up, R=512 for down -> 0.50x dims @ 2.13b ≈ 0.54 bpp!)
        {
            let gr = shared_v_approx(gpu, &orig.gate, MOE_INTER, HIDDEN, &g_cinevecs, 1024, &signs_1024);
            let ur = shared_v_approx(gpu, &orig.up, MOE_INTER, HIDDEN, &u_cinevecs, 1024, &signs_1024);
            let signs_512 = rademacher_signs(512, 0xF1AC_0512);
            let dr = shared_v_approx(gpu, &orig.down, HIDDEN, MOE_INTER, &d_cinevecs, 512, &signs_512);
            eval_and_record(14, si, &gr, &ur, &dr, &d_xe, n_tok);
        }

        // 15 vs 16: Direct A/B — Standard Frobenius SVD r=128 vs Router-Cone Weighted SVD r=128
        {
            let gr = svd_approx(gpu, &orig.gate, MOE_INTER, HIDDEN, 128, false);
            let ur = svd_approx(gpu, &orig.up, MOE_INTER, HIDDEN, 128, false);
            let dr = svd_approx(gpu, &orig.down, HIDDEN, MOE_INTER, 128, false);
            eval_and_record(15, si, &gr, &ur, &dr, &d_xe, n_tok);
        }
        {
            let gr = weighted_svd_approx(gpu, &orig.gate, MOE_INTER, HIDDEN, &cone_inputs[si], n_tok, 128, false);
            let ur = weighted_svd_approx(gpu, &orig.up, MOE_INTER, HIDDEN, &cone_inputs[si], n_tok, 128, false);
            let dr = weighted_svd_approx(gpu, &orig.down, HIDDEN, MOE_INTER, &ref_hiddens[si], n_tok, 128, false);
            eval_and_record(16, si, &gr, &ur, &dr, &d_xe, n_tok);
        }

        // 17..20: Hybrid (Base VQ/Q1 + Rank-64 Q4 Residual Compensator)
        for &(mi, base_g, base_u, base_d) in &[
            (17usize, &vq16_256_g, &vq16_256_u, &vq16_256_d),
            (18, &vq8_64_g, &vq8_64_u, &vq8_64_d),
            (19, &vq8_256_g, &vq8_256_u, &vq8_256_d),
            (20, &wht_q1_g, &wht_q1_u, &wht_q1_d),
        ] {
            let rg = sub_vecs(&orig.gate, base_g);
            let ru = sub_vecs(&orig.up, base_u);
            let rd = sub_vecs(&orig.down, base_d);
            let gr = add_vecs(base_g, &svd_approx(gpu, &rg, MOE_INTER, HIDDEN, 64, true));
            let ur = add_vecs(base_u, &svd_approx(gpu, &ru, MOE_INTER, HIDDEN, 64, true));
            let dr = add_vecs(base_d, &svd_approx(gpu, &rd, HIDDEN, MOE_INTER, 64, true));
            eval_and_record(mi, si, &gr, &ur, &dr, &d_xe, n_tok);
        }

        // 21: Hybrid WHT+VQ8D-256 + Cone-Weighted SVD r=64 Q4!
        {
            let rg = sub_vecs(&orig.gate, &vq8_256_g);
            let ru = sub_vecs(&orig.up, &vq8_256_u);
            let rd = sub_vecs(&orig.down, &vq8_256_d);
            let gr = add_vecs(&vq8_256_g, &weighted_svd_approx(gpu, &rg, MOE_INTER, HIDDEN, &cone_inputs[si], n_tok, 64, true));
            let ur = add_vecs(&vq8_256_u, &weighted_svd_approx(gpu, &ru, MOE_INTER, HIDDEN, &cone_inputs[si], n_tok, 64, true));
            let dr = add_vecs(&vq8_256_d, &weighted_svd_approx(gpu, &rd, HIDDEN, MOE_INTER, &ref_hiddens[si], n_tok, 64, true));
            eval_and_record(21, si, &gr, &ur, &dr, &d_xe, n_tok);
        }

        eprintln!("  [L{layer}] finished shootout for expert {e} ({}/{}) in {:.1}s", si + 1, sample_experts.len(), te.elapsed().as_secs_f32());
    }

    println!("\n[Probe 4] HEAD-TO-HEAD COMPRESSION SHOOTOUT (Layer {layer}, 6 experts, real Router-Cone SwiGLU):");
    println!("  {:<34} | {:>6} | {:>8} | {:>7} | {:>9} | {:>8}", "Method", "bpp", "W RelL2", "W Cos", "Out RelL2", "Out Cos");
    println!("  {:-<34}-+-{:-<6}-+-{:-<8}-+-{:-<7}-+-{:-<9}-+-{:-<8}", "", "", "", "", "", "");
    let mut json_methods = Vec::new();
    for m in &metrics {
        let (wr, wc, or, oc) = m.avg();
        println!(
            "  {:<34} | {:>6.3} | {:>8.4} | {:>7.4} | {:>9.4} | {:>8.4}",
            m.name, m.bpp, wr, wc, or, oc
        );
        json_methods.push(format!(
            "    {{\"name\": \"{}\", \"bpp\": {:.4}, \"w_rel_l2\": {:.5}, \"w_cos\": {:.5}, \"out_rel_l2\": {:.5}, \"out_cos\": {:.5}}}",
            m.name, m.bpp, wr, wc, or, oc
        ));
    }
    println!("  Layer {layer} completed in {:.1}s", t_layer.elapsed().as_secs_f32());

    let fmt_ve = |v: &[(usize, f32)]| -> String {
        let parts: Vec<String> = v.iter().map(|(r, p)| format!("[{r}, {p:.2}]")).collect();
        format!("[{}]", parts.join(", "))
    };

    format!(
        concat!(
            "  \"layer_{}\": {{\n",
            "    \"gate_max_over_std_before\": {:.3}, \"gate_max_over_std_after_wht\": {:.3},\n",
            "    \"down_max_over_std_before\": {:.3}, \"down_max_over_std_after_wht\": {:.3},\n",
            "    \"gate_pairwise_cos\": [{:.5}, {:.5}, {:.5}, {:.5}],\n",
            "    \"down_pairwise_cos\": [{:.5}, {:.5}, {:.5}, {:.5}],\n",
            "    \"gate_gram_ve\": {},\n",
            "    \"down_gram_ve\": {},\n",
            "    \"gate_cin_ve\": {},\n",
            "    \"down_cin_ve\": {},\n",
            "    \"swiglu_2d_neurons_pct_90_95_99\": [{:.2}, {:.2}, {:.2}],\n",
            "    \"methods\": [\n{}\n    ]\n",
            "  }}"
        ),
        layer,
        e0_g_st.max_over_std,
        e0_g_wht_st.max_over_std,
        e0_d_st.max_over_std,
        e0_d_wht_st.max_over_std,
        g_cos.0,
        g_cos.1,
        g_cos.2,
        g_cos.3,
        d_cos.0,
        d_cos.1,
        d_cos.2,
        d_cos.3,
        fmt_ve(&g_gram_ve),
        fmt_ve(&d_gram_ve),
        fmt_ve(&g_cin_ve),
        fmt_ve(&d_cin_ve),
        avg_sp90,
        avg_sp95,
        avg_sp99,
        json_methods.join(",\n")
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut model_dir = PathBuf::from("/mnt/flact/models/GLM-5.3-Flash");
    let mut layers = vec![3usize, 4usize];
    let mut out_path = PathBuf::from("/mnt/flact/results/probe_glm53_l3_l4.json");
    let mut run_mode_exp2 = false;
    let mut run_mode_exp3 = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--exp2" => {
                run_mode_exp2 = true;
            }
            "--exp3" => {
                run_mode_exp3 = true;
            }
            "--model-dir" => {
                i += 1;
                model_dir = PathBuf::from(&args[i]);
            }
            "--layers" => {
                i += 1;
                layers = args[i]
                    .split(',')
                    .filter_map(|s| s.trim().parse::<usize>().ok())
                    .collect();
            }
            "--out" => {
                i += 1;
                out_path = PathBuf::from(&args[i]);
            }
            _ => {}
        }
        i += 1;
    }

    eprintln!("[flact-probe] Initializing CUDA (cuBLAS + cuSOLVER) and running numerical self-test...");
    let gpu = GpuCtx::new();
    if run_mode_exp2 {
        eprintln!("[flact-probe] CUDA self-test PASSED! Starting Exp 2 on layers {:?}...", layers);
        exp2::run_exp2(&gpu, &model_dir, &layers, &out_path);
        return;
    }
    if run_mode_exp3 {
        eprintln!("[flact-probe] CUDA self-test PASSED! Starting Exp 3 on layers {:?}...", layers);
        exp3::run_exp3(&gpu, &model_dir, &layers, &out_path);
        return;
    }
    eprintln!("[flact-probe] CUDA self-test PASSED! Starting probes on layers {:?}...", layers);

    let mut layer_jsons = Vec::new();
    for &layer in &layers {
        layer_jsons.push(run_layer_probe(&gpu, &model_dir, layer));
    }

    if let Some(parent) = out_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let full_json = format!("{{\n{}\n}}\n", layer_jsons.join(",\n"));
    fs::write(&out_path, &full_json).expect("write json report");
    println!("\n[flact-probe] Full JSON report written to {:?}", out_path);
}
