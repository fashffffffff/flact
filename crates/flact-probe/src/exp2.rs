use crate::cuda::{GpuBuf, GpuCtx};
use crate::math::{
    inv_randomized_hadamard_rows, quant_scalar_group128, quant_vq_kmeans, rademacher_signs,
    randomized_hadamard_rows, rel_l2_and_cos, sigmoid, silu, Rng,
};
use crate::safetensors::ShardedModel;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

const NUM_EXPERTS: usize = 288;
const HIDDEN: usize = 4096;
const MOE_INTER: usize = 2048;
const TOP_K: usize = 8;

/// Exact nearest point in D8 lattice (integers with even sum) for 8D vector x.
#[inline]
fn nearest_d8(x: &[f32; 8]) -> ([i32; 8], f32) {
    let mut z = [0i32; 8];
    let mut sum = 0i32;
    let mut worst_i = 0usize;
    let mut worst_delta = -1.0f32;
    for i in 0..8 {
        let r = x[i].round();
        z[i] = r as i32;
        sum += z[i];
        let d = (x[i] - r).abs();
        if d > worst_delta {
            worst_delta = d;
            worst_i = i;
        }
    }
    if (sum & 1) != 0 {
        if x[worst_i] >= z[worst_i] as f32 {
            z[worst_i] += 1;
        } else {
            z[worst_i] -= 1;
        }
    }
    let mut dist = 0.0f32;
    for i in 0..8 {
        let d = x[i] - z[i] as f32;
        dist += d * d;
    }
    (z, dist)
}

/// Exact Conway-Sloane nearest point in E8 = D8 U (D8 + 0.5).
/// Returned as half-integer coords `2 * p` so every lattice point has an exact integer key.
#[inline]
fn nearest_e8_halfint(x: &[f32; 8]) -> [i32; 8] {
    let (z0, d0) = nearest_d8(x);
    let mut xs = [0.0f32; 8];
    for i in 0..8 {
        xs[i] = x[i] - 0.5;
    }
    let (z1, d1) = nearest_d8(&xs);
    let mut out = [0i32; 8];
    if d0 <= d1 {
        for i in 0..8 {
            out[i] = z0[i] * 2;
        }
    } else {
        for i in 0..8 {
            out[i] = z1[i] * 2 + 1;
        }
    }
    out
}

/// Quantize W (normalized by global std) with E8 lattice at step `delta_sigma` (in units of std).
/// Returns (reconstructed_w, shannon_entropy_bpp, unique_codewords).
/// Applies optimal post-quant alpha scaling <w, q> / <q, q> so MSE is minimized for the lattice rate!
fn quant_e8_entropy(w: &[f32], delta_sigma: f32) -> (Vec<f32>, f32, usize) {
    assert_eq!(w.len() % 8, 0);
    let n = w.len();
    let rms = (w.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / n as f64).sqrt() as f32;
    let step = (delta_sigma * rms).max(1e-12);
    let inv_step = 1.0 / step;
    let half_step = 0.5 * step;

    let n_blocks = n / 8;
    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8);
    let b_per_t = (n_blocks + n_threads - 1) / n_threads;

    let mut q_out = vec![0.0f32; n];
    let maps: Vec<HashMap<[i32; 8], u32>> = thread::scope(|s| {
        let mut handles = Vec::new();
        for (ti, dst_chunk) in q_out.chunks_mut(b_per_t * 8).enumerate() {
            let b0 = ti * b_per_t;
            let src_chunk = &w[b0 * 8..b0 * 8 + dst_chunk.len()];
            handles.push(s.spawn(move || {
                let mut counts: HashMap<[i32; 8], u32> = HashMap::with_capacity(4096);
                for (sv, dv) in src_chunk.chunks_exact(8).zip(dst_chunk.chunks_exact_mut(8)) {
                    let mut x = [0.0f32; 8];
                    for i in 0..8 {
                        x[i] = sv[i] * inv_step;
                    }
                    let key = nearest_e8_halfint(&x);
                    *counts.entry(key).or_insert(0) += 1;
                    for i in 0..8 {
                        dv[i] = (key[i] as f32) * half_step;
                    }
                }
                counts
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut total_counts: HashMap<[i32; 8], u64> = HashMap::with_capacity(16384);
    for m in maps {
        for (k, c) in m {
            *total_counts.entry(k).or_insert(0) += c as u64;
        }
    }

    // Exact empirical Shannon entropy H(code) / 8 bits per weight
    let nb_f = n_blocks as f64;
    let mut h_bits = 0.0f64;
    for &cnt in total_counts.values() {
        let p = (cnt as f64) / nb_f;
        h_bits -= p * p.log2();
    }
    let bpp = (h_bits / 8.0) as f32;

    // Optimal global post-scale alpha = <w, q> / <q, q> (free: 1 float per matrix!)
    let mut dot = 0.0f64;
    let mut qq = 0.0f64;
    for (&a, &b) in w.iter().zip(q_out.iter()) {
        dot += (a as f64) * (b as f64);
        qq += (b as f64) * (b as f64);
    }
    let alpha = (dot / qq.max(1e-30)) as f32;
    for v in q_out.iter_mut() {
        *v *= alpha;
    }
    (q_out, bpp, total_counts.len())
}

/// Calibrate E8 step `delta_sigma` via binary search to hit target Shannon entropy bpp within ±0.03 bpp.
fn quant_e8_target_bpp(w: &[f32], target_bpp: f32) -> (Vec<f32>, f32, usize) {
    // Larger delta -> coarser lattice -> lower entropy bpp
    let mut lo = 0.35f32;
    let mut hi = 4.5f32;
    let mut best = (Vec::new(), 0.0f32, 0usize);
    let mut best_err = f32::INFINITY;
    for _ in 0..8 {
        let mid = 0.5 * (lo + hi);
        let (rec, bpp, uniq) = quant_e8_entropy(w, mid);
        let err = (bpp - target_bpp).abs();
        if err < best_err {
            best_err = err;
            best = (rec, bpp, uniq);
        }
        if err < 0.025 {
            break;
        }
        if bpp > target_bpp {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    best
}

/// Multi-Codebook Residual Additive VQ (AQLM-style):
/// W ≈ sum_{m=0}^{n_cb-1} C_m[idx_m] with `refine_passes` of alternating residual coordinate descent!
/// Fits codebooks on 48k blocks, then jointly refines assignments on all blocks.
fn quant_aqlm_residual_vq(
    w: &[f32],
    dim: usize,
    k: usize,
    n_cb: usize,
    iters: usize,
    refine_passes: usize,
    seed: u64,
) -> (Vec<f32>, f32) {
    assert_eq!(w.len() % dim, 0);
    let n_blocks = w.len() / dim;
    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8);
    let mut rng = Rng::new(seed);

    let train_n = n_blocks.min(48_000);
    let stride = (n_blocks / train_n).max(1);
    let mut train_idx = Vec::with_capacity(train_n);
    let mut i = 0usize;
    while i < n_blocks && train_idx.len() < train_n {
        train_idx.push(i);
        i += stride;
    }

    // Build residual codebooks sequentially on training subset
    let mut train_res = vec![0.0f32; train_idx.len() * dim];
    for (ti, &bi) in train_idx.iter().enumerate() {
        train_res[ti * dim..(ti + 1) * dim].copy_from_slice(&w[bi * dim..(bi + 1) * dim]);
    }

    let mut codebooks: Vec<Vec<f32>> = Vec::with_capacity(n_cb);
    for m in 0..n_cb {
        let mut cents = vec![0.0f32; k * dim];
        for c in 0..k {
            let ti = (rng.next_u64() as usize) % train_idx.len();
            cents[c * dim..(c + 1) * dim].copy_from_slice(&train_res[ti * dim..(ti + 1) * dim]);
        }
        let chunk = (train_idx.len() + n_threads - 1) / n_threads;
        for _ in 0..iters {
            let partials: Vec<(Vec<f32>, Vec<usize>)> = thread::scope(|s| {
                let mut handles = Vec::new();
                for part in train_res.chunks(chunk * dim) {
                    let c_ref = &cents;
                    handles.push(s.spawn(move || {
                        let mut lsum = vec![0.0f32; k * dim];
                        let mut lcnt = vec![0usize; k];
                        for v in part.chunks_exact(dim) {
                            let best_c = nearest_c(v, c_ref, k, dim);
                            lcnt[best_c] += 1;
                            let dst = &mut lsum[best_c * dim..(best_c + 1) * dim];
                            for d in 0..dim {
                                dst[d] += v[d];
                            }
                        }
                        (lsum, lcnt)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut sums = vec![0.0f32; k * dim];
            let mut counts = vec![0usize; k];
            for (ls, lc) in partials {
                for c in 0..k {
                    counts[c] += lc[c];
                    for d in 0..dim {
                        sums[c * dim + d] += ls[c * dim + d];
                    }
                }
            }
            for c in 0..k {
                if counts[c] > 0 {
                    let inv = 1.0 / (counts[c] as f32);
                    for d in 0..dim {
                        cents[c * dim + d] = sums[c * dim + d] * inv;
                    }
                } else {
                    let ti = (rng.next_u64() as usize) % train_idx.len();
                    cents[c * dim..(c + 1) * dim].copy_from_slice(&train_res[ti * dim..(ti + 1) * dim]);
                }
            }
        }
        // Subtract codebook m from train_res
        let c_ref = &cents;
        thread::scope(|s| {
            for part in train_res.chunks_mut(chunk * dim) {
                s.spawn(move || {
                    for v in part.chunks_exact_mut(dim) {
                        let bc = nearest_c(v, c_ref, k, dim);
                        let cv = &c_ref[bc * dim..(bc + 1) * dim];
                        for d in 0..dim {
                            v[d] -= cv[d];
                        }
                    }
                });
            }
        });
        codebooks.push(cents);
        let _ = m;
    }

    // Encode all blocks with greedy init + `refine_passes` of alternating coordinate descent
    let mut out = vec![0.0f32; w.len()];
    let b_per_t = (n_blocks + n_threads - 1) / n_threads;
    thread::scope(|s| {
        for (ti, dst_chunk) in out.chunks_mut(b_per_t * dim).enumerate() {
            let b0 = ti * b_per_t;
            let src_chunk = &w[b0 * dim..b0 * dim + dst_chunk.len()];
            let cbs = &codebooks;
            s.spawn(move || {
                let mut chosen = vec![0usize; n_cb];
                let mut res = vec![0.0f32; dim];
                for (sv, dv) in src_chunk.chunks_exact(dim).zip(dst_chunk.chunks_exact_mut(dim)) {
                    res.copy_from_slice(sv);
                    for m in 0..n_cb {
                        let bc = nearest_c(&res, &cbs[m], k, dim);
                        chosen[m] = bc;
                        let cv = &cbs[m][bc * dim..(bc + 1) * dim];
                        for d in 0..dim {
                            res[d] -= cv[d];
                        }
                    }
                    // Alternating refinement: add back codebook m, re-pick best centroid
                    for _ in 0..refine_passes {
                        for m in 0..n_cb {
                            let old_cv = &cbs[m][chosen[m] * dim..(chosen[m] + 1) * dim];
                            for d in 0..dim {
                                res[d] += old_cv[d];
                            }
                            let new_c = nearest_c(&res, &cbs[m], k, dim);
                            chosen[m] = new_c;
                            let new_cv = &cbs[m][new_c * dim..(new_c + 1) * dim];
                            for d in 0..dim {
                                res[d] -= new_cv[d];
                            }
                        }
                    }
                    for d in 0..dim {
                        dv[d] = sv[d] - res[d];
                    }
                }
            });
        }
    });

    let idx_bits = (n_cb as f32) * (k as f32).log2() / (dim as f32);
    let cb_bits = (n_cb * k * dim * 16) as f32 / (w.len() as f32);
    (out, idx_bits + cb_bits)
}

#[inline(always)]
fn nearest_c(v: &[f32], cents: &[f32], k: usize, dim: usize) -> usize {
    let mut best_c = 0usize;
    let mut best_d = f32::INFINITY;
    for c in 0..k {
        let base = c * dim;
        let mut d = 0.0f32;
        for j in 0..dim {
            let diff = v[j] - cents[base + j];
            d += diff * diff;
        }
        if d < best_d {
            best_d = d;
            best_c = c;
        }
    }
    best_c
}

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
    gpu.sgemm_rm(false, true, n_tok, MOE_INTER, HIDDEN, 1.0, d_x, &d_gate, 0.0, &d_g);
    gpu.sgemm_rm(false, true, n_tok, MOE_INTER, HIDDEN, 1.0, d_x, &d_up, 0.0, &d_u);
    let mut g_h = vec![0.0f32; n_tok * MOE_INTER];
    let mut u_h = vec![0.0f32; n_tok * MOE_INTER];
    d_g.copy_to_host(&mut g_h);
    d_u.copy_to_host(&mut u_h);
    let mut hid = vec![0.0f32; n_tok * MOE_INTER];
    for i in 0..hid.len() {
        hid[i] = silu(g_h[i]) * u_h[i];
    }
    let d_hid = GpuBuf::from_slice(&hid);
    let d_out = GpuBuf::<f32>::alloc(n_tok * HIDDEN);
    gpu.sgemm_rm(false, true, n_tok, HIDDEN, MOE_INTER, 1.0, &d_hid, &d_down, 0.0, &d_out);
    let mut out = vec![0.0f32; n_tok * HIDDEN];
    d_out.copy_to_host(&mut out);
    (hid, out)
}

/// Evaluate 2D sparse SwiGLU:
/// Stage 1: use `gate_pred` to compute predicted gate activations g_pred = X @ gate_pred^T
/// Score neuron j per token by |silu(g_pred[j])| * importance[j], keep top `keep_k` neurons.
/// Stage 2: compute exact (or quantized) SwiGLU ONLY on the kept `keep_k` neurons!
fn eval_sparse_swiglu_gpu(
    gpu: &GpuCtx,
    d_x: &GpuBuf<f32>,
    n_tok: usize,
    gate_pred: &[f32],
    gate_exec: &[f32],
    up_exec: &[f32],
    down_exec: &[f32],
    neuron_imp: &[f32],
    keep_k: usize,
) -> Vec<f32> {
    let d_gpred = GpuBuf::from_slice(gate_pred);
    let d_gexec = GpuBuf::from_slice(gate_exec);
    let d_up = GpuBuf::from_slice(up_exec);
    let d_down = GpuBuf::from_slice(down_exec);

    let d_gp = GpuBuf::<f32>::alloc(n_tok * MOE_INTER);
    let d_ge = GpuBuf::<f32>::alloc(n_tok * MOE_INTER);
    let d_u = GpuBuf::<f32>::alloc(n_tok * MOE_INTER);
    gpu.sgemm_rm(false, true, n_tok, MOE_INTER, HIDDEN, 1.0, d_x, &d_gpred, 0.0, &d_gp);
    gpu.sgemm_rm(false, true, n_tok, MOE_INTER, HIDDEN, 1.0, d_x, &d_gexec, 0.0, &d_ge);
    gpu.sgemm_rm(false, true, n_tok, MOE_INTER, HIDDEN, 1.0, d_x, &d_up, 0.0, &d_u);

    let mut gp_h = vec![0.0f32; n_tok * MOE_INTER];
    let mut ge_h = vec![0.0f32; n_tok * MOE_INTER];
    let mut u_h = vec![0.0f32; n_tok * MOE_INTER];
    d_gp.copy_to_host(&mut gp_h);
    d_ge.copy_to_host(&mut ge_h);
    d_u.copy_to_host(&mut u_h);

    let mut hid = vec![0.0f32; n_tok * MOE_INTER];
    let mut scores: Vec<(f32, usize)> = Vec::with_capacity(MOE_INTER);
    for t in 0..n_tok {
        let base = t * MOE_INTER;
        scores.clear();
        for j in 0..MOE_INTER {
            let s = silu(gp_h[base + j]).abs() * neuron_imp[j];
            scores.push((s, j));
        }
        scores.select_nth_unstable_by(keep_k.min(MOE_INTER - 1), |a, b| {
            b.0.partial_cmp(&a.0).unwrap()
        });
        for &(_, j) in &scores[..keep_k] {
            hid[base + j] = silu(ge_h[base + j]) * u_h[base + j];
        }
    }

    let d_hid = GpuBuf::from_slice(&hid);
    let d_out = GpuBuf::<f32>::alloc(n_tok * HIDDEN);
    gpu.sgemm_rm(false, true, n_tok, HIDDEN, MOE_INTER, 1.0, &d_hid, &d_down, 0.0, &d_out);
    let mut out = vec![0.0f32; n_tok * HIDDEN];
    d_out.copy_to_host(&mut out);
    out
}

fn eval_oracle_sparse_gpu(
    gpu: &GpuCtx,
    ref_hid: &[f32],
    down: &[f32],
    n_tok: usize,
    keep_k: usize,
) -> Vec<f32> {
    let mut hid = vec![0.0f32; n_tok * MOE_INTER];
    let mut scores: Vec<(f32, usize)> = Vec::with_capacity(MOE_INTER);
    for t in 0..n_tok {
        let base = t * MOE_INTER;
        scores.clear();
        for j in 0..MOE_INTER {
            scores.push((ref_hid[base + j].abs(), j));
        }
        scores.select_nth_unstable_by(keep_k.min(MOE_INTER - 1), |a, b| {
            b.0.partial_cmp(&a.0).unwrap()
        });
        for &(_, j) in &scores[..keep_k] {
            hid[base + j] = ref_hid[base + j];
        }
    }
    let d_hid = GpuBuf::from_slice(&hid);
    let d_down = GpuBuf::from_slice(down);
    let d_out = GpuBuf::<f32>::alloc(n_tok * HIDDEN);
    gpu.sgemm_rm(false, true, n_tok, HIDDEN, MOE_INTER, 1.0, &d_hid, &d_down, 0.0, &d_out);
    let mut out = vec![0.0f32; n_tok * HIDDEN];
    d_out.copy_to_host(&mut out);
    out
}

fn neuron_importance(up: &[f32], down: &[f32]) -> Vec<f32> {
    // up: [2048, 4096], down: [4096, 2048]
    // importance[j] = ||up[j,:]||_2 * ||down[:,j]||_2
    let mut up_n = vec![0.0f64; MOE_INTER];
    let mut dn_n = vec![0.0f64; MOE_INTER];
    for j in 0..MOE_INTER {
        let row = &up[j * HIDDEN..(j + 1) * HIDDEN];
        up_n[j] = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    }
    for r in 0..HIDDEN {
        let row = &down[r * MOE_INTER..(r + 1) * MOE_INTER];
        for j in 0..MOE_INTER {
            dn_n[j] += (row[j] as f64) * (row[j] as f64);
        }
    }
    (0..MOE_INTER)
        .map(|j| (up_n[j] * dn_n[j].sqrt()) as f32)
        .collect()
}

fn load_expert_mats(model: &ShardedModel, layer: usize, e: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let gw = format!("model.language_model.layers.{layer}.mlp.experts.{e}.gate_proj.weight");
    let gs = format!("model.language_model.layers.{layer}.mlp.experts.{e}.gate_proj.weight_scale_inv");
    let uw = format!("model.language_model.layers.{layer}.mlp.experts.{e}.up_proj.weight");
    let us = format!("model.language_model.layers.{layer}.mlp.experts.{e}.up_proj.weight_scale_inv");
    let dw = format!("model.language_model.layers.{layer}.mlp.experts.{e}.down_proj.weight");
    let ds = format!("model.language_model.layers.{layer}.mlp.experts.{e}.down_proj.weight_scale_inv");
    let (_, _, gate) = model.load_fp8_block128(&gw, &gs).expect("gate");
    let (_, _, up) = model.load_fp8_block128(&uw, &us).expect("up");
    let (_, _, down) = model.load_fp8_block128(&dw, &ds).expect("down");
    (gate, up, down)
}

pub fn run_exp2(gpu: &GpuCtx, model_dir: &Path, layers: &[usize], out_path: &Path) {
    let signs_4096 = rademacher_signs(HIDDEN, 0xE8F1_4096);
    let signs_2048 = rademacher_signs(MOE_INTER, 0xE8F1_2048);

    let mut json_layers = Vec::new();

    for &layer in layers {
        let t0 = Instant::now();
        let shard_files: Vec<PathBuf> = match layer {
            3 => vec![
                model_dir.join("model-00031-of-00062.safetensors"),
                model_dir.join("model-00032-of-00062.safetensors"),
            ],
            4 => vec![
                model_dir.join("model-00046-of-00062.safetensors"),
                model_dir.join("model-00047-of-00062.safetensors"),
            ],
            _ => panic!("Only layers 3 and 4 available"),
        };
        let shard_refs: Vec<&Path> = shard_files.iter().map(|p| p.as_path()).collect();
        let model = ShardedModel::open(&shard_refs).expect("open shards");

        println!("\n===============================================================================");
        println!("  EXP 2 (LAYER {layer}): E8 LATTICE + RESIDUAL AQLM VQ + 2D SWIGLU PREDICTOR");
        println!("===============================================================================");

        // Route tokens via real router to get 4 representative active experts with 256 cone tokens each
        let (_, router_w) = model
            .load_f32(&format!("model.language_model.layers.{layer}.mlp.gate.weight"))
            .expect("router");
        let (_, router_bias) = model
            .load_f32(&format!("model.language_model.layers.{layer}.mlp.gate.e_score_correction_bias"))
            .expect("router bias");

        let d_router = GpuBuf::from_slice(&router_w);
        let batch_n = 4096usize;
        let d_xbatch = GpuBuf::<f32>::alloc(batch_n * HIDDEN);
        let d_logits = GpuBuf::<f32>::alloc(batch_n * NUM_EXPERTS);
        let mut rng = Rng::new(0xE200_0000 + layer as u64);
        let mut x_batch = vec![0.0f32; batch_n * HIDDEN];
        let mut logits_h = vec![0.0f32; batch_n * NUM_EXPERTS];

        // Pick 4 active experts (high/med frequency) from 16k tokens
        let mut hits = vec![0usize; NUM_EXPERTS];
        for _ in 0..4 {
            for row in x_batch.chunks_exact_mut(HIDDEN) {
                let mut ss = 0.0f32;
                for v in row.iter_mut() {
                    let g = rng.next_normal();
                    *v = g;
                    ss += g * g;
                }
                let inv = (HIDDEN as f32 / ss.max(1e-12)).sqrt();
                for v in row.iter_mut() {
                    *v *= inv;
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
                    hits[e] += 1;
                }
            }
        }
        let mut by_freq: Vec<(usize, usize)> = hits.iter().copied().enumerate().collect();
        by_freq.sort_by(|a, b| b.1.cmp(&a.1));
        let experts = [by_freq[5].0, by_freq[20].0, by_freq[50].0, by_freq[90].0];

        let target_tok = 256usize;
        let mut cone_x: Vec<Vec<f32>> = vec![Vec::new(); experts.len()];
        let mut cone_n = vec![0usize; experts.len()];
        for _ in 0..16 {
            if cone_n.iter().all(|&c| c >= target_tok) {
                break;
            }
            for row in x_batch.chunks_exact_mut(HIDDEN) {
                let mut ss = 0.0f32;
                for v in row.iter_mut() {
                    let g = rng.next_normal();
                    *v = g;
                    ss += g * g;
                }
                let inv = (HIDDEN as f32 / ss.max(1e-12)).sqrt();
                for v in row.iter_mut() {
                    *v *= inv;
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
                    if let Some(si) = experts.iter().position(|&se| se == e) {
                        if cone_n[si] < target_tok {
                            cone_x[si].extend_from_slice(&x_batch[t * HIDDEN..(t + 1) * HIDDEN]);
                            cone_n[si] += 1;
                        }
                    }
                }
            }
        }

        // Accumulators for Part A (Quantizers) and Part B (2D Sparse Predictors)
        let q_names = [
            "Baseline: WHT + Scalar Q2",
            "E8 Lattice + rANS (~1.50 bpp)",
            "E8 Lattice + rANS (~2.00 bpp)",
            "E8 Lattice + rANS (~2.50 bpp)",
            "E8 Lattice + rANS (~3.00 bpp)",
            "AQLM 2x6b / 8D (1.50 bpp, 2KB CB)",
            "AQLM 3x8b / 16D (1.50 bpp, 24KB CB)",
            "AQLM 2x8b / 8D (2.00 bpp, 8KB CB)",
            "AQLM 4D-256 VQ (2.00 bpp, 2KB CB)",
        ];
        let mut q_bpp = vec![0.0f64; q_names.len()];
        let mut q_wcos = vec![0.0f64; q_names.len()];
        let mut q_orel = vec![0.0f64; q_names.len()];
        let mut q_ocos = vec![0.0f64; q_names.len()];

        // Part B: 2D SwiGLU Sparsity Predictor matrix
        let s_names = [
            "Oracle Top-20% (410/2048) [exact W]",
            "Oracle Top-25% (512/2048) [exact W]",
            "Oracle Top-35% (717/2048) [exact W]",
            "Exact Gate -> Top-20% up/down (0.47x IO)",
            "Exact Gate -> Top-25% up/down (0.50x IO)",
            "Exact Gate -> Top-35% up/down (0.57x IO)",
            "Q1 Gate (1.1b) -> Top-25% exact up/dn",
            "Q1 Gate (1.1b) -> Top-35% exact up/dn",
            "Q2 Gate (2.1b) -> Top-25% exact up/dn",
            "Q2 Gate (2.1b) -> Top-35% exact up/dn",
            "VQ16D Gate (0.5b) -> Top-35% exact up/dn",
            "END2END: Q2 Gate + Top-35% E8(2.0b) [2.7 MB]",
            "END2END: Q2 Gate + Top-35% E8(2.5b) [3.1 MB]",
            "END2END: Q1 Gate + Top-35% E8(2.5b) [2.1 MB]",
            "END2END: Q2 Gate + Top-25% E8(2.5b) [2.5 MB]",
        ];
        let mut s_orel = vec![0.0f64; s_names.len()];
        let mut s_ocos = vec![0.0f64; s_names.len()];

        for (si, &e) in experts.iter().enumerate() {
            let te = Instant::now();
            let (gate, up, down) = load_expert_mats(&model, layer, e);
            let n_tok = cone_n[si];
            let d_xe = GpuBuf::from_slice(&cone_x[si]);
            let (ref_hid, ref_out) = eval_swiglu_gpu(gpu, &d_xe, n_tok, &gate, &up, &down);
            let imp = neuron_importance(&up, &down);

            let g_rot = randomized_hadamard_rows(&gate, MOE_INTER, HIDDEN, &signs_4096);
            let u_rot = randomized_hadamard_rows(&up, MOE_INTER, HIDDEN, &signs_4096);
            let d_rot = randomized_hadamard_rows(&down, HIDDEN, MOE_INTER, &signs_2048);

            let mut rec_q = |idx: usize, bpp: f32, gh: &[f32], uh: &[f32], dh: &[f32]| {
                let (_, gc) = rel_l2_and_cos(&gate, gh);
                let (_, uc) = rel_l2_and_cos(&up, uh);
                let (_, dc) = rel_l2_and_cos(&down, dh);
                let (_, out) = eval_swiglu_gpu(gpu, &d_xe, n_tok, gh, uh, dh);
                let (orel, ocos) = rel_l2_and_cos(&ref_out, &out);
                q_bpp[idx] += bpp as f64;
                q_wcos[idx] += ((gc + uc + dc) / 3.0) as f64;
                q_orel[idx] += orel as f64;
                q_ocos[idx] += ocos as f64;
            };

            // 0: WHT + Scalar Q2
            let (g_q2, u_q2, d_q2) = {
                let (gq, b) = quant_scalar_group128(&g_rot, 2);
                let (uq, _) = quant_scalar_group128(&u_rot, 2);
                let (dq, _) = quant_scalar_group128(&d_rot, 2);
                let gr = inv_randomized_hadamard_rows(&gq, MOE_INTER, HIDDEN, &signs_4096);
                let ur = inv_randomized_hadamard_rows(&uq, MOE_INTER, HIDDEN, &signs_4096);
                let dr = inv_randomized_hadamard_rows(&dq, HIDDEN, MOE_INTER, &signs_2048);
                rec_q(0, b, &gr, &ur, &dr);
                (gr, ur, dr)
            };
            let _ = (&u_q2, &d_q2);

            // 1..4: E8 Lattice + rANS at 1.5, 2.0, 2.5, 3.0 bpp
            let mut e8_20 = (Vec::new(), Vec::new(), Vec::new());
            let mut e8_25 = (Vec::new(), Vec::new(), Vec::new());
            for &(mi, target_b) in &[(1usize, 1.50f32), (2, 2.00), (3, 2.50), (4, 3.00)] {
                let (gq, bg, _) = quant_e8_target_bpp(&g_rot, target_b);
                let (uq, bu, _) = quant_e8_target_bpp(&u_rot, target_b);
                let (dq, bd, _) = quant_e8_target_bpp(&d_rot, target_b);
                let gr = inv_randomized_hadamard_rows(&gq, MOE_INTER, HIDDEN, &signs_4096);
                let ur = inv_randomized_hadamard_rows(&uq, MOE_INTER, HIDDEN, &signs_4096);
                let dr = inv_randomized_hadamard_rows(&dq, HIDDEN, MOE_INTER, &signs_2048);
                rec_q(mi, (bg + bu + bd) / 3.0, &gr, &ur, &dr);
                if mi == 2 {
                    e8_20 = (gr, ur, dr);
                } else if mi == 3 {
                    e8_25 = (gr, ur, dr);
                }
            }

            // 5: AQLM 2x6b / 8D (1.50 bpp)
            {
                let (gq, bg) = quant_aqlm_residual_vq(&g_rot, 8, 64, 2, 10, 2, 10 + e as u64);
                let (uq, bu) = quant_aqlm_residual_vq(&u_rot, 8, 64, 2, 10, 2, 20 + e as u64);
                let (dq, bd) = quant_aqlm_residual_vq(&d_rot, 8, 64, 2, 10, 2, 30 + e as u64);
                let gr = inv_randomized_hadamard_rows(&gq, MOE_INTER, HIDDEN, &signs_4096);
                let ur = inv_randomized_hadamard_rows(&uq, MOE_INTER, HIDDEN, &signs_4096);
                let dr = inv_randomized_hadamard_rows(&dq, HIDDEN, MOE_INTER, &signs_2048);
                rec_q(5, (bg + bu + bd) / 3.0, &gr, &ur, &dr);
            }
            // 6: AQLM 3x8b / 16D (1.50 bpp)
            {
                let (gq, bg) = quant_aqlm_residual_vq(&g_rot, 16, 256, 3, 10, 2, 40 + e as u64);
                let (uq, bu) = quant_aqlm_residual_vq(&u_rot, 16, 256, 3, 10, 2, 50 + e as u64);
                let (dq, bd) = quant_aqlm_residual_vq(&d_rot, 16, 256, 3, 10, 2, 60 + e as u64);
                let gr = inv_randomized_hadamard_rows(&gq, MOE_INTER, HIDDEN, &signs_4096);
                let ur = inv_randomized_hadamard_rows(&uq, MOE_INTER, HIDDEN, &signs_4096);
                let dr = inv_randomized_hadamard_rows(&dq, HIDDEN, MOE_INTER, &signs_2048);
                rec_q(6, (bg + bu + bd) / 3.0, &gr, &ur, &dr);
            }
            // 7: AQLM 2x8b / 8D (2.00 bpp)
            {
                let (gq, bg) = quant_aqlm_residual_vq(&g_rot, 8, 256, 2, 10, 2, 70 + e as u64);
                let (uq, bu) = quant_aqlm_residual_vq(&u_rot, 8, 256, 2, 10, 2, 80 + e as u64);
                let (dq, bd) = quant_aqlm_residual_vq(&d_rot, 8, 256, 2, 10, 2, 90 + e as u64);
                let gr = inv_randomized_hadamard_rows(&gq, MOE_INTER, HIDDEN, &signs_4096);
                let ur = inv_randomized_hadamard_rows(&uq, MOE_INTER, HIDDEN, &signs_4096);
                let dr = inv_randomized_hadamard_rows(&dq, HIDDEN, MOE_INTER, &signs_2048);
                rec_q(7, (bg + bu + bd) / 3.0, &gr, &ur, &dr);
            }
            // 8: 4D-256 VQ (2.00 bpp, ultra-fast single LUT lookup!)
            {
                let (gq, bg) = quant_vq_kmeans(&g_rot, 4, 256, 12, 110 + e as u64);
                let (uq, bu) = quant_vq_kmeans(&u_rot, 4, 256, 12, 120 + e as u64);
                let (dq, bd) = quant_vq_kmeans(&d_rot, 4, 256, 12, 130 + e as u64);
                let gr = inv_randomized_hadamard_rows(&gq, MOE_INTER, HIDDEN, &signs_4096);
                let ur = inv_randomized_hadamard_rows(&uq, MOE_INTER, HIDDEN, &signs_4096);
                let dr = inv_randomized_hadamard_rows(&dq, HIDDEN, MOE_INTER, &signs_2048);
                rec_q(8, (bg + bu + bd) / 3.0, &gr, &ur, &dr);
            }

            // --- Part B: 2D SwiGLU Sparsity Predictor Tests ---
            let g_q1 = {
                let (gq, _) = quant_scalar_group128(&g_rot, 1);
                inv_randomized_hadamard_rows(&gq, MOE_INTER, HIDDEN, &signs_4096)
            };
            let g_vq16 = {
                let (gq, _) = quant_vq_kmeans(&g_rot, 16, 256, 10, 140 + e as u64);
                inv_randomized_hadamard_rows(&gq, MOE_INTER, HIDDEN, &signs_4096)
            };

            let mut rec_s = |idx: usize, out: &[f32]| {
                let (orel, ocos) = rel_l2_and_cos(&ref_out, out);
                s_orel[idx] += orel as f64;
                s_ocos[idx] += ocos as f64;
            };

            rec_s(0, &eval_oracle_sparse_gpu(gpu, &ref_hid, &down, n_tok, 410));
            rec_s(1, &eval_oracle_sparse_gpu(gpu, &ref_hid, &down, n_tok, 512));
            rec_s(2, &eval_oracle_sparse_gpu(gpu, &ref_hid, &down, n_tok, 717));

            rec_s(3, &eval_sparse_swiglu_gpu(gpu, &d_xe, n_tok, &gate, &gate, &up, &down, &imp, 410));
            rec_s(4, &eval_sparse_swiglu_gpu(gpu, &d_xe, n_tok, &gate, &gate, &up, &down, &imp, 512));
            rec_s(5, &eval_sparse_swiglu_gpu(gpu, &d_xe, n_tok, &gate, &gate, &up, &down, &imp, 717));

            rec_s(6, &eval_sparse_swiglu_gpu(gpu, &d_xe, n_tok, &g_q1, &gate, &up, &down, &imp, 512));
            rec_s(7, &eval_sparse_swiglu_gpu(gpu, &d_xe, n_tok, &g_q1, &gate, &up, &down, &imp, 717));
            rec_s(8, &eval_sparse_swiglu_gpu(gpu, &d_xe, n_tok, &g_q2, &gate, &up, &down, &imp, 512));
            rec_s(9, &eval_sparse_swiglu_gpu(gpu, &d_xe, n_tok, &g_q2, &gate, &up, &down, &imp, 717));
            rec_s(10, &eval_sparse_swiglu_gpu(gpu, &d_xe, n_tok, &g_vq16, &gate, &up, &down, &imp, 717));

            // End-to-end combined: compressed gate predictor + top-K quantized neurons!
            rec_s(11, &eval_sparse_swiglu_gpu(gpu, &d_xe, n_tok, &g_q2, &e8_20.0, &e8_20.1, &e8_20.2, &imp, 717));
            rec_s(12, &eval_sparse_swiglu_gpu(gpu, &d_xe, n_tok, &g_q2, &e8_25.0, &e8_25.1, &e8_25.2, &imp, 717));
            rec_s(13, &eval_sparse_swiglu_gpu(gpu, &d_xe, n_tok, &g_q1, &e8_25.0, &e8_25.1, &e8_25.2, &imp, 717));
            rec_s(14, &eval_sparse_swiglu_gpu(gpu, &d_xe, n_tok, &g_q2, &e8_25.0, &e8_25.1, &e8_25.2, &imp, 512));

            eprintln!("  [Exp2 L{layer}] finished expert {e} ({}/4) in {:.1}s", si + 1, te.elapsed().as_secs_f32());
        }

        let ne = experts.len() as f64;
        println!("\n[Exp2 Part A] LATTICE E8 & RESIDUAL AQLM VQ (Layer {layer}, 4 experts):");
        println!("  {:<38} | {:>6} | {:>7} | {:>9} | {:>8}", "Method", "bpp", "W Cos", "Out RelL2", "Out Cos");
        println!("  {:-<38}-+-{:-<6}-+-{:-<7}-+-{:-<9}-+-{:-<8}", "", "", "", "", "");
        let mut jq = Vec::new();
        for i in 0..q_names.len() {
            let (b, wc, or, oc) = (q_bpp[i] / ne, q_wcos[i] / ne, q_orel[i] / ne, q_ocos[i] / ne);
            println!("  {:<38} | {:>6.3} | {:>7.4} | {:>9.4} | {:>8.4}", q_names[i], b, wc, or, oc);
            jq.push(format!(
                "      {{\"name\": \"{}\", \"bpp\": {:.4}, \"w_cos\": {:.5}, \"out_rel_l2\": {:.5}, \"out_cos\": {:.5}}}",
                q_names[i], b, wc, or, oc
            ));
        }

        println!("\n[Exp2 Part B] 2D SWIGLU SPARSE PREDICTOR & END-TO-END (Layer {layer}, 4 experts):");
        println!("  {:<46} | {:>9} | {:>8}", "Sparse Policy", "Out RelL2", "Out Cos");
        println!("  {:-<46}-+-{:-<9}-+-{:-<8}", "", "", "");
        let mut js = Vec::new();
        for i in 0..s_names.len() {
            let (or, oc) = (s_orel[i] / ne, s_ocos[i] / ne);
            println!("  {:<46} | {:>9.4} | {:>8.4}", s_names[i], or, oc);
            js.push(format!(
                "      {{\"name\": \"{}\", \"out_rel_l2\": {:.5}, \"out_cos\": {:.5}}}",
                s_names[i], or, oc
            ));
        }
        println!("  [Exp2 L{layer}] completed in {:.1}s", t0.elapsed().as_secs_f32());

        json_layers.push(format!(
            "  \"layer_{}\": {{\n    \"quantizers\": [\n{}\n    ],\n    \"sparse_predictors\": [\n{}\n    ]\n  }}",
            layer,
            jq.join(",\n"),
            js.join(",\n")
        ));
    }

    if let Some(p) = out_path.parent() {
        let _ = fs::create_dir_all(p);
    }
    let body = format!("{{\n{}\n}}\n", json_layers.join(",\n"));
    fs::write(out_path, body).expect("write exp2 json");
    println!("\n[flact-probe exp2] Full JSON report written to {:?}", out_path);
}
