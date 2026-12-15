//! Exp 3: Exact Zero-LUT Codec Quality Shootout on REAL GLM-5.3-Flash Layer 3 & Layer 4 Experts!
//! Compares register-only zero-LUT codecs (Q1, Q2, Nested Progressive 2+1b, Q3, Q4; per-row vs group-128)
//! and Asymmetric 2D-Sparse SwiGLU combinations (`Gate_bits + Top-K% Up/Down_bits`),
//! PLUS exact verification of INT8 activation quantization (`x_i8`) impact!
//!
//! Uses the EXACT `.flact` runtime geometry:
//!   - `gate` and `up` rotated along HIDDEN=4096 (`signs_in`)
//!   - `down` rotated along COLUMNS (`HIDDEN=4096`, `signs_out`) so neuron bundles are independently fetchable!

use crate::cuda::{GpuBuf, GpuCtx};
use crate::math::{
    inv_randomized_hadamard_rows, rademacher_signs, randomized_hadamard_rows, rel_l2_and_cos,
    sigmoid, silu, Rng,
};
use crate::safetensors::ShardedModel;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

const NUM_EXPERTS: usize = 288;
const HIDDEN: usize = 4096;
const MOE_INTER: usize = 2048;
const TOP_K: usize = 8;

// Exact integer register LUT levels (Gaussian Lloyd-Max optimal!)
const LLOYD_Q1: [f32; 2] = [-1.0, 1.0];
const LLOYD_Q2: [f32; 4] = [-10.0, -3.0, 3.0, 10.0];
// 8-level Lloyd-Max Gaussian centroids scaled to int8: fits 1 CUDA __byte_perm(LO, HI) + 1 AVX2 vpshufb!
const LLOYD_Q3: [f32; 8] = [-18.0, -11.0, -6.0, -2.0, 2.0, 6.0, 11.0, 18.0];
// Coarse 2-bit projection of Prog2+1 (exact weighted centroids of pairs {-18,-11}, {-6,-2}, {2,6}, {11,18})
const PROG_BASE2: [f32; 4] = [-13.5, -4.0, 4.0, 13.5];
// 16-level Lloyd-Max Gaussian centroids scaled to int8: fits 1 AVX2 vpshufb!
const LLOYD_Q4: [f32; 16] = [
    -27.0, -21.0, -17.0, -14.0, -11.0, -8.0, -5.0, -2.0,
     2.0,   5.0,   8.0,  11.0,  14.0, 17.0, 21.0, 27.0,
];

/// Quantize each group of `group_size` (4096 = per-row, 128 = per-group-128) to integer register `levels`
/// using exact Lloyd-Max nearest-level assignment + optimal least-squares post-scale `<w, q> / <q, q>`!
/// Two alternating iterations refine the scale to global MSE optimum!
fn quant_lloyd_levels(w: &[f32], group_size: usize, levels: &[f32]) -> Vec<f32> {
    assert_eq!(w.len() % group_size, 0);
    // Compute unit-variance normalized thresholds for initial scale estimate
    // (RMS of Gaussian-weighted levels roughly matches `levels.last() / max_sigma`)
    let k = levels.len();
    let max_lvl = levels[k - 1];
    // Normalized std of the integer codebook under standard normal:
    // For Q1: 1.0 -> 0.798, Q2: 10.0 -> 1.510 -> scale_init = sigma * (10.0 / 1.510)
    let lvl_rms_ratio = match k {
        2 => 1.0 / 0.7979,
        4 => 10.0 / 1.5104,
        8 => 18.0 / 2.1519,
        16 => 27.0 / 2.7326,
        _ => max_lvl / 2.0,
    };

    let mut out = vec![0.0f32; w.len()];
    let mut mids = vec![0.0f32; k - 1];
    for i in 0..k - 1 {
        mids[i] = 0.5 * (levels[i] + levels[i + 1]);
    }

    for (src, dst) in w.chunks_exact(group_size).zip(out.chunks_exact_mut(group_size)) {
        let mut s2 = 0.0f64;
        for &v in src {
            s2 += (v as f64) * (v as f64);
        }
        let rms = (s2 / group_size as f64).sqrt() as f32;
        if rms < 1e-12 {
            continue;
        }
        // alpha maps integer level -> float weight: w ≈ alpha * levels[code]
        let mut alpha = rms / lvl_rms_ratio;
        let mut codes = [0u8; 4096];

        // 2 iterations of alternating optimal assignment & least-squares alpha
        for _iter in 0..2 {
            let inv_a = 1.0 / alpha.max(1e-12);
            let mut dot_wq = 0.0f64;
            let mut dot_qq = 0.0f64;
            for i in 0..group_size {
                let z = src[i] * inv_a;
                // Binary / linear search in sorted mids
                let mut c = 0usize;
                while c < k - 1 && z > mids[c] {
                    c += 1;
                }
                codes[i] = c as u8;
                let qv = levels[c] as f64;
                dot_wq += (src[i] as f64) * qv;
                dot_qq += qv * qv;
            }
            if dot_qq > 1e-12 {
                alpha = (dot_wq / dot_qq) as f32;
            }
        }
        for i in 0..group_size {
            dst[i] = alpha * levels[codes[i] as usize];
        }
    }
    out
}

/// Nested Progressive `2+1 bit` quantizer!
/// Encodes every weight ONCE into a 3-bit code `c3 in 0..7` (using optimal 8-level Lloyd-Max Q3):
///   - Full `3.00 bpp` decode uses `c3` -> `LLOYD_Q3[c3]` (exact Q3!)
///   - Truncated `2.00 bpp` decode drops LSB (`c2 = c3 >> 1`) -> `PROG_BASE2[c2]` with its own optimal row scale!
/// Returns `(recon_2bit_truncated, recon_3bit_full)`.
fn quant_progressive_2_plus_1(w: &[f32], group_size: usize) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(w.len() % group_size, 0);
    let levels = &LLOYD_Q3;
    let mut mids = [0.0f32; 7];
    for i in 0..7 {
        mids[i] = 0.5 * (levels[i] + levels[i + 1]);
    }
    let lvl_rms_ratio = 18.0 / 2.1519;

    let mut out2 = vec![0.0f32; w.len()];
    let mut out3 = vec![0.0f32; w.len()];

    for ((src, dst2), dst3) in w
        .chunks_exact(group_size)
        .zip(out2.chunks_exact_mut(group_size))
        .zip(out3.chunks_exact_mut(group_size))
    {
        let mut s2 = 0.0f64;
        for &v in src {
            s2 += (v as f64) * (v as f64);
        }
        let rms = (s2 / group_size as f64).sqrt() as f32;
        if rms < 1e-12 {
            continue;
        }
        let mut alpha3 = rms / lvl_rms_ratio;
        let mut codes = [0u8; 4096];
        for _ in 0..2 {
            let inv_a = 1.0 / alpha3.max(1e-12);
            let mut dot_wq = 0.0f64;
            let mut dot_qq = 0.0f64;
            for i in 0..group_size {
                let z = src[i] * inv_a;
                let mut c = 0usize;
                while c < 7 && z > mids[c] {
                    c += 1;
                }
                codes[i] = c as u8;
                let qv = levels[c] as f64;
                dot_wq += (src[i] as f64) * qv;
                dot_qq += qv * qv;
            }
            if dot_qq > 1e-12 {
                alpha3 = (dot_wq / dot_qq) as f32;
            }
        }
        // Full 3-bit decode
        for i in 0..group_size {
            dst3[i] = alpha3 * levels[codes[i] as usize];
        }
        // Truncated 2-bit decode (`c2 = c3 >> 1`) with optimal least-squares scale for the 2-bit base!
        let mut d2_wq = 0.0f64;
        let mut d2_qq = 0.0f64;
        for i in 0..group_size {
            let qv = PROG_BASE2[(codes[i] >> 1) as usize] as f64;
            d2_wq += (src[i] as f64) * qv;
            d2_qq += qv * qv;
        }
        let alpha2 = if d2_qq > 1e-12 { (d2_wq / d2_qq) as f32 } else { 0.0 };
        for i in 0..group_size {
            dst2[i] = alpha2 * PROG_BASE2[(codes[i] >> 1) as usize];
        }
    }
    (out2, out3)
}

/// Simulate per-token absmax INT8 quantization of rotated input `x_rot` (exactly as Q2-VNNI / Q2-DP4A does!)
fn quantize_x_i8_sim(x_rot: &[f32], n_tok: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_tok * HIDDEN];
    for t in 0..n_tok {
        let row = &x_rot[t * HIDDEN..(t + 1) * HIDDEN];
        let mut max_abs = 0.0f32;
        for &v in row {
            max_abs = max_abs.max(v.abs());
        }
        let sc = if max_abs > 1e-12 { 127.0 / max_abs } else { 0.0 };
        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        for d in 0..HIDDEN {
            out[t * HIDDEN + d] = (row[d] * sc).round().clamp(-127.0, 127.0) * inv;
        }
    }
    out
}

fn transpose_mat(m: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = m[r * cols + c];
        }
    }
    t
}

fn load_expert_mats(model: &ShardedModel, layer: usize, e: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let f = |p: &str| {
        (
            format!("model.language_model.layers.{layer}.mlp.experts.{e}.{p}.weight"),
            format!("model.language_model.layers.{layer}.mlp.experts.{e}.{p}.weight_scale_inv"),
        )
    };
    let (gw, gs) = f("gate_proj");
    let (uw, us) = f("up_proj");
    let (dw, ds) = f("down_proj");
    let (_, _, gate) = model.load_fp8_block128(&gw, &gs).expect("gate");
    let (_, _, up) = model.load_fp8_block128(&uw, &us).expect("up");
    let (_, _, down) = model.load_fp8_block128(&dw, &ds).expect("down");
    (gate, up, down)
}

fn neuron_importance(up: &[f32], down: &[f32]) -> Vec<f32> {
    let mut imp = vec![0.0f32; MOE_INTER];
    for j in 0..MOE_INTER {
        let urow = &up[j * HIDDEN..(j + 1) * HIDDEN];
        let mut un = 0.0f64;
        for &v in urow {
            un += (v as f64) * (v as f64);
        }
        let mut dn = 0.0f64;
        for r in 0..HIDDEN {
            let v = down[r * MOE_INTER + j] as f64;
            dn += v * v;
        }
        imp[j] = (un.sqrt() * dn.sqrt()) as f32;
    }
    imp
}

/// Evaluate exact 2D-sparse (or dense when `keep_k == 2048`) SwiGLU in rotated domain using GPU cuBLAS!
/// `d_x_rot`: [n_tok, 4096], `g_rot`: [2048, 4096], `u_rot`: [2048, 4096], `dt_rot`: [2048, 4096] (down^T rotated by signs_out).
/// Returns canonical un-rotated output `y[n_tok, 4096]`.
fn eval_swiglu_rot_2d(
    gpu: &GpuCtx,
    d_x_rot: &GpuBuf<f32>,
    n_tok: usize,
    g_rot: &[f32],
    u_rot: &[f32],
    dt_rot: &[f32],
    imp: &[f32],
    keep_k: usize,
    signs_out: &[f32],
) -> Vec<f32> {
    let d_g = GpuBuf::from_slice(g_rot);
    let d_u = GpuBuf::from_slice(u_rot);
    let d_gout = GpuBuf::<f32>::alloc(n_tok * MOE_INTER);
    let d_uout = GpuBuf::<f32>::alloc(n_tok * MOE_INTER);
    gpu.sgemm_rm(false, true, n_tok, MOE_INTER, HIDDEN, 1.0, d_x_rot, &d_g, 0.0, &d_gout);
    gpu.sgemm_rm(false, true, n_tok, MOE_INTER, HIDDEN, 1.0, d_x_rot, &d_u, 0.0, &d_uout);
    let mut g_h = vec![0.0f32; n_tok * MOE_INTER];
    let mut u_h = vec![0.0f32; n_tok * MOE_INTER];
    d_gout.copy_to_host(&mut g_h);
    d_uout.copy_to_host(&mut u_h);

    let mut hid = vec![0.0f32; n_tok * MOE_INTER];
    let mut scores = vec![(0.0f32, 0usize); MOE_INTER];
    for t in 0..n_tok {
        let base = t * MOE_INTER;
        if keep_k >= MOE_INTER {
            for j in 0..MOE_INTER {
                hid[base + j] = silu(g_h[base + j]) * u_h[base + j];
            }
        } else {
            for j in 0..MOE_INTER {
                let gs = silu(g_h[base + j]);
                scores[j] = (gs.abs() * imp[j], j);
            }
            scores.select_nth_unstable_by(keep_k, |a, b| b.0.partial_cmp(&a.0).unwrap());
            for &(_, j) in &scores[..keep_k] {
                hid[base + j] = silu(g_h[base + j]) * u_h[base + j];
            }
        }
    }

    // y_rot = hid[n_tok, 2048] @ dt_rot[2048, 4096] -> [n_tok, 4096]
    let d_hid = GpuBuf::from_slice(&hid);
    let d_dt = GpuBuf::from_slice(dt_rot);
    let d_yrot = GpuBuf::<f32>::alloc(n_tok * HIDDEN);
    gpu.sgemm_rm(false, false, n_tok, HIDDEN, MOE_INTER, 1.0, &d_hid, &d_dt, 0.0, &d_yrot);
    let mut y_rot = vec![0.0f32; n_tok * HIDDEN];
    d_yrot.copy_to_host(&mut y_rot);
    inv_randomized_hadamard_rows(&y_rot, n_tok, HIDDEN, signs_out)
}

pub fn run_exp3(gpu: &GpuCtx, model_dir: &Path, layers: &[usize], out_path: &Path) {
    let signs_in = rademacher_signs(HIDDEN, 0x51A7_E001);
    let signs_out = rademacher_signs(HIDDEN, 0x51A7_E002);

    let mut report_lines = Vec::new();

    for &layer in layers {
        let tl = Instant::now();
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
        println!("\n===========================================================================================");
        println!("EXP 3 (ZERO-LUT CODEC + ASYMMETRIC 2D-SPARSE QUALITY) — GLM-5.3-Flash LAYER {}", layer);
        println!("===========================================================================================");

        let router_w_name = format!("model.language_model.layers.{layer}.mlp.gate.weight");
        let router_b_name = format!("model.language_model.layers.{layer}.mlp.gate.e_score_correction_bias");
        let (_, router_w) = model.load_f32(&router_w_name).expect("router w");
        let (_, router_bias) = model.load_f32(&router_b_name).expect("router b");
        let d_rw = GpuBuf::from_slice(&router_w);

        // Profile router activation frequencies and pick 6 real active experts across ranks
        let mut rng = Rng::new(0xE300_0000 ^ (layer as u64));
        let mut counts = vec![0usize; NUM_EXPERTS];
        let mut x_prof = vec![0.0f32; 4096 * HIDDEN];
        for v in &mut x_prof {
            *v = rng.next_normal();
        }
        let d_xp = GpuBuf::from_slice(&x_prof);
        let d_lp = GpuBuf::<f32>::alloc(4096 * NUM_EXPERTS);
        gpu.sgemm_rm(false, true, 4096, NUM_EXPERTS, HIDDEN, 1.0, &d_xp, &d_rw, 0.0, &d_lp);
        let mut lp_h = vec![0.0f32; 4096 * NUM_EXPERTS];
        d_lp.copy_to_host(&mut lp_h);
        for t in 0..4096 {
            let lrow = &lp_h[t * NUM_EXPERTS..(t + 1) * NUM_EXPERTS];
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
                counts[e] += 1;
            }
        }
        let mut by_freq: Vec<(usize, usize)> = counts.iter().enumerate().map(|(e, &c)| (c, e)).collect();
        by_freq.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let experts: Vec<usize> = [0, 8, 24, 60, 120, 180].iter().map(|&r| by_freq[r].1).collect();
        println!("[L{layer}] Sampling 6 real active experts across frequency ranks: {:?}", experts);

        // Collect 128 real router-selected cone tokens per expert
        let target_tok = 128usize;
        let mut cone_x: Vec<Vec<f32>> = (0..experts.len()).map(|_| Vec::with_capacity(target_tok * HIDDEN)).collect();
        let mut cone_n = vec![0usize; experts.len()];
        let batch = 2048usize;
        let mut x_batch = vec![0.0f32; batch * HIDDEN];
        let d_xb = GpuBuf::<f32>::alloc(batch * HIDDEN);
        let d_lb = GpuBuf::<f32>::alloc(batch * NUM_EXPERTS);
        let mut lh = vec![0.0f32; batch * NUM_EXPERTS];
        for _ in 0..40 {
            if cone_n.iter().all(|&c| c >= target_tok) {
                break;
            }
            for v in &mut x_batch {
                *v = rng.next_normal();
            }
            d_xb.copy_from_host(&x_batch);
            gpu.sgemm_rm(false, true, batch, NUM_EXPERTS, HIDDEN, 1.0, &d_xb, &d_rw, 0.0, &d_lb);
            d_lb.copy_to_host(&mut lh);
            for t in 0..batch {
                let lrow = &lh[t * NUM_EXPERTS..(t + 1) * NUM_EXPERTS];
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

        // Methods table: (name, avg_storage_bpp, io_mb_per_expert)
        let specs: Vec<(&str, f32, f32)> = vec![
            ("FP8 Ref + x_i8 activation only (sanity)",  8.000, 24.00),
            ("Dense Q2-Row   (2.00b, f32 x)",            2.000,  6.00),
            ("Dense Q2-Row   (2.00b, INT8 x_i8)",        2.000,  6.00),
            ("Dense Q2-G128  (2.125b, INT8 x_i8)",       2.125,  6.38),
            ("Dense Prog2+1  (truncated 2.00b, x_i8)",   2.000,  6.00),
            ("Dense Prog2+1  (full 3.00b, x_i8)",        3.000,  9.00),
            ("Dense Q3-Row   (3.00b, f32 x)",            3.000,  9.00),
            ("Dense Q3-Row   (3.00b, INT8 x_i8)",        3.000,  9.00),
            ("Dense Q3-G128  (3.125b, INT8 x_i8)",       3.125,  9.38),
            ("Dense Q4-Row   (4.00b, INT8 x_i8)",        4.000, 12.00),
            ("Dense Q4-G128  (4.125b, INT8 x_i8)",       4.125, 12.38),
            // 2D-Sparse Combinations (ALL with INT8 x_i8 — exact runtime behavior!)
            ("2D-35%: Q2-Row  Gate + Q2-Row  Up/Dn",     2.000,  3.40),
            ("2D-25%: Q2-Row  Gate + Q2-Row  Up/Dn",     2.000,  3.00),
            ("2D-35%: Q2-G128 Gate + Q2-G128 Up/Dn",     2.125,  3.61),
            ("2D-35%: Q2-Row  Gate + Q3-Row  Up/Dn",     2.667,  4.10),
            ("2D-25%: Q2-Row  Gate + Q3-Row  Up/Dn",     2.667,  3.50),
            ("2D-35%: Q2-G128 Gate + Q3-G128 Up/Dn",     2.792,  4.36),
            ("2D-35%: Q3-Row  Gate + Q3-Row  Up/Dn",     3.000,  5.10),
            ("2D-25%: Q3-Row  Gate + Q3-Row  Up/Dn",     3.000,  4.50),
            ("2D-35%: Q2-Row  Gate + Q4-Row  Up/Dn",     3.333,  4.80),
            ("2D-25%: Q2-Row  Gate + Q4-Row  Up/Dn",     3.333,  4.00),
            ("2D-35%: Q2-G128 Gate + Q4-G128 Up/Dn",     3.458,  5.01),
            ("2D-35%: Q1-Row  Gate + Q3-Row  Up/Dn",     2.333,  3.10),
            ("2D-35%: Q1-Row  Gate + Q4-Row  Up/Dn",     3.000,  3.80),
        ];

        let mut orel_sum = vec![0.0f64; specs.len()];
        let mut ocos_sum = vec![0.0f64; specs.len()];
        let mut wcos_sum = vec![0.0f64; specs.len()];

        for (si, &e) in experts.iter().enumerate() {
            let te = Instant::now();
            let (gate, up, down) = load_expert_mats(&model, layer, e);
            let n_tok = cone_n[si];
            let imp = neuron_importance(&up, &down);

            // Rotate inputs and weights in exact `.flact` geometry!
            let x_rot = randomized_hadamard_rows(&cone_x[si], n_tok, HIDDEN, &signs_in);
            let x_rot_i8 = quantize_x_i8_sim(&x_rot, n_tok);
            let d_xrot = GpuBuf::from_slice(&x_rot);
            let d_xrot_i8 = GpuBuf::from_slice(&x_rot_i8);

            let g_rot = randomized_hadamard_rows(&gate, MOE_INTER, HIDDEN, &signs_in);
            let u_rot = randomized_hadamard_rows(&up, MOE_INTER, HIDDEN, &signs_in);
            let down_t = transpose_mat(&down, HIDDEN, MOE_INTER); // [2048, 4096]
            let dt_rot = randomized_hadamard_rows(&down_t, MOE_INTER, HIDDEN, &signs_out);

            // Exact FP8 reference output
            let ref_out = eval_swiglu_rot_2d(gpu, &d_xrot, n_tok, &g_rot, &u_rot, &dt_rot, &imp, MOE_INTER, &signs_out);

            // Quantize all weight codecs once per expert
            let g_q1 = quant_lloyd_levels(&g_rot, HIDDEN, &LLOYD_Q1);
            let g_q2r = quant_lloyd_levels(&g_rot, HIDDEN, &LLOYD_Q2);
            let u_q2r = quant_lloyd_levels(&u_rot, HIDDEN, &LLOYD_Q2);
            let d_q2r = quant_lloyd_levels(&dt_rot, HIDDEN, &LLOYD_Q2);

            let g_q2g = quant_lloyd_levels(&g_rot, 128, &LLOYD_Q2);
            let u_q2g = quant_lloyd_levels(&u_rot, 128, &LLOYD_Q2);
            let d_q2g = quant_lloyd_levels(&dt_rot, 128, &LLOYD_Q2);

            let (g_p2, g_p3) = quant_progressive_2_plus_1(&g_rot, HIDDEN);
            let (u_p2, u_p3) = quant_progressive_2_plus_1(&u_rot, HIDDEN);
            let (d_p2, d_p3) = quant_progressive_2_plus_1(&dt_rot, HIDDEN);

            let g_q3r = quant_lloyd_levels(&g_rot, HIDDEN, &LLOYD_Q3);
            let u_q3r = quant_lloyd_levels(&u_rot, HIDDEN, &LLOYD_Q3);
            let d_q3r = quant_lloyd_levels(&dt_rot, HIDDEN, &LLOYD_Q3);

            let g_q3g = quant_lloyd_levels(&g_rot, 128, &LLOYD_Q3);
            let u_q3g = quant_lloyd_levels(&u_rot, 128, &LLOYD_Q3);
            let d_q3g = quant_lloyd_levels(&dt_rot, 128, &LLOYD_Q3);

            let g_q4r = quant_lloyd_levels(&g_rot, HIDDEN, &LLOYD_Q4);
            let u_q4r = quant_lloyd_levels(&u_rot, HIDDEN, &LLOYD_Q4);
            let d_q4r = quant_lloyd_levels(&dt_rot, HIDDEN, &LLOYD_Q4);

            let g_q4g = quant_lloyd_levels(&g_rot, 128, &LLOYD_Q4);
            let u_q4g = quant_lloyd_levels(&u_rot, 128, &LLOYD_Q4);
            let d_q4g = quant_lloyd_levels(&dt_rot, 128, &LLOYD_Q4);

            let mut rec = |idx: usize, dx: &GpuBuf<f32>, gq: &[f32], uq: &[f32], dq: &[f32], keep_k: usize| {
                let (_, gc) = rel_l2_and_cos(&g_rot, gq);
                let (_, uc) = rel_l2_and_cos(&u_rot, uq);
                let (_, dc) = rel_l2_and_cos(&dt_rot, dq);
                let out = eval_swiglu_rot_2d(gpu, dx, n_tok, gq, uq, dq, &imp, keep_k, &signs_out);
                let (orel, ocos) = rel_l2_and_cos(&ref_out, &out);
                wcos_sum[idx] += ((gc + uc + dc) / 3.0) as f64;
                orel_sum[idx] += orel as f64;
                ocos_sum[idx] += ocos as f64;
            };

            rec(0,  &d_xrot_i8, &g_rot, &u_rot, &dt_rot, MOE_INTER);
            rec(1,  &d_xrot,    &g_q2r, &u_q2r, &d_q2r,  MOE_INTER);
            rec(2,  &d_xrot_i8, &g_q2r, &u_q2r, &d_q2r,  MOE_INTER);
            rec(3,  &d_xrot_i8, &g_q2g, &u_q2g, &d_q2g,  MOE_INTER);
            rec(4,  &d_xrot_i8, &g_p2,  &u_p2,  &d_p2,   MOE_INTER);
            rec(5,  &d_xrot_i8, &g_p3,  &u_p3,  &d_p3,   MOE_INTER);
            rec(6,  &d_xrot,    &g_q3r, &u_q3r, &d_q3r,  MOE_INTER);
            rec(7,  &d_xrot_i8, &g_q3r, &u_q3r, &d_q3r,  MOE_INTER);
            rec(8,  &d_xrot_i8, &g_q3g, &u_q3g, &d_q3g,  MOE_INTER);
            rec(9,  &d_xrot_i8, &g_q4r, &u_q4r, &d_q4r,  MOE_INTER);
            rec(10, &d_xrot_i8, &g_q4g, &u_q4g, &d_q4g,  MOE_INTER);

            rec(11, &d_xrot_i8, &g_q2r, &u_q2r, &d_q2r,  717);
            rec(12, &d_xrot_i8, &g_q2r, &u_q2r, &d_q2r,  512);
            rec(13, &d_xrot_i8, &g_q2g, &u_q2g, &d_q2g,  717);
            rec(14, &d_xrot_i8, &g_q2r, &u_q3r, &d_q3r,  717);
            rec(15, &d_xrot_i8, &g_q2r, &u_q3r, &d_q3r,  512);
            rec(16, &d_xrot_i8, &g_q2g, &u_q3g, &d_q3g,  717);
            rec(17, &d_xrot_i8, &g_q3r, &u_q3r, &d_q3r,  717);
            rec(18, &d_xrot_i8, &g_q3r, &u_q3r, &d_q3r,  512);
            rec(19, &d_xrot_i8, &g_q2r, &u_q4r, &d_q4r,  717);
            rec(20, &d_xrot_i8, &g_q2r, &u_q4r, &d_q4r,  512);
            rec(21, &d_xrot_i8, &g_q2g, &u_q4g, &d_q4g,  717);
            rec(22, &d_xrot_i8, &g_q1,  &u_q3r, &d_q3r,  717);
            rec(23, &d_xrot_i8, &g_q1,  &u_q4r, &d_q4r,  717);

            eprintln!("  [L{layer}] Expert {:3} ({}/{}) done in {:.2}s", e, si + 1, experts.len(), te.elapsed().as_secs_f64());
        }

        let ne = experts.len() as f64;
        println!(
            "\n  {:<42} | {:>6} | {:>7} | {:>7} | {:>8} | {:>8}",
            "Codec / 2D-Sparse Combo", "bpp", "IO/exp", "W Cos", "Out RelL2", "Out Cos"
        );
        println!("  {:-<42}-+-{:-<6}-+-{:-<7}-+-{:-<7}-+-{:-<8}-+-{:-<8}", "", "", "", "", "", "");
        let mut layer_entries = Vec::new();
        for (i, &(name, bpp, io_mb)) in specs.iter().enumerate() {
            let wc = wcos_sum[i] / ne;
            let or = orel_sum[i] / ne;
            let oc = ocos_sum[i] / ne;
            println!(
                "  {:<42} | {:>6.3} | {:>4.2} MB | {:>7.4} | {:>8.4} | {:>8.4}",
                name, bpp, io_mb, wc, or, oc
            );
            layer_entries.push(format!(
                "    {{\"name\": {:?}, \"bpp\": {:.3}, \"io_mb\": {:.2}, \"w_cos\": {:.5}, \"out_rel_l2\": {:.5}, \"out_cos\": {:.5}}}",
                name, bpp, io_mb, wc, or, oc
            ));
        }
        println!("[L{layer}] Completed in {:.1}s", tl.elapsed().as_secs_f64());
        report_lines.push(format!("  \"layer_{layer}\": [\n{}\n  ]", layer_entries.join(",\n")));
    }

    if let Some(p) = out_path.parent() {
        let _ = fs::create_dir_all(p);
    }
    let json = format!("{{\n{}\n}}\n", report_lines.join(",\n"));
    fs::write(out_path, &json).expect("write exp3 json");
    println!("\n[exp3] Report saved to {:?}", out_path);
}
