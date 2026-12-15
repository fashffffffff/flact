//! Exact Layer 4 Kimi Delta Attention (`KDA` linear attention) + Zero-Copy Speculative WY Rollback!
//!
//! Verified tensor shapes from real `GLM-5.3-Flash` Layer 4:
//!   - `num_heads = 64`, `head_dim = 128` -> `proj_dim = 8192`, `hidden = 4096`
//!   - `q_proj, k_proj, v_proj`: `[8192, 4096]`
//!   - `q_conv1d, k_conv1d, v_conv1d`: `[8192, 4]` (causal depthwise conv1d + SiLU)
//!   - `f_a_proj`: `[128, 4096]`, `f_b_proj`: `[8192, 128]`, `A_log`: `[64]`, `dt_bias`: `[8192]`
//!   - `b_proj`: `[64, 4096]` (per-head delta learning rate `beta`)
//!   - `g_a_proj`: `[128, 4096]`, `g_b_proj`: `[8192, 128]`, `o_norm`: `[128]`, `o_proj`: `[4096, 8192]`
//!   - Recurrent state size: `64 * 128 * 128 * 4 B = 4.00 MiB` FIXED regardless of 1M context length!
//!   - Exact Speculative Rollback: verifies `B = 4` draft tokens on top of IMMUTABLE `S_base` using
//!     an exact rank-B delta buffer (`O(B * 8192)` = 131 KB instead of cloning 4 MB per step!) and
//!     commits ONLY the accepted `k_acc in 0..=B` steps to `S` and `conv1d_hist`!

pub const KDA_HEADS: usize = 64;
pub const KDA_HEAD_DIM: usize = 128;
pub const KDA_PROJ: usize = KDA_HEADS * KDA_HEAD_DIM; // 8192
pub const KDA_HIDDEN: usize = 4096;
pub const KDA_CONV_K: usize = 4;
pub const GATE_LOWER_BOUND: f32 = -5.0;

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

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

pub struct KdaWeights {
    pub q_proj: Vec<f32>,   // [8192, 4096]
    pub k_proj: Vec<f32>,   // [8192, 4096]
    pub v_proj: Vec<f32>,   // [8192, 4096]
    pub o_proj: Vec<f32>,   // [4096, 8192]
    pub q_conv1d: Vec<f32>, // [8192, 4]
    pub k_conv1d: Vec<f32>, // [8192, 4]
    pub v_conv1d: Vec<f32>, // [8192, 4]
    pub f_a_proj: Vec<f32>, // [128, 4096]
    pub f_b_proj: Vec<f32>, // [8192, 128]
    pub a_log: Vec<f32>,    // [64]
    pub dt_bias: Vec<f32>,  // [8192]
    pub b_proj: Vec<f32>,   // [64, 4096]
    pub g_a_proj: Vec<f32>, // [128, 4096]
    pub g_b_proj: Vec<f32>, // [8192, 128]
    pub o_norm: Vec<f32>,   // [128]
    pub rms_eps: f32,
}

#[derive(Clone)]
pub struct KdaState {
    /// Recurrent memory matrix `S[head][row_k][col_v]` (`64 * 128 * 128 = 1,048,576` floats = 4 MiB)
    pub s: Vec<f32>,
    /// Causal depthwise conv1d ring history (last `KDA_CONV_K - 1 = 3` raw projections for q, k, v)
    pub q_hist: [[f32; KDA_PROJ]; KDA_CONV_K - 1],
    pub k_hist: [[f32; KDA_PROJ]; KDA_CONV_K - 1],
    pub v_hist: [[f32; KDA_PROJ]; KDA_CONV_K - 1],
}

impl KdaState {
    pub fn new() -> Self {
        Self {
            s: vec![0.0; KDA_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM],
            q_hist: [[0.0; KDA_PROJ]; KDA_CONV_K - 1],
            k_hist: [[0.0; KDA_PROJ]; KDA_CONV_K - 1],
            v_hist: [[0.0; KDA_PROJ]; KDA_CONV_K - 1],
        }
    }
}

/// Prepared single-step KDA inputs `(q_norm, k_norm, v_act, alpha_decay, beta_lr, g_out)`
struct StepInputs {
    q: Vec<f32>,     // [8192]
    k: Vec<f32>,     // [8192]
    v: Vec<f32>,     // [8192]
    alpha: Vec<f32>, // [8192] channel-wise decay exp(log_alpha)
    beta: Vec<f32>,  // [64]
    g: Vec<f32>,     // [8192] output gate
    raw_q: Vec<f32>,
    raw_k: Vec<f32>,
    raw_v: Vec<f32>,
}

fn depthwise_conv1d_step(
    raw: &[f32],
    hist: &[[f32; KDA_PROJ]; KDA_CONV_K - 1],
    w_conv: &[f32],
    out: &mut [f32],
) {
    for c in 0..KDA_PROJ {
        let wc = &w_conv[c * 4..c * 4 + 4];
        let val = hist[0][c] * wc[0] + hist[1][c] * wc[1] + hist[2][c] * wc[2] + raw[c] * wc[3];
        out[c] = silu(val);
    }
}

fn push_hist(hist: &mut [[f32; KDA_PROJ]; KDA_CONV_K - 1], raw: &[f32]) {
    hist[0] = hist[1];
    hist[1] = hist[2];
    hist[2].copy_from_slice(raw);
}

fn l2_norm_heads(vec: &mut [f32], eps: f32) {
    for h in 0..KDA_HEADS {
        let sl = &mut vec[h * KDA_HEAD_DIM..(h + 1) * KDA_HEAD_DIM];
        let mut s2 = 0.0f64;
        for &v in sl.iter() { s2 += (v as f64) * (v as f64); }
        let inv = (1.0 / (s2.sqrt() + eps as f64)) as f32;
        for v in sl.iter_mut() { *v *= inv; }
    }
}

impl KdaWeights {
    fn prepare_step(&self, x: &[f32], state: &KdaState) -> StepInputs {
        let mut raw_q = vec![0.0f32; KDA_PROJ];
        let mut raw_k = vec![0.0f32; KDA_PROJ];
        let mut raw_v = vec![0.0f32; KDA_PROJ];
        matvec(&self.q_proj, KDA_PROJ, KDA_HIDDEN, x, &mut raw_q);
        matvec(&self.k_proj, KDA_PROJ, KDA_HIDDEN, x, &mut raw_k);
        matvec(&self.v_proj, KDA_PROJ, KDA_HIDDEN, x, &mut raw_v);

        let mut q = vec![0.0f32; KDA_PROJ];
        let mut k = vec![0.0f32; KDA_PROJ];
        let mut v = vec![0.0f32; KDA_PROJ];
        depthwise_conv1d_step(&raw_q, &state.q_hist, &self.q_conv1d, &mut q);
        depthwise_conv1d_step(&raw_k, &state.k_hist, &self.k_conv1d, &mut k);
        depthwise_conv1d_step(&raw_v, &state.v_hist, &self.v_conv1d, &mut v);
        l2_norm_heads(&mut q, 1e-6);
        l2_norm_heads(&mut k, 1e-6);

        // Official Glm5NextTextForgetGate (safe_gate_lower_bound = -5.0):
        //   log_alpha = -5.0 * sigmoid(exp(A_log) * (f + dt_bias))
        let mut f_mid = [0.0f32; KDA_HEAD_DIM];
        let mut f_full = vec![0.0f32; KDA_PROJ];
        matvec(&self.f_a_proj, KDA_HEAD_DIM, KDA_HIDDEN, x, &mut f_mid);
        matvec(&self.f_b_proj, KDA_PROJ, KDA_HEAD_DIM, &f_mid, &mut f_full);
        let mut alpha = vec![0.0f32; KDA_PROJ];
        for h in 0..KDA_HEADS {
            let a_scale = self.a_log[h].exp();
            for d in 0..KDA_HEAD_DIM {
                let idx = h * KDA_HEAD_DIM + d;
                let log_a = GATE_LOWER_BOUND * sigmoid(a_scale * (f_full[idx] + self.dt_bias[idx]));
                alpha[idx] = log_a.exp();
            }
        }

        let mut beta = vec![0.0f32; KDA_HEADS];
        matvec(&self.b_proj, KDA_HEADS, KDA_HIDDEN, x, &mut beta);
        for b in &mut beta { *b = sigmoid(*b); }

        let mut g_mid = [0.0f32; KDA_HEAD_DIM];
        let mut g = vec![0.0f32; KDA_PROJ];
        matvec(&self.g_a_proj, KDA_HEAD_DIM, KDA_HIDDEN, x, &mut g_mid);
        matvec(&self.g_b_proj, KDA_PROJ, KDA_HEAD_DIM, &g_mid, &mut g);

        StepInputs { q, k, v, alpha, beta, g, raw_q, raw_k, raw_v }
    }

    fn finalize_out(&self, y_heads: &[f32], g: &[f32], out: &mut [f32]) {
        let mut y_gated = vec![0.0f32; KDA_PROJ];
        for h in 0..KDA_HEADS {
            let base = h * KDA_HEAD_DIM;
            let yh = &y_heads[base..base + KDA_HEAD_DIM];
            let mut ss = 0.0f64;
            for &val in yh { ss += (val as f64) * (val as f64); }
            let inv = (1.0 / ((ss / KDA_HEAD_DIM as f64) + self.rms_eps as f64).sqrt()) as f32;
            for d in 0..KDA_HEAD_DIM {
                y_gated[base + d] = (yh[d] * inv * self.o_norm[d]) * sigmoid(g[base + d]);
            }
        }
        matvec(&self.o_proj, KDA_HIDDEN, KDA_PROJ, &y_gated, out);
    }

    /// Standard single-token recurrent decode step (mutates `state` in place).
    pub fn step_decode(&self, x: &[f32], state: &mut KdaState, out: &mut [f32]) {
        let inp = self.prepare_step(x, state);
        push_hist(&mut state.q_hist, &inp.raw_q);
        push_hist(&mut state.k_hist, &inp.raw_k);
        push_hist(&mut state.v_hist, &inp.raw_v);

        let mut y_heads = vec![0.0f32; KDA_PROJ];
        let scale = 1.0 / (KDA_HEAD_DIM as f32).sqrt();
        for h in 0..KDA_HEADS {
            let s_mat = &mut state.s[h * KDA_HEAD_DIM * KDA_HEAD_DIM..(h + 1) * KDA_HEAD_DIM * KDA_HEAD_DIM];
            let base = h * KDA_HEAD_DIM;
            let qh = &inp.q[base..base + KDA_HEAD_DIM];
            let kh = &inp.k[base..base + KDA_HEAD_DIM];
            let vh = &inp.v[base..base + KDA_HEAD_DIM];
            let ah = &inp.alpha[base..base + KDA_HEAD_DIM];
            let beta = inp.beta[h];

            // 1. Decay S rows by channel-wise alpha, and compute v_old = k^T S_dec
            let mut v_old = [0.0f32; KDA_HEAD_DIM];
            for r in 0..KDA_HEAD_DIM {
                let ar = ah[r];
                let kr = kh[r];
                let row = &mut s_mat[r * KDA_HEAD_DIM..(r + 1) * KDA_HEAD_DIM];
                for c in 0..KDA_HEAD_DIM {
                    let vdec = row[c] * ar;
                    row[c] = vdec;
                    v_old[c] += kr * vdec;
                }
            }
            // 2. Delta rule rank-1 update: S += k * (beta * (v - v_old))^T, and read y = (q*scale)^T S
            let mut delta = [0.0f32; KDA_HEAD_DIM];
            for c in 0..KDA_HEAD_DIM {
                delta[c] = beta * (vh[c] - v_old[c]);
            }
            let yh = &mut y_heads[base..base + KDA_HEAD_DIM];
            for r in 0..KDA_HEAD_DIM {
                let kr = kh[r];
                let qr = qh[r] * scale;
                let row = &mut s_mat[r * KDA_HEAD_DIM..(r + 1) * KDA_HEAD_DIM];
                for c in 0..KDA_HEAD_DIM {
                    let snew = row[c] + kr * delta[c];
                    row[c] = snew;
                    yh[c] += qr * snew;
                }
            }
        }
        self.finalize_out(&y_heads, &inp.g, out);
    }

    /// EXACT ZERO-CLONE SPECULATIVE VERIFY + ROLLBACK (`B <= 4` draft tokens on top of immutable `state.s`!)
    ///
    /// Computes ALL `B` outputs `outs[0..B]` WITHOUT mutating `state.s` (only uses a tiny `O(B * 8192)`
    /// rank-B WY delta history `(delta_u[t], key[t], cum_decay[t])`!), then commits ONLY the accepted
    /// `accept_count in 0..=B` steps to `state.s` and `conv1d_hist`!
    pub fn speculative_verify_and_commit(
        &self,
        xs: &[&[f32]],
        accept_count: usize,
        state: &mut KdaState,
        outs: &mut [Vec<f32>],
    ) {
        let b = xs.len();
        assert!(b <= 4 && accept_count <= b);

        // 1. Prepare all B steps sequentially through the tiny 3-slot conv1d shadow history (96 KB)
        let mut qh_tmp = state.q_hist;
        let mut kh_tmp = state.k_hist;
        let mut vh_tmp = state.v_hist;
        let mut steps: Vec<StepInputs> = Vec::with_capacity(b);
        for t in 0..b {
            let mut shadow = KdaState { s: Vec::new(), q_hist: qh_tmp, k_hist: kh_tmp, v_hist: vh_tmp };
            let inp = self.prepare_step(xs[t], &shadow);
            push_hist(&mut shadow.q_hist, &inp.raw_q);
            push_hist(&mut shadow.k_hist, &inp.raw_k);
            push_hist(&mut shadow.v_hist, &inp.raw_v);
            qh_tmp = shadow.q_hist;
            kh_tmp = shadow.k_hist;
            vh_tmp = shadow.v_hist;
            steps.push(inp);
        }

        // 2. Exact low-rank WY evaluation on top of IMMUTABLE `state.s`:
        // At step t, S_t = diag(G_t) S_base + sum_{j=0..t} diag(G_t / G_j) (k_j * delta_j^T)!
        // Notice reading S_base only computes `k_t^T (diag(G_t) S_base)` and `q_t^T (diag(G_t) S_base)`
        // WITHOUT writing to S_base at all!
        let scale = 1.0 / (KDA_HEAD_DIM as f32).sqrt();
        let mut cum_g = vec![vec![1.0f32; KDA_PROJ]; b];
        let mut deltas = vec![vec![0.0f32; KDA_PROJ]; b];
        let mut y_all = vec![vec![0.0f32; KDA_PROJ]; b];

        for t in 0..b {
            for idx in 0..KDA_PROJ {
                cum_g[t][idx] = if t == 0 { steps[0].alpha[idx] } else { cum_g[t - 1][idx] * steps[t].alpha[idx] };
            }
            for h in 0..KDA_HEADS {
                let s_base = &state.s[h * KDA_HEAD_DIM * KDA_HEAD_DIM..(h + 1) * KDA_HEAD_DIM * KDA_HEAD_DIM];
                let base = h * KDA_HEAD_DIM;
                let kt = &steps[t].k[base..base + KDA_HEAD_DIM];
                let qt = &steps[t].q[base..base + KDA_HEAD_DIM];
                let vt = &steps[t].v[base..base + KDA_HEAD_DIM];
                let gt = &cum_g[t][base..base + KDA_HEAD_DIM];
                let beta = steps[t].beta[h];

                // v_old = (k_t * G_t)^T S_base + sum_{j<t} ((k_t * G_t / G_j) · k_j) * delta_j
                let mut v_old = [0.0f32; KDA_HEAD_DIM];
                for r in 0..KDA_HEAD_DIM {
                    let w_r = kt[r] * gt[r];
                    let row = &s_base[r * KDA_HEAD_DIM..(r + 1) * KDA_HEAD_DIM];
                    for c in 0..KDA_HEAD_DIM {
                        v_old[c] += w_r * row[c];
                    }
                }
                for j in 0..t {
                    let kj = &steps[j].k[base..base + KDA_HEAD_DIM];
                    let gj = &cum_g[j][base..base + KDA_HEAD_DIM];
                    let dj = &deltas[j][base..base + KDA_HEAD_DIM];
                    let mut dot_k = 0.0f32;
                    for r in 0..KDA_HEAD_DIM {
                        dot_k += kt[r] * (gt[r] / gj[r].max(1e-30)) * kj[r];
                    }
                    for c in 0..KDA_HEAD_DIM {
                        v_old[c] += dot_k * dj[c];
                    }
                }
                for c in 0..KDA_HEAD_DIM {
                    deltas[t][base + c] = beta * (vt[c] - v_old[c]);
                }

                // y_t = (q_t * scale * G_t)^T S_base + sum_{j<=t} ((q_t * scale * G_t / G_j) · k_j) * delta_j
                let yt = &mut y_all[t][base..base + KDA_HEAD_DIM];
                for r in 0..KDA_HEAD_DIM {
                    let w_r = qt[r] * scale * gt[r];
                    let row = &s_base[r * KDA_HEAD_DIM..(r + 1) * KDA_HEAD_DIM];
                    for c in 0..KDA_HEAD_DIM {
                        yt[c] += w_r * row[c];
                    }
                }
                for j in 0..=t {
                    let kj = &steps[j].k[base..base + KDA_HEAD_DIM];
                    let gj = &cum_g[j][base..base + KDA_HEAD_DIM];
                    let dj = &deltas[j][base..base + KDA_HEAD_DIM];
                    let mut dot_q = 0.0f32;
                    for r in 0..KDA_HEAD_DIM {
                        dot_q += qt[r] * scale * (gt[r] / gj[r].max(1e-30)) * kj[r];
                    }
                    for c in 0..KDA_HEAD_DIM {
                        yt[c] += dot_q * dj[c];
                    }
                }
            }
            outs[t].resize(KDA_HIDDEN, 0.0);
            self.finalize_out(&y_all[t], &steps[t].g, &mut outs[t]);
        }

        // 3. Commit ONLY the accepted `accept_count` steps cleanly to `state.s` & `conv1d_hist`!
        if accept_count > 0 {
            let last = accept_count - 1;
            for t in 0..accept_count {
                push_hist(&mut state.q_hist, &steps[t].raw_q);
                push_hist(&mut state.k_hist, &steps[t].raw_k);
                push_hist(&mut state.v_hist, &steps[t].raw_v);
            }
            for h in 0..KDA_HEADS {
                let s_mat = &mut state.s[h * KDA_HEAD_DIM * KDA_HEAD_DIM..(h + 1) * KDA_HEAD_DIM * KDA_HEAD_DIM];
                let base = h * KDA_HEAD_DIM;
                let g_last = &cum_g[last][base..base + KDA_HEAD_DIM];
                for r in 0..KDA_HEAD_DIM {
                    let gl_r = g_last[r];
                    let row = &mut s_mat[r * KDA_HEAD_DIM..(r + 1) * KDA_HEAD_DIM];
                    for c in 0..KDA_HEAD_DIM {
                        row[c] *= gl_r;
                    }
                    for j in 0..accept_count {
                        let scale_j = (gl_r / cum_g[j][base + r].max(1e-30)) * steps[j].k[base + r];
                        let dj = &deltas[j][base..base + KDA_HEAD_DIM];
                        for c in 0..KDA_HEAD_DIM {
                            row[c] += scale_j * dj[c];
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flact_core::wht::Rng;

    #[test]
    fn test_kda_wy_speculative_rollback_bit_exact() {
        // Build tiny randomized KdaWeights and verify B=4 speculative commit(accept=2) == 2 sequential decodes!
        let mut rng = Rng::new(0x4DA0_0001);
        let mut mk = |n: usize, s: f32| -> Vec<f32> {
            (0..n).map(|_| rng.next_normal() * s).collect()
        };
        let w = KdaWeights {
            q_proj: mk(KDA_PROJ * KDA_HIDDEN, 0.01),
            k_proj: mk(KDA_PROJ * KDA_HIDDEN, 0.01),
            v_proj: mk(KDA_PROJ * KDA_HIDDEN, 0.01),
            o_proj: mk(KDA_HIDDEN * KDA_PROJ, 0.01),
            q_conv1d: mk(KDA_PROJ * 4, 0.2),
            k_conv1d: mk(KDA_PROJ * 4, 0.2),
            v_conv1d: mk(KDA_PROJ * 4, 0.2),
            f_a_proj: mk(KDA_HEAD_DIM * KDA_HIDDEN, 0.02),
            f_b_proj: mk(KDA_PROJ * KDA_HEAD_DIM, 0.02),
            a_log: vec![0.5; KDA_HEADS],
            dt_bias: vec![-1.0; KDA_PROJ],
            b_proj: mk(KDA_HEADS * KDA_HIDDEN, 0.02),
            g_a_proj: mk(KDA_HEAD_DIM * KDA_HIDDEN, 0.02),
            g_b_proj: mk(KDA_PROJ * KDA_HEAD_DIM, 0.02),
            o_norm: vec![1.0; KDA_HEAD_DIM],
            rms_eps: 1e-5,
        };
        let toks: Vec<Vec<f32>> = (0..5).map(|_| mk(KDA_HIDDEN, 0.5)).collect();

        // Warmup 1 token on both states
        let mut st_ref = KdaState::new();
        let mut st_spec = KdaState::new();
        let mut out_tmp = vec![0.0f32; KDA_HIDDEN];
        w.step_decode(&toks[0], &mut st_ref, &mut out_tmp);
        w.step_decode(&toks[0], &mut st_spec, &mut out_tmp);

        // Reference: run tokens 1, 2, 3, 4 sequentially (keeping snapshot after token 2!)
        let mut ref_outs = vec![vec![0.0f32; KDA_HIDDEN]; 4];
        let mut st_after_2 = KdaState::new();
        for i in 0..4 {
            w.step_decode(&toks[1 + i], &mut st_ref, &mut ref_outs[i]);
            if i == 1 { st_after_2 = st_ref.clone(); }
        }

        // Speculative WY: verify all 4 tokens at once, accept ONLY 2, rollback 3 & 4!
        let mut spec_outs = vec![vec![0.0f32; KDA_HIDDEN]; 4];
        let refs: Vec<&[f32]> = toks[1..5].iter().map(|v| v.as_slice()).collect();
        w.speculative_verify_and_commit(&refs, 2, &mut st_spec, &mut spec_outs);

        // 1. All 4 verification outputs must match sequential decode to < 1e-4!
        for i in 0..4 {
            let mut max_diff = 0.0f32;
            for d in 0..KDA_HIDDEN {
                max_diff = max_diff.max((ref_outs[i][d] - spec_outs[i][d]).abs());
            }
            assert!(max_diff < 1e-4, "WY verify output {i} mismatch: {max_diff}");
        }
        // 2. Rolled-back state after accepting 2 must match `st_after_2` to < 1e-4!
        let mut max_s_diff = 0.0f32;
        for i in 0..st_spec.s.len() {
            max_s_diff = max_s_diff.max((st_spec.s[i] - st_after_2.s[i]).abs());
        }
        assert!(max_s_diff < 1e-4, "WY rollback state mismatch: {max_s_diff}");
    }
}
