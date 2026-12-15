//! Exact `Glm5Next` Manifold-Constrained Hyper-Connections (`mHC`, `hc_mult = 4`, `Sinkhorn-20`).
//!
//! Verified directly against real `GLM-5.3-Flash` Layer 3 & Layer 4 safetensors weights:
//!   - `hc_fn`    : `[24, 16384]` (projects RMS-normalized flattened 4-stream state `[4 * 4096]`)
//!   - `hc_base`  : `[24]`        = `[pre(4), post(4), res(16)]`
//!   - `hc_scale` : `[3]`         = `[alpha_pre, alpha_post, alpha_res]`
//!   - `H_pre`  = `sigmoid(alpha_pre * raw[0..4] + base[0..4])`
//!   - `H_post` = `2 * sigmoid(alpha_post * raw[4..8] + base[4..8])`
//!   - `H_res`  = `Sinkhorn20(exp(alpha_res * raw[8..24] + base[8..24]))` (4x4 doubly stochastic!)

pub const HC_MULT: usize = 4;
pub const HIDDEN: usize = 4096;
pub const HC_DIM: usize = HC_MULT * HIDDEN; // 16384

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub struct MhcWeights {
    pub fn_w: Vec<f32>,   // [24, 16384]
    pub base: [f32; 24],
    pub scale: [f32; 3],
    pub eps: f32,
    pub sinkhorn_iters: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct MhcCoeffs {
    pub h_pre: [f32; HC_MULT],
    pub h_post: [f32; HC_MULT],
    pub h_res: [[f32; HC_MULT]; HC_MULT],
}

/// Exact official Glm5NextTextHyperConnection Sinkhorn-Knopp projection:
///   comb = softmax(logits, dim=-1) + eps
///   comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
///   for _ in range(iters - 1): row_norm; col_norm
pub fn sinkhorn_4x4(logits: &[f32; 16], iters: usize, eps: f32) -> [[f32; 4]; 4] {
    let mut m = [[0.0f32; 4]; 4];
    for r in 0..4 {
        let mut rmax = f32::NEG_INFINITY;
        for c in 0..4 {
            rmax = rmax.max(logits[r * 4 + c]);
        }
        let mut rsum = 0.0f32;
        for c in 0..4 {
            m[r][c] = (logits[r * 4 + c] - rmax).exp();
            rsum += m[r][c];
        }
        let rinv = 1.0 / rsum;
        for c in 0..4 {
            m[r][c] = m[r][c] * rinv + eps;
        }
    }
    // Initial column normalization (dim=-2)
    for c in 0..4 {
        let s = m[0][c] + m[1][c] + m[2][c] + m[3][c] + eps;
        let inv = 1.0 / s;
        for r in 0..4 {
            m[r][c] *= inv;
        }
    }
    for _ in 0..iters.saturating_sub(1) {
        // Row normalize (dim=-1)
        for r in 0..4 {
            let s = m[r][0] + m[r][1] + m[r][2] + m[r][3] + eps;
            let inv = 1.0 / s;
            for c in 0..4 {
                m[r][c] *= inv;
            }
        }
        // Column normalize (dim=-2)
        for c in 0..4 {
            let s = m[0][c] + m[1][c] + m[2][c] + m[3][c] + eps;
            let inv = 1.0 / s;
            for r in 0..4 {
                m[r][c] *= inv;
            }
        }
    }
    m
}

impl MhcWeights {
    /// Compute dynamic mHC mixing coefficients `(H_pre, H_post, H_res)` from 4-stream state `x[4 * 4096]`.
    pub fn compute_coeffs(&self, x: &[f32]) -> MhcCoeffs {
        debug_assert_eq!(x.len(), HC_DIM);
        let mut ss = 0.0f64;
        for &v in x {
            ss += (v as f64) * (v as f64);
        }
        let inv_rms = (1.0 / ((ss / HC_DIM as f64) + self.eps as f64).sqrt()) as f32;

        let mut raw = [0.0f32; 24];
        for r in 0..24 {
            let row = &self.fn_w[r * HC_DIM..(r + 1) * HC_DIM];
            let mut dot = 0.0f64;
            for i in 0..HC_DIM {
                dot += (row[i] as f64) * (x[i] as f64);
            }
            raw[r] = (dot as f32) * inv_rms;
        }

        let mut h_pre = [0.0f32; 4];
        let mut h_post = [0.0f32; 4];
        let mut res_logits = [0.0f32; 16];
        for i in 0..4 {
            h_pre[i] = sigmoid(self.scale[0] * raw[i] + self.base[i]) + self.eps;
            h_post[i] = 2.0 * sigmoid(self.scale[1] * raw[4 + i] + self.base[4 + i]);
        }
        for i in 0..16 {
            res_logits[i] = self.scale[2] * raw[8 + i] + self.base[8 + i];
        }
        let h_res = sinkhorn_4x4(&res_logits, self.sinkhorn_iters, self.eps);
        MhcCoeffs { h_pre, h_post, h_res }
    }

    /// Pre-contraction: reduce 4-stream state `x[4 * 4096]` -> single stream `h_in[4096]`.
    pub fn pre_mix(coeffs: &MhcCoeffs, x: &[f32], h_in: &mut [f32]) {
        for d in 0..HIDDEN {
            h_in[d] = coeffs.h_pre[0] * x[d]
                + coeffs.h_pre[1] * x[HIDDEN + d]
                + coeffs.h_pre[2] * x[2 * HIDDEN + d]
                + coeffs.h_pre[3] * x[3 * HIDDEN + d];
        }
    }

    /// Post-expansion + doubly-stochastic residual mixing: `x_next = H_res^T @ x + H_post^T @ h_out`.
    pub fn post_mix(coeffs: &MhcCoeffs, x: &[f32], h_out: &[f32], x_next: &mut [f32]) {
        for d in 0..HIDDEN {
            let x0 = x[d];
            let x1 = x[HIDDEN + d];
            let x2 = x[2 * HIDDEN + d];
            let x3 = x[3 * HIDDEN + d];
            let ho = h_out[d];
            for r in 0..4 {
                x_next[r * HIDDEN + d] = coeffs.h_res[0][r] * x0
                    + coeffs.h_res[1][r] * x1
                    + coeffs.h_res[2][r] * x2
                    + coeffs.h_res[3][r] * x3
                    + coeffs.h_post[r] * ho;
            }
        }
    }
}

pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f64;
    for &v in x {
        ss += (v as f64) * (v as f64);
    }
    let inv = (1.0 / ((ss / n as f64) + eps as f64).sqrt()) as f32;
    for i in 0..n {
        out[i] = x[i] * inv * weight[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sinkhorn_doubly_stochastic() {
        let logits = [
            0.06, -8.02, -8.05, -8.03,
            -7.82, -0.32, -7.90, -7.77,
            -7.95, -7.63, -0.29, -8.07,
            -7.80, -7.86, -7.87, -0.21,
        ];
        let m = sinkhorn_4x4(&logits, 20, 1e-6);
        for r in 0..4 {
            let rs: f32 = m[r].iter().sum();
            assert!((rs - 1.0).abs() < 1e-3, "row {r} sum = {rs}");
            assert!(m[r][r] > 0.99, "diagonal should be near 1.0, got {}", m[r][r]);
        }
        for c in 0..4 {
            let cs: f32 = (0..4).map(|r| m[r][c]).sum();
            assert!((cs - 1.0).abs() < 1e-3, "col {c} sum = {cs}");
        }
    }
}
