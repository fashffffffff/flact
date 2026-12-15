use std::thread;

/// Simple deterministic xorshift64* PRNG (no external deps).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Standard normal N(0, 1) via Box-Muller.
    pub fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

pub fn rademacher_signs(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 })
        .collect()
}

/// Normalized in-place Fast Walsh-Hadamard Transform for power-of-2 length.
/// Involution: wht(wht(x)) == x.
pub fn wht_inplace(x: &mut [f32]) {
    let n = x.len();
    assert!(n.is_power_of_two(), "WHT requires power-of-2 length, got {n}");
    let mut h = 1;
    while h < n {
        let step = h << 1;
        let mut i = 0;
        while i < n {
            for j in i..i + h {
                let u = x[j];
                let v = x[j + h];
                x[j] = u + v;
                x[j + h] = u - v;
            }
            i += step;
        }
        h = step;
    }
    let scale = 1.0 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
}

/// Apply randomized Hadamard transform along rows (dim = cols): y = (x * diag(s)) @ H
pub fn randomized_hadamard_rows(w: &[f32], rows: usize, cols: usize, signs: &[f32]) -> Vec<f32> {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(signs.len(), cols);
    let mut out = w.to_vec();
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
    let chunk_rows = (rows + n_threads - 1) / n_threads;
    thread::scope(|s| {
        for slice in out.chunks_mut(chunk_rows * cols) {
            s.spawn(move || {
                for row in slice.chunks_exact_mut(cols) {
                    for c in 0..cols {
                        row[c] *= signs[c];
                    }
                    wht_inplace(row);
                }
            });
        }
    });
    out
}

/// Inverse of randomized_hadamard_rows: x = (y @ H) * diag(s)
pub fn inv_randomized_hadamard_rows(y: &[f32], rows: usize, cols: usize, signs: &[f32]) -> Vec<f32> {
    assert_eq!(y.len(), rows * cols);
    assert_eq!(signs.len(), cols);
    let mut out = y.to_vec();
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
    let chunk_rows = (rows + n_threads - 1) / n_threads;
    thread::scope(|s| {
        for slice in out.chunks_mut(chunk_rows * cols) {
            s.spawn(move || {
                for row in slice.chunks_exact_mut(cols) {
                    wht_inplace(row);
                    for c in 0..cols {
                        row[c] *= signs[c];
                    }
                }
            });
        }
    });
    out
}

/// Group-128 symmetric integer quantizer (bits = 4 -> [-7..7], bits = 2 -> [-1.5..1.5] 4 levels, bits = 1 -> {-1, +1}).
/// Returns (reconstructed, exact_bpp_including_fp16_scales).
pub fn quant_scalar_group128(w: &[f32], bits: u32) -> (Vec<f32>, f32) {
    let g = 128usize;
    let mut out = vec![0.0f32; w.len()];
    for (src, dst) in w.chunks(g).zip(out.chunks_mut(g)) {
        match bits {
            4 => {
                // Symmetric 4-bit: 15 levels [-7..7] (or asymmetric 16 levels; use optimal 16-level uniform [-7.5..7.5] or [-7..7])
                let max_abs = src.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                if max_abs < 1e-12 {
                    continue;
                }
                let scale = max_abs / 7.0;
                let inv = 1.0 / scale;
                for (i, &x) in src.iter().enumerate() {
                    let q = (x * inv).round().clamp(-7.0, 7.0);
                    dst[i] = q * scale;
                }
            }
            2 => {
                // 4-level Lloyd-optimal Gaussian symmetric levels: {-1.510, -0.453, +0.453, +1.510} * sigma
                // Better than naive uniform [-1,0,1] for 2-bit!
                let rms = (src.iter().map(|&x| x * x).sum::<f32>() / src.len() as f32).sqrt();
                if rms < 1e-12 {
                    continue;
                }
                let levels = [-1.5104 * rms, -0.4528 * rms, 0.4528 * rms, 1.5104 * rms];
                for (i, &x) in src.iter().enumerate() {
                    let mut best = levels[0];
                    let mut best_d = (x - best).abs();
                    for &lv in &levels[1..] {
                        let d = (x - lv).abs();
                        if d < best_d {
                            best_d = d;
                            best = lv;
                        }
                    }
                    dst[i] = best;
                }
            }
            1 => {
                // Optimal 1-bit sign quantizer: alpha = mean(|x|)
                let alpha = src.iter().map(|&x| x.abs()).sum::<f32>() / src.len() as f32;
                for (i, &x) in src.iter().enumerate() {
                    dst[i] = if x >= 0.0 { alpha } else { -alpha };
                }
            }
            _ => unreachable!(),
        }
    }
    let bpp = bits as f32 + 16.0 / (g as f32);
    (out, bpp)
}

/// Group-128 optimal ternary quantizer {-alpha, 0, +alpha} (1.585 bits + fp16 scale = 1.71 bpp).
pub fn quant_ternary_group128(w: &[f32]) -> (Vec<f32>, f32) {
    let g = 128usize;
    let mut out = vec![0.0f32; w.len()];
    for (src, dst) in w.chunks(g).zip(out.chunks_mut(g)) {
        // Optimal threshold delta ≈ 0.7 * mean(|x|) (TWN closed-form approximation)
        let mean_abs = src.iter().map(|&x| x.abs()).sum::<f32>() / src.len() as f32;
        if mean_abs < 1e-12 {
            continue;
        }
        let thresh = 0.7 * mean_abs;
        let mut sum_pos = 0.0f32;
        let mut cnt = 0usize;
        for &x in src {
            if x.abs() > thresh {
                sum_pos += x.abs();
                cnt += 1;
            }
        }
        let alpha = if cnt > 0 { sum_pos / cnt as f32 } else { 0.0 };
        for (i, &x) in src.iter().enumerate() {
            dst[i] = if x > thresh {
                alpha
            } else if x < -thresh {
                -alpha
            } else {
                0.0
            };
        }
    }
    let bpp = 1.585 + 16.0 / (g as f32);
    (out, bpp)
}

/// Multi-threaded K-means Vector Quantizer on blocks of dimension `dim` with `k` centroids.
/// Trains codebook on a subsample (up to 65,536 blocks) for speed, then encodes all blocks.
/// Returns (reconstructed, exact_bpp_including_fp16_codebook).
pub fn quant_vq_kmeans(w: &[f32], dim: usize, k: usize, iters: usize, seed: u64) -> (Vec<f32>, f32) {
    assert_eq!(w.len() % dim, 0);
    let n_blocks = w.len() / dim;
    let mut rng = Rng::new(seed);

    // Subsample up to 48,000 blocks for fast centroid fitting
    let train_n = n_blocks.min(48_000);
    let stride = (n_blocks / train_n).max(1);
    let mut train_idx = Vec::with_capacity(train_n);
    let mut idx = 0usize;
    while idx < n_blocks && train_idx.len() < train_n {
        train_idx.push(idx);
        idx += stride;
    }

    // Initialize centroids from random training blocks
    let mut centroids = vec![0.0f32; k * dim];
    for c in 0..k {
        let bi = train_idx[(rng.next_u64() as usize) % train_idx.len()];
        centroids[c * dim..(c + 1) * dim].copy_from_slice(&w[bi * dim..(bi + 1) * dim]);
    }

    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);

    for _ in 0..iters {
        let mut sums = vec![0.0f32; k * dim];
        let mut counts = vec![0usize; k];

        let chunk = (train_idx.len() + n_threads - 1) / n_threads;
        let partials: Vec<(Vec<f32>, Vec<usize>)> = thread::scope(|s| {
            let mut handles = Vec::new();
            for part in train_idx.chunks(chunk) {
                let cents = &centroids;
                handles.push(s.spawn(move || {
                    let mut lsum = vec![0.0f32; k * dim];
                    let mut lcnt = vec![0usize; k];
                    for &bi in part {
                        let v = &w[bi * dim..(bi + 1) * dim];
                        let best_c = nearest_centroid(v, cents, k, dim);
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

        for (lsum, lcnt) in partials {
            for c in 0..k {
                counts[c] += lcnt[c];
                for d in 0..dim {
                    sums[c * dim + d] += lsum[c * dim + d];
                }
            }
        }

        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / (counts[c] as f32);
                for d in 0..dim {
                    centroids[c * dim + d] = sums[c * dim + d] * inv;
                }
            } else {
                let bi = train_idx[(rng.next_u64() as usize) % train_idx.len()];
                centroids[c * dim..(c + 1) * dim].copy_from_slice(&w[bi * dim..(bi + 1) * dim]);
            }
        }
    }

    // Encode & reconstruct all blocks in parallel
    let mut out = vec![0.0f32; w.len()];
    let blocks_per_t = (n_blocks + n_threads - 1) / n_threads;
    thread::scope(|s| {
        for (ti, dst_chunk) in out.chunks_mut(blocks_per_t * dim).enumerate() {
            let b0 = ti * blocks_per_t;
            let src_chunk = &w[b0 * dim..b0 * dim + dst_chunk.len()];
            let cents = &centroids;
            s.spawn(move || {
                for (sv, dv) in src_chunk.chunks_exact(dim).zip(dst_chunk.chunks_exact_mut(dim)) {
                    let c = nearest_centroid(sv, cents, k, dim);
                    dv.copy_from_slice(&cents[c * dim..(c + 1) * dim]);
                }
            });
        }
    });

    let index_bits = (k as f32).log2();
    let codebook_bits_per_param = (k * dim * 16) as f32 / (w.len() as f32);
    let bpp = index_bits / (dim as f32) + codebook_bits_per_param;
    (out, bpp)
}

#[inline(always)]
fn nearest_centroid(v: &[f32], cents: &[f32], k: usize, dim: usize) -> usize {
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

pub fn rel_l2_and_cos(ref_v: &[f32], approx_v: &[f32]) -> (f32, f32) {
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut app_sq = 0.0f64;
    let mut dot = 0.0f64;
    for (&a, &b) in ref_v.iter().zip(approx_v.iter()) {
        let af = a as f64;
        let bf = b as f64;
        let d = af - bf;
        diff_sq += d * d;
        ref_sq += af * af;
        app_sq += bf * bf;
        dot += af * bf;
    }
    let rel_l2 = (diff_sq / ref_sq.max(1e-30)).sqrt() as f32;
    let cos = (dot / (ref_sq.sqrt() * app_sq.sqrt()).max(1e-30)) as f32;
    (rel_l2, cos)
}

pub struct DistStats {
    pub frob: f32,
    pub std: f32,
    pub max_abs: f32,
    pub max_over_std: f32,
    pub kurtosis: f32,
}

pub fn dist_stats(w: &[f32]) -> DistStats {
    let n = w.len() as f64;
    let mut sum2 = 0.0f64;
    let mut sum4 = 0.0f64;
    let mut max_abs = 0.0f32;
    for &x in w {
        let ax = x.abs();
        if ax > max_abs {
            max_abs = ax;
        }
        let x2 = (x as f64) * (x as f64);
        sum2 += x2;
        sum4 += x2 * x2;
    }
    let var = sum2 / n;
    let std = var.sqrt() as f32;
    let kurtosis = (sum4 / n / (var * var).max(1e-30)) as f32;
    DistStats {
        frob: sum2.sqrt() as f32,
        std,
        max_abs,
        max_over_std: max_abs / std.max(1e-12),
        kurtosis,
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
