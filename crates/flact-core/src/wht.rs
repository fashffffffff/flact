/// Fast Walsh-Hadamard Transform (normalized, self-inverse) + deterministic Rademacher sign masks.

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

#[inline]
pub fn wht_inplace(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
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

/// Forward randomized WHT on a single vector: y = H @ (diag(signs) * x)
pub fn rwht_vec(x: &[f32], signs: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), signs.len());
    assert_eq!(out.len(), x.len());
    for i in 0..x.len() {
        out[i] = x[i] * signs[i];
    }
    wht_inplace(out);
}

/// Inverse randomized WHT on a single vector: x = diag(signs) * (H @ y)
pub fn inv_rwht_vec(y: &[f32], signs: &[f32], out: &mut [f32]) {
    assert_eq!(y.len(), signs.len());
    assert_eq!(out.len(), y.len());
    out.copy_from_slice(y);
    wht_inplace(out);
    for i in 0..out.len() {
        out[i] *= signs[i];
    }
}
