//! Unified Zero-LUT Progressive `2+1 bit` Lloyd-Gaussian Codec (`FLCT0002`)
//!
//! Encodes every WHT-rotated 4096-element weight vector ONCE into two strictly nested bit-planes:
//!   - `base2[1024 B]` (2 bits/weight): unified nibble-interleaved 4-level coarse Lloyd codes
//!     * Decoded levels: `PROG_BASE2 = [-13, -4, +4, +13]` (exact int8, ratio 3.25 ≈ Lloyd 3.33!)
//!     * Unsigned +13 shift for AVX-VNNI `vpdpbusd`: `[0, 9, 17, 26]` (zero overflow!)
//!   - `lsb1[512 B]`   (1 bit/weight): optional refinement plane subdividing each coarse cell into 2!
//!     * Combined 3-bit code `c3 = (base2 << 1) | lsb1` in `0..7`
//!     * Decoded levels: `LLOYD_Q3 = [-18, -11, -6, -2, +2, +6, +11, +18]` (exact 8-level Lloyd-Max!)
//!     * Unsigned +18 shift for AVX-VNNI `vpdpbusd`: `[0, 7, 12, 16, 20, 24, 29, 36]` (zero overflow!)
//!
//! Bit layout (shared BIT-FOR-BIT between NVIDIA SM 8.9 `__byte_perm + __dp4a` and x86 AVX-VNNI `vpshufb + vpdpbusd`):
//!   For each 16-weight block `v[0..15]`:
//!   - `base2` packs into 4 bytes (`uint32_t u`):
//!       b0: [v0(b0..1), v4(b2..3), v1(b4..5), v5(b6..7)]
//!       b1: [v2(b0..1), v6(b2..3), v3(b4..5), v7(b6..7)]
//!       b2: [v8(b0..1), v12(b2..3), v9(b4..5), v13(b6..7)]
//!       b3: [v10(b0..1), v14(b2..3), v11(b4..5), v15(b6..7)]
//!     GPU unpacks 4 groups in 1 op each: `(u >> {0, 2, 16, 18}) & 0x3333u`.
//!   - `lsb1` packs into 2 bytes (`uint16_t r`):
//!       r_lo (byte 0): bit 0=v0, 1=v4, 2=v8, 3=v12, 4=v1, 5=v5, 6=v9, 7=v13
//!       r_hi (byte 1): bit 0=v2, 1=v6, 2=v10, 3=v14, 4=v3, 5=v7, 6=v11, 7=v15
//!     GPU unpacks 4 groups in 1 op each: `(r >> {0, 1, 2, 3}) & 0x1111u`,
//!     so `sel3 = (((u >> sh_b) & 0x3333u) << 1) | ((r >> sh_r) & 0x1111u)` feeds DIRECTLY into
//!     ONE single hardware `__byte_perm(LLOYD8_LO, LLOYD8_HI, sel3)`!!

pub const LLOYD_Q3_I8: [i8; 8] = [-18, -11, -6, -2, 2, 6, 11, 18];
pub const LLOYD_Q3_F32: [f32; 8] = [-18.0, -11.0, -6.0, -2.0, 2.0, 6.0, 11.0, 18.0];
pub const LLOYD_Q3_U8_BIAS: i32 = 18;
pub const LLOYD_Q3_U8: [u8; 8] = [0, 7, 12, 16, 20, 24, 29, 36];

// Integer coarse 2-bit levels matching pairs {-18,-11}, {-6,-2}, {2,6}, {11,18}:
// Exact Gaussian-weighted centroids are {-13.5, -4.0, +4.0, +13.5}; integer {-13, -4, +4, +13} has ratio 3.25!
pub const PROG_BASE2_I8: [i8; 4] = [-13, -4, 4, 13];
pub const PROG_BASE2_F32: [f32; 4] = [-13.0, -4.0, 4.0, 13.0];
pub const PROG_BASE2_U8_BIAS: i32 = 13;
pub const PROG_BASE2_U8: [u8; 4] = [0, 9, 17, 26];

/// Canonical index inside `[0..len]` corresponding to CPU AVX2 32B-stream slot `pos`.
/// Works for any `len` divisible by 128 (e.g. 4096).
#[inline(always)]
pub const fn cpu_slot_to_canon(pos: usize) -> usize {
    let g = pos >> 7;
    let rem = pos & 127;
    let plane = rem >> 5;
    let j = rem & 31;
    let k = j >> 2;
    let m = j & 3;
    (g << 7)
        + (k << 4)
        + ((m & 1) << 1)
        + ((m >> 1) << 3)
        + ((plane & 1) << 2)
        + (plane >> 1)
}

/// Encode one WHT-rotated row `w` (length divisible by 128, e.g. 4096) into nested `Prog2+1`:
///   - `base2_out`: length `w.len() / 4` (1024 B for 4096)
///   - `lsb1_out`:  length `w.len() / 8` (512 B for 4096)
/// Returns `(scale2, scale3)` — optimal least-squares scales for 2-bit base and 3-bit full decode!
pub fn encode_row_prog23(w: &[f32], base2_out: &mut [u8], lsb1_out: &mut [u8]) -> (f32, f32) {
    let n = w.len();
    debug_assert_eq!(n % 128, 0);
    debug_assert_eq!(base2_out.len(), n / 4);
    debug_assert_eq!(lsb1_out.len(), n / 8);

    let mut s2 = 0.0f64;
    for &v in w {
        s2 += (v as f64) * (v as f64);
    }
    let rms = (s2 / n as f64).sqrt() as f32;
    if rms < 1e-12 {
        base2_out.fill(0);
        lsb1_out.fill(0);
        return (0.0, 0.0);
    }

    // Exact midpoints between adjacent LLOYD_Q3_F32 levels: {-14.5, -8.5, -4.0, 0.0, +4.0, +8.5, +14.5}
    const MIDS: [f32; 7] = [-14.5, -8.5, -4.0, 0.0, 4.0, 8.5, 14.5];
    let mut alpha3 = rms / (18.0 / 2.1519);
    let mut codes = [0u8; 4096];
    let codes_sl = &mut codes[..n];

    // 2 alternating iterations of nearest-level assignment + exact least-squares scale
    for _ in 0..2 {
        let inv_a = 1.0 / alpha3.max(1e-12);
        let mut dot_wq = 0.0f64;
        let mut dot_qq = 0.0f64;
        for i in 0..n {
            let z = w[i] * inv_a;
            // Branchless-friendly binary decision tree (3 comparisons!)
            let c = if z < 0.0 {
                if z < MIDS[1] {
                    if z < MIDS[0] { 0 } else { 1 }
                } else if z < MIDS[2] {
                    2
                } else {
                    3
                }
            } else if z < MIDS[5] {
                if z < MIDS[4] { 4 } else { 5 }
            } else if z < MIDS[6] {
                6
            } else {
                7
            };
            codes_sl[i] = c;
            let qv = LLOYD_Q3_F32[c as usize] as f64;
            dot_wq += (w[i] as f64) * qv;
            dot_qq += qv * qv;
        }
        if dot_qq > 1e-12 {
            alpha3 = (dot_wq / dot_qq) as f32;
        }
    }

    // Optimal least-squares scale for truncated 2-bit base (`c2 = c3 >> 1`)
    let mut d2_wq = 0.0f64;
    let mut d2_qq = 0.0f64;
    for i in 0..n {
        let qv = PROG_BASE2_F32[(codes_sl[i] >> 1) as usize] as f64;
        d2_wq += (w[i] as f64) * qv;
        d2_qq += qv * qv;
    }
    let alpha2 = if d2_qq > 1e-12 { (d2_wq / d2_qq) as f32 } else { 0.0 };

    // Pack into unified GPU+CPU nibble-interleaved layout (16 weights -> 4B base2 + 2B lsb1)
    let n_blk16 = n / 16;
    for blk in 0..n_blk16 {
        let v = &codes_sl[blk * 16..(blk + 1) * 16];
        let b2 = |idx: usize| (v[idx] >> 1) & 3;
        let l1 = |idx: usize| v[idx] & 1;

        let boff = blk * 4;
        base2_out[boff]     = b2(0) | (b2(4) << 2) | (b2(1) << 4) | (b2(5) << 6);
        base2_out[boff + 1] = b2(2) | (b2(6) << 2) | (b2(3) << 4) | (b2(7) << 6);
        base2_out[boff + 2] = b2(8) | (b2(12) << 2) | (b2(9) << 4) | (b2(13) << 6);
        base2_out[boff + 3] = b2(10) | (b2(14) << 2) | (b2(11) << 4) | (b2(15) << 6);

        let loff = blk * 2;
        lsb1_out[loff] = l1(0)
            | (l1(4) << 1)
            | (l1(8) << 2)
            | (l1(12) << 3)
            | (l1(1) << 4)
            | (l1(5) << 5)
            | (l1(9) << 6)
            | (l1(13) << 7);
        lsb1_out[loff + 1] = l1(2)
            | (l1(6) << 1)
            | (l1(10) << 2)
            | (l1(14) << 3)
            | (l1(3) << 4)
            | (l1(7) << 5)
            | (l1(11) << 6)
            | (l1(15) << 7);
    }

    (alpha2, alpha3)
}

/// Scalar reference decode of 2-bit base plane (using exact GPU `(u >> sh) & 0x3333` shifts!)
pub fn decode_row_q2_ref(base2: &[u8], scale2: f32, out: &mut [f32]) {
    let n_blk16 = base2.len() / 4;
    for blk in 0..n_blk16 {
        let o = blk * 4;
        let u = (base2[o] as usize)
            | ((base2[o + 1] as usize) << 8)
            | ((base2[o + 2] as usize) << 16)
            | ((base2[o + 3] as usize) << 24);
        for (gi, &sh) in [0usize, 2, 16, 18].iter().enumerate() {
            let sel = (u >> sh) & 0x3333;
            let dst = blk * 16 + gi * 4;
            out[dst]     = scale2 * PROG_BASE2_F32[sel & 3];
            out[dst + 1] = scale2 * PROG_BASE2_F32[(sel >> 4) & 3];
            out[dst + 2] = scale2 * PROG_BASE2_F32[(sel >> 8) & 3];
            out[dst + 3] = scale2 * PROG_BASE2_F32[(sel >> 12) & 3];
        }
    }
}

/// Scalar reference decode of full 3-bit (`base2 + lsb1`) plane (using exact GPU `sel3` shifts!)
pub fn decode_row_q3_ref(base2: &[u8], lsb1: &[u8], scale3: f32, out: &mut [f32]) {
    let n_blk16 = base2.len() / 4;
    for blk in 0..n_blk16 {
        let o = blk * 4;
        let u = (base2[o] as usize)
            | ((base2[o + 1] as usize) << 8)
            | ((base2[o + 2] as usize) << 16)
            | ((base2[o + 3] as usize) << 24);
        let lo = blk * 2;
        let r = (lsb1[lo] as usize) | ((lsb1[lo + 1] as usize) << 8);
        for (gi, &(sh_b, sh_r)) in [(0usize, 0usize), (2, 1), (16, 2), (18, 3)].iter().enumerate() {
            let sel3 = (((u >> sh_b) & 0x3333) << 1) | ((r >> sh_r) & 0x1111);
            let dst = blk * 16 + gi * 4;
            out[dst]     = scale3 * LLOYD_Q3_F32[sel3 & 7];
            out[dst + 1] = scale3 * LLOYD_Q3_F32[(sel3 >> 4) & 7];
            out[dst + 2] = scale3 * LLOYD_Q3_F32[(sel3 >> 8) & 7];
            out[dst + 3] = scale3 * LLOYD_Q3_F32[(sel3 >> 12) & 7];
        }
    }
}

/// Verify the CPU AVX2 32B-load unpack matches GPU `sel3` unpack BIT-FOR-BIT!
pub fn decode_row_q3_cpu_layout_ref(base2: &[u8], lsb1: &[u8], scale3: f32, out: &mut [f32]) {
    let n_g128 = base2.len() / 32;
    for g in 0..n_g128 {
        let b32 = &base2[g * 32..(g + 1) * 32];
        let r16 = &lsb1[g * 16..(g + 1) * 16];
        // Expand 16B `r16` -> 32B `r32` exactly like AVX2 `vpunpcklwd` / `vpunpckhwd`!
        let mut r32 = [0u8; 32];
        for k in 0..8 {
            r32[4 * k]     = r16[2 * k];
            r32[4 * k + 1] = r16[2 * k + 1];
            r32[4 * k + 2] = r16[2 * k] >> 2;
            r32[4 * k + 3] = r16[2 * k + 1] >> 2;
        }
        let shifts = [(0u8, 0u8), (2, 1), (4, 4), (6, 5)];
        for (plane, &(sb, sr)) in shifts.iter().enumerate() {
            for j in 0..32 {
                let c3 = (((b32[j] >> sb) & 3) << 1) | ((r32[j] >> sr) & 1);
                let canon = cpu_slot_to_canon(g * 128 + plane * 32 + j);
                out[canon] = scale3 * LLOYD_Q3_F32[c3 as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wht::Rng;

    #[test]
    fn test_prog23_cpu_gpu_bit_exact() {
        let mut rng = Rng::new(0x2323_2323);
        let mut w = vec![0.0f32; 4096];
        for v in &mut w {
            *v = rng.next_normal();
        }
        let mut base2 = vec![0u8; 1024];
        let mut lsb1 = vec![0u8; 512];
        let (sc2, sc3) = encode_row_prog23(&w, &mut base2, &mut lsb1);

        let mut dec2 = vec![0.0f32; 4096];
        let mut dec3_gpu = vec![0.0f32; 4096];
        let mut dec3_cpu = vec![0.0f32; 4096];
        decode_row_q2_ref(&base2, sc2, &mut dec2);
        decode_row_q3_ref(&base2, &lsb1, sc3, &mut dec3_gpu);
        decode_row_q3_cpu_layout_ref(&base2, &lsb1, sc3, &mut dec3_cpu);

        for i in 0..4096 {
            assert_eq!(dec3_gpu[i], dec3_cpu[i], "mismatch at index {i}");
        }
        let cos = |a: &[f32], b: &[f32]| -> f64 {
            let (mut d, mut na, mut nb) = (0.0, 0.0, 0.0);
            for i in 0..a.len() {
                d += (a[i] as f64) * (b[i] as f64);
                na += (a[i] as f64) * (a[i] as f64);
                nb += (b[i] as f64) * (b[i] as f64);
            }
            d / (na.sqrt() * nb.sqrt())
        };
        let c2 = cos(&w, &dec2);
        let c3 = cos(&w, &dec3_gpu);
        assert!(c2 > 0.935, "Q2 cosine too low: {c2}");
        assert!(c3 > 0.980, "Q3 cosine too low: {c3}");
    }
}
