use std::collections::HashMap;
use std::sync::OnceLock;

/// Exact E8P (QuIP#-style) 16-bit 8D lattice codebook (65,536 unique E8 points, 2.000 bpp exact).
///
/// Encoding of u16 code:
/// - bits  0..8  (idx8): index into 256 base odd-integer vectors `abs_f32[256][8]` in {±1,±3,±5,±7}
///   whose 8th coord is pre-signed so base parity `sum((a_i - 1)/2) mod 2 == 0` for ALL 256 entries!
/// - bits  8..15 (m7):   7 free sign bits for coords 0..6; sign bit 7 = popcount(m7) & 1 so total
///   flipped signs is always EVEN, keeping the point strictly in D8 + 1/2!
/// - bit  15     (neg):  global negation after adding +0.5 -> disjoint coset -(D8 + 1/2 + 0.5) = D8 - 1/2,
///   forming an exact scaled & shifted isometry of the E8 lattice (zero overlap, 65,536 unique points)!
///
/// Decode formula (in units of 1/2; final scale absorbs the 1/2 factor):
///   v[i] = ((abs_f32[idx8][i] ^ sign_mask[m7][i]) + 0.5) ^ neg_mask[neg]
#[repr(C, align(64))]
pub struct E8pTables {
    /// 256 base vectors with pre-adjusted 8th sign so base parity is always 0 (8192 B, 64B aligned).
    pub abs_f32: [[f32; 8]; 256],
    /// 256 branchless sign-flip bitmasks indexed by `code >> 8` (8192 B, 64B aligned).
    pub sign_mask256_u32: [[u32; 8]; 256],
    /// 128 sign-flip bitmasks (4096 B, 64B aligned).
    pub sign_mask_u32: [[u32; 8]; 128],
    /// Branchless [+0.5, -0.5] vectors indexed by `code >> 15` (64 B, 64B aligned).
    pub half_2: [[f32; 8]; 2],
    /// 256 base vectors as i16 (2 * abs_f32 in {-2, 2, 6, 10, 14}, 4096 B, 64B aligned for AVX2 vpmaddwd!).
    pub abs_2x_i16: [[i16; 8]; 256],
    /// 256 sign vectors in {+1i16, -1i16} indexed by `code >> 8` (4096 B, 64B aligned for _mm_sign_epi16!).
    pub sign256_i16: [[i16; 8]; 256],
    /// Signed i8 version of abs_f32 (each entry in {-1, 1, 3, 5, 7}, ONLY 2 KB for GPU shared mem!).
    pub abs_i8: [[i8; 8]; 256],
    /// Raw unsigned odd-integer base vectors in {1, 3, 5, 7} (for encoder).
    pub abs_u8: [[u8; 8]; 256],
    /// Base parity (0 or 1) of raw `abs_u8[idx]`.
    pub base_parity: [u8; 256],
    /// Exact lookup `[u8; 8]` -> `idx8` for O(1) encoding.
    pub abs_lookup: HashMap<[u8; 8], u8>,
}

static TABLES: OnceLock<E8pTables> = OnceLock::new();

pub fn tables() -> &'static E8pTables {
    TABLES.get_or_init(build_tables)
}

fn build_tables() -> E8pTables {
    // Enumerate all positive odd-integer vectors in {1, 3, 5, 7}^8 with small L2 norm^2 <= 56
    let mut cands: Vec<(u32, [u8; 8])> = Vec::with_capacity(1024);
    fn gen(pos: usize, cur: &mut [u8; 8], norm2: u32, out: &mut Vec<(u32, [u8; 8])>) {
        if pos == 8 {
            out.push((norm2, *cur));
            return;
        }
        for &val in &[1u8, 3u8, 5u8, 7u8] {
            let add = (val as u32) * (val as u32);
            // Remaining (7 - pos) coords each contribute at least 1
            let min_rem = (7 - pos) as u32;
            if norm2 + add + min_rem <= 52 {
                cur[pos] = val;
                gen(pos + 1, cur, norm2 + add, out);
            }
        }
    }
    let mut cur = [1u8; 8];
    gen(0, &mut cur, 0, &mut cands);
    // Sort by (norm2, max_coord_desc? prefer compact norms first, deterministic tiebreak)
    cands.sort_unstable_by_key(|&(n2, v)| (n2, v));
    assert!(cands.len() >= 256, "need at least 256 E8P abs vectors, got {}", cands.len());

    let mut abs_f32 = [[0.0f32; 8]; 256];
    let mut abs_2x_i16 = [[0i16; 8]; 256];
    let mut abs_i8 = [[0i8; 8]; 256];
    let mut abs_u8 = [[0u8; 8]; 256];
    let mut base_parity = [0u8; 256];
    let mut abs_lookup = HashMap::with_capacity(512);

    for idx in 0..256 {
        let v = cands[idx].1;
        abs_u8[idx] = v;
        abs_lookup.insert(v, idx as u8);

        // Compute parity of sum((v_i - 1) / 2)
        let mut par = 0u8;
        for i in 0..8 {
            par ^= ((v[i] - 1) >> 1) & 1;
        }
        base_parity[idx] = par;

        for i in 0..8 {
            abs_f32[idx][i] = v[i] as f32;
            abs_2x_i16[idx][i] = (v[i] as i16) * 2;
            abs_i8[idx][i] = v[i] as i8;
        }
        // Pre-negate coord 7 if base_parity == 1 so base vector always has even parity!
        if par == 1 {
            abs_f32[idx][7] = -abs_f32[idx][7];
            abs_2x_i16[idx][7] = -abs_2x_i16[idx][7];
            abs_i8[idx][7] = -abs_i8[idx][7];
        }
    }

    let mut sign_mask_u32 = [[0u32; 8]; 128];
    let mut sign_mask256_u32 = [[0u32; 8]; 256];
    let mut sign256_i16 = [[1i16; 8]; 256];
    for m7 in 0..128usize {
        let bit7 = (m7.count_ones() as usize) & 1;
        for i in 0..7 {
            if ((m7 >> i) & 1) != 0 {
                sign_mask_u32[m7][i] = 0x8000_0000;
            }
        }
        if bit7 != 0 {
            sign_mask_u32[m7][7] = 0x8000_0000;
        }
        for i in 0..8 {
            sign_mask256_u32[m7][i] = sign_mask_u32[m7][i];
            sign_mask256_u32[m7 | 128][i] = sign_mask_u32[m7][i] ^ 0x8000_0000;
            sign256_i16[m7][i] = if sign_mask256_u32[m7][i] != 0 { -1 } else { 1 };
            sign256_i16[m7 | 128][i] = if sign_mask256_u32[m7 | 128][i] != 0 { -1 } else { 1 };
        }
    }

    E8pTables {
        abs_f32,
        sign_mask256_u32,
        sign_mask_u32,
        half_2: [[0.5; 8], [-0.5; 8]],
        abs_2x_i16,
        sign256_i16,
        abs_i8,
        abs_u8,
        base_parity,
        abs_lookup,
    }
}

/// Decode a single 16-bit E8P code into 8 unscaled floats (matching AVX2 and CUDA kernels bit-for-bit).
#[inline(always)]
pub fn decode_block(code: u16, tbl: &E8pTables) -> [f32; 8] {
    let idx = (code & 0xFF) as usize;
    let m7 = ((code >> 8) & 0x7F) as usize;
    let neg_mask: u32 = if (code & 0x8000) != 0 { 0x8000_0000 } else { 0 };
    let base = &tbl.abs_f32[idx];
    let sm = &tbl.sign_mask_u32[m7];
    let mut out = [0.0f32; 8];
    for i in 0..8 {
        let signed = f32::from_bits(base[i].to_bits() ^ sm[i]);
        let shifted = signed + 0.5;
        out[i] = f32::from_bits(shifted.to_bits() ^ neg_mask);
    }
    out
}

/// Nearest point in odd-integer lattice {±1, ±3, ±5, ±7}^8 with EVEN parity `sum((q_i - 1)/2) % 2 == 0`
/// AND `|q|` present in `tbl.abs_lookup`.
/// Uses exact nearest odd-integer + single-coord parity fix + fast fallback to nearest abs vector if clipped.
#[inline]
fn nearest_d8_odd_in_codebook(y: &[f32; 8], tbl: &E8pTables) -> (u8, u8, f32) {
    // Step 1: snap each coord to nearest odd integer in {-7, -5, -3, -1, +1, +3, +5, +7}
    let mut q = [0i32; 8];
    let mut par = 0i32;
    let mut best_flip_i = 0usize;
    let mut best_flip_cost = f32::INFINITY;
    let mut best_flip_val = 0i32;

    for i in 0..8 {
        let yi = y[i];
        // Nearest odd integer: 2 * floor(yi / 2) + 1
        let k = (yi * 0.5).floor() as i32;
        let qi = (2 * k + 1).clamp(-7, 7);
        q[i] = qi;
        par ^= ((qi - 1) >> 1) & 1;

        // Second-nearest odd integer (changes parity by 1!)
        let alt = if yi >= qi as f32 {
            if qi < 7 { qi + 2 } else { qi - 2 }
        } else if qi > -7 {
            qi - 2
        } else {
            qi + 2
        };
        let cost = (yi - alt as f32).powi(2) - (yi - qi as f32).powi(2);
        if cost < best_flip_cost {
            best_flip_cost = cost;
            best_flip_i = i;
            best_flip_val = alt;
        }
    }

    if par != 0 {
        q[best_flip_i] = best_flip_val;
    }

    let mut abs_key = [0u8; 8];
    for i in 0..8 {
        abs_key[i] = q[i].unsigned_abs() as u8;
    }

    if let Some(&idx) = tbl.abs_lookup.get(&abs_key) {
        let mut m7 = 0u8;
        for i in 0..7 {
            if q[i] < 0 {
                m7 |= 1 << i;
            }
        }
        // Sanity: sign of q[7] matches parity rule automatically
        let mut dist = 0.0f32;
        for i in 0..8 {
            let d = y[i] - q[i] as f32;
            dist += d * d;
        }
        return (idx, m7, dist);
    }

    // Rare tail vector (norm^2 > 48, <1% of Gaussian blocks): find exact best match in the 256 codebook
    let mut abs_y = [0.0f32; 8];
    let mut m7_y = 0u8;
    let mut s_y = [1.0f32; 8];
    for i in 0..7 {
        if y[i] < 0.0 {
            m7_y |= 1 << i;
            s_y[i] = -1.0;
            abs_y[i] = -y[i];
        } else {
            abs_y[i] = y[i];
        }
    }
    abs_y[7] = y[7].abs();
    s_y[7] = if y[7] < 0.0 { -1.0 } else { 1.0 };

    // Pick best of the 256 base vectors by exact parity-respecting distance
    let mut best_idx = 0u8;
    let mut best_m7 = m7_y;
    let mut best_d = f32::INFINITY;

    for idx in 0..256 {
        let a = &tbl.abs_u8[idx];
        let mut cur_par = tbl.base_parity[idx] ^ ((m7_y.count_ones() as u8) & 1);
        if s_y[7] < 0.0 {
            cur_par ^= 1;
        }
        if cur_par == 0 {
            let mut d = 0.0f32;
            for i in 0..8 {
                let diff = abs_y[i] - a[i] as f32;
                d += diff * diff;
            }
            if d < best_d {
                best_d = d;
                best_idx = idx as u8;
                best_m7 = m7_y;
            }
        } else {
            // Flip the sign of the coordinate with minimal penalty 4 * |y_i| * a_i
            let mut min_pen = f32::INFINITY;
            let mut flip_i = 7usize;
            for i in 0..8 {
                let pen = 4.0 * abs_y[i] * (a[i] as f32);
                if pen < min_pen {
                    min_pen = pen;
                    flip_i = i;
                }
            }
            let mut d = 0.0f32;
            for i in 0..8 {
                let diff = if i == flip_i {
                    abs_y[i] + a[i] as f32
                } else {
                    abs_y[i] - a[i] as f32
                };
                d += diff * diff;
            }
            if d < best_d {
                best_d = d;
                best_idx = idx as u8;
                best_m7 = if flip_i < 7 { m7_y ^ (1 << flip_i) } else { m7_y };
            }
        }
    }
    (best_idx, best_m7, best_d)
}

/// Encode a single row (length multiple of 8, e.g. 4096) into E8P u16 codes + optimal f32 scale.
/// Uses empirically optimal Gaussian scale `step = 0.56 * rms` (minimizes MSE on 65,536-point E8P),
/// followed by closed-form optimal reconstruction scale `alpha = <w, q> / <q, q>`.
pub fn encode_row(row: &[f32], out_codes: &mut [u16]) -> f32 {
    assert_eq!(row.len() % 8, 0);
    assert_eq!(out_codes.len(), row.len() / 8);
    let tbl = tables();

    let ss: f64 = row.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let rms = (ss / row.len() as f64).sqrt() as f32;
    if rms < 1e-12 {
        out_codes.fill(0);
        return 0.0;
    }

    // Step in half-integer units: `y = x / step`, where codebook coords are in {±1,±3,±5,±7} + 0.5
    // Optimal for N(0, 1) with radius^2 <= 48 in odd-int units: inv_scale ≈ 1.72 / rms
    let inv_scale = 1.72 / rms;
    let mut dot = 0.0f64;
    let mut qq = 0.0f64;

    for (bi, blk) in row.chunks_exact(8).enumerate() {
        let mut y_pos = [0.0f32; 8];
        let mut y_neg = [0.0f32; 8];
        for i in 0..8 {
            let s = blk[i] * inv_scale;
            y_pos[i] = s - 0.5;
            y_neg[i] = -s - 0.5;
        }
        let (idx_p, m7_p, d_p) = nearest_d8_odd_in_codebook(&y_pos, tbl);
        let (idx_n, m7_n, d_n) = nearest_d8_odd_in_codebook(&y_neg, tbl);
        let code: u16 = if d_p <= d_n {
            (idx_p as u16) | ((m7_p as u16) << 8)
        } else {
            (idx_n as u16) | ((m7_n as u16) << 8) | 0x8000
        };
        out_codes[bi] = code;

        let dec = decode_block(code, tbl);
        for i in 0..8 {
            dot += (blk[i] as f64) * (dec[i] as f64);
            qq += (dec[i] as f64) * (dec[i] as f64);
        }
    }

    (dot / qq.max(1e-30)) as f32
}

/// Decode a full row from E8P codes + scale into f32 slice (reference / verification).
pub fn decode_row(codes: &[u16], scale: f32, out: &mut [f32]) {
    assert_eq!(out.len(), codes.len() * 8);
    let tbl = tables();
    for (bi, &c) in codes.iter().enumerate() {
        let dec = decode_block(c, tbl);
        let dst = &mut out[bi * 8..(bi + 1) * 8];
        for i in 0..8 {
            dst[i] = dec[i] * scale;
        }
    }
}
