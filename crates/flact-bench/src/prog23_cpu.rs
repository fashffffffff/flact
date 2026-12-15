//! `.flact2` (FLCT0002) ZERO-LUT Progressive `2+1 bit` AVX-VNNI + `i16 vpmullw` CPU Engine!
//! Runs Mode 0 (`Q2+Q2`), Mode 1 (`Q2 Gate + Q3 Up/Dn`), and Mode 2 (`Q3+Q3`) directly from ONE `.flact2` file!

use crate::q2_cpu::{unpermute_y_to_canon, QuantInputU8, HIDDEN, MOE_INTER};
use flact_core::format_v2::{ExpertBase2View, ExpertLsb1View};
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::thread;

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[inline]
unsafe fn hsum_epi32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let s4 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
    let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
    _mm_cvtsi128_si32(s1)
}

/// 2-row AVX-VNNI `Base-2b` (`PROG_BASE2 = [-13, -4, +4, +13]`, u8 shifted +13 = `[0, 9, 17, 26]`)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
pub unsafe fn dot2_p23_q2_vnni(
    p0: *const u8,
    p1: *const u8,
    sc0: f32,
    sc1: f32,
    xq: &QuantInputU8,
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let lut = _mm256_setr_epi8(
        0, 9, 17, 26, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 9, 17, 26, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    );
    let mask3 = _mm256_set1_epi8(0x03);
    let mut a00 = _mm256_setzero_si256();
    let mut a01 = _mm256_setzero_si256();
    let mut a10 = _mm256_setzero_si256();
    let mut a11 = _mm256_setzero_si256();

    let x_ptr = xq.x_i8_perm.as_ptr();
    let mut off = 0usize;
    while off < 1024 {
        let r0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
        let r1 = _mm256_loadu_si256(p1.add(off) as *const __m256i);
        let xbase = off * 4;
        let x0 = _mm256_load_si256(x_ptr.add(xbase) as *const __m256i);
        let x1 = _mm256_load_si256(x_ptr.add(xbase + 32) as *const __m256i);
        let x2 = _mm256_load_si256(x_ptr.add(xbase + 64) as *const __m256i);
        let x3 = _mm256_load_si256(x_ptr.add(xbase + 96) as *const __m256i);

        a00 = _mm256_dpbusd_epi32(a00, _mm256_shuffle_epi8(lut, _mm256_and_si256(r0, mask3)), x0);
        a01 = _mm256_dpbusd_epi32(a01, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r0, 2), mask3)), x1);
        a00 = _mm256_dpbusd_epi32(a00, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r0, 4), mask3)), x2);
        a01 = _mm256_dpbusd_epi32(a01, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r0, 6), mask3)), x3);

        a10 = _mm256_dpbusd_epi32(a10, _mm256_shuffle_epi8(lut, _mm256_and_si256(r1, mask3)), x0);
        a11 = _mm256_dpbusd_epi32(a11, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r1, 2), mask3)), x1);
        a10 = _mm256_dpbusd_epi32(a10, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r1, 4), mask3)), x2);
        a11 = _mm256_dpbusd_epi32(a11, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r1, 6), mask3)), x3);
        off += 32;
    }
    let d0 = hsum_epi32(_mm256_add_epi32(a00, a01)) - 13 * xq.sum_x;
    let d1 = hsum_epi32(_mm256_add_epi32(a10, a11)) - 13 * xq.sum_x;
    ((d0 as f32) * (sc0 * xq.inv_scale), (d1 as f32) * (sc1 * xq.inv_scale))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn expand_lsb16_to_32(l_ptr: *const u8) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let r16 = _mm_loadu_si128(l_ptr as *const __m128i);
    let r16_sh2 = _mm_srli_epi16(r16, 2);
    let lo = _mm_unpacklo_epi16(r16, r16_sh2);
    let hi = _mm_unpackhi_epi16(r16, r16_sh2);
    _mm256_set_m128i(hi, lo)
}

/// ZERO-LUT 3-bit (`Base-2b + LSB-1b`) AVX-VNNI dot product!
/// `LLOYD_Q3 = [-18, -11, -6, -2, +2, +6, +11, +18]`, u8 shifted +18 = `[0, 7, 12, 16, 20, 24, 29, 36]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
pub unsafe fn dot_p23_q3_vnni(
    b_ptr: *const u8,
    l_ptr: *const u8,
    sc3: f32,
    xq: &QuantInputU8,
) -> f32 {
    use std::arch::x86_64::*;
    let lut8 = _mm256_setr_epi8(
        0, 7, 12, 16, 20, 24, 29, 36, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 7, 12, 16, 20, 24, 29, 36, 0, 0, 0, 0, 0, 0, 0, 0,
    );
    let mask6 = _mm256_set1_epi8(0x06);
    let mask1 = _mm256_set1_epi8(0x01);
    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    let x_ptr = xq.x_i8_perm.as_ptr();

    let mut off = 0usize;
    while off < 1024 {
        let b = _mm256_loadu_si256(b_ptr.add(off) as *const __m256i);
        let r = expand_lsb16_to_32(l_ptr.add(off >> 1));
        let xbase = off * 4;

        let c0 = _mm256_or_si256(_mm256_and_si256(_mm256_add_epi8(b, b), mask6), _mm256_and_si256(r, mask1));
        let c1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 1), mask6), _mm256_and_si256(_mm256_srli_epi16(r, 1), mask1));
        let c2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 3), mask6), _mm256_and_si256(_mm256_srli_epi16(r, 4), mask1));
        let c3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 5), mask6), _mm256_and_si256(_mm256_srli_epi16(r, 5), mask1));

        a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi8(lut8, c0), _mm256_load_si256(x_ptr.add(xbase) as *const __m256i));
        a1 = _mm256_dpbusd_epi32(a1, _mm256_shuffle_epi8(lut8, c1), _mm256_load_si256(x_ptr.add(xbase + 32) as *const __m256i));
        a2 = _mm256_dpbusd_epi32(a2, _mm256_shuffle_epi8(lut8, c2), _mm256_load_si256(x_ptr.add(xbase + 64) as *const __m256i));
        a3 = _mm256_dpbusd_epi32(a3, _mm256_shuffle_epi8(lut8, c3), _mm256_load_si256(x_ptr.add(xbase + 96) as *const __m256i));
        off += 32;
    }
    let sum = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
    let raw = hsum_epi32(sum) - 18 * xq.sum_x;
    (raw as f32) * (sc3 * xq.inv_scale)
}

/// 4-neuron blocked `i16` `vpmullw` axpy for BOTH Q2 (`UPDN_Q3 = false`) and Q3 (`UPDN_Q3 = true`)!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_p23_i16_batch4<const Q3: bool>(
    b_ptrs: [*const u8; 4],
    l_ptrs: [*const u8; 4],
    coeffs: [f32; 4],
    count: usize,
    y_perm: &mut [f32],
) {
    use std::arch::x86_64::*;

    let mut max_c = 0.0f32;
    for k in 0..count {
        max_c = max_c.max(coeffs[k].abs());
    }
    if max_c < 1e-18 {
        return;
    }
    // Max |w| = 18 for Q3 (4*18*440 = 31680 < 32767), 13 for Q2 (4*13*600 = 31200 < 32767)
    let cq_max = if Q3 { 440.0f32 } else { 600.0f32 };
    let inv_sc = max_c / cq_max;
    let sc = cq_max / max_c;
    let mut cq = [0i16; 4];
    for k in 0..count {
        cq[k] = (coeffs[k] * sc).round().clamp(-cq_max, cq_max) as i16;
    }

    let lut = if Q3 {
        _mm256_setr_epi8(
            -18, -11, -6, -2, 2, 6, 11, 18, 0, 0, 0, 0, 0, 0, 0, 0,
            -18, -11, -6, -2, 2, 6, 11, 18, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    } else {
        _mm256_setr_epi8(
            -13, -4, 4, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            -13, -4, 4, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    };
    let mask3 = _mm256_set1_epi8(0x03);
    let mask6 = _mm256_set1_epi8(0x06);
    let mask1 = _mm256_set1_epi8(0x01);
    let cv = [
        _mm256_set1_epi16(cq[0]),
        _mm256_set1_epi16(cq[1]),
        _mm256_set1_epi16(cq[2]),
        _mm256_set1_epi16(cq[3]),
    ];
    let sv = _mm256_set1_ps(inv_sc);
    let y_ptr = y_perm.as_mut_ptr();

    #[inline(always)]
    unsafe fn acc16(w32: __m256i, c: __m256i, lo: &mut __m256i, hi: &mut __m256i) {
        let lo128 = _mm256_castsi256_si128(w32);
        let hi128 = _mm256_extracti128_si256(w32, 1);
        *lo = _mm256_add_epi16(*lo, _mm256_mullo_epi16(_mm256_cvtepi8_epi16(lo128), c));
        *hi = _mm256_add_epi16(*hi, _mm256_mullo_epi16(_mm256_cvtepi8_epi16(hi128), c));
    }

    #[inline(always)]
    unsafe fn flush16(v16: __m256i, sv: __m256, dst: *mut f32) {
        let lo128 = _mm256_castsi256_si128(v16);
        let hi128 = _mm256_extracti128_si256(v16, 1);
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(lo128));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(hi128));
        _mm256_storeu_ps(dst, _mm256_fmadd_ps(f0, sv, _mm256_loadu_ps(dst)));
        _mm256_storeu_ps(dst.add(8), _mm256_fmadd_ps(f1, sv, _mm256_loadu_ps(dst.add(8))));
    }

    let mut off = 0usize;
    while off < 1024 {
        let mut p0_lo = _mm256_setzero_si256();
        let mut p0_hi = _mm256_setzero_si256();
        let mut p1_lo = _mm256_setzero_si256();
        let mut p1_hi = _mm256_setzero_si256();
        let mut p2_lo = _mm256_setzero_si256();
        let mut p2_hi = _mm256_setzero_si256();
        let mut p3_lo = _mm256_setzero_si256();
        let mut p3_hi = _mm256_setzero_si256();

        for m in 0..count {
            let b = _mm256_loadu_si256(b_ptrs[m].add(off) as *const __m256i);
            if Q3 {
                let r = expand_lsb16_to_32(l_ptrs[m].add(off >> 1));
                let c0 = _mm256_or_si256(_mm256_and_si256(_mm256_add_epi8(b, b), mask6), _mm256_and_si256(r, mask1));
                let c1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 1), mask6), _mm256_and_si256(_mm256_srli_epi16(r, 1), mask1));
                let c2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 3), mask6), _mm256_and_si256(_mm256_srli_epi16(r, 4), mask1));
                let c3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 5), mask6), _mm256_and_si256(_mm256_srli_epi16(r, 5), mask1));
                acc16(_mm256_shuffle_epi8(lut, c0), cv[m], &mut p0_lo, &mut p0_hi);
                acc16(_mm256_shuffle_epi8(lut, c1), cv[m], &mut p1_lo, &mut p1_hi);
                acc16(_mm256_shuffle_epi8(lut, c2), cv[m], &mut p2_lo, &mut p2_hi);
                acc16(_mm256_shuffle_epi8(lut, c3), cv[m], &mut p3_lo, &mut p3_hi);
            } else {
                acc16(_mm256_shuffle_epi8(lut, _mm256_and_si256(b, mask3)), cv[m], &mut p0_lo, &mut p0_hi);
                acc16(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(b, 2), mask3)), cv[m], &mut p1_lo, &mut p1_hi);
                acc16(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(b, 4), mask3)), cv[m], &mut p2_lo, &mut p2_hi);
                acc16(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(b, 6), mask3)), cv[m], &mut p3_lo, &mut p3_hi);
            }
        }

        let ybase = off * 4;
        flush16(p0_lo, sv, y_ptr.add(ybase));
        flush16(p0_hi, sv, y_ptr.add(ybase + 16));
        flush16(p1_lo, sv, y_ptr.add(ybase + 32));
        flush16(p1_hi, sv, y_ptr.add(ybase + 48));
        flush16(p2_lo, sv, y_ptr.add(ybase + 64));
        flush16(p2_hi, sv, y_ptr.add(ybase + 80));
        flush16(p3_lo, sv, y_ptr.add(ybase + 96));
        flush16(p3_hi, sv, y_ptr.add(ybase + 112));
        off += 32;
    }
}

#[repr(align(64))]
struct AlignedAtomic(AtomicUsize);
struct Job {
    func: fn(usize, usize, *const ()),
    ctx: *const (),
    nt: usize,
}
struct P23Pool {
    n_workers: usize,
    w_epoch: [AlignedAtomic; 16],
    done: AlignedAtomic,
    job: AtomicPtr<Job>,
}
static POOL_P23: OnceLock<&'static P23Pool> = OnceLock::new();

fn pool() -> &'static P23Pool {
    *POOL_P23.get_or_init(|| {
        let p: &'static P23Pool = Box::leak(Box::new(P23Pool {
            n_workers: 15,
            w_epoch: std::array::from_fn(|_| AlignedAtomic(AtomicUsize::new(0))),
            done: AlignedAtomic(AtomicUsize::new(0)),
            job: AtomicPtr::new(std::ptr::null_mut()),
        }));
        for wid in 1..=15 {
            thread::spawn(move || {
                let mut seen = 0usize;
                loop {
                    let mut cur = p.w_epoch[wid].0.load(Ordering::Acquire);
                    let mut sp = 0u32;
                    while cur == seen {
                        if sp < 400 { std::hint::spin_loop(); sp += 1; }
                        else if sp < 1200 { thread::yield_now(); sp += 1; }
                        else { thread::sleep(std::time::Duration::from_micros(20)); }
                        cur = p.w_epoch[wid].0.load(Ordering::Acquire);
                    }
                    seen = cur;
                    let jp = p.job.load(Ordering::Acquire);
                    if !jp.is_null() {
                        let j = unsafe { &*jp };
                        (j.func)(wid, j.nt, j.ctx);
                    }
                    p.done.0.fetch_add(1, Ordering::Release);
                }
            });
        }
        p
    })
}

impl P23Pool {
    fn run<F: Fn(usize, usize) + Sync>(&self, n_threads: usize, f: &F) {
        let nt = n_threads.min(16).max(1);
        if nt == 1 { f(0, 1); return; }
        fn tramp<F: Fn(usize, usize) + Sync>(tid: usize, nt: usize, ctx: *const ()) {
            unsafe { (&*(ctx as *const F))(tid, nt) };
        }
        let mut j = Job { func: tramp::<F>, ctx: (f as *const F) as *const (), nt };
        self.done.0.store(0, Ordering::Relaxed);
        self.job.store(&mut j as *mut Job, Ordering::Release);
        for wid in 1..nt { self.w_epoch[wid].0.fetch_add(1, Ordering::AcqRel); }
        f(0, nt);
        while self.done.0.load(Ordering::Acquire) < nt - 1 { std::hint::spin_loop(); }
        self.job.store(std::ptr::null_mut(), Ordering::Release);
    }
}

pub struct P23CpuScratch {
    gate_silu: Vec<f32>,
    scores: Vec<(f32, u16)>,
    active_tasks: Vec<(u16, u16, f32)>,
    partials: Vec<f32>,
    y_perm: Vec<f32>,
}

impl P23CpuScratch {
    pub fn new(max_experts: usize, max_threads: usize) -> Self {
        Self {
            gate_silu: vec![0.0; max_experts * MOE_INTER],
            scores: vec![(0.0, 0); max_experts * MOE_INTER],
            active_tasks: vec![(0, 0, 0.0); max_experts * MOE_INTER],
            partials: vec![0.0; max_threads * HIDDEN],
            y_perm: vec![0.0; HIDDEN],
        }
    }
}

/// Run `.flact2` experts on CPU DDR5!
/// `mode`: 0 = Q2+Q2, 1 = Q2 Gate + Q3 Up/Dn, 2 = Q3 Gate + Q3 Up/Dn!
pub fn run_experts_p23_cpu(
    experts: &[(ExpertBase2View<'_>, Option<ExpertLsb1View<'_>>, f32)],
    mode: usize,
    xq: &QuantInputU8,
    keep_k: usize,
    n_threads: usize,
    scratch: &mut P23CpuScratch,
    y_out: &mut [f32],
) {
    if experts.is_empty() {
        y_out.fill(0.0);
        return;
    }
    let p = pool();
    let nt = n_threads.min(16).max(1);
    let n_exp = experts.len();
    let total_rows = n_exp * MOE_INTER;
    let k = keep_k.min(MOE_INTER);
    let tasks_len = n_exp * k;
    let gate_q3 = mode >= 2;
    let updn_q3 = mode >= 1;

    let g_base = scratch.gate_silu.as_mut_ptr() as usize;
    let s_base = scratch.scores.as_mut_ptr() as usize;
    let t_base = scratch.active_tasks.as_mut_ptr() as usize;

    // Stage 1: Gate projection
    let next_row = AtomicUsize::new(0);
    p.run(nt, &|_tid, _| {
        let g_ptr = g_base as *mut f32;
        let s_ptr = s_base as *mut (f32, u16);
        loop {
            let r0 = next_row.fetch_add(64, Ordering::Relaxed);
            if r0 >= total_rows { break; }
            let r1 = (r0 + 64).min(total_rows);
            let mut global = r0;
            while global + 1 < r1 {
                let ei = global / MOE_INTER;
                let j = global % MOE_INTER;
                let b2 = experts[ei].0;
                let imp = b2.imp();
                let (v0, v1) = if gate_q3 {
                    let l1 = experts[ei].1.unwrap();
                    let gb = b2.gate_base2().as_ptr();
                    let gl = l1.gate_lsb1().as_ptr();
                    let gsc = l1.gate_sc3();
                    unsafe {
                        (
                            dot_p23_q3_vnni(gb.add(j * 1024), gl.add(j * 512), gsc[j], xq),
                            dot_p23_q3_vnni(gb.add((j + 1) * 1024), gl.add((j + 1) * 512), gsc[j + 1], xq),
                        )
                    }
                } else {
                    let gb = b2.gate_base2().as_ptr();
                    let gsc = b2.gate_sc2();
                    unsafe { dot2_p23_q2_vnni(gb.add(j * 1024), gb.add((j + 1) * 1024), gsc[j], gsc[j + 1], xq) }
                };
                let s0 = silu(v0);
                let s1 = silu(v1);
                unsafe {
                    *g_ptr.add(global) = s0;
                    *g_ptr.add(global + 1) = s1;
                    *s_ptr.add(global) = (s0.abs() * imp[j], j as u16);
                    *s_ptr.add(global + 1) = (s1.abs() * imp[j + 1], (j + 1) as u16);
                }
                global += 2;
            }
        }
    });

    // Stage 1b: Parallel Top-K + sort ascending
    p.run(nt.min(n_exp), &|tid, n_act| {
        let g_ptr = g_base as *const f32;
        let s_ptr = s_base as *mut (f32, u16);
        let t_ptr = t_base as *mut (u16, u16, f32);
        let mut ei = tid;
        while ei < n_exp {
            let base = ei * MOE_INTER;
            let sl = unsafe { std::slice::from_raw_parts_mut(s_ptr.add(base), MOE_INTER) };
            if k < MOE_INTER {
                sl.select_nth_unstable_by(k, |a, b| b.0.partial_cmp(&a.0).unwrap());
                sl[..k].sort_unstable_by_key(|&(_, j)| j);
            }
            let w = experts[ei].2;
            let dst = unsafe { std::slice::from_raw_parts_mut(t_ptr.add(ei * k), k) };
            for i in 0..k {
                let j_u16 = sl[i].1;
                dst[i] = (ei as u16, j_u16, unsafe { *g_ptr.add(base + j_u16 as usize) } * w);
            }
            ei += n_act;
        }
    });

    // Stage 2: Sparse Up + Down
    let p_base = scratch.partials.as_mut_ptr() as usize;
    let tasks_ref = &scratch.active_tasks[..tasks_len];
    let next_task = AtomicUsize::new(0);
    p.run(nt, &|tid, _| {
        let local_y = unsafe { std::slice::from_raw_parts_mut((p_base as *mut f32).add(tid * HIDDEN), HIDDEN) };
        local_y.fill(0.0);
        loop {
            let i0 = next_task.fetch_add(16, Ordering::Relaxed);
            if i0 >= tasks_len { break; }
            let i1 = (i0 + 16).min(tasks_len);
            let mut idx = i0;
            while idx < i1 {
                let cnt = (i1 - idx).min(4);
                let mut dn_b = [std::ptr::null::<u8>(); 4];
                let mut dn_l = [std::ptr::null::<u8>(); 4];
                let mut dn_c = [0.0f32; 4];

                if updn_q3 {
                    for m in 0..cnt {
                        let (ei, j, gsw) = tasks_ref[idx + m];
                        let b2 = experts[ei as usize].0;
                        let l1 = experts[ei as usize].1.unwrap();
                        let (ub, db) = b2.neuron_base2(j as usize);
                        let (ul, dl) = l1.neuron_lsb1(j as usize);
                        let uv = unsafe { dot_p23_q3_vnni(ub.as_ptr(), ul.as_ptr(), l1.up_sc3()[j as usize], xq) };
                        dn_b[m] = db.as_ptr();
                        dn_l[m] = dl.as_ptr();
                        dn_c[m] = gsw * uv * l1.dn_sc3()[j as usize];
                    }
                    unsafe { axpy_p23_i16_batch4::<true>(dn_b, dn_l, dn_c, cnt, local_y) };
                } else {
                    let mut m = 0usize;
                    while m + 1 < cnt {
                        let (ei0, j0, gsw0) = tasks_ref[idx + m];
                        let (ei1, j1, gsw1) = tasks_ref[idx + m + 1];
                        let b20 = experts[ei0 as usize].0;
                        let b21 = experts[ei1 as usize].0;
                        let (ub0, db0) = b20.neuron_base2(j0 as usize);
                        let (ub1, db1) = b21.neuron_base2(j1 as usize);
                        let (uv0, uv1) = unsafe {
                            dot2_p23_q2_vnni(ub0.as_ptr(), ub1.as_ptr(), b20.up_sc2()[j0 as usize], b21.up_sc2()[j1 as usize], xq)
                        };
                        dn_b[m] = db0.as_ptr();
                        dn_b[m + 1] = db1.as_ptr();
                        dn_c[m] = gsw0 * uv0 * b20.dn_sc2()[j0 as usize];
                        dn_c[m + 1] = gsw1 * uv1 * b21.dn_sc2()[j1 as usize];
                        m += 2;
                    }
                    if m < cnt {
                        let (ei0, j0, gsw0) = tasks_ref[idx + m];
                        let b20 = experts[ei0 as usize].0;
                        let (ub0, db0) = b20.neuron_base2(j0 as usize);
                        let (uv0, _) = unsafe { dot2_p23_q2_vnni(ub0.as_ptr(), ub0.as_ptr(), b20.up_sc2()[j0 as usize], 0.0, xq) };
                        dn_b[m] = db0.as_ptr();
                        dn_c[m] = gsw0 * uv0 * b20.dn_sc2()[j0 as usize];
                    }
                    unsafe { axpy_p23_i16_batch4::<false>(dn_b, dn_l, dn_c, cnt, local_y) };
                }
                idx += cnt;
            }
        }
    });

    // Reduce + unpermute
    scratch.y_perm.fill(0.0);
    for t in 0..nt {
        let off = t * HIDDEN;
        for i in 0..HIDDEN { scratch.y_perm[i] += scratch.partials[off + i]; }
    }
    unpermute_y_to_canon(&scratch.y_perm, y_out);
}
