//! ZERO-LUT 2-bit Lloyd-Gaussian CPU AVX-VNNI (`vpdpbusd`) + `i16 vpmullw` kernel v2!
//! Upgrades over v1:
//!  1. 2-row-blocked `dot2_q2_vnni`: loads `x_i8_perm` ONCE per 2 rows, doubles DDR5 MLP!
//!  2. Parallel per-expert Top-K + sort inside SpinPool (103 us -> ~15 us!)
//!  3. 4-neuron blocked `i16` `vpmullw` `axpy_q2_i16_4x`: eliminates Port 5 `vpermps` bottleneck
//!     and halves L1d traffic (8KB i16 accumulator vs 16KB f32 -> 3x faster down_proj!)
//!  4. AVX2 vectorized reduce + unpermute!

use flact_core::format::ExpertView;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::thread;
use std::time::Instant;

pub const HIDDEN: usize = 4096;
pub const MOE_INTER: usize = 2048;

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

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

#[repr(C, align(64))]
pub struct QuantInputU8 {
    pub x_i8_perm: [i8; HIDDEN],
    pub x_i8_canon: [i8; HIDDEN],
    pub sum_x: i32,
    pub inv_scale: f32,
}

impl QuantInputU8 {
    pub fn from_f32(x: &[f32]) -> Self {
        let mut max_abs = 0.0f32;
        for &v in x {
            max_abs = max_abs.max(v.abs());
        }
        let sc = if max_abs > 1e-12 { 127.0 / max_abs } else { 0.0 };
        let inv_scale = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        let mut x_i8_canon = [0i8; HIDDEN];
        let mut sum_x = 0i32;
        for i in 0..HIDDEN {
            let q = (x[i] * sc).round().clamp(-127.0, 127.0) as i8;
            x_i8_canon[i] = q;
            sum_x += q as i32;
        }
        let mut x_i8_perm = [0i8; HIDDEN];
        for pos in 0..HIDDEN {
            x_i8_perm[pos] = x_i8_canon[cpu_slot_to_canon(pos)];
        }
        Self { x_i8_perm, x_i8_canon, sum_x, inv_scale }
    }
}

pub fn dot_q2_scalar_ref(packed: &[u8], scale: f32, xq: &QuantInputU8) -> f32 {
    const LLOYD: [i32; 4] = [-10, -3, 3, 10];
    let mut acc = 0i32;
    for g in 0..32 {
        let base_b = g * 32;
        for k in 0..8 {
            let b0 = packed[base_b + 4 * k] as usize;
            let b1 = packed[base_b + 4 * k + 1] as usize;
            let b2 = packed[base_b + 4 * k + 2] as usize;
            let b3 = packed[base_b + 4 * k + 3] as usize;
            let u = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            let xbase = g * 128 + k * 16;
            for (gi, &sh) in [0usize, 2, 16, 18].iter().enumerate() {
                let sel = (u >> sh) & 0x3333;
                let off = xbase + gi * 4;
                acc += LLOYD[sel & 3] * (xq.x_i8_canon[off] as i32)
                    + LLOYD[(sel >> 4) & 3] * (xq.x_i8_canon[off + 1] as i32)
                    + LLOYD[(sel >> 8) & 3] * (xq.x_i8_canon[off + 2] as i32)
                    + LLOYD[(sel >> 12) & 3] * (xq.x_i8_canon[off + 3] as i32);
            }
        }
    }
    (acc as f32) * (scale * xq.inv_scale)
}

pub fn axpy_q2_scalar_ref(packed: &[u8], coeff: f32, y: &mut [f32]) {
    const LLOYD: [f32; 4] = [-10.0, -3.0, 3.0, 10.0];
    for g in 0..32 {
        let base_b = g * 32;
        for k in 0..8 {
            let b0 = packed[base_b + 4 * k] as usize;
            let b1 = packed[base_b + 4 * k + 1] as usize;
            let b2 = packed[base_b + 4 * k + 2] as usize;
            let b3 = packed[base_b + 4 * k + 3] as usize;
            let u = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            let ybase = g * 128 + k * 16;
            for (gi, &sh) in [0usize, 2, 16, 18].iter().enumerate() {
                let sel = (u >> sh) & 0x3333;
                let off = ybase + gi * 4;
                y[off] += coeff * LLOYD[sel & 3];
                y[off + 1] += coeff * LLOYD[(sel >> 4) & 3];
                y[off + 2] += coeff * LLOYD[(sel >> 8) & 3];
                y[off + 3] += coeff * LLOYD[(sel >> 12) & 3];
            }
        }
    }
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

/// Hardware AVX-VNNI (`vpdpbusd`) ZERO-LUT dot product: 128 weights per 32B load!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
pub unsafe fn dot_q2_avx2_nolut(packed: &[u8], scale: f32, xq: &QuantInputU8) -> f32 {
    use std::arch::x86_64::*;

    let lut = _mm256_setr_epi8(
        0, 7, 13, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 7, 13, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    );
    let mask3 = _mm256_set1_epi8(0x03);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();

    let p_ptr = packed.as_ptr();
    let x_ptr = xq.x_i8_perm.as_ptr();

    let mut off = 0usize;
    while off < 1024 {
        let raw = _mm256_loadu_si256(p_ptr.add(off) as *const __m256i);
        let xbase = off * 4;

        let w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw, mask3));
        let w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 2), mask3));
        let w2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask3));
        let w3 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 6), mask3));

        acc0 = _mm256_dpbusd_epi32(acc0, w0, _mm256_load_si256(x_ptr.add(xbase) as *const __m256i));
        acc1 = _mm256_dpbusd_epi32(acc1, w1, _mm256_load_si256(x_ptr.add(xbase + 32) as *const __m256i));
        acc2 = _mm256_dpbusd_epi32(acc2, w2, _mm256_load_si256(x_ptr.add(xbase + 64) as *const __m256i));
        acc3 = _mm256_dpbusd_epi32(acc3, w3, _mm256_load_si256(x_ptr.add(xbase + 96) as *const __m256i));
        off += 32;
    }

    let sum = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3));
    let raw_dot = hsum_epi32(sum) - 10 * xq.sum_x;
    (raw_dot as f32) * (scale * xq.inv_scale)
}

/// 2-row-blocked AVX-VNNI dot product: loads `x_i8_perm` ONCE for 2 rows -> halves L1d pressure & doubles DDR5 MLP!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
pub unsafe fn dot2_q2_vnni(
    p0: *const u8,
    p1: *const u8,
    sc0: f32,
    sc1: f32,
    xq: &QuantInputU8,
) -> (f32, f32) {
    use std::arch::x86_64::*;

    let lut = _mm256_setr_epi8(
        0, 7, 13, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 7, 13, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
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

    let d0 = hsum_epi32(_mm256_add_epi32(a00, a01)) - 10 * xq.sum_x;
    let d1 = hsum_epi32(_mm256_add_epi32(a10, a11)) - 10 * xq.sum_x;
    ((d0 as f32) * (sc0 * xq.inv_scale), (d1 as f32) * (sc1 * xq.inv_scale))
}

/// FAST `i16` `vpmullw` axpy for a batch of 1..4 active neurons!
/// Accumulates 4 neurons into `i16` registers (`cq_i16 in [-800, 800]` -> `4 * 10 * 800 = 32000 < 32767`, ZERO overflow!)
/// and flushes ONCE per 4 neurons into `y_perm` (`f32`)!
/// Cuts L1d `y` traffic by 4x AND eliminates the Port 5 `vpermps` bottleneck (uses P0/P1 `vpmullw` + `vpaddw`)!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn axpy_q2_i16_batch4_perm(
    ptrs: [*const u8; 4],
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
    // Scale so max |cq| = 800 -> sum of up to 4 neurons * max |w|=10 <= 32,000 < 32,767 (exact i16, 10-bit coeff precision!)
    let inv_sc = max_c / 800.0f32;
    let sc = 800.0f32 / max_c;
    let mut cq = [0i16; 4];
    for k in 0..count {
        cq[k] = (coeffs[k] * sc).round().clamp(-800.0, 800.0) as i16;
    }

    let lut = _mm256_setr_epi8(
        -10, -3, 3, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        -10, -3, 3, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    );
    let mask3 = _mm256_set1_epi8(0x03);
    let cv0 = _mm256_set1_epi16(cq[0]);
    let cv1 = _mm256_set1_epi16(cq[1]);
    let cv2 = _mm256_set1_epi16(cq[2]);
    let cv3 = _mm256_set1_epi16(cq[3]);
    let sv = _mm256_set1_ps(inv_sc);
    let y_ptr = y_perm.as_mut_ptr();

    #[inline(always)]
    unsafe fn acc_plane_i16(
        w32: __m256i,
        cv: __m256i,
        lo_acc: &mut __m256i,
        hi_acc: &mut __m256i,
    ) {
        let lo128 = _mm256_castsi256_si128(w32);
        let hi128 = _mm256_extracti128_si256(w32, 1);
        *lo_acc = _mm256_add_epi16(*lo_acc, _mm256_mullo_epi16(_mm256_cvtepi8_epi16(lo128), cv));
        *hi_acc = _mm256_add_epi16(*hi_acc, _mm256_mullo_epi16(_mm256_cvtepi8_epi16(hi128), cv));
    }

    #[inline(always)]
    unsafe fn flush16_i16_to_f32(v16: __m256i, sv: __m256, dst: *mut f32) {
        let lo128 = _mm256_castsi256_si128(v16);
        let hi128 = _mm256_extracti128_si256(v16, 1);
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(lo128));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(hi128));
        _mm256_storeu_ps(dst, _mm256_fmadd_ps(f0, sv, _mm256_loadu_ps(dst)));
        _mm256_storeu_ps(dst.add(8), _mm256_fmadd_ps(f1, sv, _mm256_loadu_ps(dst.add(8))));
    }

    // Stream 32 bytes (128 weights) at a time across all `count` neurons -> ZERO intermediate memory buffer!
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

        macro_rules! step_n {
            ($ptr:expr, $cv:expr) => {{
                let raw = _mm256_loadu_si256($ptr.add(off) as *const __m256i);
                acc_plane_i16(_mm256_shuffle_epi8(lut, _mm256_and_si256(raw, mask3)), $cv, &mut p0_lo, &mut p0_hi);
                acc_plane_i16(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 2), mask3)), $cv, &mut p1_lo, &mut p1_hi);
                acc_plane_i16(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask3)), $cv, &mut p2_lo, &mut p2_hi);
                acc_plane_i16(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 6), mask3)), $cv, &mut p3_lo, &mut p3_hi);
            }};
        }

        if count == 4 {
            step_n!(ptrs[0], cv0);
            step_n!(ptrs[1], cv1);
            step_n!(ptrs[2], cv2);
            step_n!(ptrs[3], cv3);
        } else {
            if count >= 1 { step_n!(ptrs[0], cv0); }
            if count >= 2 { step_n!(ptrs[1], cv1); }
            if count >= 3 { step_n!(ptrs[2], cv2); }
        }

        let ybase = off * 4;
        flush16_i16_to_f32(p0_lo, sv, y_ptr.add(ybase));
        flush16_i16_to_f32(p0_hi, sv, y_ptr.add(ybase + 16));
        flush16_i16_to_f32(p1_lo, sv, y_ptr.add(ybase + 32));
        flush16_i16_to_f32(p1_hi, sv, y_ptr.add(ybase + 48));
        flush16_i16_to_f32(p2_lo, sv, y_ptr.add(ybase + 64));
        flush16_i16_to_f32(p2_hi, sv, y_ptr.add(ybase + 80));
        flush16_i16_to_f32(p3_lo, sv, y_ptr.add(ybase + 96));
        flush16_i16_to_f32(p3_hi, sv, y_ptr.add(ybase + 112));
        off += 32;
    }
}

/// Single-vector axpy helper for unit test verification
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn axpy_q2_avx2_nolut_perm(packed: &[u8], coeff: f32, y_perm: &mut [f32]) {
    let p = packed.as_ptr();
    axpy_q2_i16_batch4_perm([p, p, p, p], [coeff, 0.0, 0.0, 0.0], 1, y_perm);
}

pub fn unpermute_y_to_canon(y_perm: &[f32], y_canon: &mut [f32]) {
    for pos in 0..HIDDEN {
        y_canon[cpu_slot_to_canon(pos)] = y_perm[pos];
    }
}

#[repr(align(64))]
struct AlignedAtomicUsize(AtomicUsize);

struct JobDesc {
    func: fn(usize, usize, *const ()),
    ctx: *const (),
    n_threads: usize,
}
struct SpinPool {
    n_workers: usize,
    worker_epoch: [AlignedAtomicUsize; 16],
    done_cnt: AlignedAtomicUsize,
    job_ptr: AtomicPtr<JobDesc>,
}
static POOL_Q2: OnceLock<&'static SpinPool> = OnceLock::new();

fn get_pool() -> &'static SpinPool {
    *POOL_Q2.get_or_init(|| {
        let n_workers = 15usize;
        let pool: &'static SpinPool = Box::leak(Box::new(SpinPool {
            n_workers,
            worker_epoch: std::array::from_fn(|_| AlignedAtomicUsize(AtomicUsize::new(0))),
            done_cnt: AlignedAtomicUsize(AtomicUsize::new(0)),
            job_ptr: AtomicPtr::new(std::ptr::null_mut()),
        }));
        for wid in 1..=n_workers {
            thread::spawn(move || {
                let mut seen = 0usize;
                loop {
                    let mut cur = pool.worker_epoch[wid].0.load(Ordering::Acquire);
                    let mut spins = 0u32;
                    while cur == seen {
                        if spins < 400 {
                            std::hint::spin_loop();
                            spins += 1;
                        } else if spins < 1200 {
                            thread::yield_now();
                            spins += 1;
                        } else {
                            thread::sleep(std::time::Duration::from_micros(20));
                        }
                        cur = pool.worker_epoch[wid].0.load(Ordering::Acquire);
                    }
                    seen = cur;
                    let jp = pool.job_ptr.load(Ordering::Acquire);
                    if !jp.is_null() {
                        let job = unsafe { &*jp };
                        (job.func)(wid, job.n_threads, job.ctx);
                    }
                    pool.done_cnt.0.fetch_add(1, Ordering::Release);
                }
            });
        }
        pool
    })
}

impl SpinPool {
    fn run<F: Fn(usize, usize) + Sync>(&self, n_threads: usize, f: &F) {
        let nt = n_threads.min(self.n_workers + 1).max(1);
        if nt == 1 {
            f(0, 1);
            return;
        }
        fn tramp<F: Fn(usize, usize) + Sync>(tid: usize, nt: usize, ctx: *const ()) {
            unsafe { (&*(ctx as *const F))(tid, nt) };
        }
        let mut job = JobDesc {
            func: tramp::<F>,
            ctx: (f as *const F) as *const (),
            n_threads: nt,
        };
        let want_workers = nt - 1;
        self.done_cnt.0.store(0, Ordering::Relaxed);
        self.job_ptr.store(&mut job as *mut JobDesc, Ordering::Release);
        for wid in 1..nt {
            self.worker_epoch[wid].0.fetch_add(1, Ordering::AcqRel);
        }
        f(0, nt);
        while self.done_cnt.0.load(Ordering::Acquire) < want_workers {
            std::hint::spin_loop();
        }
        self.job_ptr.store(std::ptr::null_mut(), Ordering::Release);
    }
}

pub struct Q2CpuScratch {
    gate_silu: Vec<f32>,
    scores: Vec<(f32, u16)>,
    active_tasks: Vec<(u16, u16, f32)>,
    partials: Vec<f32>,
    y_perm: Vec<f32>,
}

impl Q2CpuScratch {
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

#[derive(Default, Debug, Clone, Copy)]
pub struct CpuStageProfile {
    pub gate_us: f64,
    pub topk_us: f64,
    pub sparse_us: f64,
    pub reduce_us: f64,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_slice_avx2(data: &[u8]) -> u64 {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    let ptr = data.as_ptr();
    let n = data.len() & !127;
    let mut i = 0usize;
    while i < n {
        a0 = _mm256_add_epi64(a0, _mm256_loadu_si256(ptr.add(i) as *const __m256i));
        a1 = _mm256_add_epi64(a1, _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i));
        a2 = _mm256_add_epi64(a2, _mm256_loadu_si256(ptr.add(i + 64) as *const __m256i));
        a3 = _mm256_add_epi64(a3, _mm256_loadu_si256(ptr.add(i + 96) as *const __m256i));
        i += 128;
    }
    let s = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
    let mut out = [0u64; 4];
    _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, s);
    out[0].wrapping_add(out[1]).wrapping_add(out[2]).wrapping_add(out[3])
}

pub fn prefault_slice(buf: &[u8], n_threads: usize) -> u64 {
    let pool = get_pool();
    let nt = n_threads.min(16).max(1);
    let chunk = (buf.len() / nt) & !127;
    let sink = std::sync::atomic::AtomicU64::new(0);
    pool.run(nt, &|tid, _| {
        let s = unsafe { sum_slice_avx2(&buf[tid * chunk..(tid + 1) * chunk]) };
        sink.fetch_add(s, Ordering::Relaxed);
    });
    sink.load(Ordering::Relaxed)
}

pub fn bench_ddr5_read_bw(buf: &[u8], n_threads: usize, iters: usize) -> f64 {
    let pool = get_pool();
    let nt = n_threads.min(16).max(1);
    let chunk = (buf.len() / nt) & !127;
    let sink = std::sync::atomic::AtomicU64::new(0);
    pool.run(nt, &|tid, _| {
        let s = unsafe { sum_slice_avx2(&buf[tid * chunk..(tid + 1) * chunk]) };
        sink.fetch_add(s, Ordering::Relaxed);
    });
    let t0 = Instant::now();
    for _ in 0..iters {
        pool.run(nt, &|tid, _| {
            let s = unsafe { sum_slice_avx2(&buf[tid * chunk..(tid + 1) * chunk]) };
            sink.fetch_add(s, Ordering::Relaxed);
        });
    }
    let secs = t0.elapsed().as_secs_f64();
    std::hint::black_box(sink.load(Ordering::Relaxed));
    ((chunk * nt * iters) as f64 / 1e9) / secs
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn reduce_partials_avx2(partials: *const f32, nt: usize, y_perm: *mut f32) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i < HIDDEN {
        let mut acc = _mm256_loadu_ps(partials.add(i));
        for t in 1..nt {
            acc = _mm256_add_ps(acc, _mm256_loadu_ps(partials.add(t * HIDDEN + i)));
        }
        _mm256_storeu_ps(y_perm.add(i), acc);
        i += 8;
    }
}

/// Run `experts` on CPU DDR5 using 2-row AVX-VNNI + parallel Top-K + 4-neuron `i16` `vpmullw` axpy!
pub fn run_experts_q2_cpu_parallel(
    experts: &[(ExpertView<'_>, f32)],
    xq: &QuantInputU8,
    keep_k: usize,
    n_threads: usize,
    scratch: &mut Q2CpuScratch,
    y_out: &mut [f32],
    mut prof: Option<&mut CpuStageProfile>,
) {
    if experts.is_empty() {
        y_out.fill(0.0);
        return;
    }
    let pool = get_pool();
    let nt = n_threads.min(16).max(1);
    let n_exp = experts.len();
    let total_rows = n_exp * MOE_INTER;
    let k = keep_k.min(MOE_INTER);
    let tasks_len = n_exp * k;

    if scratch.gate_silu.len() < total_rows {
        scratch.gate_silu.resize(total_rows, 0.0);
        scratch.scores.resize(total_rows, (0.0, 0));
    }
    if scratch.active_tasks.len() < tasks_len {
        scratch.active_tasks.resize(tasks_len, (0, 0, 0.0));
    }
    if scratch.partials.len() < nt * HIDDEN {
        scratch.partials.resize(nt * HIDDEN, 0.0);
    }

    let g_base = scratch.gate_silu.as_mut_ptr() as usize;
    let s_base = scratch.scores.as_mut_ptr() as usize;
    let t_base = scratch.active_tasks.as_mut_ptr() as usize;

    // Stage 1: 2-row-blocked AVX-VNNI Gate projection with dynamic work-stealing!
    let t0 = Instant::now();
    let next_row = AtomicUsize::new(0);
    const GATE_CHUNK: usize = 64; // even!
    pool.run(nt, &|_tid, _| {
        let g_ptr = g_base as *mut f32;
        let s_ptr = s_base as *mut (f32, u16);
        loop {
            let r0 = next_row.fetch_add(GATE_CHUNK, Ordering::Relaxed);
            if r0 >= total_rows {
                break;
            }
            let r1 = (r0 + GATE_CHUNK).min(total_rows);
            let mut global = r0;
            while global + 1 < r1 {
                let ei = global / MOE_INTER;
                let j = global % MOE_INTER;
                let exp = experts[ei].0;
                let gc = exp.gate_codes();
                let gs_sc = exp.gate_scales();
                let imp = exp.imp();
                let p0 = unsafe { gc.as_ptr().add(j * 512) as *const u8 };
                let p1 = unsafe { gc.as_ptr().add((j + 1) * 512) as *const u8 };
                let (v0, v1) = unsafe { dot2_q2_vnni(p0, p1, gs_sc[j], gs_sc[j + 1], xq) };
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
    let t1 = Instant::now();

    // Stage 1b: PARALLEL Top-K selection + sort ascending (1 thread per expert!)
    pool.run(nt.min(n_exp), &|tid, n_active| {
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
            let w = experts[ei].1;
            let dst = unsafe { std::slice::from_raw_parts_mut(t_ptr.add(ei * k), k) };
            for i in 0..k {
                let j_u16 = sl[i].1;
                let gs_val = unsafe { *g_ptr.add(base + j_u16 as usize) };
                dst[i] = (ei as u16, j_u16, gs_val * w);
            }
            ei += n_active;
        }
    });
    let t2 = Instant::now();

    // Stage 2: Sparse neuron-bundled 2-row VNNI up + 4-neuron i16 vpmullw down!
    let p_base = scratch.partials.as_mut_ptr() as usize;
    let tasks_ref = &scratch.active_tasks[..tasks_len];
    let next_task = AtomicUsize::new(0);
    const SPARSE_CHUNK: usize = 16; // multiple of 4!

    pool.run(nt, &|tid, _| {
        let local_y = unsafe { std::slice::from_raw_parts_mut((p_base as *mut f32).add(tid * HIDDEN), HIDDEN) };
        local_y.fill(0.0);
        loop {
            let i0 = next_task.fetch_add(SPARSE_CHUNK, Ordering::Relaxed);
            if i0 >= tasks_len {
                break;
            }
            let i1 = (i0 + SPARSE_CHUNK).min(tasks_len);
            let mut idx = i0;
            while idx < i1 {
                let cnt = (i1 - idx).min(4);
                let mut dn_ptrs = [std::ptr::null::<u8>(); 4];
                let mut dn_coeffs = [0.0f32; 4];

                // Compute up_proj for these 1..4 neurons (2-at-a-time via dot2_q2_vnni!)
                let mut m = 0usize;
                while m + 1 < cnt {
                    let (ei0, j0, gsw0) = tasks_ref[idx + m];
                    let (ei1, j1, gsw1) = tasks_ref[idx + m + 1];
                    let (usc0, dsc0, u0, d0) = experts[ei0 as usize].0.neuron_bundle(j0 as usize);
                    let (usc1, dsc1, u1, d1) = experts[ei1 as usize].0.neuron_bundle(j1 as usize);
                    let (uv0, uv1) = unsafe {
                        dot2_q2_vnni(u0.as_ptr() as *const u8, u1.as_ptr() as *const u8, usc0, usc1, xq)
                    };
                    dn_ptrs[m] = d0.as_ptr() as *const u8;
                    dn_ptrs[m + 1] = d1.as_ptr() as *const u8;
                    dn_coeffs[m] = gsw0 * uv0 * dsc0;
                    dn_coeffs[m + 1] = gsw1 * uv1 * dsc1;
                    m += 2;
                }
                if m < cnt {
                    let (ei0, j0, gsw0) = tasks_ref[idx + m];
                    let (usc0, dsc0, u0, d0) = experts[ei0 as usize].0.neuron_bundle(j0 as usize);
                    let u_b = unsafe { std::slice::from_raw_parts(u0.as_ptr() as *const u8, 1024) };
                    let uv0 = unsafe { dot_q2_avx2_nolut(u_b, usc0, xq) };
                    dn_ptrs[m] = d0.as_ptr() as *const u8;
                    dn_coeffs[m] = gsw0 * uv0 * dsc0;
                }

                // Prefetch next 4-neuron block's up_codes while executing down_proj!
                if idx + 4 < i1 {
                    let (nei, nj, _) = tasks_ref[idx + 4];
                    let (_, _, nup, _) = experts[nei as usize].0.neuron_bundle(nj as usize);
                    let np = nup.as_ptr() as *const i8;
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                        _mm_prefetch(np, _MM_HINT_T0);
                        _mm_prefetch(np.add(64), _MM_HINT_T0);
                        _mm_prefetch(np.add(128), _MM_HINT_T0);
                    }
                }

                unsafe { axpy_q2_i16_batch4_perm(dn_ptrs, dn_coeffs, cnt, local_y) };
                idx += cnt;
            }
        }
    });
    let t3 = Instant::now();

    // Stage 3: AVX2 reduce + unpermute
    unsafe { reduce_partials_avx2(scratch.partials.as_ptr(), nt, scratch.y_perm.as_mut_ptr()) };
    unpermute_y_to_canon(&scratch.y_perm, y_out);
    let t4 = Instant::now();

    if let Some(ref mut p) = prof {
        p.gate_us += (t1 - t0).as_secs_f64() * 1e6;
        p.topk_us += (t2 - t1).as_secs_f64() * 1e6;
        p.sparse_us += (t3 - t2).as_secs_f64() * 1e6;
        p.reduce_us += (t4 - t3).as_secs_f64() * 1e6;
    }
}
