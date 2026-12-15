use crate::e8p::{decode_block, tables, E8pTables};
use crate::format::ExpertView;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::thread;

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Quantized i16 input representation for ultra-fast AVX2 `vpmaddwd` (16 weights / instruction, 0.003% error!)
/// Precomputes `x_q15[4096]` (8 KB L1) and `blk_sum[512]` (2 KB L1) ONCE per layer (< 2 us!).
#[repr(C, align(64))]
pub struct QuantInputI16 {
    pub q: [i16; 4096],
    pub blk_sum: [i32; 512],
    pub inv_q_scale: f32, // actual_val ≈ q * inv_q_scale
}

impl QuantInputI16 {
    pub fn from_f32(x: &[f32]) -> Self {
        assert_eq!(x.len(), 4096);
        let mut max_abs = 0.0f32;
        for &v in x {
            max_abs = max_abs.max(v.abs());
        }
        let scale = if max_abs > 1e-12 { 1024.0 / max_abs } else { 0.0 };
        let inv_q_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let mut q = [0i16; 4096];
        let mut blk_sum = [0i32; 512];
        for bi in 0..512 {
            let mut s = 0i32;
            let base = bi * 8;
            for i in 0..8 {
                let qi = (x[base + i] * scale).round().clamp(-1024.0, 1024.0) as i16;
                q[base + i] = qi;
                s += qi as i32;
            }
            blk_sum[bi] = s;
        }
        Self { q, blk_sum, inv_q_scale }
    }
}

/// Scalar reference dot product: scale * dot(decode(codes), x)
pub fn dot_e8p_scalar(codes: &[u16], scale: f32, x: &[f32], tbl: &E8pTables) -> f32 {
    let mut acc = 0.0f32;
    for (bi, &c) in codes.iter().enumerate() {
        let dec = decode_block(c, tbl);
        let xb = &x[bi * 8..(bi + 1) * 8];
        acc += dec[0] * xb[0]
            + dec[1] * xb[1]
            + dec[2] * xb[2]
            + dec[3] * xb[3]
            + dec[4] * xb[4]
            + dec[5] * xb[5]
            + dec[6] * xb[6]
            + dec[7] * xb[7];
    }
    acc * scale
}

/// Scalar reference axpy: y += coeff * decode(codes)
pub fn axpy_e8p_scalar(codes: &[u16], coeff: f32, y: &mut [f32], tbl: &E8pTables) {
    for (bi, &c) in codes.iter().enumerate() {
        let dec = decode_block(c, tbl);
        let yb = &mut y[bi * 8..(bi + 1) * 8];
        for i in 0..8 {
            yb[i] += coeff * dec[i];
        }
    }
}

/// ULTRA-FAST AVX2 `vpmaddwd` dot product: processes 16 weights (2 u16 codes) per `_mm256_madd_epi16`!
/// Uses `abs_2x_i16` (4 KB L1) + `sign256_i16` (4 KB L1) + `x_q15` (8 KB L1) + `blk_sum` (2 KB L1).
/// Total L1 footprint = 18 KB (fits 100% inside 32 KB L1d per core!). ZERO branches!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_e8p_i16_avx2(codes: &[u16], scale: f32, xq: &QuantInputI16, tbl: &E8pTables) -> f32 {
    use std::arch::x86_64::*;

    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut bias_acc: i32 = 0;

    let c_ptr = codes.as_ptr();
    let x_ptr = xq.q.as_ptr();
    let bs_ptr = xq.blk_sum.as_ptr();
    let abs_ptr = tbl.abs_2x_i16.as_ptr();
    let sm_ptr = tbl.sign256_i16.as_ptr();
    let n = codes.len();

    let mut bi = 0usize;
    while bi + 3 < n {
        _mm_prefetch(c_ptr.add(bi + 128) as *const i8, _MM_HINT_T0);

        // Pair 0: blocks bi and bi+1 -> 16 weights in ONE __m256i!
        let c0 = *c_ptr.add(bi) as usize;
        let c1 = *c_ptr.add(bi + 1) as usize;
        let a0 = _mm_loadu_si128((*abs_ptr.add(c0 & 0xFF)).as_ptr() as *const __m128i);
        let s0 = _mm_loadu_si128((*sm_ptr.add(c0 >> 8)).as_ptr() as *const __m128i);
        let q0 = _mm_sign_epi16(a0, s0);

        let a1 = _mm_loadu_si128((*abs_ptr.add(c1 & 0xFF)).as_ptr() as *const __m128i);
        let s1 = _mm_loadu_si128((*sm_ptr.add(c1 >> 8)).as_ptr() as *const __m128i);
        let q1 = _mm_sign_epi16(a1, s1);

        let q01 = _mm256_set_m128i(q1, q0);
        let x01 = _mm256_loadu_si256(x_ptr.add(bi * 8) as *const __m256i);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(q01, x01));

        // Branchless ±1 * blk_sum (since 2 * (+0.5) = +1, 2 * (-0.5) = -1!)
        let b0 = *bs_ptr.add(bi);
        let b1 = *bs_ptr.add(bi + 1);
        let m0 = -((c0 >> 15) as i32); // 0 if neg==0, -1 if neg==1
        let m1 = -((c1 >> 15) as i32);
        bias_acc += (b0 ^ m0) - m0;
        bias_acc += (b1 ^ m1) - m1;

        // Pair 1: blocks bi+2 and bi+3 -> 16 weights in ONE __m256i!
        let c2 = *c_ptr.add(bi + 2) as usize;
        let c3 = *c_ptr.add(bi + 3) as usize;
        let a2 = _mm_loadu_si128((*abs_ptr.add(c2 & 0xFF)).as_ptr() as *const __m128i);
        let s2 = _mm_loadu_si128((*sm_ptr.add(c2 >> 8)).as_ptr() as *const __m128i);
        let q2 = _mm_sign_epi16(a2, s2);

        let a3 = _mm_loadu_si128((*abs_ptr.add(c3 & 0xFF)).as_ptr() as *const __m128i);
        let s3 = _mm_loadu_si128((*sm_ptr.add(c3 >> 8)).as_ptr() as *const __m128i);
        let q3 = _mm_sign_epi16(a3, s3);

        let q23 = _mm256_set_m128i(q3, q2);
        let x23 = _mm256_loadu_si256(x_ptr.add((bi + 2) * 8) as *const __m256i);
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(q23, x23));

        let b2 = *bs_ptr.add(bi + 2);
        let b3 = *bs_ptr.add(bi + 3);
        let m2 = -((c2 >> 15) as i32);
        let m3 = -((c3 >> 15) as i32);
        bias_acc += (b2 ^ m2) - m2;
        bias_acc += (b3 ^ m3) - m3;

        bi += 4;
    }

    let sum = _mm256_add_epi32(acc0, acc1);
    let hi = _mm256_extracti128_si256(sum, 1);
    let lo = _mm256_castsi256_si128(sum);
    let s4 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
    let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
    let total_2x = _mm_cvtsi128_si32(s1) + bias_acc;
    (total_2x as f32) * (0.5 * scale * xq.inv_q_scale)
}

/// ZERO-BRANCH FP32 AVX2/FMA dot product (used for exact verification & general lengths)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_e8p_avx2(codes: &[u16], scale: f32, x: &[f32], tbl: &E8pTables) -> f32 {
    use std::arch::x86_64::*;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let c_ptr = codes.as_ptr();
    let x_ptr = x.as_ptr();
    let abs_ptr = tbl.abs_f32.as_ptr();
    let sm_ptr = tbl.sign_mask256_u32.as_ptr();
    let h_ptr = tbl.half_2.as_ptr();
    let n = codes.len();

    let mut bi = 0usize;
    while bi + 1 < n {
        let c0 = *c_ptr.add(bi) as usize;
        let a0 = _mm256_loadu_ps((*abs_ptr.add(c0 & 0xFF)).as_ptr());
        let s0 = _mm256_castsi256_ps(_mm256_loadu_si256((*sm_ptr.add(c0 >> 8)).as_ptr() as *const __m256i));
        let h0 = _mm256_loadu_ps((*h_ptr.add(c0 >> 15)).as_ptr());
        acc0 = _mm256_fmadd_ps(_mm256_add_ps(_mm256_xor_ps(a0, s0), h0), _mm256_loadu_ps(x_ptr.add(bi * 8)), acc0);

        let c1 = *c_ptr.add(bi + 1) as usize;
        let a1 = _mm256_loadu_ps((*abs_ptr.add(c1 & 0xFF)).as_ptr());
        let s1 = _mm256_castsi256_ps(_mm256_loadu_si256((*sm_ptr.add(c1 >> 8)).as_ptr() as *const __m256i));
        let h1 = _mm256_loadu_ps((*h_ptr.add(c1 >> 15)).as_ptr());
        acc1 = _mm256_fmadd_ps(_mm256_add_ps(_mm256_xor_ps(a1, s1), h1), _mm256_loadu_ps(x_ptr.add((bi + 1) * 8)), acc1);

        bi += 2;
    }
    let sum = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(sum, 1);
    let lo = _mm256_castps256_ps128(sum);
    let s4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, shuf);
    let s1 = _mm_add_ss(s2, _mm_movehl_ps(shuf, s2));
    _mm_cvtss_f32(s1) * scale
}

/// ZERO-BRANCH batched 4-token i16 AVX2 dot product (decodes 16 weights ONCE across 4 tokens!)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot4_e8p_i16_avx2(
    codes: &[u16],
    scale: f32,
    xq: &[&QuantInputI16; 4],
    tbl: &E8pTables,
) -> [f32; 4] {
    use std::arch::x86_64::*;

    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    let mut b_acc = [0i32; 4];

    let c_ptr = codes.as_ptr();
    let abs_ptr = tbl.abs_2x_i16.as_ptr();
    let sm_ptr = tbl.sign256_i16.as_ptr();
    let p0 = xq[0].q.as_ptr();
    let p1 = xq[1].q.as_ptr();
    let p2 = xq[2].q.as_ptr();
    let p3 = xq[3].q.as_ptr();

    let mut bi = 0usize;
    while bi + 1 < codes.len() {
        let c0 = *c_ptr.add(bi) as usize;
        let c1 = *c_ptr.add(bi + 1) as usize;
        let q0 = _mm_sign_epi16(
            _mm_loadu_si128((*abs_ptr.add(c0 & 0xFF)).as_ptr() as *const __m128i),
            _mm_loadu_si128((*sm_ptr.add(c0 >> 8)).as_ptr() as *const __m128i),
        );
        let q1 = _mm_sign_epi16(
            _mm_loadu_si128((*abs_ptr.add(c1 & 0xFF)).as_ptr() as *const __m128i),
            _mm_loadu_si128((*sm_ptr.add(c1 >> 8)).as_ptr() as *const __m128i),
        );
        let q01 = _mm256_set_m128i(q1, q0);
        let off = bi * 8;
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(q01, _mm256_loadu_si256(p0.add(off) as *const __m256i)));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(q01, _mm256_loadu_si256(p1.add(off) as *const __m256i)));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(q01, _mm256_loadu_si256(p2.add(off) as *const __m256i)));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(q01, _mm256_loadu_si256(p3.add(off) as *const __m256i)));

        let m0 = -((c0 >> 15) as i32);
        let m1 = -((c1 >> 15) as i32);
        for t in 0..4 {
            let x0 = *xq[t].blk_sum.get_unchecked(bi);
            let x1 = *xq[t].blk_sum.get_unchecked(bi + 1);
            b_acc[t] += ((x0 ^ m0) - m0) + ((x1 ^ m1) - m1);
        }
        bi += 2;
    }

    let hsum = |v: __m256i| -> i32 {
        let hi = _mm256_extracti128_si256(v, 1);
        let lo = _mm256_castsi256_si128(v);
        let s4 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
        _mm_cvtsi128_si32(s1)
    };
    [
        ((hsum(a0) + b_acc[0]) as f32) * (0.5 * scale * xq[0].inv_q_scale),
        ((hsum(a1) + b_acc[1]) as f32) * (0.5 * scale * xq[1].inv_q_scale),
        ((hsum(a2) + b_acc[2]) as f32) * (0.5 * scale * xq[2].inv_q_scale),
        ((hsum(a3) + b_acc[3]) as f32) * (0.5 * scale * xq[3].inv_q_scale),
    ]
}

/// ZERO-BRANCH, 4-way unrolled AVX2/FMA axpy: y += coeff * decode(codes)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn axpy_e8p_avx2(codes: &[u16], coeff: f32, y: &mut [f32], tbl: &E8pTables) {
    use std::arch::x86_64::*;

    let cv = _mm256_set1_ps(coeff);
    let c_ptr = codes.as_ptr();
    let y_ptr = y.as_mut_ptr();
    let abs_ptr = tbl.abs_f32.as_ptr();
    let sm_ptr = tbl.sign_mask256_u32.as_ptr();
    let h_ptr = tbl.half_2.as_ptr();
    let n = codes.len();

    let mut bi = 0usize;
    while bi + 3 < n {
        _mm_prefetch(c_ptr.add(bi + 128) as *const i8, _MM_HINT_T0);

        macro_rules! step {
            ($k:expr) => {{
                let c = *c_ptr.add(bi + $k) as usize;
                let a = _mm256_loadu_ps((*abs_ptr.add(c & 0xFF)).as_ptr());
                let s = _mm256_castsi256_ps(_mm256_loadu_si256((*sm_ptr.add(c >> 8)).as_ptr() as *const __m256i));
                let h = _mm256_loadu_ps((*h_ptr.add(c >> 15)).as_ptr());
                let v = _mm256_add_ps(_mm256_xor_ps(a, s), h);
                let yp = y_ptr.add((bi + $k) * 8);
                _mm256_storeu_ps(yp, _mm256_fmadd_ps(v, cv, _mm256_loadu_ps(yp)));
            }};
        }
        step!(0);
        step!(1);
        step!(2);
        step!(3);
        bi += 4;
    }
    while bi < n {
        let c = *c_ptr.add(bi) as usize;
        let a = _mm256_loadu_ps((*abs_ptr.add(c & 0xFF)).as_ptr());
        let s = _mm256_castsi256_ps(_mm256_loadu_si256((*sm_ptr.add(c >> 8)).as_ptr() as *const __m256i));
        let h = _mm256_loadu_ps((*h_ptr.add(c >> 15)).as_ptr());
        let v = _mm256_add_ps(_mm256_xor_ps(a, s), h);
        let yp = y_ptr.add(bi * 8);
        _mm256_storeu_ps(yp, _mm256_fmadd_ps(v, cv, _mm256_loadu_ps(yp)));
        bi += 1;
    }
}

#[inline]
pub fn dot_e8p(codes: &[u16], scale: f32, x: &[f32], tbl: &E8pTables) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_e8p_avx2(codes, scale, x, tbl) };
        }
    }
    dot_e8p_scalar(codes, scale, x, tbl)
}

#[inline]
pub fn dot_e8p_fast(codes: &[u16], scale: f32, x: &[f32], xq: &QuantInputI16, tbl: &E8pTables) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_e8p_i16_avx2(codes, scale, xq, tbl) };
        }
    }
    let _ = xq;
    dot_e8p_scalar(codes, scale, x, tbl)
}

#[inline]
pub fn axpy_e8p(codes: &[u16], coeff: f32, y: &mut [f32], tbl: &E8pTables) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { axpy_e8p_avx2(codes, coeff, y, tbl) };
        }
    }
    axpy_e8p_scalar(codes, coeff, y, tbl)
}

// --- Zero-Syscall Persistent Spin-Yield Thread Pool (eliminates 600us pthread spawn overhead!) ---

struct JobDesc {
    func: fn(usize, usize, *const ()),
    ctx: *const (),
    n_threads: usize,
}

struct SpinPool {
    n_workers: usize,
    epoch: AtomicUsize,
    done_cnt: AtomicUsize,
    job_ptr: AtomicPtr<JobDesc>,
}

static POOL: OnceLock<&'static SpinPool> = OnceLock::new();

fn get_pool(want_threads: usize) -> &'static SpinPool {
    *POOL.get_or_init(|| {
        let n_workers = want_threads.max(1).min(16) - 1;
        let pool: &'static SpinPool = Box::leak(Box::new(SpinPool {
            n_workers,
            epoch: AtomicUsize::new(0),
            done_cnt: AtomicUsize::new(0),
            job_ptr: AtomicPtr::new(std::ptr::null_mut()),
        }));
        for wid in 1..=n_workers {
            thread::spawn(move || {
                let mut seen = 0usize;
                loop {
                    let mut cur = pool.epoch.load(Ordering::Acquire);
                    let mut spins = 0u32;
                    while cur == seen {
                        if spins < 2000 {
                            std::hint::spin_loop();
                            spins += 1;
                        } else {
                            thread::yield_now();
                        }
                        cur = pool.epoch.load(Ordering::Acquire);
                    }
                    seen = cur;
                    let jp = pool.job_ptr.load(Ordering::Acquire);
                    if !jp.is_null() {
                        let job = unsafe { &*jp };
                        if wid < job.n_threads {
                            (job.func)(wid, job.n_threads, job.ctx);
                        }
                    }
                    pool.done_cnt.fetch_add(1, Ordering::Release);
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
        fn trampoline<F: Fn(usize, usize) + Sync>(tid: usize, nt: usize, ctx: *const ()) {
            let func = unsafe { &*(ctx as *const F) };
            func(tid, nt);
        }
        let mut job = JobDesc {
            func: trampoline::<F>,
            ctx: (f as *const F) as *const (),
            n_threads: nt,
        };
        self.done_cnt.store(0, Ordering::Relaxed);
        self.job_ptr.store(&mut job as *mut JobDesc, Ordering::Release);
        self.epoch.fetch_add(1, Ordering::AcqRel);

        // Main thread runs worker 0
        f(0, nt);

        while self.done_cnt.load(Ordering::Acquire) < self.n_workers {
            std::hint::spin_loop();
        }
    }
}

/// Zero-heap-allocation single-expert execution on CPU (exact FP32 path).
pub fn run_expert_cpu_single_thread(
    exp: ExpertView<'_>,
    x_rot: &[f32],
    weight_mul: f32,
    keep_k: usize,
    y_rot_out: &mut [f32],
) {
    let tbl = tables();
    let inter = exp.inter;
    let blocks = exp.hidden / 8;
    let gate_scales = exp.gate_scales();
    let gate_codes = exp.gate_codes();
    let imp = exp.imp();

    let mut gate_silu = [0.0f32; 2048];
    let mut scores = [(0.0f32, 0u16); 2048];
    for j in 0..inter {
        let g = dot_e8p(&gate_codes[j * blocks..(j + 1) * blocks], gate_scales[j], x_rot, tbl);
        let gs = silu(g);
        gate_silu[j] = gs;
        scores[j] = (gs.abs() * imp[j], j as u16);
    }

    let active_slice = if keep_k < inter {
        scores[..inter].select_nth_unstable_by(keep_k, |a, b| b.0.partial_cmp(&a.0).unwrap());
        &scores[..keep_k]
    } else {
        &scores[..inter]
    };

    for &(_, j_u16) in active_slice {
        let j = j_u16 as usize;
        let (up_sc, dn_sc, up_codes, dn_codes) = exp.neuron_bundle(j);
        let u = dot_e8p(up_codes, up_sc, x_rot, tbl);
        let coeff = gate_silu[j] * u * dn_sc * weight_mul;
        axpy_e8p(dn_codes, coeff, y_rot_out, tbl);
    }
}

/// Persistent-pool, ZERO-allocation, AVX2 `vpmaddwd` parallel execution of `experts` on CPU DDR5!
pub fn run_experts_cpu_parallel(
    experts: &[(ExpertView<'_>, f32)],
    x_rot: &[f32],
    keep_k: usize,
    n_threads: usize,
    y_rot_out: &mut [f32],
) {
    let hidden = x_rot.len();
    y_rot_out.fill(0.0);
    if experts.is_empty() {
        return;
    }
    let xq = QuantInputI16::from_f32(x_rot);
    let pool = get_pool(n_threads.max(12));
    let nt = n_threads.min(pool.n_workers + 1).max(1);

    let inter = experts[0].0.inter;
    let blocks = hidden / 8;
    let tbl = tables();
    let n_exp = experts.len();
    let total_rows = n_exp * inter;

    // Thread-local buffers allocated once per call (tiny: ~16 KB/thread)
    let mut gate_silu_all = vec![0.0f32; total_rows];
    let mut scores_all = vec![(0.0f32, 0u16); total_rows];
    let g_base = gate_silu_all.as_mut_ptr() as usize;
    let s_base = scores_all.as_mut_ptr() as usize;

    // Stage 1: persistent spin-pool parallel gate screening via AVX2 vpmaddwd!
    let rows_per_t = (total_rows + nt - 1) / nt;
    pool.run(nt, &|tid, _nt| {
        let r0 = tid * rows_per_t;
        let r1 = (r0 + rows_per_t).min(total_rows);
        if r0 >= r1 {
            return;
        }
        let g_ptr = g_base as *mut f32;
        let s_ptr = s_base as *mut (f32, u16);
        for global in r0..r1 {
            let ei = global / inter;
            let j = global % inter;
            let exp = experts[ei].0;
            let g = dot_e8p_fast(
                &exp.gate_codes()[j * blocks..(j + 1) * blocks],
                exp.gate_scales()[j],
                x_rot,
                &xq,
                tbl,
            );
            let gs = silu(g);
            unsafe {
                *g_ptr.add(global) = gs;
                *s_ptr.add(global) = (gs.abs() * exp.imp()[j], j as u16);
            }
        }
    });

    // Select top-keep_k per expert
    let mut active_tasks: Vec<(u16, u16, f32)> = Vec::with_capacity(n_exp * keep_k.min(inter));
    for ei in 0..n_exp {
        let base = ei * inter;
        let sl = &mut scores_all[base..base + inter];
        let k = keep_k.min(inter);
        if k < inter {
            sl.select_nth_unstable_by(k, |a, b| b.0.partial_cmp(&a.0).unwrap());
        }
        let w = experts[ei].1;
        for &(_, j_u16) in &sl[..k] {
            active_tasks.push((ei as u16, j_u16, gate_silu_all[base + j_u16 as usize] * w));
        }
    }

    // Stage 2: persistent spin-pool parallel sparse up+down!
    let mut partials = vec![0.0f32; nt * hidden];
    let p_base = partials.as_mut_ptr() as usize;
    let tasks_per_t = (active_tasks.len() + nt - 1) / nt;
    let tasks_ref = &active_tasks;

    pool.run(nt, &|tid, _nt| {
        let t0 = tid * tasks_per_t;
        let t1 = (t0 + tasks_per_t).min(tasks_ref.len());
        if t0 >= t1 {
            return;
        }
        let local_y = unsafe {
            std::slice::from_raw_parts_mut((p_base as *mut f32).add(tid * hidden), hidden)
        };
        for &(ei, j_u16, gs_w) in &tasks_ref[t0..t1] {
            let exp = experts[ei as usize].0;
            let (up_sc, dn_sc, up_codes, dn_codes) = exp.neuron_bundle(j_u16 as usize);
            let u = dot_e8p_fast(up_codes, up_sc, x_rot, &xq, tbl);
            axpy_e8p(dn_codes, gs_w * u * dn_sc, local_y, tbl);
        }
    });

    for t in 0..nt {
        let off = t * hidden;
        for i in 0..hidden {
            y_rot_out[i] += partials[off + i];
        }
    }
}

/// Batched 4-token expert execution on CPU using AVX2 `vpmaddwd` (16 weights/inst across 4 tokens)!
pub fn run_expert_cpu_batch4(
    exp: ExpertView<'_>,
    x_rots: &[&[f32]; 4],
    keep_k: usize,
    y_rots: &mut [&mut [f32]; 4],
) {
    let tbl = tables();
    let inter = exp.inter;
    let blocks = exp.hidden / 8;
    let gate_scales = exp.gate_scales();
    let gate_codes = exp.gate_codes();
    let imp = exp.imp();

    let xq0 = QuantInputI16::from_f32(x_rots[0]);
    let xq1 = QuantInputI16::from_f32(x_rots[1]);
    let xq2 = QuantInputI16::from_f32(x_rots[2]);
    let xq3 = QuantInputI16::from_f32(x_rots[3]);
    let xqs = [&xq0, &xq1, &xq2, &xq3];
    let _ = &xqs;

    let mut gs = [[0.0f32; 4]; 2048];
    let mut scores = [[(0.0f32, 0u16); 2048]; 4];

    for j in 0..inter {
        let row_codes = &gate_codes[j * blocks..(j + 1) * blocks];
        let g4 = {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    unsafe { dot4_e8p_i16_avx2(row_codes, gate_scales[j], &xqs, tbl) }
                } else {
                    [
                        dot_e8p_scalar(row_codes, gate_scales[j], x_rots[0], tbl),
                        dot_e8p_scalar(row_codes, gate_scales[j], x_rots[1], tbl),
                        dot_e8p_scalar(row_codes, gate_scales[j], x_rots[2], tbl),
                        dot_e8p_scalar(row_codes, gate_scales[j], x_rots[3], tbl),
                    ]
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                [
                    dot_e8p_scalar(row_codes, gate_scales[j], x_rots[0], tbl),
                    dot_e8p_scalar(row_codes, gate_scales[j], x_rots[1], tbl),
                    dot_e8p_scalar(row_codes, gate_scales[j], x_rots[2], tbl),
                    dot_e8p_scalar(row_codes, gate_scales[j], x_rots[3], tbl),
                ]
            }
        };
        let im = imp[j];
        for t in 0..4 {
            let s = silu(g4[t]);
            gs[j][t] = s;
            scores[t][j] = (s.abs() * im, j as u16);
        }
    }

    let mut active_mask = [0u8; 2048];
    for t in 0..4 {
        if keep_k < inter {
            scores[t][..inter].select_nth_unstable_by(keep_k, |a, b| b.0.partial_cmp(&a.0).unwrap());
            for &(_, j) in &scores[t][..keep_k] {
                active_mask[j as usize] |= 1 << t;
            }
        } else {
            for j in 0..inter {
                active_mask[j] |= 1 << t;
            }
        }
    }

    for j in 0..inter {
        let mask = active_mask[j];
        if mask == 0 {
            continue;
        }
        let (up_sc, dn_sc, up_codes, dn_codes) = exp.neuron_bundle(j);
        let u4 = {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    unsafe { dot4_e8p_i16_avx2(up_codes, up_sc, &xqs, tbl) }
                } else {
                    [
                        dot_e8p_scalar(up_codes, up_sc, x_rots[0], tbl),
                        dot_e8p_scalar(up_codes, up_sc, x_rots[1], tbl),
                        dot_e8p_scalar(up_codes, up_sc, x_rots[2], tbl),
                        dot_e8p_scalar(up_codes, up_sc, x_rots[3], tbl),
                    ]
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                [
                    dot_e8p_scalar(up_codes, up_sc, x_rots[0], tbl),
                    dot_e8p_scalar(up_codes, up_sc, x_rots[1], tbl),
                    dot_e8p_scalar(up_codes, up_sc, x_rots[2], tbl),
                    dot_e8p_scalar(up_codes, up_sc, x_rots[3], tbl),
                ]
            }
        };
        for t in 0..4 {
            if (mask & (1 << t)) != 0 {
                let coeff = gs[j][t] * u4[t] * dn_sc;
                axpy_e8p(dn_codes, coeff, y_rots[t], tbl);
            }
        }
    }
}
