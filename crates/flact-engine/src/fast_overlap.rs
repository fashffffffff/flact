//! Pipeline Overlap, Parallel WHT+Quant, Pinned Async DMA, and Online Coding Hotmap Optimizer.
//!
//! Eliminates the three remaining latency bottlenecks between `flact-run` v1 (`14.3–15.1 tok/s`)
//! and peak hardware throughput (`25–30+ tok/s` on RTX 4060 + DDR5 AVX-VNNI + NVMe `O_DIRECT`):
//!
//! 1. **[`FastWhtQuantizer`]**:
//!    - Precomputes `[u16; 4096]` permutation tables (`cpu_slot_to_canon`, `cpu_q4_slot_to_canon`) once at startup.
//!    - Executes register-fused `rwht_vec` + symmetric `i8` quantization + `x_p23`/`x_q4` pre-permutation
//!      in parallel across `batch` (`1..=4`) threads on [`CpuSpinPool`] with **zero per-layer heap allocations**.
//!    - Executes fused `inv_rwht_vec` + residual add (`sh_out + moe_out`) in parallel across `batch` threads.
//!    - Bit-for-bit identical to serial `flact_core::wht::{rwht_vec, inv_rwht_vec}` + `QuantInputBatch::from_canonical_i8`.
//!
//! 2. **[`PinnedHostBuf<T>`] + [`CudaStreamPair`] + [`OverlappedLayerPipeline`]**:
//!    - Page-locked pinned host DMA memory (`cudaHostAlloc` under `#[cfg(flact_cuda)]`, portable `Vec<T>`
//!      fallback on non-CUDA hosts).
//!    - Dual non-blocking CUDA streams (`bb_stream`, `moe_stream` created with `cudaStreamNonBlocking`)
//!      and low-overhead events (`ev_router_ready`, `ev_d2h_ready`, `ev_shared_done`, `ev_moe_prep`, `ev_moe_done`)
//!      so `bb_stream` NEVER implicitly serializes against legacy default stream 0 (`flact_gpu_run_q4_experts`).
//!    - Keeps the 4-stream `x4` hidden state (`[batch, 16384]`) **100% GPU-resident across layers**,
//!      submits NVMe `O_DIRECT` cold reads immediately upon `ev_d2h_ready` (even BEFORE WHT!), and overlaps
//!      `Shared Expert Q4 (bb_stream)` || `VRAM Q4 MoE (moe_stream)` || `RAM Q4/Q3/Q2 (CpuSpinPool)` || `NVMe O_DIRECT`.
//!
//! 3. **[`LiveCodingHotmap`]**:
//!    - Lock-free atomic LFU + routing-mass + LRU recorder tracking real router activations across sessions.
//!    - Exports exact JSON compatible with BOTH `flact_compile::backbone_compile::CodingHotmap::load`
//!      AND `scripts/stream_compile_glm53.py --coding-hotmap`.
//!    - Computes concrete per-layer promotion/demotion diffs (`compute_promotion_plan`) so after 1–2 coding
//!      prompts the hottest coding experts automatically move into `VRAM Q4` / `RAM Q3` / `RAM Q2`.

use crate::coding_profile::{CodingAllocationSummary, ExpertTier};
use crate::mhc::HC_DIM;
use crate::tier_dispatcher::{
    run_q2_cpu_masked_add, run_q3_cpu_masked_add, run_q4_cpu_masked_add, CpuQ4Expert, CpuRamExpert,
    CpuScratch, CpuSpinPool, DispatchedExpert, LayerDispatchStats, LayerResidency, ModelResidency,
    QuantInputBatch, TierDispatcher, HIDDEN, MAX_BATCH, NUM_EXPERTS,
};
use flact_compile::backbone_compile::{CodingHotmap, LayerCodingTiers};
use flact_core::format_v2::{ExpertBase2View, ExpertLsb1View};
use flact_core::q23::cpu_slot_to_canon;
use flact_core::q4::cpu_q4_slot_to_canon;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::fs;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[cfg(flact_cuda)]
use crate::gpu::ffi::*;
#[cfg(flact_cuda)]
use crate::mla::{MLA_HEADS, MLA_HEAD_DIM, MLA_KV_LORA, MLA_Q_LORA};

/// GLM-5.3-Flash Top-K routed experts per token.
pub const ROUTER_TOP_K: usize = 8;
/// GLM-5.3-Flash RMSNorm epsilon (`1e-5`).
pub const RMS_EPS: f32 = 1e-5;
/// GLM-5.3-Flash mHC Sinkhorn epsilon (`1e-6`).
pub const HC_EPS: f32 = 1e-6;
/// GLM-5.3-Flash router scaling factor (`2.5`).
pub const ROUTED_SCALING: f32 = 2.5;
/// GLM-5.3-Flash KDA projection width (`64 * 128`).
pub const KDA_PROJ: usize = 8192;
/// GLM-5.3-Flash KDA head count.
pub const KDA_HEADS: usize = 64;

const WHT_SCALE_4096: f32 = 1.0 / 64.0; // exact 1.0 / sqrt(4096.0)
const INVALID_SLOT: u32 = u32::MAX;
const WEIGHT_FP_SCALE: f64 = 1_000_000.0;

#[cfg(flact_cuda)]
mod cuda_sys {
    use std::ffi::c_void;

    pub const CUDA_H2D: i32 = 1;
    pub const CUDA_D2H: i32 = 2;
    pub const CUDA_HOST_ALLOC_DEFAULT: u32 = 0;
    pub const CUDA_STREAM_NON_BLOCKING: u32 = 1;
    pub const CUDA_EVENT_DISABLE_TIMING: u32 = 2;
    pub const CUDA_ERROR_NOT_READY: i32 = 600;

    extern "C" {
        pub fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
        pub fn cudaFree(dev_ptr: *mut c_void) -> i32;
        pub fn cudaHostAlloc(p_host: *mut *mut c_void, size: usize, flags: u32) -> i32;
        pub fn cudaFreeHost(ptr: *mut c_void) -> i32;
        pub fn cudaMemcpyAsync(
            dst: *mut c_void,
            src: *const c_void,
            count: usize,
            kind: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn cudaMemset(dev_ptr: *mut c_void, val: i32, count: usize) -> i32;
        pub fn cudaMemsetAsync(
            dev_ptr: *mut c_void,
            val: i32,
            count: usize,
            stream: *mut c_void,
        ) -> i32;
        pub fn cudaStreamCreateWithFlags(p_stream: *mut *mut c_void, flags: u32) -> i32;
        pub fn cudaStreamDestroy(stream: *mut c_void) -> i32;
        pub fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
        pub fn cudaStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: u32) -> i32;
        pub fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: u32) -> i32;
        pub fn cudaEventDestroy(event: *mut c_void) -> i32;
        pub fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> i32;
        pub fn cudaEventSynchronize(event: *mut c_void) -> i32;
        pub fn cudaEventQuery(event: *mut c_void) -> i32;
    }

    #[inline]
    pub fn ck(code: i32, ctx: &str) -> Result<(), String> {
        if code == 0 {
            Ok(())
        } else {
            Err(format!("CUDA error in {ctx}: code={code}"))
        }
    }
}

/// Allocate a zero-initialized 64-byte-aligned [`QuantInputBatch`] on the heap once at startup
/// so callers avoid placing a 32 KiB struct on the stack inside hot loops.
pub fn new_quant_input_batch() -> Box<QuantInputBatch> {
    Box::new(QuantInputBatch {
        x_p23: [[0i8; HIDDEN]; MAX_BATCH],
        x_q4: [[0i8; HIDDEN]; MAX_BATCH],
        sum_x: [0i32; MAX_BATCH],
        inv_sc: [0.0f32; MAX_BATCH],
        batch: 0,
    })
}

// =========================================================================
// 1. FastWhtQuantizer (Parallel Register-Fused WHT + Precomputed Permute)
// =========================================================================

/// Zero-allocation, parallel WHT + symmetric INT8 quantizer + AVX-VNNI pre-permuter.
///
/// Precomputes both `[u16; 4096]` permutation LUTs (`cpu_slot_to_canon`, `cpu_q4_slot_to_canon`)
/// once at startup and executes across `batch` (`1..=4`) threads via [`CpuSpinPool`].
/// Every floating-point butterfly matches `flact_core::wht::{rwht_vec, inv_rwht_vec}` bit-for-bit.
pub struct FastWhtQuantizer {
    p23_to_canon: Box<[u16; HIDDEN]>,
    q4_to_canon: Box<[u16; HIDDEN]>,
}

/// Register-fused forward randomized WHT for `HIDDEN = 4096`.
///
/// Fuses sign multiplication with stages `h = 1, 2, 4` in registers (eliminating 3 full L1 passes),
/// auto-vectorizes stages `h = 8..=1024` via disjoint `split_at_mut`, and fuses stage `h = 2048`
/// with `* (1.0 / 64.0)` and `max_abs` reduction. Produces IEEE-754 bit-exact output matching
/// `flact_core::wht::rwht_vec`.
#[inline]
fn fast_rwht_4096_with_max(src: &[f32], signs_in: &[f32], dst: &mut [f32]) -> f32 {
    debug_assert_eq!(src.len(), HIDDEN);
    debug_assert_eq!(signs_in.len(), HIDDEN);
    debug_assert_eq!(dst.len(), HIDDEN);

    // Stages h = 1, 2, 4 fused with sign multiply on 8-element blocks in registers.
    let mut i = 0usize;
    while i < HIDDEN {
        let x0 = src[i] * signs_in[i];
        let x1 = src[i + 1] * signs_in[i + 1];
        let x2 = src[i + 2] * signs_in[i + 2];
        let x3 = src[i + 3] * signs_in[i + 3];
        let x4 = src[i + 4] * signs_in[i + 4];
        let x5 = src[i + 5] * signs_in[i + 5];
        let x6 = src[i + 6] * signs_in[i + 6];
        let x7 = src[i + 7] * signs_in[i + 7];

        // h = 1
        let a0 = x0 + x1;
        let a1 = x0 - x1;
        let a2 = x2 + x3;
        let a3 = x2 - x3;
        let a4 = x4 + x5;
        let a5 = x4 - x5;
        let a6 = x6 + x7;
        let a7 = x6 - x7;

        // h = 2
        let b0 = a0 + a2;
        let b2 = a0 - a2;
        let b1 = a1 + a3;
        let b3 = a1 - a3;
        let b4 = a4 + a6;
        let b6 = a4 - a6;
        let b5 = a5 + a7;
        let b7 = a5 - a7;

        // h = 4
        dst[i] = b0 + b4;
        dst[i + 1] = b1 + b5;
        dst[i + 2] = b2 + b6;
        dst[i + 3] = b3 + b7;
        dst[i + 4] = b0 - b4;
        dst[i + 5] = b1 - b5;
        dst[i + 6] = b2 - b6;
        dst[i + 7] = b3 - b7;

        i += 8;
    }

    // Stages h = 8, 16, 32, 64, 128, 256, 512, 1024 (auto-vectorized AVX2/NEON).
    let mut h = 8usize;
    while h < 2048 {
        let step = h << 1;
        for chunk in dst.chunks_exact_mut(step) {
            let (lo, hi) = chunk.split_at_mut(h);
            for j in 0..h {
                let u = lo[j];
                let v = hi[j];
                lo[j] = u + v;
                hi[j] = u - v;
            }
        }
        h = step;
    }

    // Final stage h = 2048 fused with exact 1/sqrt(4096) scaling and max_abs scan.
    let (lo, hi) = dst.split_at_mut(2048);
    let mut max_abs = 0.0f32;
    for j in 0..2048 {
        let u = lo[j];
        let v = hi[j];
        let p = (u + v) * WHT_SCALE_4096;
        let q = (u - v) * WHT_SCALE_4096;
        lo[j] = p;
        hi[j] = q;
        max_abs = max_abs.max(p.abs()).max(q.abs());
    }
    max_abs
}

/// Register-fused inverse randomized WHT for `HIDDEN = 4096` with optional fused residual add.
///
/// Matches `flact_core::wht::inv_rwht_vec` (plus optional `residual[d] + out[d]`) bit-for-bit.
#[inline]
fn fast_inv_rwht_4096(src: &[f32], signs_out: &[f32], residual: Option<&[f32]>, dst: &mut [f32]) {
    debug_assert_eq!(src.len(), HIDDEN);
    debug_assert_eq!(signs_out.len(), HIDDEN);
    debug_assert_eq!(dst.len(), HIDDEN);

    // Stages h = 1, 2, 4 in registers directly from `src`.
    let mut i = 0usize;
    while i < HIDDEN {
        let x0 = src[i];
        let x1 = src[i + 1];
        let x2 = src[i + 2];
        let x3 = src[i + 3];
        let x4 = src[i + 4];
        let x5 = src[i + 5];
        let x6 = src[i + 6];
        let x7 = src[i + 7];

        // h = 1
        let a0 = x0 + x1;
        let a1 = x0 - x1;
        let a2 = x2 + x3;
        let a3 = x2 - x3;
        let a4 = x4 + x5;
        let a5 = x4 - x5;
        let a6 = x6 + x7;
        let a7 = x6 - x7;

        // h = 2
        let b0 = a0 + a2;
        let b2 = a0 - a2;
        let b1 = a1 + a3;
        let b3 = a1 - a3;
        let b4 = a4 + a6;
        let b6 = a4 - a6;
        let b5 = a5 + a7;
        let b7 = a5 - a7;

        // h = 4
        dst[i] = b0 + b4;
        dst[i + 1] = b1 + b5;
        dst[i + 2] = b2 + b6;
        dst[i + 3] = b3 + b7;
        dst[i + 4] = b0 - b4;
        dst[i + 5] = b1 - b5;
        dst[i + 6] = b2 - b6;
        dst[i + 7] = b3 - b7;

        i += 8;
    }

    // Stages h = 8..=1024
    let mut h = 8usize;
    while h < 2048 {
        let step = h << 1;
        for chunk in dst.chunks_exact_mut(step) {
            let (lo, hi) = chunk.split_at_mut(h);
            for j in 0..h {
                let u = lo[j];
                let v = hi[j];
                lo[j] = u + v;
                hi[j] = u - v;
            }
        }
        h = step;
    }

    // Final stage h = 2048 fused with `* WHT_SCALE_4096 * signs_out` and optional residual add.
    let (lo, hi) = dst.split_at_mut(2048);
    let (s_lo, s_hi) = signs_out.split_at(2048);
    if let Some(res) = residual {
        debug_assert_eq!(res.len(), HIDDEN);
        let (r_lo, r_hi) = res.split_at(2048);
        for j in 0..2048 {
            let u = lo[j];
            let v = hi[j];
            lo[j] = r_lo[j] + ((u + v) * WHT_SCALE_4096) * s_lo[j];
            hi[j] = r_hi[j] + ((u - v) * WHT_SCALE_4096) * s_hi[j];
        }
    } else {
        for j in 0..2048 {
            let u = lo[j];
            let v = hi[j];
            lo[j] = ((u + v) * WHT_SCALE_4096) * s_lo[j];
            hi[j] = ((u - v) * WHT_SCALE_4096) * s_hi[j];
        }
    }
}

/// Apply precomputed `p23` and `q4` permutation tables to canonical `i8[4096]`, writing directly
/// into `x_p23_out` and `x_q4_out` with 4x unrolling and zero bounds checks.
#[inline]
fn permute_token_from_lut(
    canon: &[i8; HIDDEN],
    p23_lut: &[u16; HIDDEN],
    q4_lut: &[u16; HIDDEN],
    x_p23_out: &mut [i8; HIDDEN],
    x_q4_out: &mut [i8; HIDDEN],
) {
    // Safety: Every LUT entry is `< HIDDEN` (4096), validated once at construction time.
    let mut pos = 0usize;
    while pos < HIDDEN {
        unsafe {
            let p0 = *p23_lut.get_unchecked(pos) as usize;
            let p1 = *p23_lut.get_unchecked(pos + 1) as usize;
            let p2 = *p23_lut.get_unchecked(pos + 2) as usize;
            let p3 = *p23_lut.get_unchecked(pos + 3) as usize;
            *x_p23_out.get_unchecked_mut(pos) = *canon.get_unchecked(p0);
            *x_p23_out.get_unchecked_mut(pos + 1) = *canon.get_unchecked(p1);
            *x_p23_out.get_unchecked_mut(pos + 2) = *canon.get_unchecked(p2);
            *x_p23_out.get_unchecked_mut(pos + 3) = *canon.get_unchecked(p3);

            let q0 = *q4_lut.get_unchecked(pos) as usize;
            let q1 = *q4_lut.get_unchecked(pos + 1) as usize;
            let q2 = *q4_lut.get_unchecked(pos + 2) as usize;
            let q3 = *q4_lut.get_unchecked(pos + 3) as usize;
            *x_q4_out.get_unchecked_mut(pos) = *canon.get_unchecked(q0);
            *x_q4_out.get_unchecked_mut(pos + 1) = *canon.get_unchecked(q1);
            *x_q4_out.get_unchecked_mut(pos + 2) = *canon.get_unchecked(q2);
            *x_q4_out.get_unchecked_mut(pos + 3) = *canon.get_unchecked(q3);
        }
        pos += 4;
    }
}

/// Quantize a single rotated `f32[4096]` token into symmetric `i8[4096]` + `(inv_sc, sum_x)`
/// matching `QuantInputBatch::from_f32_batch` bit-for-bit.
#[inline]
fn quantize_rot_token(rot: &[f32], max_abs: f32, canon_out: &mut [i8; HIDDEN]) -> (f32, i32) {
    debug_assert_eq!(rot.len(), HIDDEN);
    let sc = if max_abs > 1e-12 { 127.0 / max_abs } else { 0.0 };
    let inv_sc = if sc > 0.0 { 1.0 / sc } else { 0.0 };
    let mut sum_x = 0i32;
    for i in 0..HIDDEN {
        let q = (rot[i] * sc).round().clamp(-127.0, 127.0) as i8;
        canon_out[i] = q;
        sum_x += q as i32;
    }
    (inv_sc, sum_x)
}

impl FastWhtQuantizer {
    /// Precompute both `[u16; 4096]` AVX-VNNI permutation tables once at startup.
    pub fn new() -> Self {
        let mut p23_to_canon = Box::new([0u16; HIDDEN]);
        let mut q4_to_canon = Box::new([0u16; HIDDEN]);
        for pos in 0..HIDDEN {
            let c23 = cpu_slot_to_canon(pos);
            let cq4 = cpu_q4_slot_to_canon(pos);
            debug_assert!(c23 < HIDDEN && cq4 < HIDDEN);
            p23_to_canon[pos] = c23 as u16;
            q4_to_canon[pos] = cq4 as u16;
        }
        Self {
            p23_to_canon,
            q4_to_canon,
        }
    }

    #[inline(always)]
    pub fn p23_to_canon(&self) -> &[u16; HIDDEN] {
        &self.p23_to_canon
    }

    #[inline(always)]
    pub fn q4_to_canon(&self) -> &[u16; HIDDEN] {
        &self.q4_to_canon
    }

    /// Parallel forward randomized WHT + symmetric INT8 quant + `x_p23`/`x_q4` pre-permutation
    /// across `batch` (`1..=4`) threads via `pool`.
    ///
    /// Writes directly into caller-owned reusable buffers with **zero heap allocations**:
    /// - `x_rot_out[..batch * HIDDEN]`: WHT-rotated `f32` activations
    /// - `x_i8_out[..batch * HIDDEN]`: flat canonical `i8` activations (directly reinterpretable
    ///   as `[batch, 1024]` little-endian `i32` words for CUDA `__dp4a`!)
    /// - `xq_out`: populated `x_p23`, `x_q4`, `sum_x`, `inv_sc`, and `batch`
    #[allow(clippy::too_many_arguments)]
    pub fn wht_and_quantize_parallel(
        &self,
        pool: &CpuSpinPool,
        h_norm: &[f32],
        signs_in: &[f32],
        batch: usize,
        x_rot_out: &mut [f32],
        x_i8_out: &mut [i8],
        xq_out: &mut QuantInputBatch,
    ) {
        assert!(
            (1..=MAX_BATCH).contains(&batch),
            "invalid batch {batch} (expected 1..={MAX_BATCH})"
        );
        assert!(h_norm.len() >= batch * HIDDEN, "h_norm too short");
        assert_eq!(signs_in.len(), HIDDEN, "signs_in len != {HIDDEN}");
        assert!(x_rot_out.len() >= batch * HIDDEN, "x_rot_out too short");
        assert!(x_i8_out.len() >= batch * HIDDEN, "x_i8_out too short");

        xq_out.batch = batch;
        let p23_lut = &*self.p23_to_canon;
        let q4_lut = &*self.q4_to_canon;

        let rot_base = x_rot_out.as_mut_ptr() as usize;
        let i8_base = x_i8_out.as_mut_ptr() as usize;
        let p23_base = xq_out.x_p23.as_mut_ptr() as usize;
        let q4_base = xq_out.x_q4.as_mut_ptr() as usize;
        let sum_base = xq_out.sum_x.as_mut_ptr() as usize;
        let isc_base = xq_out.inv_sc.as_mut_ptr() as usize;

        pool.run(batch, &|tid, _| {
            if tid >= batch {
                return;
            }
            let src = &h_norm[tid * HIDDEN..(tid + 1) * HIDDEN];
            // Safety: each worker `tid in 0..batch` exclusively owns token slot `tid`.
            unsafe {
                let rot = std::slice::from_raw_parts_mut(
                    (rot_base as *mut f32).add(tid * HIDDEN),
                    HIDDEN,
                );
                let canon_ptr = (i8_base as *mut i8).add(tid * HIDDEN) as *mut [i8; HIDDEN];
                let p23_ptr = (p23_base as *mut [i8; HIDDEN]).add(tid);
                let q4_ptr = (q4_base as *mut [i8; HIDDEN]).add(tid);

                let max_abs = fast_rwht_4096_with_max(src, signs_in, rot);
                let (inv_sc, sum_x) = quantize_rot_token(rot, max_abs, &mut *canon_ptr);
                *(sum_base as *mut i32).add(tid) = sum_x;
                *(isc_base as *mut f32).add(tid) = inv_sc;
                permute_token_from_lut(&*canon_ptr, p23_lut, q4_lut, &mut *p23_ptr, &mut *q4_ptr);
            }
        });
    }

    /// Convenience variant of [`Self::wht_and_quantize_parallel`] when the caller does not need
    /// canonical `x_i8` retained externally (uses a 4 KiB stack array per worker thread).
    pub fn wht_and_quantize_into_xq(
        &self,
        pool: &CpuSpinPool,
        h_norm: &[f32],
        signs_in: &[f32],
        batch: usize,
        x_rot_out: &mut [f32],
        xq_out: &mut QuantInputBatch,
    ) {
        assert!(
            (1..=MAX_BATCH).contains(&batch),
            "invalid batch {batch} (expected 1..={MAX_BATCH})"
        );
        assert!(h_norm.len() >= batch * HIDDEN, "h_norm too short");
        assert_eq!(signs_in.len(), HIDDEN, "signs_in len != {HIDDEN}");
        assert!(x_rot_out.len() >= batch * HIDDEN, "x_rot_out too short");

        xq_out.batch = batch;
        let p23_lut = &*self.p23_to_canon;
        let q4_lut = &*self.q4_to_canon;

        let rot_base = x_rot_out.as_mut_ptr() as usize;
        let p23_base = xq_out.x_p23.as_mut_ptr() as usize;
        let q4_base = xq_out.x_q4.as_mut_ptr() as usize;
        let sum_base = xq_out.sum_x.as_mut_ptr() as usize;
        let isc_base = xq_out.inv_sc.as_mut_ptr() as usize;

        pool.run(batch, &|tid, _| {
            if tid >= batch {
                return;
            }
            let src = &h_norm[tid * HIDDEN..(tid + 1) * HIDDEN];
            let mut canon = [0i8; HIDDEN];
            unsafe {
                let rot = std::slice::from_raw_parts_mut(
                    (rot_base as *mut f32).add(tid * HIDDEN),
                    HIDDEN,
                );
                let p23_ptr = (p23_base as *mut [i8; HIDDEN]).add(tid);
                let q4_ptr = (q4_base as *mut [i8; HIDDEN]).add(tid);

                let max_abs = fast_rwht_4096_with_max(src, signs_in, rot);
                let (inv_sc, sum_x) = quantize_rot_token(rot, max_abs, &mut canon);
                *(sum_base as *mut i32).add(tid) = sum_x;
                *(isc_base as *mut f32).add(tid) = inv_sc;
                permute_token_from_lut(&canon, p23_lut, q4_lut, &mut *p23_ptr, &mut *q4_ptr);
            }
        });
    }

    /// Parallel zero-allocation drop-in replacement for `QuantInputBatch::from_canonical_i8`.
    pub fn permute_canonical_i8_parallel(
        &self,
        pool: &CpuSpinPool,
        x_i8: &[[i8; HIDDEN]],
        x_inv_sc: &[f32],
        xq_out: &mut QuantInputBatch,
    ) {
        let batch = x_i8.len().min(x_inv_sc.len()).min(MAX_BATCH);
        xq_out.batch = batch;
        if batch == 0 {
            return;
        }
        let p23_lut = &*self.p23_to_canon;
        let q4_lut = &*self.q4_to_canon;

        let p23_base = xq_out.x_p23.as_mut_ptr() as usize;
        let q4_base = xq_out.x_q4.as_mut_ptr() as usize;
        let sum_base = xq_out.sum_x.as_mut_ptr() as usize;
        let isc_base = xq_out.inv_sc.as_mut_ptr() as usize;

        pool.run(batch, &|tid, _| {
            if tid >= batch {
                return;
            }
            let canon = &x_i8[tid];
            let mut sum_x = 0i32;
            for &q in canon.iter() {
                sum_x += q as i32;
            }
            unsafe {
                *(sum_base as *mut i32).add(tid) = sum_x;
                *(isc_base as *mut f32).add(tid) = x_inv_sc[tid];
                let p23_ptr = (p23_base as *mut [i8; HIDDEN]).add(tid);
                let q4_ptr = (q4_base as *mut [i8; HIDDEN]).add(tid);
                permute_token_from_lut(canon, p23_lut, q4_lut, &mut *p23_ptr, &mut *q4_ptr);
            }
        });
    }

    /// Parallel inverse randomized WHT across `batch` (`1..=4`) threads with zero heap allocations.
    pub fn inv_wht_parallel(
        &self,
        pool: &CpuSpinPool,
        y_rot: &[f32],
        signs_out: &[f32],
        batch: usize,
        out: &mut [f32],
    ) {
        assert!(
            (1..=MAX_BATCH).contains(&batch),
            "invalid batch {batch} (expected 1..={MAX_BATCH})"
        );
        assert!(y_rot.len() >= batch * HIDDEN, "y_rot too short");
        assert_eq!(signs_out.len(), HIDDEN, "signs_out len != {HIDDEN}");
        assert!(out.len() >= batch * HIDDEN, "out too short");

        let out_base = out.as_mut_ptr() as usize;
        pool.run(batch, &|tid, _| {
            if tid >= batch {
                return;
            }
            let src = &y_rot[tid * HIDDEN..(tid + 1) * HIDDEN];
            unsafe {
                let dst = std::slice::from_raw_parts_mut(
                    (out_base as *mut f32).add(tid * HIDDEN),
                    HIDDEN,
                );
                fast_inv_rwht_4096(src, signs_out, None, dst);
            }
        });
    }

    /// Parallel fused inverse randomized WHT + residual add (`out = residual + inv_rwht(y_rot)`)
    /// across `batch` (`1..=4`) threads with zero heap allocations.
    pub fn inv_wht_add_parallel(
        &self,
        pool: &CpuSpinPool,
        y_rot: &[f32],
        signs_out: &[f32],
        residual: &[f32],
        batch: usize,
        out: &mut [f32],
    ) {
        assert!(
            (1..=MAX_BATCH).contains(&batch),
            "invalid batch {batch} (expected 1..={MAX_BATCH})"
        );
        assert!(y_rot.len() >= batch * HIDDEN, "y_rot too short");
        assert!(residual.len() >= batch * HIDDEN, "residual too short");
        assert_eq!(signs_out.len(), HIDDEN, "signs_out len != {HIDDEN}");
        assert!(out.len() >= batch * HIDDEN, "out too short");

        let out_base = out.as_mut_ptr() as usize;
        pool.run(batch, &|tid, _| {
            if tid >= batch {
                return;
            }
            let src = &y_rot[tid * HIDDEN..(tid + 1) * HIDDEN];
            let res = &residual[tid * HIDDEN..(tid + 1) * HIDDEN];
            unsafe {
                let dst = std::slice::from_raw_parts_mut(
                    (out_base as *mut f32).add(tid * HIDDEN),
                    HIDDEN,
                );
                fast_inv_rwht_4096(src, signs_out, Some(res), dst);
            }
        });
    }
}

impl Default for FastWhtQuantizer {
    fn default() -> Self {
        Self::new()
    }
}

// =========================================================================
// 2. PinnedHostBuf<T> (Page-Locked DMA on CUDA, Portable Vec<T> Fallback)
// =========================================================================

/// Page-locked pinned host DMA buffer for zero-bounce async PCIe H2D/D2H transfers.
///
/// - Under `#[cfg(flact_cuda)]`: backed by `cudaHostAlloc(..., cudaHostAllocDefault)`
///   (cacheable on CPU + page-locked for full PCIe Gen4 async DMA).
/// - On non-CUDA hosts (macOS / CPU-only Linux): backed by a normal portable `Vec<T>`.
pub struct PinnedHostBuf<T: Copy> {
    #[cfg(flact_cuda)]
    ptr: *mut T,
    #[cfg(flact_cuda)]
    len: usize,
    #[cfg(not(flact_cuda))]
    buf: Vec<T>,
}

impl<T: Copy + Default> PinnedHostBuf<T> {
    /// Allocate a pinned (on CUDA) or portable `Vec` (on non-CUDA) buffer of `len` default elements.
    pub fn new(len: usize) -> Result<Self, String> {
        #[cfg(flact_cuda)]
        {
            if len == 0 {
                return Ok(Self {
                    ptr: ptr::null_mut(),
                    len: 0,
                });
            }
            let elem_sz = std::mem::size_of::<T>().max(1);
            let bytes = len
                .checked_mul(elem_sz)
                .ok_or_else(|| format!("PinnedHostBuf size overflow for len={len}"))?;
            let mut raw = ptr::null_mut();
            cuda_sys::ck(
                unsafe {
                    cuda_sys::cudaHostAlloc(&mut raw, bytes, cuda_sys::CUDA_HOST_ALLOC_DEFAULT)
                },
                "cudaHostAlloc",
            )?;
            let typed = raw as *mut T;
            let def = T::default();
            for i in 0..len {
                unsafe {
                    ptr::write(typed.add(i), def);
                }
            }
            Ok(Self { ptr: typed, len })
        }

        #[cfg(not(flact_cuda))]
        {
            Ok(Self {
                buf: vec![T::default(); len],
            })
        }
    }

    /// Allocate a buffer initialized by copying `data`.
    pub fn from_slice(data: &[T]) -> Result<Self, String> {
        let mut out = Self::new(data.len())?;
        out.copy_from_slice(data);
        Ok(out)
    }
}

impl<T: Copy> PinnedHostBuf<T> {
    #[inline(always)]
    pub fn len(&self) -> usize {
        #[cfg(flact_cuda)]
        {
            self.len
        }
        #[cfg(not(flact_cuda))]
        {
            self.buf.len()
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    pub fn byte_len(&self) -> usize {
        self.len() * std::mem::size_of::<T>()
    }

    /// Returns `true` when backed by real CUDA page-locked pinned memory (`cudaHostAlloc`).
    #[inline(always)]
    pub fn is_pinned(&self) -> bool {
        #[cfg(flact_cuda)]
        {
            !self.ptr.is_null()
        }
        #[cfg(not(flact_cuda))]
        {
            false
        }
    }

    #[inline(always)]
    pub fn as_ptr(&self) -> *const T {
        #[cfg(flact_cuda)]
        {
            if self.len == 0 {
                ptr::NonNull::<T>::dangling().as_ptr()
            } else {
                self.ptr
            }
        }
        #[cfg(not(flact_cuda))]
        {
            self.buf.as_ptr()
        }
    }

    #[inline(always)]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        #[cfg(flact_cuda)]
        {
            if self.len == 0 {
                ptr::NonNull::<T>::dangling().as_ptr()
            } else {
                self.ptr
            }
        }
        #[cfg(not(flact_cuda))]
        {
            self.buf.as_mut_ptr()
        }
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[T] {
        #[cfg(flact_cuda)]
        {
            if self.len == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
            }
        }
        #[cfg(not(flact_cuda))]
        {
            self.buf.as_slice()
        }
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        #[cfg(flact_cuda)]
        {
            if self.len == 0 {
                &mut []
            } else {
                unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
            }
        }
        #[cfg(not(flact_cuda))]
        {
            self.buf.as_mut_slice()
        }
    }

    /// Copy `src` into the prefix `self[..src.len()]`.
    #[inline]
    pub fn copy_from_slice(&mut self, src: &[T]) {
        assert!(
            src.len() <= self.len(),
            "PinnedHostBuf::copy_from_slice overflow: {} > {}",
            src.len(),
            self.len()
        );
        self.as_mut_slice()[..src.len()].copy_from_slice(src);
    }

    /// Copy the prefix `self[..dst.len()]` into `dst`.
    #[inline]
    pub fn copy_to_slice(&self, dst: &mut [T]) {
        assert!(
            dst.len() <= self.len(),
            "PinnedHostBuf::copy_to_slice overflow: {} > {}",
            dst.len(),
            self.len()
        );
        dst.copy_from_slice(&self.as_slice()[..dst.len()]);
    }

    #[inline]
    pub fn fill(&mut self, val: T) {
        self.as_mut_slice().fill(val);
    }

    /// Enqueue an asynchronous H2D DMA transfer of `count` elements onto `stream`.
    ///
    /// # Safety
    /// `d_dst` must point to at least `count` valid device elements of `T`, and `stream`
    /// must be a valid `cudaStream_t` (or null for default stream).
    #[cfg(flact_cuda)]
    #[inline]
    pub unsafe fn copy_to_device_async(
        &self,
        d_dst: *mut T,
        count: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        if count > self.len {
            return Err(format!(
                "PinnedHostBuf H2D count {count} exceeds len {}",
                self.len
            ));
        }
        cuda_sys::ck(
            cuda_sys::cudaMemcpyAsync(
                d_dst as *mut c_void,
                self.ptr as *const c_void,
                count * std::mem::size_of::<T>(),
                cuda_sys::CUDA_H2D,
                stream,
            ),
            "cudaMemcpyAsync(H2D)",
        )
    }

    /// Enqueue an asynchronous D2H DMA transfer of `count` elements from `d_src` onto `stream`.
    ///
    /// # Safety
    /// `d_src` must point to at least `count` valid device elements of `T`, and `stream`
    /// must be a valid `cudaStream_t` (or null for default stream).
    #[cfg(flact_cuda)]
    #[inline]
    pub unsafe fn copy_from_device_async(
        &mut self,
        d_src: *const T,
        count: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        if count > self.len {
            return Err(format!(
                "PinnedHostBuf D2H count {count} exceeds len {}",
                self.len
            ));
        }
        cuda_sys::ck(
            cuda_sys::cudaMemcpyAsync(
                self.ptr as *mut c_void,
                d_src as *const c_void,
                count * std::mem::size_of::<T>(),
                cuda_sys::CUDA_D2H,
                stream,
            ),
            "cudaMemcpyAsync(D2H)",
        )
    }
}

impl<T: Copy> Deref for PinnedHostBuf<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T: Copy> DerefMut for PinnedHostBuf<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

#[cfg(flact_cuda)]
impl<T: Copy> Drop for PinnedHostBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = cuda_sys::cudaFreeHost(self.ptr as *mut c_void);
            }
            self.ptr = ptr::null_mut();
            self.len = 0;
        }
    }
}

unsafe impl<T: Copy + Send> Send for PinnedHostBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for PinnedHostBuf<T> {}

// =========================================================================
// 3. CudaStreamPair (Non-Blocking Streams + Low-Overhead Events)
// =========================================================================

/// Dual non-blocking CUDA streams and timing-disabled events for 4-way hardware overlap:
/// `Shared Expert Q4 (bb_stream)` || `VRAM Q4 MoE (moe_stream)` || `CPU RAM AVX-VNNI` || `NVMe O_DIRECT`.
///
/// Both `bb_stream` and `moe_stream` are created with `cudaStreamNonBlocking` so `bb_stream`
/// NEVER implicitly stalls on legacy stream 0 when `flact_gpu_run_q4_experts` executes.
/// On non-CUDA hosts, all stream/event methods compile cleanly as zero-cost no-ops.
pub struct CudaStreamPair {
    bb_stream: *mut c_void,
    moe_stream: *mut c_void,
    ev_router_ready: *mut c_void,
    ev_d2h_ready: *mut c_void,
    ev_shared_done: *mut c_void,
    ev_moe_prep: *mut c_void,
    ev_moe_done: *mut c_void,
}

impl CudaStreamPair {
    /// Create non-blocking `bb_stream` and `moe_stream` plus all synchronization events.
    pub fn new() -> Result<Self, String> {
        #[cfg(flact_cuda)]
        {
            let mut pair = Self {
                bb_stream: ptr::null_mut(),
                moe_stream: ptr::null_mut(),
                ev_router_ready: ptr::null_mut(),
                ev_d2h_ready: ptr::null_mut(),
                ev_shared_done: ptr::null_mut(),
                ev_moe_prep: ptr::null_mut(),
                ev_moe_done: ptr::null_mut(),
            };
            // On early error return, `pair`'s `Drop` impl automatically destroys every already-created handle.
            cuda_sys::ck(
                unsafe {
                    cuda_sys::cudaStreamCreateWithFlags(
                        &mut pair.bb_stream,
                        cuda_sys::CUDA_STREAM_NON_BLOCKING,
                    )
                },
                "cudaStreamCreateWithFlags(bb_stream)",
            )?;
            cuda_sys::ck(
                unsafe {
                    cuda_sys::cudaStreamCreateWithFlags(
                        &mut pair.moe_stream,
                        cuda_sys::CUDA_STREAM_NON_BLOCKING,
                    )
                },
                "cudaStreamCreateWithFlags(moe_stream)",
            )?;
            for (dst, name) in [
                (&mut pair.ev_router_ready, "ev_router_ready"),
                (&mut pair.ev_d2h_ready, "ev_d2h_ready"),
                (&mut pair.ev_shared_done, "ev_shared_done"),
                (&mut pair.ev_moe_prep, "ev_moe_prep"),
                (&mut pair.ev_moe_done, "ev_moe_done"),
            ] {
                cuda_sys::ck(
                    unsafe {
                        cuda_sys::cudaEventCreateWithFlags(dst, cuda_sys::CUDA_EVENT_DISABLE_TIMING)
                    },
                    name,
                )?;
            }
            Ok(pair)
        }

        #[cfg(not(flact_cuda))]
        {
            Ok(Self {
                bb_stream: ptr::null_mut(),
                moe_stream: ptr::null_mut(),
                ev_router_ready: ptr::null_mut(),
                ev_d2h_ready: ptr::null_mut(),
                ev_shared_done: ptr::null_mut(),
                ev_moe_prep: ptr::null_mut(),
                ev_moe_done: ptr::null_mut(),
            })
        }
    }

    #[inline(always)]
    pub fn bb_stream(&self) -> *mut c_void {
        self.bb_stream
    }

    #[inline(always)]
    pub fn moe_stream(&self) -> *mut c_void {
        self.moe_stream
    }

    #[inline(always)]
    pub fn ev_router_ready(&self) -> *mut c_void {
        self.ev_router_ready
    }

    #[inline(always)]
    pub fn ev_d2h_ready(&self) -> *mut c_void {
        self.ev_d2h_ready
    }

    #[inline(always)]
    pub fn ev_shared_done(&self) -> *mut c_void {
        self.ev_shared_done
    }

    /// Record `ev_router_ready` on `bb_stream` right after `flact_gpu_router_top8`.
    #[inline]
    pub fn record_router_ready(&self) -> Result<(), String> {
        #[cfg(flact_cuda)]
        {
            cuda_sys::ck(
                unsafe { cuda_sys::cudaEventRecord(self.ev_router_ready, self.bb_stream) },
                "record(ev_router_ready)",
            )
        }
        #[cfg(not(flact_cuda))]
        {
            Ok(())
        }
    }

    /// Make `moe_stream` wait on `ev_router_ready` on the GPU side (zero host stall!).
    #[inline]
    pub fn moe_wait_router_ready(&self) -> Result<(), String> {
        #[cfg(flact_cuda)]
        {
            cuda_sys::ck(
                unsafe { cuda_sys::cudaStreamWaitEvent(self.moe_stream, self.ev_router_ready, 0) },
                "moe_stream wait ev_router_ready",
            )
        }
        #[cfg(not(flact_cuda))]
        {
            Ok(())
        }
    }

    /// Record `ev_d2h_ready` on `moe_stream` after enqueueing pinned D2H of `h_norm` + `top8`.
    #[inline]
    pub fn record_d2h_ready(&self) -> Result<(), String> {
        #[cfg(flact_cuda)]
        {
            cuda_sys::ck(
                unsafe { cuda_sys::cudaEventRecord(self.ev_d2h_ready, self.moe_stream) },
                "record(ev_d2h_ready)",
            )
        }
        #[cfg(not(flact_cuda))]
        {
            Ok(())
        }
    }

    /// Block the host until pinned `h_norm` + `top8_ids/wts` D2H has landed (~15 us after router).
    #[inline]
    pub fn sync_d2h_ready(&self) -> Result<(), String> {
        #[cfg(flact_cuda)]
        {
            cuda_sys::ck(
                unsafe { cuda_sys::cudaEventSynchronize(self.ev_d2h_ready) },
                "sync(ev_d2h_ready)",
            )
        }
        #[cfg(not(flact_cuda))]
        {
            Ok(())
        }
    }

    /// Record `ev_shared_done` on `bb_stream` after `Shared Expert Q4` + async `sh_out` D2H.
    #[inline]
    pub fn record_shared_done(&self) -> Result<(), String> {
        #[cfg(flact_cuda)]
        {
            cuda_sys::ck(
                unsafe { cuda_sys::cudaEventRecord(self.ev_shared_done, self.bb_stream) },
                "record(ev_shared_done)",
            )
        }
        #[cfg(not(flact_cuda))]
        {
            Ok(())
        }
    }

    /// Block the host until `ev_shared_done` completes (typically 0 us — overlapped with CPU MoE!).
    #[inline]
    pub fn sync_shared_done(&self) -> Result<(), String> {
        #[cfg(flact_cuda)]
        {
            cuda_sys::ck(
                unsafe { cuda_sys::cudaEventSynchronize(self.ev_shared_done) },
                "sync(ev_shared_done)",
            )
        }
        #[cfg(not(flact_cuda))]
        {
            Ok(())
        }
    }

    /// Non-blocking poll of `ev_shared_done`.
    #[inline]
    pub fn is_shared_done(&self) -> Result<bool, String> {
        #[cfg(flact_cuda)]
        {
            let rc = unsafe { cuda_sys::cudaEventQuery(self.ev_shared_done) };
            if rc == 0 {
                Ok(true)
            } else if rc == cuda_sys::CUDA_ERROR_NOT_READY {
                Ok(false)
            } else {
                Err(format!("CUDA error in query(ev_shared_done): code={rc}"))
            }
        }
        #[cfg(not(flact_cuda))]
        {
            Ok(true)
        }
    }

    /// GPU-side bridge: stream 0 waits for `moe_stream` (used right before `flact_gpu_run_q4_experts`).
    #[inline]
    pub fn bridge_moe_to_default(&self) -> Result<(), String> {
        #[cfg(flact_cuda)]
        {
            cuda_sys::ck(
                unsafe { cuda_sys::cudaEventRecord(self.ev_moe_prep, self.moe_stream) },
                "record(ev_moe_prep)",
            )?;
            cuda_sys::ck(
                unsafe { cuda_sys::cudaStreamWaitEvent(ptr::null_mut(), self.ev_moe_prep, 0) },
                "default_stream wait ev_moe_prep",
            )
        }
        #[cfg(not(flact_cuda))]
        {
            Ok(())
        }
    }

    /// GPU-side bridge: `moe_stream` waits for stream 0 (used right after `flact_gpu_run_q4_experts`).
    #[inline]
    pub fn bridge_default_to_moe(&self) -> Result<(), String> {
        #[cfg(flact_cuda)]
        {
            cuda_sys::ck(
                unsafe { cuda_sys::cudaEventRecord(self.ev_moe_done, ptr::null_mut()) },
                "record(ev_moe_done)",
            )?;
            cuda_sys::ck(
                unsafe { cuda_sys::cudaStreamWaitEvent(self.moe_stream, self.ev_moe_done, 0) },
                "moe_stream wait ev_moe_done",
            )
        }
        #[cfg(not(flact_cuda))]
        {
            Ok(())
        }
    }

    #[inline]
    pub fn sync_bb_stream(&self) -> Result<(), String> {
        #[cfg(flact_cuda)]
        {
            cuda_sys::ck(
                unsafe { cuda_sys::cudaStreamSynchronize(self.bb_stream) },
                "cudaStreamSynchronize(bb_stream)",
            )
        }
        #[cfg(not(flact_cuda))]
        {
            Ok(())
        }
    }

    #[inline]
    pub fn sync_moe_stream(&self) -> Result<(), String> {
        #[cfg(flact_cuda)]
        {
            cuda_sys::ck(
                unsafe { cuda_sys::cudaStreamSynchronize(self.moe_stream) },
                "cudaStreamSynchronize(moe_stream)",
            )
        }
        #[cfg(not(flact_cuda))]
        {
            Ok(())
        }
    }
}

impl Drop for CudaStreamPair {
    fn drop(&mut self) {
        #[cfg(flact_cuda)]
        unsafe {
            for ev in [
                self.ev_router_ready,
                self.ev_d2h_ready,
                self.ev_shared_done,
                self.ev_moe_prep,
                self.ev_moe_done,
            ] {
                if !ev.is_null() {
                    let _ = cuda_sys::cudaEventDestroy(ev);
                }
            }
            for st in [self.bb_stream, self.moe_stream] {
                if !st.is_null() {
                    let _ = cuda_sys::cudaStreamDestroy(st);
                }
            }
        }
        self.bb_stream = ptr::null_mut();
        self.moe_stream = ptr::null_mut();
        self.ev_router_ready = ptr::null_mut();
        self.ev_d2h_ready = ptr::null_mut();
        self.ev_shared_done = ptr::null_mut();
        self.ev_moe_prep = ptr::null_mut();
        self.ev_moe_done = ptr::null_mut();
    }
}

// =========================================================================
// 4. GPU-Resident Scratch & Layer Views (CUDA Only)
// =========================================================================

#[cfg(flact_cuda)]
pub struct GpuDevBuf<T> {
    pub ptr: *mut T,
    pub len: usize,
}

#[cfg(flact_cuda)]
impl<T> GpuDevBuf<T> {
    pub fn alloc(len: usize) -> Result<Self, String> {
        let mut p = ptr::null_mut();
        let bytes = (len * std::mem::size_of::<T>()).max(4);
        cuda_sys::ck(unsafe { cuda_sys::cudaMalloc(&mut p, bytes) }, "cudaMalloc")?;
        cuda_sys::ck(unsafe { cuda_sys::cudaMemset(p, 0, bytes) }, "cudaMemset")?;
        Ok(Self {
            ptr: p as *mut T,
            len,
        })
    }

    /// # Safety
    /// `stream` must be a valid `cudaStream_t` (or null for default stream).
    #[inline]
    pub unsafe fn zero_async(&self, count: usize, stream: *mut c_void) -> Result<(), String> {
        let n = count.min(self.len);
        if n == 0 {
            return Ok(());
        }
        cuda_sys::ck(
            cuda_sys::cudaMemsetAsync(
                self.ptr as *mut c_void,
                0,
                n * std::mem::size_of::<T>(),
                stream,
            ),
            "cudaMemsetAsync",
        )
    }
}

#[cfg(flact_cuda)]
impl<T> Drop for GpuDevBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = cuda_sys::cudaFree(self.ptr as *mut c_void);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

/// Non-owning CUDA device pointer view of a Zero-LUT Q4 matrix (`[rows, cols]`).
#[cfg(flact_cuda)]
#[derive(Clone, Copy, Debug)]
pub struct GpuQ4MatView {
    pub data: *const u8,
    pub scales: *const f32,
    pub rows: i32,
    pub cols: i32,
}

/// Non-owning CUDA device pointer view of mHC dynamic hyper-connection weights.
#[cfg(flact_cuda)]
#[derive(Clone, Copy, Debug)]
pub struct GpuMhcView {
    pub fn_w: *const f32,
    pub base: *const f32,
    pub scale: *const f32,
}

/// Non-owning CUDA device pointer view of MLA `kv_b_proj` + latent KV cache in Q4, BF16, or F32.
#[cfg(flact_cuda)]
#[derive(Clone, Copy, Debug)]
pub enum GpuMlaKvBView {
    Q4 {
        kv_b_q4: *const u8,
        kv_b_scales: *const f32,
        c_kv_cache: *const f32,
    },
    Bf16 {
        kv_b_bf16: *const u16,
        c_kv_cache_bf16: *const u16,
    },
    F32 {
        kv_b_f32: *const f32,
        c_kv_cache_f32: *const f32,
    },
}

/// Non-owning CUDA device pointer view of a layer's attention block (`MLA` or `KDA`).
#[cfg(flact_cuda)]
#[derive(Clone, Copy, Debug)]
pub enum GpuAttnView {
    Mla {
        q_a: GpuQ4MatView,
        q_a_norm: *const f32,
        q_b: GpuQ4MatView,
        kv_a: GpuQ4MatView,
        kv_a_norm: *const f32,
        kv_b: GpuMlaKvBView,
        o_proj: GpuQ4MatView,
        /// Optional sparse Lightning Indexer active positions (`null` = dense causal decode).
        active_pos: *const i32,
        seq_len: i32,
        n_active: i32,
    },
    Kda {
        q_proj: GpuQ4MatView,
        k_proj: GpuQ4MatView,
        v_proj: GpuQ4MatView,
        o_proj: GpuQ4MatView,
        f_a: GpuQ4MatView,
        f_b: GpuQ4MatView,
        g_a: GpuQ4MatView,
        g_b: GpuQ4MatView,
        b_proj: GpuQ4MatView,
        q_conv1d: *const f32,
        k_conv1d: *const f32,
        v_conv1d: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        o_norm: *const f32,
        s_state: *mut f32,
        q_hist: *mut f32,
        k_hist: *mut f32,
        v_hist: *mut f32,
        /// Optional external WY rollback buffers (`null` = use pipeline scratch buffers).
        wy_k: *mut f32,
        wy_g: *mut f32,
        wy_d: *mut f32,
    },
}

/// Non-owning CUDA device pointer view of one complete compiled MoE layer (`mHC + Attn + SharedQ4 + Router + VRAM Q4`).
#[cfg(flact_cuda)]
pub struct GpuMoeLayerView<'a> {
    pub hc_attn: GpuMhcView,
    pub hc_ffn: GpuMhcView,
    pub input_ln: *const f32,
    pub post_ln: *const f32,
    pub attn: GpuAttnView,
    pub sh_gate: GpuQ4MatView,
    pub sh_up: GpuQ4MatView,
    pub sh_down: GpuQ4MatView,
    pub router_w: *const f32,
    pub router_bias: *const f32,
    /// Device pointers to Tier-1 VRAM Q4 experts indexed by `ResidencyEntry::slot`.
    pub vram_q4_ptrs: &'a [*const u8],
    pub signs_in: &'a [f32],
    pub signs_out: &'a [f32],
}

/// All GPU-resident persistent state & scratch buffers owned by [`OverlappedLayerPipeline`].
///
/// Notice `d_x4` stays 100% resident in VRAM from Layer 0 through Layer 44 with ZERO inter-layer
/// host transfers, and `d_moe_xi8`/`d_moe_xsc`/`d_moe_y_rot` are strictly disjoint from
/// `d_xi8_4k`/`d_xsc_4k`/`d_sh_out` so `bb_stream` and `moe_stream` never alias!
#[cfg(flact_cuda)]
pub struct GpuPipelineScratch {
    pub d_x4: GpuDevBuf<f32>,
    pub d_x4_mid: GpuDevBuf<f32>,
    pub d_h_in: GpuDevBuf<f32>,
    pub d_h_norm: GpuDevBuf<f32>,
    pub d_h_out: GpuDevBuf<f32>,
    pub d_coeffs: GpuDevBuf<GpuMhcCoeffs>,
    pub d_xi8_4k: GpuDevBuf<i32>,
    pub d_xsc_4k: GpuDevBuf<f32>,
    pub d_xi8_big: GpuDevBuf<i32>,
    pub d_xsc_big: GpuDevBuf<f32>,
    // MLA scratch
    pub d_q_lat: GpuDevBuf<f32>,
    pub d_q_full: GpuDevBuf<f32>,
    pub d_c_kv_cur: GpuDevBuf<f32>,
    pub d_o_full: GpuDevBuf<f32>,
    // KDA scratch
    pub d_raw_q: GpuDevBuf<f32>,
    pub d_raw_k: GpuDevBuf<f32>,
    pub d_raw_v: GpuDevBuf<f32>,
    pub d_f_mid: GpuDevBuf<f32>,
    pub d_f_full: GpuDevBuf<f32>,
    pub d_g_mid: GpuDevBuf<f32>,
    pub d_g_full: GpuDevBuf<f32>,
    pub d_beta_raw: GpuDevBuf<f32>,
    pub d_wy_k: GpuDevBuf<f32>,
    pub d_wy_g: GpuDevBuf<f32>,
    pub d_wy_d: GpuDevBuf<f32>,
    pub d_y_gated: GpuDevBuf<f32>,
    // Shared Expert + Router scratch (bb_stream)
    pub d_sh_hid_f: GpuDevBuf<f32>,
    pub d_sh_hid_i: GpuDevBuf<i32>,
    pub d_sh_hid_sc: GpuDevBuf<f32>,
    pub d_sh_out: GpuDevBuf<f32>,
    pub d_r_scr: GpuDevBuf<f32>,
    pub d_top8_ids: GpuDevBuf<i32>,
    pub d_top8_wts: GpuDevBuf<f32>,
    // VRAM Q4 MoE scratch (strictly disjoint for moe_stream!)
    pub d_moe_xi8: GpuDevBuf<i32>,
    pub d_moe_xsc: GpuDevBuf<f32>,
    pub d_moe_gs: GpuDevBuf<f32>,
    pub d_moe_scores: GpuDevBuf<f32>,
    pub d_moe_act_idx: GpuDevBuf<i32>,
    pub d_moe_act_cnt: GpuDevBuf<i32>,
    pub d_moe_coeff: GpuDevBuf<f32>,
    pub d_moe_y_rot: GpuDevBuf<f32>,
}

#[cfg(flact_cuda)]
impl GpuPipelineScratch {
    pub fn new() -> Result<Self, String> {
        Ok(Self {
            d_x4: GpuDevBuf::alloc(MAX_BATCH * HC_DIM)?,
            d_x4_mid: GpuDevBuf::alloc(MAX_BATCH * HC_DIM)?,
            d_h_in: GpuDevBuf::alloc(MAX_BATCH * HIDDEN)?,
            d_h_norm: GpuDevBuf::alloc(MAX_BATCH * HIDDEN)?,
            d_h_out: GpuDevBuf::alloc(MAX_BATCH * HIDDEN)?,
            d_coeffs: GpuDevBuf::alloc(MAX_BATCH)?,
            d_xi8_4k: GpuDevBuf::alloc(MAX_BATCH * (HIDDEN / 4))?,
            d_xsc_4k: GpuDevBuf::alloc(MAX_BATCH)?,
            d_xi8_big: GpuDevBuf::alloc(MAX_BATCH * (16384 / 4))?,
            d_xsc_big: GpuDevBuf::alloc(MAX_BATCH)?,
            d_q_lat: GpuDevBuf::alloc(MAX_BATCH * MLA_Q_LORA)?,
            d_q_full: GpuDevBuf::alloc(MAX_BATCH * MLA_HEADS * MLA_HEAD_DIM)?,
            d_c_kv_cur: GpuDevBuf::alloc(MAX_BATCH * MLA_KV_LORA)?,
            d_o_full: GpuDevBuf::alloc(MAX_BATCH * MLA_HEADS * MLA_HEAD_DIM)?,
            d_raw_q: GpuDevBuf::alloc(MAX_BATCH * KDA_PROJ)?,
            d_raw_k: GpuDevBuf::alloc(MAX_BATCH * KDA_PROJ)?,
            d_raw_v: GpuDevBuf::alloc(MAX_BATCH * KDA_PROJ)?,
            d_f_mid: GpuDevBuf::alloc(MAX_BATCH * 128)?,
            d_f_full: GpuDevBuf::alloc(MAX_BATCH * KDA_PROJ)?,
            d_g_mid: GpuDevBuf::alloc(MAX_BATCH * 128)?,
            d_g_full: GpuDevBuf::alloc(MAX_BATCH * KDA_PROJ)?,
            d_beta_raw: GpuDevBuf::alloc(MAX_BATCH * KDA_HEADS)?,
            d_wy_k: GpuDevBuf::alloc(MAX_BATCH * KDA_PROJ)?,
            d_wy_g: GpuDevBuf::alloc(MAX_BATCH * KDA_PROJ)?,
            d_wy_d: GpuDevBuf::alloc(MAX_BATCH * KDA_PROJ)?,
            d_y_gated: GpuDevBuf::alloc(MAX_BATCH * KDA_PROJ)?,
            d_sh_hid_f: GpuDevBuf::alloc(MAX_BATCH * 2048)?,
            d_sh_hid_i: GpuDevBuf::alloc(MAX_BATCH * 512)?,
            d_sh_hid_sc: GpuDevBuf::alloc(MAX_BATCH)?,
            d_sh_out: GpuDevBuf::alloc(MAX_BATCH * HIDDEN)?,
            d_r_scr: GpuDevBuf::alloc(2 * MAX_BATCH * NUM_EXPERTS)?,
            d_top8_ids: GpuDevBuf::alloc(MAX_BATCH * ROUTER_TOP_K)?,
            d_top8_wts: GpuDevBuf::alloc(MAX_BATCH * ROUTER_TOP_K)?,
            d_moe_xi8: GpuDevBuf::alloc(MAX_BATCH * (HIDDEN / 4))?,
            d_moe_xsc: GpuDevBuf::alloc(MAX_BATCH)?,
            d_moe_gs: GpuDevBuf::alloc(16 * MAX_BATCH * 2048)?,
            d_moe_scores: GpuDevBuf::alloc(16 * MAX_BATCH * 2048)?,
            d_moe_act_idx: GpuDevBuf::alloc(16 * 2048)?,
            d_moe_act_cnt: GpuDevBuf::alloc(16)?,
            d_moe_coeff: GpuDevBuf::alloc(16 * MAX_BATCH * 2048)?,
            d_moe_y_rot: GpuDevBuf::alloc(MAX_BATCH * HIDDEN)?,
        })
    }
}

// =========================================================================
// 5. OverlappedLayerPipeline (Zero-Copy GPU-Resident 4-Way Overlapped Runner)
// =========================================================================

/// Fine-grained per-layer timing & hit breakdown returned by [`OverlappedLayerPipeline`].
#[derive(Clone, Copy, Debug, Default)]
pub struct OverlappedLayerStats {
    /// Time from layer launch until `ev_d2h_ready` fires (mHC + Attn + Router + pinned D2H;
    /// excludes `Shared Expert Q4`, which runs concurrently on `bb_stream`!).
    pub backbone_to_router_us: f64,
    /// Parallel host WHT + symmetric INT8 quant + AVX-VNNI permutation time.
    pub wht_quant_us: f64,
    /// Overlapped 3-tier MoE + parallel `inv_rwht_vec + sh_out` + async `mHC_ffn_post` launch time.
    pub moe_overlapped_us: f64,
    /// Total wall-clock latency of the layer call.
    pub total_us: f64,
    /// 3-tier dispatch hit/miss counts and NVMe/CPU timings.
    pub dispatch: LayerDispatchStats,
}

/// Zero-copy, GPU-resident, 4-way overlapped layer execution pipeline.
///
/// Reuses ALL pinned DMA buffers, `QuantInputBatch`, `CpuScratch`, and GPU scratch across layers
/// for **zero hot-loop heap allocations** and keeps the 4-stream `x4` state 100% in VRAM across
/// consecutive layers.
pub struct OverlappedLayerPipeline {
    quantizer: FastWhtQuantizer,
    streams: CudaStreamPair,
    cpu_pool: Arc<CpuSpinPool>,
    cpu_scratch: CpuScratch,
    xq: Box<QuantInputBatch>,
    x_rot_scratch: Vec<f32>,
    y_rot_cpu: Vec<f32>,
    pin_h_norm: PinnedHostBuf<f32>,
    #[cfg(flact_cuda)]
    pin_top8_ids: PinnedHostBuf<i32>,
    #[cfg(flact_cuda)]
    pin_top8_wts: PinnedHostBuf<f32>,
    pin_x_i8: PinnedHostBuf<i8>,
    #[cfg(flact_cuda)]
    pin_x_inv_sc: PinnedHostBuf<f32>,
    pin_moe_y_rot: PinnedHostBuf<f32>,
    pin_sh_out: PinnedHostBuf<f32>,
    /// Double-buffered `ffn_out` pinned H2D staging so async `mHC_ffn_post` never races next layer.
    #[cfg(flact_cuda)]
    pin_ffn_out: [PinnedHostBuf<f32>; 2],
    pin_x4_io: PinnedHostBuf<f32>,
    #[cfg(flact_cuda)]
    ffn_ping_pong: usize,
    #[cfg(flact_cuda)]
    gpu: GpuPipelineScratch,
}

impl OverlappedLayerPipeline {
    /// Allocate all reusable pinned host buffers, precomputed WHT permutation LUTs,
    /// dual non-blocking CUDA streams/events, and GPU-resident scratch buffers.
    pub fn new(cpu_pool: Arc<CpuSpinPool>) -> Result<Self, String> {
        let streams = CudaStreamPair::new()?;
        #[cfg(flact_cuda)]
        let gpu = GpuPipelineScratch::new()?;

        Ok(Self {
            quantizer: FastWhtQuantizer::new(),
            streams,
            cpu_pool,
            cpu_scratch: CpuScratch::new(),
            xq: new_quant_input_batch(),
            x_rot_scratch: vec![0.0f32; MAX_BATCH * HIDDEN],
            y_rot_cpu: vec![0.0f32; MAX_BATCH * HIDDEN],
            pin_h_norm: PinnedHostBuf::new(MAX_BATCH * HIDDEN)?,
            #[cfg(flact_cuda)]
            pin_top8_ids: PinnedHostBuf::new(MAX_BATCH * ROUTER_TOP_K)?,
            #[cfg(flact_cuda)]
            pin_top8_wts: PinnedHostBuf::new(MAX_BATCH * ROUTER_TOP_K)?,
            pin_x_i8: PinnedHostBuf::new(MAX_BATCH * HIDDEN)?,
            #[cfg(flact_cuda)]
            pin_x_inv_sc: PinnedHostBuf::new(MAX_BATCH)?,
            pin_moe_y_rot: PinnedHostBuf::new(MAX_BATCH * HIDDEN)?,
            pin_sh_out: PinnedHostBuf::new(MAX_BATCH * HIDDEN)?,
            #[cfg(flact_cuda)]
            pin_ffn_out: [
                PinnedHostBuf::new(MAX_BATCH * HIDDEN)?,
                PinnedHostBuf::new(MAX_BATCH * HIDDEN)?,
            ],
            pin_x4_io: PinnedHostBuf::new(MAX_BATCH * HC_DIM)?,
            #[cfg(flact_cuda)]
            ffn_ping_pong: 0,
            #[cfg(flact_cuda)]
            gpu,
        })
    }

    #[inline(always)]
    pub fn quantizer(&self) -> &FastWhtQuantizer {
        &self.quantizer
    }

    #[inline(always)]
    pub fn streams(&self) -> &CudaStreamPair {
        &self.streams
    }

    #[inline(always)]
    pub fn cpu_pool(&self) -> &Arc<CpuSpinPool> {
        &self.cpu_pool
    }

    #[inline(always)]
    pub fn pinned_h_norm(&self) -> &PinnedHostBuf<f32> {
        &self.pin_h_norm
    }

    #[inline(always)]
    pub fn pinned_sh_out(&self) -> &PinnedHostBuf<f32> {
        &self.pin_sh_out
    }

    #[inline(always)]
    pub fn pinned_x4_io(&self) -> &PinnedHostBuf<f32> {
        &self.pin_x4_io
    }

    #[cfg(flact_cuda)]
    #[inline(always)]
    pub fn gpu_scratch(&self) -> &GpuPipelineScratch {
        &self.gpu
    }

    /// GPU device pointer to the persistent 4-stream state `x4[batch, 16384]`.
    #[cfg(flact_cuda)]
    #[inline(always)]
    pub fn d_x4_ptr(&self) -> *mut f32 {
        self.gpu.d_x4.ptr
    }

    /// Upload initial 4-stream state `x4[batch * 16384]` ONCE at the start of a decode step
    /// via pinned async H2D onto `bb_stream` (stays GPU-resident across all 45 layers!).
    pub fn upload_x4(&mut self, x4_host: &[f32], batch: usize) -> Result<(), String> {
        if batch == 0 || batch > MAX_BATCH {
            return Err(format!("invalid batch {batch} (expected 1..={MAX_BATCH})"));
        }
        let n = batch * HC_DIM;
        if x4_host.len() < n {
            return Err(format!("x4_host too small: {} < {n}", x4_host.len()));
        }
        self.pin_x4_io.copy_from_slice(&x4_host[..n]);
        #[cfg(flact_cuda)]
        unsafe {
            self.pin_x4_io
                .copy_to_device_async(self.gpu.d_x4.ptr, n, self.streams.bb_stream())?;
        }
        Ok(())
    }

    /// Download final 4-stream state `x4[batch * 16384]` ONCE after the last layer completes.
    pub fn download_x4(&mut self, batch: usize, x4_host_out: &mut [f32]) -> Result<(), String> {
        if batch == 0 || batch > MAX_BATCH {
            return Err(format!("invalid batch {batch} (expected 1..={MAX_BATCH})"));
        }
        let n = batch * HC_DIM;
        if x4_host_out.len() < n {
            return Err(format!("x4_host_out too small: {} < {n}", x4_host_out.len()));
        }
        #[cfg(flact_cuda)]
        {
            unsafe {
                self.pin_x4_io.copy_from_device_async(
                    self.gpu.d_x4.ptr,
                    n,
                    self.streams.bb_stream(),
                )?;
            }
            self.streams.sync_bb_stream()?;
        }
        self.pin_x4_io.copy_to_slice(&mut x4_host_out[..n]);
        Ok(())
    }

    /// Synchronize both non-blocking CUDA streams (never calls `cudaDeviceSynchronize`).
    pub fn sync_all(&self) -> Result<(), String> {
        self.streams.sync_bb_stream()?;
        self.streams.sync_moe_stream()?;
        Ok(())
    }

    /// Execute ONE full compiled MoE layer (`mHC + Attn(MLA/KDA) + mHC + Router + SharedQ4 || 3-Tier MoE + mHC_post`)
    /// keeping `d_x4` 100% GPU-resident across layers and overlapping ALL four hardware engines!
    #[cfg(flact_cuda)]
    #[allow(clippy::too_many_arguments)]
    pub fn run_compiled_moe_layer(
        &mut self,
        slot_layer_id: usize,
        model_layer_idx: usize,
        batch: usize,
        accept_count: i32,
        layer: &GpuMoeLayerView<'_>,
        dispatcher: &mut TierDispatcher,
        hotmap: Option<&LiveCodingHotmap>,
    ) -> Result<OverlappedLayerStats, String> {
        if batch == 0 || batch > MAX_BATCH {
            return Err(format!("invalid batch {batch} (expected 1..={MAX_BATCH})"));
        }
        let b = batch as i32;
        let hc_attn = layer.hc_attn;
        let hc_ffn = layer.hc_ffn;
        let input_ln = layer.input_ln;
        let post_ln = layer.post_ln;
        let attn = layer.attn;
        let sh_gate = layer.sh_gate;
        let sh_up = layer.sh_up;
        let sh_down = layer.sh_down;
        let router_w = layer.router_w;
        let router_bias = layer.router_bias;

        self.run_overlapped_layer_custom(
            slot_layer_id,
            model_layer_idx,
            batch,
            layer.vram_q4_ptrs,
            layer.signs_in,
            layer.signs_out,
            dispatcher,
            hotmap,
            |bb_st, scr| -> Result<(), String> {
                // 1. mHC Attn Pre-Mix -> Input RMSNorm -> INT8 Quant (all on bb_stream, d_x4 already on GPU!)
                cuda_sys::ck(
                    unsafe {
                        flact_gpu_mhc_coeffs_and_premix(
                            scr.d_x4.ptr,
                            hc_attn.fn_w,
                            hc_attn.base,
                            hc_attn.scale,
                            b,
                            HC_EPS,
                            20,
                            scr.d_h_in.ptr,
                            scr.d_coeffs.ptr,
                            bb_st,
                        )
                    },
                    "mhc_attn_pre",
                )?;
                cuda_sys::ck(
                    unsafe {
                        flact_gpu_rmsnorm(
                            scr.d_h_in.ptr,
                            input_ln,
                            HIDDEN as i32,
                            b,
                            RMS_EPS,
                            scr.d_h_norm.ptr,
                            bb_st,
                        )
                    },
                    "input_ln",
                )?;
                cuda_sys::ck(
                    unsafe {
                        flact_gpu_quant_x_i8(
                            scr.d_h_norm.ptr,
                            HIDDEN as i32,
                            b,
                            scr.d_xi8_4k.ptr,
                            scr.d_xsc_4k.ptr,
                            bb_st,
                        )
                    },
                    "quant_attn_in",
                )?;

                // 2. Attention: NoPE Sparse MLA OR KDA Linear Attention (WY B=4 rollback) on bb_stream
                match attn {
                    GpuAttnView::Mla {
                        q_a,
                        q_a_norm,
                        q_b,
                        kv_a,
                        kv_a_norm,
                        kv_b,
                        o_proj,
                        active_pos,
                        seq_len,
                        n_active,
                    } => {
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_q4_gemv_b(
                                    q_a.data,
                                    q_a.scales,
                                    q_a.rows,
                                    q_a.cols,
                                    b,
                                    scr.d_xi8_4k.ptr,
                                    scr.d_xsc_4k.ptr,
                                    scr.d_q_lat.ptr,
                                    Q4_ACT_NONE,
                                    bb_st,
                                )
                            },
                            "mla_q_a",
                        )?;
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_rmsnorm(
                                    scr.d_q_lat.ptr,
                                    q_a_norm,
                                    MLA_Q_LORA as i32,
                                    b,
                                    RMS_EPS,
                                    scr.d_q_lat.ptr,
                                    bb_st,
                                )
                            },
                            "mla_q_a_norm",
                        )?;
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_quant_x_i8(
                                    scr.d_q_lat.ptr,
                                    MLA_Q_LORA as i32,
                                    b,
                                    scr.d_xi8_big.ptr,
                                    scr.d_xsc_big.ptr,
                                    bb_st,
                                )
                            },
                            "mla_q_lat_i8",
                        )?;
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_q4_gemv_b(
                                    q_b.data,
                                    q_b.scales,
                                    q_b.rows,
                                    q_b.cols,
                                    b,
                                    scr.d_xi8_big.ptr,
                                    scr.d_xsc_big.ptr,
                                    scr.d_q_full.ptr,
                                    Q4_ACT_NONE,
                                    bb_st,
                                )
                            },
                            "mla_q_b",
                        )?;
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_q4_gemv_b(
                                    kv_a.data,
                                    kv_a.scales,
                                    kv_a.rows,
                                    kv_a.cols,
                                    b,
                                    scr.d_xi8_4k.ptr,
                                    scr.d_xsc_4k.ptr,
                                    scr.d_c_kv_cur.ptr,
                                    Q4_ACT_NONE,
                                    bb_st,
                                )
                            },
                            "mla_kv_a",
                        )?;
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_rmsnorm(
                                    scr.d_c_kv_cur.ptr,
                                    kv_a_norm,
                                    MLA_KV_LORA as i32,
                                    b,
                                    RMS_EPS,
                                    scr.d_c_kv_cur.ptr,
                                    bb_st,
                                )
                            },
                            "mla_kv_a_norm",
                        )?;
                        match kv_b {
                            GpuMlaKvBView::Q4 {
                                kv_b_q4,
                                kv_b_scales,
                                c_kv_cache,
                            } => {
                                cuda_sys::ck(
                                    unsafe {
                                        flact_gpu_mla_absorbed_decode_q4(
                                            scr.d_q_full.ptr,
                                            kv_b_q4,
                                            kv_b_scales,
                                            c_kv_cache,
                                            active_pos,
                                            seq_len,
                                            n_active,
                                            b,
                                            scr.d_o_full.ptr,
                                            bb_st,
                                        )
                                    },
                                    "mla_decode_q4",
                                )?;
                            }
                            GpuMlaKvBView::Bf16 {
                                kv_b_bf16,
                                c_kv_cache_bf16,
                            } => {
                                cuda_sys::ck(
                                    unsafe {
                                        flact_gpu_mla_absorbed_decode_bf16(
                                            scr.d_q_full.ptr,
                                            kv_b_bf16,
                                            c_kv_cache_bf16,
                                            active_pos,
                                            seq_len,
                                            n_active,
                                            b,
                                            scr.d_o_full.ptr,
                                            bb_st,
                                        )
                                    },
                                    "mla_decode_bf16",
                                )?;
                            }
                            GpuMlaKvBView::F32 {
                                kv_b_f32,
                                c_kv_cache_f32,
                            } => {
                                cuda_sys::ck(
                                    unsafe {
                                        flact_gpu_mla_absorbed_decode(
                                            scr.d_q_full.ptr,
                                            kv_b_f32,
                                            c_kv_cache_f32,
                                            active_pos,
                                            seq_len,
                                            n_active,
                                            b,
                                            scr.d_o_full.ptr,
                                            bb_st,
                                        )
                                    },
                                    "mla_decode_f32",
                                )?;
                            }
                        }
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_quant_x_i8(
                                    scr.d_o_full.ptr,
                                    (MLA_HEADS * MLA_HEAD_DIM) as i32,
                                    b,
                                    scr.d_xi8_big.ptr,
                                    scr.d_xsc_big.ptr,
                                    bb_st,
                                )
                            },
                            "mla_o_i8",
                        )?;
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_q4_gemv_b(
                                    o_proj.data,
                                    o_proj.scales,
                                    o_proj.rows,
                                    o_proj.cols,
                                    b,
                                    scr.d_xi8_big.ptr,
                                    scr.d_xsc_big.ptr,
                                    scr.d_h_out.ptr,
                                    Q4_ACT_NONE,
                                    bb_st,
                                )
                            },
                            "mla_o_proj",
                        )?;
                    }
                    GpuAttnView::Kda {
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        f_a,
                        f_b,
                        g_a,
                        g_b,
                        b_proj,
                        q_conv1d,
                        k_conv1d,
                        v_conv1d,
                        a_log,
                        dt_bias,
                        o_norm,
                        s_state,
                        q_hist,
                        k_hist,
                        v_hist,
                        wy_k,
                        wy_g,
                        wy_d,
                    } => {
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_q4_gemv_b(
                                    q_proj.data,
                                    q_proj.scales,
                                    q_proj.rows,
                                    q_proj.cols,
                                    b,
                                    scr.d_xi8_4k.ptr,
                                    scr.d_xsc_4k.ptr,
                                    scr.d_raw_q.ptr,
                                    Q4_ACT_NONE,
                                    bb_st,
                                )
                            },
                            "kda_q",
                        )?;
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_q4_gemv_b(
                                    k_proj.data,
                                    k_proj.scales,
                                    k_proj.rows,
                                    k_proj.cols,
                                    b,
                                    scr.d_xi8_4k.ptr,
                                    scr.d_xsc_4k.ptr,
                                    scr.d_raw_k.ptr,
                                    Q4_ACT_NONE,
                                    bb_st,
                                )
                            },
                            "kda_k",
                        )?;
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_q4_gemv_b(
                                    v_proj.data,
                                    v_proj.scales,
                                    v_proj.rows,
                                    v_proj.cols,
                                    b,
                                    scr.d_xi8_4k.ptr,
                                    scr.d_xsc_4k.ptr,
                                    scr.d_raw_v.ptr,
                                    Q4_ACT_NONE,
                                    bb_st,
                                )
                            },
                            "kda_v",
                        )?;
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_q4_gemv_b(
                                    f_a.data,
                                    f_a.scales,
                                    f_a.rows,
                                    f_a.cols,
                                    b,
                                    scr.d_xi8_4k.ptr,
                                    scr.d_xsc_4k.ptr,
                                    scr.d_f_mid.ptr,
                                    Q4_ACT_NONE,
                                    bb_st,
                                )
                            },
                            "kda_fa",
                        )?;
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_quant_x_i8(
                                    scr.d_f_mid.ptr,
                                    128,
                                    b,
                                    scr.d_xi8_big.ptr,
                                    scr.d_xsc_big.ptr,
                                    bb_st,
                                )
                            },
                            "kda_fa_i8",
                        )?;
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_q4_gemv_b(
                                    f_b.data,
                                    f_b.scales,
                                    f_b.rows,
                                    f_b.cols,
                                    b,
                                    scr.d_xi8_big.ptr,
                                    scr.d_xsc_big.ptr,
                                    scr.d_f_full.ptr,
                                    Q4_ACT_NONE,
                                    bb_st,
                                )
                            },
                            "kda_fb",
                        )?;
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_q4_gemv_b(
                                    g_a.data,
                                    g_a.scales,
                                    g_a.rows,
                                    g_a.cols,
                                    b,
                                    scr.d_xi8_4k.ptr,
                                    scr.d_xsc_4k.ptr,
                                    scr.d_g_mid.ptr,
                                    Q4_ACT_NONE,
                                    bb_st,
                                )
                            },
                            "kda_ga",
                        )?;
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_quant_x_i8(
                                    scr.d_g_mid.ptr,
                                    128,
                                    b,
                                    scr.d_xi8_big.ptr,
                                    scr.d_xsc_big.ptr,
                                    bb_st,
                                )
                            },
                            "kda_ga_i8",
                        )?;
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_q4_gemv_b(
                                    g_b.data,
                                    g_b.scales,
                                    g_b.rows,
                                    g_b.cols,
                                    b,
                                    scr.d_xi8_big.ptr,
                                    scr.d_xsc_big.ptr,
                                    scr.d_g_full.ptr,
                                    Q4_ACT_NONE,
                                    bb_st,
                                )
                            },
                            "kda_gb",
                        )?;
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_q4_gemv_b(
                                    b_proj.data,
                                    b_proj.scales,
                                    b_proj.rows,
                                    b_proj.cols,
                                    b,
                                    scr.d_xi8_4k.ptr,
                                    scr.d_xsc_4k.ptr,
                                    scr.d_beta_raw.ptr,
                                    Q4_ACT_NONE,
                                    bb_st,
                                )
                            },
                            "kda_b",
                        )?;
                        let eff_wy_k = if wy_k.is_null() { scr.d_wy_k.ptr } else { wy_k };
                        let eff_wy_g = if wy_g.is_null() { scr.d_wy_g.ptr } else { wy_g };
                        let eff_wy_d = if wy_d.is_null() { scr.d_wy_d.ptr } else { wy_d };
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_kda_step_and_wy_b4(
                                    scr.d_raw_q.ptr,
                                    scr.d_raw_k.ptr,
                                    scr.d_raw_v.ptr,
                                    scr.d_f_full.ptr,
                                    scr.d_beta_raw.ptr,
                                    scr.d_g_full.ptr,
                                    q_conv1d,
                                    k_conv1d,
                                    v_conv1d,
                                    a_log,
                                    dt_bias,
                                    o_norm,
                                    RMS_EPS,
                                    b,
                                    accept_count,
                                    s_state,
                                    q_hist,
                                    k_hist,
                                    v_hist,
                                    eff_wy_k,
                                    eff_wy_g,
                                    eff_wy_d,
                                    scr.d_y_gated.ptr,
                                    bb_st,
                                )
                            },
                            "kda_wy",
                        )?;
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_quant_x_i8(
                                    scr.d_y_gated.ptr,
                                    KDA_PROJ as i32,
                                    b,
                                    scr.d_xi8_big.ptr,
                                    scr.d_xsc_big.ptr,
                                    bb_st,
                                )
                            },
                            "kda_yi8",
                        )?;
                        cuda_sys::ck(
                            unsafe {
                                flact_gpu_q4_gemv_b(
                                    o_proj.data,
                                    o_proj.scales,
                                    o_proj.rows,
                                    o_proj.cols,
                                    b,
                                    scr.d_xi8_big.ptr,
                                    scr.d_xsc_big.ptr,
                                    scr.d_h_out.ptr,
                                    Q4_ACT_NONE,
                                    bb_st,
                                )
                            },
                            "kda_o_proj",
                        )?;
                    }
                }

                // 3. mHC Attn Post-Mix -> mHC FFN Pre-Mix -> Post-Attn RMSNorm -> Router Top-8
                //    (Router runs BEFORE Shared Expert Q4 so CPU + NVMe wake immediately!)
                cuda_sys::ck(
                    unsafe {
                        flact_gpu_mhc_postmix(
                            scr.d_coeffs.ptr,
                            scr.d_x4.ptr,
                            scr.d_h_out.ptr,
                            b,
                            scr.d_x4_mid.ptr,
                            bb_st,
                        )
                    },
                    "mhc_attn_post",
                )?;
                cuda_sys::ck(
                    unsafe {
                        flact_gpu_mhc_coeffs_and_premix(
                            scr.d_x4_mid.ptr,
                            hc_ffn.fn_w,
                            hc_ffn.base,
                            hc_ffn.scale,
                            b,
                            HC_EPS,
                            20,
                            scr.d_h_in.ptr,
                            scr.d_coeffs.ptr,
                            bb_st,
                        )
                    },
                    "mhc_ffn_pre",
                )?;
                cuda_sys::ck(
                    unsafe {
                        flact_gpu_rmsnorm(
                            scr.d_h_in.ptr,
                            post_ln,
                            HIDDEN as i32,
                            b,
                            RMS_EPS,
                            scr.d_h_norm.ptr,
                            bb_st,
                        )
                    },
                    "post_ln",
                )?;
                cuda_sys::ck(
                    unsafe {
                        flact_gpu_router_top8(
                            router_w,
                            router_bias,
                            scr.d_h_norm.ptr,
                            NUM_EXPERTS as i32,
                            HIDDEN as i32,
                            b,
                            ROUTED_SCALING,
                            scr.d_r_scr.ptr,
                            scr.d_top8_ids.ptr,
                            scr.d_top8_wts.ptr,
                            bb_st,
                        )
                    },
                    "router_top8",
                )
            },
            |bb_st, scr| -> Result<(), String> {
                // Launched on bb_stream IMMEDIATELY after ev_router_ready — overlaps 100% with
                // pinned D2H (moe_stream) + parallel WHT + NVMe O_DIRECT + VRAM Q4 + CPU RAM MoE!
                cuda_sys::ck(
                    unsafe {
                        flact_gpu_quant_x_i8(
                            scr.d_h_norm.ptr,
                            HIDDEN as i32,
                            b,
                            scr.d_xi8_4k.ptr,
                            scr.d_xsc_4k.ptr,
                            bb_st,
                        )
                    },
                    "quant_shared_in",
                )?;
                cuda_sys::ck(
                    unsafe {
                        flact_gpu_shared_expert_q4(
                            sh_gate.data,
                            sh_gate.scales,
                            sh_up.data,
                            sh_up.scales,
                            sh_down.data,
                            sh_down.scales,
                            HIDDEN as i32,
                            2048,
                            b,
                            scr.d_xi8_4k.ptr,
                            scr.d_xsc_4k.ptr,
                            scr.d_sh_hid_f.ptr,
                            scr.d_sh_hid_i.ptr,
                            scr.d_sh_hid_sc.ptr,
                            scr.d_sh_out.ptr,
                            0,
                            bb_st,
                        )
                    },
                    "shared_expert_q4",
                )
            },
        )
    }

    /// Extensible GPU-overlapped layer runner accepting custom pre-router and shared-expert closures.
    ///
    /// Orchestrates the exact 4-way hardware overlap:
    /// 1. `launch_pre_router(bb_stream, gpu)` -> records `ev_router_ready`
    /// 2. `moe_stream` waits on `ev_router_ready` and DMAs ONLY `h_norm` + `top8_ids/wts` -> `ev_d2h_ready`
    /// 3. `bb_stream` IMMEDIATELY runs `launch_shared_q4` + async D2H `sh_out` -> `ev_shared_done`
    /// 4. Host waits on `ev_d2h_ready` (~15 us), immediately partitions + submits async NVMe `O_DIRECT`
    ///    reads BEFORE WHT, runs parallel `FastWhtQuantizer`, launches VRAM Q4 on `moe_stream`,
    ///    computes RAM Q4/Q3/Q2 on `CpuSpinPool`, streams cold NVMe `Base-2b`, joins `moe_stream` +
    ///    `ev_shared_done`, runs parallel `inv_wht_add_parallel`, and enqueues async H2D + `mHC_ffn_post`
    ///    straight into GPU-resident `d_x4` with ZERO host barrier before Layer `L + 1`!
    #[cfg(flact_cuda)]
    #[allow(clippy::too_many_arguments)]
    pub fn run_overlapped_layer_custom<FPre, FSh>(
        &mut self,
        slot_layer_id: usize,
        model_layer_idx: usize,
        batch: usize,
        vram_q4_ptrs: &[*const u8],
        signs_in: &[f32],
        signs_out: &[f32],
        dispatcher: &mut TierDispatcher,
        hotmap: Option<&LiveCodingHotmap>,
        launch_pre_router: FPre,
        launch_shared_q4: FSh,
    ) -> Result<OverlappedLayerStats, String>
    where
        FPre: FnOnce(*mut c_void, &GpuPipelineScratch) -> Result<(), String>,
        FSh: FnOnce(*mut c_void, &GpuPipelineScratch) -> Result<(), String>,
    {
        if batch == 0 || batch > MAX_BATCH {
            return Err(format!("invalid batch {batch} (expected 1..={MAX_BATCH})"));
        }
        let b = batch as i32;
        let t_layer0 = Instant::now();

        let bb_st = self.streams.bb_stream();
        let moe_st = self.streams.moe_stream();

        // Phase 1: Launch backbone up through Router Top-8 on `bb_stream` -> record `ev_router_ready`.
        launch_pre_router(bb_st, &self.gpu)?;
        self.streams.record_router_ready()?;

        // Phase 2: Immediately fork copy-engine D2H (`h_norm` + `top8`) on `moe_stream`
        // AND compute-engine `Shared Expert Q4` + `sh_out` D2H on `bb_stream` (ZERO host stall!).
        self.streams.moe_wait_router_ready()?;
        unsafe {
            self.pin_h_norm.copy_from_device_async(
                self.gpu.d_h_norm.ptr,
                batch * HIDDEN,
                moe_st,
            )?;
            self.pin_top8_ids.copy_from_device_async(
                self.gpu.d_top8_ids.ptr,
                batch * ROUTER_TOP_K,
                moe_st,
            )?;
            self.pin_top8_wts.copy_from_device_async(
                self.gpu.d_top8_wts.ptr,
                batch * ROUTER_TOP_K,
                moe_st,
            )?;
        }
        self.streams.record_d2h_ready()?;

        launch_shared_q4(bb_st, &self.gpu)?;
        unsafe {
            self.pin_sh_out.copy_from_device_async(
                self.gpu.d_sh_out.ptr,
                batch * HIDDEN,
                bb_st,
            )?;
        }
        self.streams.record_shared_done()?;

        // Phase 3: Wake host as soon as tiny Router + `h_norm` D2H lands (~15 us after Router!).
        self.streams.sync_d2h_ready()?;
        let backbone_to_router_us = t_layer0.elapsed().as_secs_f64() * 1e6;

        let t_moe0 = Instant::now();

        // Build zero-alloc stack-resident routed table straight from pinned `top8_ids/wts`.
        let mut routed_arr = [[(0usize, 0.0f32); ROUTER_TOP_K]; MAX_BATCH];
        {
            let ids = self.pin_top8_ids.as_slice();
            let wts = self.pin_top8_wts.as_slice();
            for (t, tok_slot) in routed_arr.iter_mut().enumerate().take(batch) {
                for (k, entry) in tok_slot.iter_mut().enumerate() {
                    let idx = t * ROUTER_TOP_K + k;
                    *entry = (ids[idx].max(0) as usize, wts[idx]);
                }
            }
            if let Some(hm) = hotmap {
                hm.record_top8_raw(model_layer_idx, batch, ids, wts);
            }
        }
        if dispatcher.config().record_telemetry {
            let res = dispatcher.residency();
            for tok in routed_arr.iter().take(batch) {
                for &(eid, _) in tok {
                    res.record_activation(slot_layer_id, eid);
                }
            }
        }

        // Partition batch across tiers BEFORE WHT so NVMe `O_DIRECT` cold reads start immediately!
        let part = dispatcher.partition_batch(slot_layer_id, &routed_arr[..batch]);
        let mut nvme_total_us = 0u64;
        let mut cpu_total_us = 0u64;

        let nvme_arc = dispatcher.nvme_reader().cloned();
        let (first_ssd, rest_ssd) = if part.ssd_list.is_empty() {
            (&part.ssd_list[..0], &part.ssd_list[..0])
        } else {
            let reader = nvme_arc.as_ref().ok_or_else(|| {
                format!(
                    "layer {slot_layer_id} has {} SSD cold misses but no NvmeColdReader configured",
                    part.ssd_list.len()
                )
            })?;
            let split = part.ssd_list.len().min(reader.pool().capacity());
            (&part.ssd_list[..split], &part.ssd_list[split..])
        };

        let first_cold_batch = if !first_ssd.is_empty() {
            let reader = nvme_arc.as_ref().unwrap();
            let mut ids = [0usize; 32];
            let cold_batch = if first_ssd.len() <= ids.len() {
                for (i, e) in first_ssd.iter().enumerate() {
                    ids[i] = e.expert_id;
                }
                let t0 = Instant::now();
                let h = reader.submit_cold_reads(slot_layer_id, &ids[..first_ssd.len()])?;
                nvme_total_us += t0.elapsed().as_micros() as u64;
                h
            } else {
                let ids_vec: Vec<usize> = first_ssd.iter().map(|e| e.expert_id).collect();
                let t0 = Instant::now();
                let h = reader.submit_cold_reads(slot_layer_id, &ids_vec)?;
                nvme_total_us += t0.elapsed().as_micros() as u64;
                h
            };
            Some(cold_batch)
        } else {
            None
        };

        // Phase 4: Parallel `FastWhtQuantizer` across `batch` threads (overlapped w/ SharedQ4 + NVMe!).
        let t_wht0 = Instant::now();
        self.quantizer.wht_and_quantize_parallel(
            &self.cpu_pool,
            self.pin_h_norm.as_slice(),
            signs_in,
            batch,
            &mut self.x_rot_scratch,
            self.pin_x_i8.as_mut_slice(),
            &mut self.xq,
        );
        // Copy inv_sc into pinned DMA buffer (and zero unused slots `batch..MAX_BATCH` for B>1 kernel).
        {
            let dst_sc = self.pin_x_inv_sc.as_mut_slice();
            for (t, slot) in dst_sc.iter_mut().enumerate().take(MAX_BATCH) {
                *slot = if t < batch { self.xq.inv_sc[t] } else { 0.0 };
            }
            if batch > 1 && batch < MAX_BATCH {
                self.pin_x_i8.as_mut_slice()[batch * HIDDEN..MAX_BATCH * HIDDEN].fill(0);
            }
        }
        let wht_quant_us = t_wht0.elapsed().as_secs_f64() * 1e6;

        // Phase 5: Launch GPU `VRAM Q4` MoE asynchronously via `moe_stream` (16 KB packed `i8` H2D!).
        let keep_k = dispatcher.config().keep_k_for_batch(batch);
        let mut gpu_moe_launched = false;
        if !part.vram_list.is_empty() && !vram_q4_ptrs.is_empty() {
            let mut ptrs_buf = [ptr::null::<u8>(); 32];
            let mut wts_buf = [0.0f32; 32];
            let mut n_vram = 0usize;
            for de in &part.vram_list {
                let s = de.slot as usize;
                if s < vram_q4_ptrs.len() && n_vram < ptrs_buf.len() {
                    ptrs_buf[n_vram] = vram_q4_ptrs[s];
                    let cnt = de.active_token_count().max(1) as f32;
                    wts_buf[n_vram] = de.total_weight() / cnt;
                    n_vram += 1;
                }
            }
            if n_vram > 0 {
                let upload_i8_elems = if batch == 1 { HIDDEN } else { MAX_BATCH * HIDDEN };
                let upload_sc_elems = if batch == 1 { 1 } else { MAX_BATCH };
                let y_zero_elems = if batch == 1 { HIDDEN } else { MAX_BATCH * HIDDEN };

                // Upload canonical quantized `i8` directly (4x smaller than f32 + skips quant kernel!).
                unsafe {
                    cuda_sys::ck(
                        cuda_sys::cudaMemcpyAsync(
                            self.gpu.d_moe_xi8.ptr as *mut c_void,
                            self.pin_x_i8.as_ptr() as *const c_void,
                            upload_i8_elems,
                            cuda_sys::CUDA_H2D,
                            moe_st,
                        ),
                        "moe_xi8_h2d_async",
                    )?;
                    self.pin_x_inv_sc.copy_to_device_async(
                        self.gpu.d_moe_xsc.ptr,
                        upload_sc_elems,
                        moe_st,
                    )?;
                }
                unsafe {
                    self.gpu.d_moe_y_rot.zero_async(y_zero_elems, moe_st)?;
                }
                self.streams.bridge_moe_to_default()?;

                // Execute in chunks of <= 16 experts (`MAX_EXP = 16` in `tier4_gpu.cu`).
                let mut off = 0usize;
                while off < n_vram {
                    let chunk = (n_vram - off).min(16);
                    cuda_sys::ck(
                        unsafe {
                            flact_gpu_run_q4_experts(
                                ptrs_buf[off..].as_ptr(),
                                wts_buf[off..].as_ptr(),
                                chunk as i32,
                                b,
                                keep_k as i32,
                                self.gpu.d_moe_xi8.ptr,
                                self.gpu.d_moe_xsc.ptr,
                                self.gpu.d_moe_gs.ptr,
                                self.gpu.d_moe_scores.ptr,
                                self.gpu.d_moe_act_idx.ptr,
                                self.gpu.d_moe_act_cnt.ptr,
                                self.gpu.d_moe_coeff.ptr,
                                self.gpu.d_moe_y_rot.ptr,
                            )
                        },
                        "flact_gpu_run_q4_experts",
                    )?;
                    off += chunk;
                }

                self.streams.bridge_default_to_moe()?;
                unsafe {
                    self.pin_moe_y_rot.copy_from_device_async(
                        self.gpu.d_moe_y_rot.ptr,
                        batch * HIDDEN,
                        moe_st,
                    )?;
                }
                gpu_moe_launched = true;
            }
        }

        // Phase 6: Compute CPU `RAM Q4/Q3/Q2` AVX-VNNI in parallel with SharedQ4 + VRAM Q4 + NVMe!
        self.y_rot_cpu[..batch * HIDDEN].fill(0.0);
        let cpu_threads = dispatcher.config().cpu_threads;
        if !part.ram_list.is_empty() {
            let t_cpu = Instant::now();
            Self::compute_ram_list_with_xq(
                &self.cpu_pool,
                &mut self.cpu_scratch,
                dispatcher.ram_store(),
                slot_layer_id,
                &part.ram_list,
                &self.xq,
                keep_k,
                cpu_threads,
                &mut self.y_rot_cpu[..batch * HIDDEN],
            )?;
            cpu_total_us += t_cpu.elapsed().as_micros() as u64;
        }

        // Phase 7: Stream each completing NVMe `O_DIRECT` cold expert directly onto `CpuSpinPool`!
        if let Some(cold_batch) = first_cold_batch {
            let reader = nvme_arc.as_ref().unwrap();
            loop {
                let t_wait = Instant::now();
                let next_opt = reader.wait_next_ready(&cold_batch);
                nvme_total_us += t_wait.elapsed().as_micros() as u64;
                let Some(item_res) = next_opt else {
                    break;
                };
                let (item_idx, _eid, buf_slice) = item_res?;
                let meta = first_ssd[item_idx];
                let view = cold_batch.base2_view(buf_slice);
                let t_cpu = Instant::now();
                run_q2_cpu_masked_add(
                    &self.cpu_pool,
                    &mut self.cpu_scratch,
                    &[(view, meta.tok_mask, meta.per_tok_weight)],
                    &self.xq,
                    keep_k,
                    cpu_threads,
                    &mut self.y_rot_cpu[..batch * HIDDEN],
                );
                cpu_total_us += t_cpu.elapsed().as_micros() as u64;
            }
        }
        if !rest_ssd.is_empty() {
            let reader = nvme_arc.as_ref().unwrap();
            let cap = reader.pool().capacity();
            for chunk in rest_ssd.chunks(cap) {
                let ids: Vec<usize> = chunk.iter().map(|e| e.expert_id).collect();
                let t_sub = Instant::now();
                let cold_batch = reader.submit_cold_reads(slot_layer_id, &ids)?;
                nvme_total_us += t_sub.elapsed().as_micros() as u64;
                loop {
                    let t_wait = Instant::now();
                    let next_opt = reader.wait_next_ready(&cold_batch);
                    nvme_total_us += t_wait.elapsed().as_micros() as u64;
                    let Some(item_res) = next_opt else {
                        break;
                    };
                    let (item_idx, _eid, buf_slice) = item_res?;
                    let meta = chunk[item_idx];
                    let view = cold_batch.base2_view(buf_slice);
                    let t_cpu = Instant::now();
                    run_q2_cpu_masked_add(
                        &self.cpu_pool,
                        &mut self.cpu_scratch,
                        &[(view, meta.tok_mask, meta.per_tok_weight)],
                        &self.xq,
                        keep_k,
                        cpu_threads,
                        &mut self.y_rot_cpu[..batch * HIDDEN],
                    );
                    cpu_total_us += t_cpu.elapsed().as_micros() as u64;
                }
            }
        }

        // Phase 8: Join `moe_stream` (GPU VRAM Q4) and sum into rotated output.
        if gpu_moe_launched {
            self.streams.sync_moe_stream()?;
            let gpu_y = self.pin_moe_y_rot.as_slice();
            let dst = &mut self.y_rot_cpu[..batch * HIDDEN];
            for i in 0..batch * HIDDEN {
                dst[i] += gpu_y[i];
            }
        }

        // Phase 9: Join `ev_shared_done` (normally 0 us!) -> parallel `inv_rwht + sh_out` ->
        // async pinned H2D + `mHC_ffn_post` straight into GPU-resident `d_x4` for Layer L+1!
        self.streams.sync_shared_done()?;
        let pp = self.ffn_ping_pong;
        self.ffn_ping_pong ^= 1;

        self.quantizer.inv_wht_add_parallel(
            &self.cpu_pool,
            &self.y_rot_cpu[..batch * HIDDEN],
            signs_out,
            self.pin_sh_out.as_slice(),
            batch,
            self.pin_ffn_out[pp].as_mut_slice(),
        );

        unsafe {
            self.pin_ffn_out[pp].copy_to_device_async(
                self.gpu.d_h_out.ptr,
                batch * HIDDEN,
                bb_st,
            )?;
        }
        cuda_sys::ck(
            unsafe {
                flact_gpu_mhc_postmix(
                    self.gpu.d_coeffs.ptr,
                    self.gpu.d_x4_mid.ptr,
                    self.gpu.d_h_out.ptr,
                    b,
                    self.gpu.d_x4.ptr,
                    bb_st,
                )
            },
            "mhc_ffn_post",
        )?;
        // Intentionally NO stream sync here: Layer L+1 enqueues immediately behind `mhc_ffn_post`!

        let moe_overlapped_us = t_moe0.elapsed().as_secs_f64() * 1e6;
        let total_us = t_layer0.elapsed().as_secs_f64() * 1e6;

        Ok(OverlappedLayerStats {
            backbone_to_router_us,
            wht_quant_us,
            moe_overlapped_us,
            total_us,
            dispatch: LayerDispatchStats {
                vram_hits: part.vram_list.len(),
                ram_hits: part.ram_list.len(),
                ssd_misses: part.ssd_list.len(),
                ssd_dropped: part.ssd_dropped,
                nvme_us: nvme_total_us,
                cpu_us: cpu_total_us,
                total_us: moe_overlapped_us as u64,
                vram_renorm: part.vram_renorm,
                dropped_rank0_mask: part.dropped_rank0_mask,
            },
        })
    }

    /// Portable (CPU + NVMe + optional GPU closure) zero-allocation overlapped MoE step.
    ///
    /// Executes the exact same optimized host pipeline on both CUDA and non-CUDA hosts:
    /// early NVMe `O_DIRECT` submission before WHT -> parallel [`FastWhtQuantizer`] ->
    /// RAM `Q4/Q3/Q2` AVX-VNNI + streaming NVMe `Base-2b` -> parallel fused `inv_wht_add_parallel`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_host_moe_step<R, F>(
        &mut self,
        slot_layer_id: usize,
        model_layer_idx: usize,
        batch: usize,
        h_norm: &[f32],
        sh_out: &[f32],
        routed: &[R],
        signs_in: &[f32],
        signs_out: &[f32],
        dispatcher: &mut TierDispatcher,
        hotmap: Option<&LiveCodingHotmap>,
        gpu_vram_runner: F,
        ffn_out: &mut [f32],
    ) -> Result<OverlappedLayerStats, String>
    where
        R: AsRef<[(usize, f32)]>,
        F: FnOnce(&[DispatchedExpert], &[i8], &[f32], &mut [f32]) -> Result<bool, String>,
    {
        if batch == 0 || batch > MAX_BATCH {
            return Err(format!("invalid batch {batch} (expected 1..={MAX_BATCH})"));
        }
        if h_norm.len() < batch * HIDDEN
            || sh_out.len() < batch * HIDDEN
            || ffn_out.len() < batch * HIDDEN
            || routed.len() < batch
        {
            return Err("buffer length mismatch in run_host_moe_step".into());
        }

        let t0 = Instant::now();
        if let Some(hm) = hotmap {
            hm.record_batch_routes(model_layer_idx, &routed[..batch]);
        }
        if dispatcher.config().record_telemetry {
            let res = dispatcher.residency();
            for tok in routed.iter().take(batch) {
                for &(eid, _) in tok.as_ref() {
                    res.record_activation(slot_layer_id, eid);
                }
            }
        }

        let part = dispatcher.partition_batch(slot_layer_id, &routed[..batch]);
        let mut nvme_total_us = 0u64;
        let mut cpu_total_us = 0u64;

        let nvme_arc = dispatcher.nvme_reader().cloned();
        let (first_ssd, rest_ssd) = if part.ssd_list.is_empty() {
            (&part.ssd_list[..0], &part.ssd_list[..0])
        } else {
            let reader = nvme_arc.as_ref().ok_or_else(|| {
                format!(
                    "layer {slot_layer_id} has {} SSD cold misses but no NvmeColdReader configured",
                    part.ssd_list.len()
                )
            })?;
            let split = part.ssd_list.len().min(reader.pool().capacity());
            (&part.ssd_list[..split], &part.ssd_list[split..])
        };

        let first_cold = if !first_ssd.is_empty() {
            let reader = nvme_arc.as_ref().unwrap();
            let ids: Vec<usize> = first_ssd.iter().map(|e| e.expert_id).collect();
            let t_sub = Instant::now();
            let b = reader.submit_cold_reads(slot_layer_id, &ids)?;
            nvme_total_us += t_sub.elapsed().as_micros() as u64;
            Some(b)
        } else {
            None
        };

        let t_wht = Instant::now();
        self.quantizer.wht_and_quantize_parallel(
            &self.cpu_pool,
            h_norm,
            signs_in,
            batch,
            &mut self.x_rot_scratch,
            self.pin_x_i8.as_mut_slice(),
            &mut self.xq,
        );
        let wht_quant_us = t_wht.elapsed().as_secs_f64() * 1e6;

        self.y_rot_cpu[..batch * HIDDEN].fill(0.0);
        let keep_k = dispatcher.config().keep_k_for_batch(batch);
        let cpu_threads = dispatcher.config().cpu_threads;

        if !part.vram_list.is_empty() {
            self.pin_moe_y_rot.as_mut_slice()[..batch * HIDDEN].fill(0.0);
            let ran = gpu_vram_runner(
                &part.vram_list,
                &self.pin_x_i8.as_slice()[..batch * HIDDEN],
                &self.xq.inv_sc[..batch],
                &mut self.pin_moe_y_rot.as_mut_slice()[..batch * HIDDEN],
            )?;
            if ran {
                let g = self.pin_moe_y_rot.as_slice();
                for (dst, &gv) in self.y_rot_cpu[..batch * HIDDEN].iter_mut().zip(g.iter()) {
                    *dst += gv;
                }
            }
        }

        if !part.ram_list.is_empty() {
            let t_cpu = Instant::now();
            Self::compute_ram_list_with_xq(
                &self.cpu_pool,
                &mut self.cpu_scratch,
                dispatcher.ram_store(),
                slot_layer_id,
                &part.ram_list,
                &self.xq,
                keep_k,
                cpu_threads,
                &mut self.y_rot_cpu[..batch * HIDDEN],
            )?;
            cpu_total_us += t_cpu.elapsed().as_micros() as u64;
        }

        if let Some(cold_batch) = first_cold {
            let reader = nvme_arc.as_ref().unwrap();
            loop {
                let t_wait = Instant::now();
                let next_opt = reader.wait_next_ready(&cold_batch);
                nvme_total_us += t_wait.elapsed().as_micros() as u64;
                let Some(item_res) = next_opt else {
                    break;
                };
                let (item_idx, _eid, buf_slice) = item_res?;
                let meta = first_ssd[item_idx];
                let view = cold_batch.base2_view(buf_slice);
                let t_cpu = Instant::now();
                run_q2_cpu_masked_add(
                    &self.cpu_pool,
                    &mut self.cpu_scratch,
                    &[(view, meta.tok_mask, meta.per_tok_weight)],
                    &self.xq,
                    keep_k,
                    cpu_threads,
                    &mut self.y_rot_cpu[..batch * HIDDEN],
                );
                cpu_total_us += t_cpu.elapsed().as_micros() as u64;
            }
        }

        if !rest_ssd.is_empty() {
            let reader = nvme_arc.as_ref().unwrap();
            let cap = reader.pool().capacity();
            for chunk in rest_ssd.chunks(cap) {
                let ids: Vec<usize> = chunk.iter().map(|e| e.expert_id).collect();
                let t_sub = Instant::now();
                let cold_batch = reader.submit_cold_reads(slot_layer_id, &ids)?;
                nvme_total_us += t_sub.elapsed().as_micros() as u64;
                loop {
                    let t_wait = Instant::now();
                    let next_opt = reader.wait_next_ready(&cold_batch);
                    nvme_total_us += t_wait.elapsed().as_micros() as u64;
                    let Some(item_res) = next_opt else {
                        break;
                    };
                    let (item_idx, _eid, buf_slice) = item_res?;
                    let meta = chunk[item_idx];
                    let view = cold_batch.base2_view(buf_slice);
                    let t_cpu = Instant::now();
                    run_q2_cpu_masked_add(
                        &self.cpu_pool,
                        &mut self.cpu_scratch,
                        &[(view, meta.tok_mask, meta.per_tok_weight)],
                        &self.xq,
                        keep_k,
                        cpu_threads,
                        &mut self.y_rot_cpu[..batch * HIDDEN],
                    );
                    cpu_total_us += t_cpu.elapsed().as_micros() as u64;
                }
            }
        }

        self.quantizer.inv_wht_add_parallel(
            &self.cpu_pool,
            &self.y_rot_cpu[..batch * HIDDEN],
            signs_out,
            sh_out,
            batch,
            ffn_out,
        );

        let total_us = t0.elapsed().as_secs_f64() * 1e6;
        Ok(OverlappedLayerStats {
            backbone_to_router_us: 0.0,
            wht_quant_us,
            moe_overlapped_us: total_us,
            total_us,
            dispatch: LayerDispatchStats {
                vram_hits: part.vram_list.len(),
                ram_hits: part.ram_list.len(),
                ssd_misses: part.ssd_list.len(),
                ssd_dropped: part.ssd_dropped,
                nvme_us: nvme_total_us,
                cpu_us: cpu_total_us,
                total_us: total_us as u64,
                vram_renorm: part.vram_renorm,
                dropped_rank0_mask: part.dropped_rank0_mask,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_ram_list_with_xq(
        pool: &CpuSpinPool,
        scratch: &mut CpuScratch,
        ram_store: &crate::tier_dispatcher::CpuRamExpertStore,
        layer: usize,
        ram_list: &[DispatchedExpert],
        xq: &QuantInputBatch,
        keep_k: usize,
        cpu_threads: usize,
        y_rot_out: &mut [f32],
    ) -> Result<(), String> {
        let mut q4_batch: Vec<(&CpuQ4Expert, u8, [f32; MAX_BATCH])> = Vec::new();
        let mut q3_batch: Vec<(ExpertBase2View<'_>, ExpertLsb1View<'_>, u8, [f32; MAX_BATCH])> =
            Vec::new();
        let mut q2_batch: Vec<(ExpertBase2View<'_>, u8, [f32; MAX_BATCH])> = Vec::new();

        for exp in ram_list {
            let stored = ram_store.get(layer, exp.expert_id).ok_or_else(|| {
                format!(
                    "RAM expert (layer={layer}, exp={}) missing from CpuRamExpertStore",
                    exp.expert_id
                )
            })?;
            match stored {
                CpuRamExpert::Q4(q4) => {
                    q4_batch.push((q4.as_ref(), exp.tok_mask, exp.per_tok_weight));
                }
                CpuRamExpert::Q3Owned { base2, lsb1 } => {
                    if exp.tier == ExpertTier::RamQ2 {
                        q2_batch.push((base2.view(), exp.tok_mask, exp.per_tok_weight));
                    } else {
                        q3_batch.push((
                            base2.view(),
                            lsb1.view(),
                            exp.tok_mask,
                            exp.per_tok_weight,
                        ));
                    }
                }
                CpuRamExpert::Q2Owned { base2 } => {
                    q2_batch.push((base2.view(), exp.tok_mask, exp.per_tok_weight));
                }
                CpuRamExpert::FlactV2 {
                    layer: flact,
                    exp_id,
                    use_q3,
                } => {
                    let b2 = flact.expert_base2(*exp_id);
                    if *use_q3 && exp.tier != ExpertTier::RamQ2 {
                        if let Some(l1) = flact.expert_lsb1(*exp_id) {
                            q3_batch.push((b2, l1, exp.tok_mask, exp.per_tok_weight));
                        } else {
                            q2_batch.push((b2, exp.tok_mask, exp.per_tok_weight));
                        }
                    } else {
                        q2_batch.push((b2, exp.tok_mask, exp.per_tok_weight));
                    }
                }
            }
        }

        if !q4_batch.is_empty() {
            run_q4_cpu_masked_add(pool, scratch, &q4_batch, xq, keep_k, cpu_threads, y_rot_out);
        }
        if !q3_batch.is_empty() {
            run_q3_cpu_masked_add(pool, scratch, &q3_batch, xq, keep_k, cpu_threads, y_rot_out);
        }
        if !q2_batch.is_empty() {
            run_q2_cpu_masked_add(pool, scratch, &q2_batch, xq, keep_k, cpu_threads, y_rot_out);
        }
        Ok(())
    }
}

// =========================================================================
// 6. LiveCodingHotmap (Online LFU/LRU Hotmap Recorder & Dynamic Promoter)
// =========================================================================

#[inline(always)]
const fn tier_priority(t: ExpertTier) -> u8 {
    match t {
        ExpertTier::VramQ4 => 7,
        ExpertTier::VramQ2 => 6,
        ExpertTier::RamQ4 => 5,
        ExpertTier::RamQ3 => 4,
        ExpertTier::RamQ2 => 3,
        ExpertTier::RamQ2Half => 2,
        ExpertTier::RamSign1 => 1,
        ExpertTier::SsdQ2 => 0,
    }
}

/// Target per-layer expert slot capacities across the 4 fast tiers (remaining experts stay `SsdQ2`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TierBudget {
    pub vram_q4: usize,
    pub ram_q4: usize,
    pub ram_q3: usize,
    pub ram_q2: usize,
}

impl TierBudget {
    #[inline]
    pub const fn new(vram_q4: usize, ram_q4: usize, ram_q3: usize, ram_q2: usize) -> Self {
        Self {
            vram_q4,
            ram_q4,
            ram_q3,
            ram_q2,
        }
    }

    #[inline]
    pub fn from_allocation(summary: &CodingAllocationSummary) -> Self {
        Self {
            vram_q4: summary.vram_q4_per_layer,
            ram_q4: summary.ram_q4_per_layer,
            ram_q3: summary.ram_q3_per_layer,
            ram_q2: summary.ram_q2_per_layer,
        }
    }

    /// Derive budget matching the exact slot counts currently resident in `layer`.
    #[inline]
    pub fn from_layer_residency(layer: &LayerResidency) -> Self {
        let counts = layer.tier_counts();
        Self {
            vram_q4: counts[0],
            ram_q4: counts[1],
            ram_q3: counts[2],
            ram_q2: counts[3],
        }
    }

    #[inline(always)]
    pub const fn total_fast(&self) -> usize {
        self.vram_q4 + self.ram_q4 + self.ram_q3 + self.ram_q2
    }
}

/// One expert tier move (promotion or demotion) computed by [`LiveCodingHotmap::compute_promotion_plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertTierMove {
    pub expert_id: usize,
    pub from_tier: ExpertTier,
    pub to_tier: ExpertTier,
    pub hits: u64,
    pub last_step: u64,
    pub rank: usize,
}

/// Complete promotion/demotion diff for a single MoE layer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LayerPromotionPlan {
    pub model_layer_idx: usize,
    /// Experts moving UP into a faster or higher-precision tier (sorted hottest-first).
    pub promotions: Vec<ExpertTierMove>,
    /// Experts moving DOWN to free slots for promoted experts (sorted coldest-first).
    pub demotions: Vec<ExpertTierMove>,
    /// Observed fast-tier hit rate BEFORE applying moves, in basis points (`0..=10000`).
    pub before_fast_hit_rate_bps: u32,
    /// Observed fast-tier hit rate AFTER applying moves, in basis points (`0..=10000`).
    pub after_fast_hit_rate_bps: u32,
    /// Full desired tier assignment for every expert `0..num_experts`.
    pub target_tiers: Vec<ExpertTier>,
}

impl LayerPromotionPlan {
    #[inline]
    pub fn before_fast_hit_rate(&self) -> f64 {
        self.before_fast_hit_rate_bps as f64 / 10_000.0
    }

    #[inline]
    pub fn after_fast_hit_rate(&self) -> f64 {
        self.after_fast_hit_rate_bps as f64 / 10_000.0
    }

    #[inline]
    pub fn is_noop(&self) -> bool {
        self.promotions.is_empty() && self.demotions.is_empty()
    }
}

struct AtomicExpertStats {
    hits: AtomicU64,
    weight_fp: AtomicU64,
    last_step: AtomicU64,
}

impl AtomicExpertStats {
    fn new() -> Self {
        Self {
            hits: AtomicU64::new(0),
            weight_fp: AtomicU64::new(0),
            last_step: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    fn record(&self, weight: f32, step: u64) {
        self.hits.fetch_add(1, Ordering::Relaxed);
        if weight.is_finite() && weight > 0.0 {
            let fp = ((weight as f64) * WEIGHT_FP_SCALE).round() as u64;
            if fp > 0 {
                self.weight_fp.fetch_add(fp, Ordering::Relaxed);
            }
        }
        self.last_step.store(step, Ordering::Relaxed);
    }

    #[inline(always)]
    fn snapshot(&self) -> (u64, u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.weight_fp.load(Ordering::Relaxed),
            self.last_step.load(Ordering::Relaxed),
        )
    }

    fn decay(&self, shift: u32) {
        if shift == 0 {
            return;
        }
        let h = self.hits.load(Ordering::Relaxed) >> shift;
        let w = self.weight_fp.load(Ordering::Relaxed) >> shift;
        self.hits.store(h, Ordering::Relaxed);
        self.weight_fp.store(w, Ordering::Relaxed);
    }
}

struct LiveLayerStats {
    model_layer_idx: usize,
    experts: Vec<AtomicExpertStats>,
    tokens_observed: AtomicU64,
}

impl LiveLayerStats {
    fn new(model_layer_idx: usize, num_experts: usize) -> Self {
        let experts = (0..num_experts).map(|_| AtomicExpertStats::new()).collect();
        Self {
            model_layer_idx,
            experts,
            tokens_observed: AtomicU64::new(0),
        }
    }
}

/// Online Coding-Domain LFU/LRU Hotmap Recorder & Dynamic Tier Promoter.
///
/// Tracks real router Top-8 activations across prompts and sessions with lock-free atomics,
/// exports exact JSON compatible with BOTH `flact_compile::backbone_compile::CodingHotmap::load`
/// and `scripts/stream_compile_glm53.py --coding-hotmap`, and computes concrete per-layer
/// promotion/demotion diffs so hot coding experts migrate into `VRAM Q4` / `RAM Q3` / `RAM Q2`.
pub struct LiveCodingHotmap {
    profile: String,
    num_experts: usize,
    layers: Vec<LiveLayerStats>,
    layer_to_slot: HashMap<usize, usize>,
    step_counter: AtomicU64,
}

impl LiveCodingHotmap {
    /// Create a recorder tracking an arbitrary set of MoE model layer indices (e.g., `&[3, 4]`
    /// or `&(3..=44).collect::<Vec<_>>()`).
    pub fn new(profile: impl Into<String>, layer_indices: &[usize], num_experts: usize) -> Self {
        let mut sorted_unique: Vec<usize> = layer_indices.to_vec();
        sorted_unique.sort_unstable();
        sorted_unique.dedup();

        let mut layers = Vec::with_capacity(sorted_unique.len());
        let mut layer_to_slot = HashMap::with_capacity(sorted_unique.len());
        for (slot, &lid) in sorted_unique.iter().enumerate() {
            layers.push(LiveLayerStats::new(lid, num_experts));
            layer_to_slot.insert(lid, slot);
        }

        Self {
            profile: profile.into(),
            num_experts,
            layers,
            layer_to_slot,
            step_counter: AtomicU64::new(0),
        }
    }

    /// Convenience constructor for all 42 `GLM-5.3-Flash` MoE layers (`3..=44`, `288` experts).
    pub fn new_glm53(profile: impl Into<String>) -> Self {
        let ids: Vec<usize> = (3..=44).collect();
        Self::new(profile, &ids, NUM_EXPERTS)
    }

    /// Seed a live hotmap directly from an existing [`ModelResidency`]'s atomic LFU counters.
    pub fn from_model_residency(
        profile: impl Into<String>,
        slot_to_model_layer: &[usize],
        residency: &ModelResidency,
    ) -> Self {
        let hm = Self::new(profile, slot_to_model_layer, residency.num_experts());
        let counts = residency.export_hotmap();
        for (slot, &lid) in slot_to_model_layer.iter().enumerate() {
            let Some(&dst_slot) = hm.layer_to_slot.get(&lid) else {
                continue;
            };
            let Some(layer_counts) = counts.get(slot) else {
                continue;
            };
            let dst = &hm.layers[dst_slot];
            for (eid, &c) in layer_counts.iter().enumerate().take(hm.num_experts) {
                if c > 0 {
                    dst.experts[eid].hits.store(c, Ordering::Relaxed);
                    dst.experts[eid]
                        .weight_fp
                        .store(c.saturating_mul(WEIGHT_FP_SCALE as u64), Ordering::Relaxed);
                    dst.experts[eid].last_step.store(1, Ordering::Relaxed);
                }
            }
        }
        hm
    }

    #[inline]
    pub fn profile(&self) -> &str {
        &self.profile
    }

    #[inline]
    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    #[inline]
    pub fn layer_indices(&self) -> Vec<usize> {
        self.layers.iter().map(|l| l.model_layer_idx).collect()
    }

    /// Seed or merge an on-disk [`CodingHotmap`] prior into this live recorder across sessions.
    pub fn merge_from_coding_hotmap(
        &self,
        hotmap: &CodingHotmap,
        q4_seed_hits: u64,
        q3_seed_hits: u64,
    ) {
        let step = self.step_counter.fetch_add(1, Ordering::Relaxed) + 1;
        for (&lid, tiers) in &hotmap.layers {
            let Some(&slot) = self.layer_to_slot.get(&lid) else {
                continue;
            };
            let dst = &self.layers[slot];
            for &eid in &tiers.q4_experts {
                if eid < self.num_experts && q4_seed_hits > 0 {
                    dst.experts[eid].hits.fetch_add(q4_seed_hits, Ordering::Relaxed);
                    dst.experts[eid].weight_fp.fetch_add(
                        q4_seed_hits.saturating_mul(WEIGHT_FP_SCALE as u64),
                        Ordering::Relaxed,
                    );
                    dst.experts[eid].last_step.store(step, Ordering::Relaxed);
                }
            }
            for &eid in &tiers.q3_experts {
                if eid < self.num_experts && q3_seed_hits > 0 {
                    dst.experts[eid].hits.fetch_add(q3_seed_hits, Ordering::Relaxed);
                    dst.experts[eid].weight_fp.fetch_add(
                        q3_seed_hits.saturating_mul(WEIGHT_FP_SCALE as u64),
                        Ordering::Relaxed,
                    );
                    dst.experts[eid].last_step.store(step, Ordering::Relaxed);
                }
            }
        }
    }

    /// Record one token's `(expert_id, router_weight)` activations for `model_layer_idx`.
    #[inline]
    pub fn record_token_routes(&self, model_layer_idx: usize, routes: &[(usize, f32)]) {
        let Some(&slot) = self.layer_to_slot.get(&model_layer_idx) else {
            return;
        };
        let layer = &self.layers[slot];
        let step = self.step_counter.fetch_add(1, Ordering::Relaxed) + 1;
        layer.tokens_observed.fetch_add(1, Ordering::Relaxed);
        for &(eid, w) in routes {
            if eid < self.num_experts {
                layer.experts[eid].record(w, step);
            }
        }
    }

    /// Record a batch (`1..=4`) of token route lists for `model_layer_idx`.
    #[inline]
    pub fn record_batch_routes<R: AsRef<[(usize, f32)]>>(
        &self,
        model_layer_idx: usize,
        routed: &[R],
    ) {
        let Some(&slot) = self.layer_to_slot.get(&model_layer_idx) else {
            return;
        };
        let layer = &self.layers[slot];
        let step = self.step_counter.fetch_add(1, Ordering::Relaxed) + 1;
        layer
            .tokens_observed
            .fetch_add(routed.len() as u64, Ordering::Relaxed);
        for tok in routed {
            for &(eid, w) in tok.as_ref() {
                if eid < self.num_experts {
                    layer.experts[eid].record(w, step);
                }
            }
        }
    }

    /// Zero-allocation recording directly from raw pinned Top-8 router output arrays.
    #[inline]
    pub fn record_top8_raw(
        &self,
        model_layer_idx: usize,
        batch: usize,
        top8_ids: &[i32],
        top8_wts: &[f32],
    ) {
        let Some(&slot) = self.layer_to_slot.get(&model_layer_idx) else {
            return;
        };
        let layer = &self.layers[slot];
        let step = self.step_counter.fetch_add(1, Ordering::Relaxed) + 1;
        layer.tokens_observed.fetch_add(batch as u64, Ordering::Relaxed);
        let n = (batch * ROUTER_TOP_K).min(top8_ids.len()).min(top8_wts.len());
        for i in 0..n {
            let eid = top8_ids[i];
            if eid >= 0 && (eid as usize) < self.num_experts {
                layer.experts[eid as usize].record(top8_wts[i], step);
            }
        }
    }

    /// Exponentially age all counters (`>>= shift`) so long-running sessions adapt rapidly
    /// when switching coding languages or domains.
    pub fn decay_counters(&self, shift: u32) {
        for layer in &self.layers {
            for e in &layer.experts {
                e.decay(shift);
            }
        }
    }

    /// Total tokens observed for `model_layer_idx`.
    pub fn tokens_observed(&self, model_layer_idx: usize) -> u64 {
        self.layer_to_slot
            .get(&model_layer_idx)
            .map_or(0, |&s| self.layers[s].tokens_observed.load(Ordering::Relaxed))
    }

    /// Snapshot raw `(hits, weight_fp, last_step)` for `(model_layer_idx, expert_id)`.
    pub fn expert_stats(&self, model_layer_idx: usize, expert_id: usize) -> (u64, u64, u64) {
        self.layer_to_slot
            .get(&model_layer_idx)
            .and_then(|&s| self.layers[s].experts.get(expert_id))
            .map_or((0, 0, 0), AtomicExpertStats::snapshot)
    }

    /// Return all expert IDs `0..num_experts` for `model_layer_idx` sorted hottest-first by
    /// total routing weight mass (falling back to LFU `hits`), tie-broken by LRU `last_step`,
    /// then `expert_id` ascending.
    pub fn ranked_experts(&self, model_layer_idx: usize) -> Vec<usize> {
        let Some(&slot) = self.layer_to_slot.get(&model_layer_idx) else {
            return (0..self.num_experts).collect();
        };
        let layer = &self.layers[slot];
        let mut stats: Vec<(usize, u64, u64, u64)> = layer
            .experts
            .iter()
            .enumerate()
            .map(|(eid, e)| {
                let (h, w, step) = e.snapshot();
                (eid, h, w, step)
            })
            .collect();
        let any_weight = stats.iter().any(|&(_, _, w, _)| w > 0);
        stats.sort_unstable_by(|a, b| {
            let ord = if any_weight {
                b.2.cmp(&a.2).then_with(|| b.1.cmp(&a.1))
            } else {
                b.1.cmp(&a.1)
            };
            ord.then_with(|| b.3.cmp(&a.3)).then_with(|| a.0.cmp(&b.0))
        });
        stats.into_iter().map(|(eid, _, _, _)| eid).collect()
    }

    /// Normalized frequency distribution (descending, summing to `1.0`) ready for
    /// `crate::coding_profile::optimize_coding_allocation`.
    pub fn ranked_frequencies_desc(&self, model_layer_idx: usize) -> Vec<f64> {
        let Some(&slot) = self.layer_to_slot.get(&model_layer_idx) else {
            return vec![1.0 / self.num_experts.max(1) as f64; self.num_experts];
        };
        let layer = &self.layers[slot];
        let mut vals: Vec<f64> = layer
            .experts
            .iter()
            .map(|e| {
                let (h, w, _) = e.snapshot();
                if w > 0 {
                    w as f64
                } else {
                    h as f64
                }
            })
            .collect();
        vals.sort_unstable_by(|a, b| b.total_cmp(a));
        let sum: f64 = vals.iter().sum();
        if sum > 0.0 {
            for v in &mut vals {
                *v /= sum;
            }
        } else if !vals.is_empty() {
            let u = 1.0 / vals.len() as f64;
            vals.fill(u);
        }
        vals
    }

    /// Build an in-memory `flact_compile::backbone_compile::CodingHotmap` with disjoint top-`n_q4`
    /// (`q4_experts`) and next-`n_q3` (`q3_experts`) coding specialists per layer.
    pub fn export_coding_hotmap(&self, n_q4: usize, n_q3: usize) -> CodingHotmap {
        let mut layers = BTreeMap::new();
        for layer in &self.layers {
            let ranked = self.ranked_experts(layer.model_layer_idx);
            let q4_end = n_q4.min(ranked.len());
            let q3_end = (q4_end + n_q3).min(ranked.len());
            layers.insert(
                layer.model_layer_idx,
                LayerCodingTiers {
                    q4_experts: ranked[..q4_end].to_vec(),
                    q3_experts: ranked[q4_end..q3_end].to_vec(),
                },
            );
        }
        CodingHotmap {
            profile: self.profile.clone(),
            layers,
        }
    }

    /// Serialize to exact JSON compatible with BOTH `flact_compile::backbone_compile::CodingHotmap::load`
    /// AND `scripts/stream_compile_glm53.py --coding-hotmap`.
    pub fn export_json(&self, n_q4: usize, n_q3: usize) -> String {
        let hotmap = self.export_coding_hotmap(n_q4, n_q3);
        let total_tokens: u64 = self
            .layers
            .iter()
            .map(|l| l.tokens_observed.load(Ordering::Relaxed))
            .max()
            .unwrap_or(0);

        let mut out = String::with_capacity(self.layers.len() * 256 + 256);
        out.push_str("{\n");
        out.push_str("  \"version\": 1,\n");
        out.push_str("  \"profile\": \"");
        push_json_escaped(&mut out, &hotmap.profile);
        out.push_str("\",\n");
        out.push_str(&format!("  \"default_q4_per_layer\": {n_q4},\n"));
        out.push_str(&format!("  \"default_q3_per_layer\": {n_q3},\n"));
        out.push_str(&format!("  \"total_tokens_observed\": {total_tokens},\n"));
        out.push_str("  \"layers\": {\n");

        let n_layers = hotmap.layers.len();
        for (idx, (&lid, tiers)) in hotmap.layers.iter().enumerate() {
            out.push_str(&format!("    \"{lid}\": {{\"q4\": ["));
            for (i, &e) in tiers.q4_experts.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&e.to_string());
            }
            out.push_str("], \"q3\": [");
            for (i, &e) in tiers.q3_experts.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&e.to_string());
            }
            out.push_str("]}");
            if idx + 1 < n_layers {
                out.push(',');
            }
            out.push('\n');
        }
        out.push_str("  }\n");
        out.push_str("}\n");
        out
    }

    /// Atomically persist the coding hotmap JSON to disk (`path.tmp` -> `rename`).
    pub fn save_json(&self, path: &Path, n_q4: usize, n_q3: usize) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("mkdir {:?}: {e}", parent))?;
            }
        }
        let json = self.export_json(n_q4, n_q3);
        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(".tmp");
        let tmp_path = std::path::PathBuf::from(tmp_os);
        fs::write(&tmp_path, json.as_bytes())
            .map_err(|e| format!("write {:?}: {e}", tmp_path))?;
        fs::rename(&tmp_path, path)
            .map_err(|e| format!("rename {:?} -> {:?}: {e}", tmp_path, path))
    }

    /// Compute the concrete promotion/demotion diff between `current` [`LayerResidency`] and the
    /// hotmap-optimal placement under `budget`.
    ///
    /// - Experts with `hits >= min_hits_to_promote` are ranked strictly by observed hotmap priority.
    /// - Experts below `min_hits_to_promote` keep their relative current-tier priority first so
    ///   unvisited slots do not needlessly churn during cold-start warm-up.
    /// - Target slot counts strictly respect `budget` (`vram_q4`, `ram_q4`, `ram_q3`, `ram_q2`).
    pub fn compute_promotion_plan(
        &self,
        model_layer_idx: usize,
        current: &LayerResidency,
        budget: TierBudget,
        min_hits_to_promote: u64,
    ) -> LayerPromotionPlan {
        let n = current.len().min(self.num_experts);
        let mut meta: Vec<(usize, u64, u64, u64, ExpertTier)> = Vec::with_capacity(n);
        let mut any_weight = false;
        let mut total_hits = 0u64;
        let mut before_fast_hits = 0u64;

        for eid in 0..n {
            let (hits, wfp, step) = self.expert_stats(model_layer_idx, eid);
            let cur_tier = current.tier(eid);
            if wfp > 0 {
                any_weight = true;
            }
            total_hits = total_hits.saturating_add(hits);
            if cur_tier != ExpertTier::SsdQ2 {
                before_fast_hits = before_fast_hits.saturating_add(hits);
            }
            meta.push((eid, hits, wfp, step, cur_tier));
        }

        meta.sort_unstable_by(|a, b| {
            let a_active = a.1 >= min_hits_to_promote;
            let b_active = b.1 >= min_hits_to_promote;
            b_active
                .cmp(&a_active)
                .then_with(|| {
                    if a_active {
                        if any_weight {
                            b.2.cmp(&a.2).then_with(|| b.1.cmp(&a.1))
                        } else {
                            b.1.cmp(&a.1)
                        }
                        .then_with(|| b.3.cmp(&a.3))
                    } else {
                        // Below threshold: keep already-resident experts in place before cold ones.
                        tier_priority(b.4)
                            .cmp(&tier_priority(a.4))
                            .then_with(|| b.1.cmp(&a.1))
                            .then_with(|| b.3.cmp(&a.3))
                    }
                })
                .then_with(|| a.0.cmp(&b.0))
        });

        let c_vq4 = budget.vram_q4.min(n);
        let c_rq4 = budget.ram_q4.min(n.saturating_sub(c_vq4));
        let c_rq3 = budget.ram_q3.min(n.saturating_sub(c_vq4 + c_rq4));
        let c_rq2 = budget.ram_q2.min(n.saturating_sub(c_vq4 + c_rq4 + c_rq3));

        let end_vq4 = c_vq4;
        let end_rq4 = end_vq4 + c_rq4;
        let end_rq3 = end_rq4 + c_rq3;
        let end_rq2 = end_rq3 + c_rq2;

        let mut target_tiers = vec![ExpertTier::SsdQ2; n];
        let mut promotions = Vec::new();
        let mut demotions = Vec::new();
        let mut after_fast_hits = 0u64;

        for (rank, &(eid, hits, _wfp, last_step, cur_tier)) in meta.iter().enumerate() {
            let tgt = if rank < end_vq4 {
                ExpertTier::VramQ4
            } else if rank < end_rq4 {
                ExpertTier::RamQ4
            } else if rank < end_rq3 {
                ExpertTier::RamQ3
            } else if rank < end_rq2 {
                ExpertTier::RamQ2
            } else {
                ExpertTier::SsdQ2
            };
            target_tiers[eid] = tgt;
            if tgt != ExpertTier::SsdQ2 {
                after_fast_hits = after_fast_hits.saturating_add(hits);
            }

            let cur_p = tier_priority(cur_tier);
            let tgt_p = tier_priority(tgt);
            if tgt_p > cur_p {
                promotions.push(ExpertTierMove {
                    expert_id: eid,
                    from_tier: cur_tier,
                    to_tier: tgt,
                    hits,
                    last_step,
                    rank,
                });
            } else if tgt_p < cur_p {
                demotions.push(ExpertTierMove {
                    expert_id: eid,
                    from_tier: cur_tier,
                    to_tier: tgt,
                    hits,
                    last_step,
                    rank,
                });
            }
        }

        // Order promotions hottest-first (lowest rank first), demotions coldest-first (highest rank first).
        promotions.sort_unstable_by_key(|m| m.rank);
        demotions.sort_unstable_by_key(|m| std::cmp::Reverse(m.rank));

        let to_bps = |num: u64, den: u64| -> u32 {
            if den == 0 {
                0
            } else {
                ((num as u128 * 10_000u128 + (den as u128 / 2)) / den as u128).min(10_000) as u32
            }
        };

        LayerPromotionPlan {
            model_layer_idx,
            promotions,
            demotions,
            before_fast_hit_rate_bps: to_bps(before_fast_hits, total_hits),
            after_fast_hit_rate_bps: to_bps(after_fast_hits, total_hits),
            target_tiers,
        }
    }

    /// Compute promotion plans across every mounted layer in `residency`.
    pub fn compute_model_promotion_plan(
        &self,
        residency: &ModelResidency,
        slot_to_model_layer: &[usize],
        budget: TierBudget,
        min_hits_to_promote: u64,
    ) -> Vec<LayerPromotionPlan> {
        let mut plans = Vec::with_capacity(slot_to_model_layer.len());
        for (slot, &model_lid) in slot_to_model_layer.iter().enumerate() {
            if let Some(layer_res) = residency.layer(slot) {
                plans.push(self.compute_promotion_plan(
                    model_lid,
                    layer_res,
                    budget,
                    min_hits_to_promote,
                ));
            }
        }
        plans
    }
}

/// Apply a [`LayerPromotionPlan`] to a mutable [`LayerResidency`], assigning dense `0..cap` pool
/// slot IDs per fast tier and `u32::MAX` for cold `SsdQ2` experts.
pub fn apply_promotion_plan_to_residency(
    plan: &LayerPromotionPlan,
    residency: &mut LayerResidency,
) {
    let mut next_slot = [0u32; 7]; // [VramQ4, VramQ2, RamQ4, RamQ3, RamQ2, RamQ2Half, RamSign1]
    let n = residency.len().min(plan.target_tiers.len());
    for eid in 0..n {
        let tier = plan.target_tiers[eid];
        let slot = match tier {
            ExpertTier::VramQ4 => {
                let s = next_slot[0];
                next_slot[0] += 1;
                s
            }
            ExpertTier::VramQ2 => {
                let s = next_slot[1];
                next_slot[1] += 1;
                s
            }
            ExpertTier::RamQ4 => {
                let s = next_slot[2];
                next_slot[2] += 1;
                s
            }
            ExpertTier::RamQ3 => {
                let s = next_slot[3];
                next_slot[3] += 1;
                s
            }
            ExpertTier::RamQ2 => {
                let s = next_slot[4];
                next_slot[4] += 1;
                s
            }
            ExpertTier::RamQ2Half => {
                let s = next_slot[5];
                next_slot[5] += 1;
                s
            }
            ExpertTier::RamSign1 => {
                let s = next_slot[6];
                next_slot[6] += 1;
                s
            }
            ExpertTier::SsdQ2 => INVALID_SLOT,
        };
        residency.set_tier(eid, tier, slot);
    }
}

fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
}

// =========================================================================
// 7. Unit Tests
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coding_profile::synthetic_coding_zipf_freqs;
    use flact_core::wht::{inv_rwht_vec, rademacher_signs, rwht_vec, Rng};

    #[test]
    fn test_fast_wht_quantizer_matches_serial_bit_exact() {
        let pool = CpuSpinPool::new(4);
        let quantizer = FastWhtQuantizer::new();
        let signs_in = rademacher_signs(HIDDEN, 0xF1AC_0001_0000_0003);
        let signs_out = rademacher_signs(HIDDEN, 0xF1AC_0002_0000_0003);

        for &batch in &[1usize, 4usize] {
            let mut rng = Rng::new(0x5EED_0000 + batch as u64);
            let mut h_norm = vec![0.0f32; batch * HIDDEN];
            let mut y_rot = vec![0.0f32; batch * HIDDEN];
            let mut residual = vec![0.0f32; batch * HIDDEN];
            for i in 0..batch * HIDDEN {
                h_norm[i] = rng.next_normal() * 1.75;
                y_rot[i] = rng.next_normal() * 0.85;
                residual[i] = rng.next_normal() * 0.5;
            }

            // 1. Serial reference: `rwht_vec` + symmetric i8 quant + `QuantInputBatch::from_canonical_i8`
            let mut serial_x_rot = vec![0.0f32; batch * HIDDEN];
            let mut serial_x_i8 = vec![[0i8; HIDDEN]; batch];
            let mut serial_inv_sc = vec![0.0f32; batch];
            for t in 0..batch {
                let s0 = t * HIDDEN;
                let s1 = s0 + HIDDEN;
                rwht_vec(&h_norm[s0..s1], &signs_in, &mut serial_x_rot[s0..s1]);
                let mut max_abs = 0.0f32;
                for &v in &serial_x_rot[s0..s1] {
                    max_abs = max_abs.max(v.abs());
                }
                let sc = if max_abs > 1e-12 { 127.0 / max_abs } else { 0.0 };
                serial_inv_sc[t] = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                for i in 0..HIDDEN {
                    serial_x_i8[t][i] = (serial_x_rot[s0 + i] * sc).round().clamp(-127.0, 127.0) as i8;
                }
            }
            let serial_xq = QuantInputBatch::from_canonical_i8(&serial_x_i8, &serial_inv_sc);

            // 2. Parallel FastWhtQuantizer (zero alloc into reusable buffers)
            let mut par_x_rot = vec![0.0f32; batch * HIDDEN];
            let mut par_x_i8_flat = vec![0i8; batch * HIDDEN];
            let mut par_xq = new_quant_input_batch();
            quantizer.wht_and_quantize_parallel(
                &pool,
                &h_norm,
                &signs_in,
                batch,
                &mut par_x_rot,
                &mut par_x_i8_flat,
                &mut par_xq,
            );

            // Verify bit-for-bit equality of rotated f32, canonical i8, inv_sc, sum_x, x_p23, x_q4!
            assert_eq!(par_xq.batch, serial_xq.batch);
            for t in 0..batch {
                assert_eq!(
                    par_xq.inv_sc[t].to_bits(),
                    serial_xq.inv_sc[t].to_bits(),
                    "batch={batch} tok={t} inv_sc mismatch"
                );
                assert_eq!(par_xq.sum_x[t], serial_xq.sum_x[t], "sum_x mismatch");
                for i in 0..HIDDEN {
                    let a = par_x_rot[t * HIDDEN + i];
                    let b = serial_x_rot[t * HIDDEN + i];
                    assert_eq!(
                        (a - b).abs(),
                        0.0,
                        "batch={batch} tok={t} idx={i} rwht diff={}",
                        a - b
                    );
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "batch={batch} tok={t} idx={i} rwht bit mismatch"
                    );
                    assert_eq!(
                        par_x_i8_flat[t * HIDDEN + i],
                        serial_x_i8[t][i],
                        "batch={batch} tok={t} idx={i} x_i8 mismatch"
                    );
                    assert_eq!(
                        par_xq.x_p23[t][i], serial_xq.x_p23[t][i],
                        "batch={batch} tok={t} pos={i} x_p23 mismatch"
                    );
                    assert_eq!(
                        par_xq.x_q4[t][i], serial_xq.x_q4[t][i],
                        "batch={batch} tok={t} pos={i} x_q4 mismatch"
                    );
                }
            }

            // Also verify `permute_canonical_i8_parallel` matches bit-exact!
            let mut perm_xq = new_quant_input_batch();
            quantizer.permute_canonical_i8_parallel(&pool, &serial_x_i8, &serial_inv_sc, &mut perm_xq);
            for t in 0..batch {
                assert_eq!(perm_xq.sum_x[t], serial_xq.sum_x[t]);
                assert_eq!(perm_xq.inv_sc[t].to_bits(), serial_xq.inv_sc[t].to_bits());
                assert_eq!(perm_xq.x_p23[t], serial_xq.x_p23[t]);
                assert_eq!(perm_xq.x_q4[t], serial_xq.x_q4[t]);
            }

            // 3. Verify `inv_wht_parallel` AND `inv_wht_add_parallel` match serial `inv_rwht_vec` bit-for-bit!
            let mut serial_inv = vec![0.0f32; batch * HIDDEN];
            let mut serial_add = vec![0.0f32; batch * HIDDEN];
            for t in 0..batch {
                let s0 = t * HIDDEN;
                let s1 = s0 + HIDDEN;
                inv_rwht_vec(&y_rot[s0..s1], &signs_out, &mut serial_inv[s0..s1]);
                for d in 0..HIDDEN {
                    serial_add[s0 + d] = residual[s0 + d] + serial_inv[s0 + d];
                }
            }

            let mut par_inv = vec![0.0f32; batch * HIDDEN];
            let mut par_add = vec![0.0f32; batch * HIDDEN];
            quantizer.inv_wht_parallel(&pool, &y_rot, &signs_out, batch, &mut par_inv);
            quantizer.inv_wht_add_parallel(&pool, &y_rot, &signs_out, &residual, batch, &mut par_add);

            for i in 0..batch * HIDDEN {
                assert_eq!(
                    (par_inv[i] - serial_inv[i]).abs(),
                    0.0,
                    "batch={batch} idx={i} inv_rwht diff"
                );
                assert_eq!(
                    par_inv[i].to_bits(),
                    serial_inv[i].to_bits(),
                    "batch={batch} idx={i} inv_rwht bit mismatch"
                );
                assert_eq!(
                    (par_add[i] - serial_add[i]).abs(),
                    0.0,
                    "batch={batch} idx={i} inv_rwht_add diff"
                );
                assert_eq!(
                    par_add[i].to_bits(),
                    serial_add[i].to_bits(),
                    "batch={batch} idx={i} inv_rwht_add bit mismatch"
                );
            }
        }

        // Edge case: exact zero vector produces zero i8 and zero inv_sc without NaN/Inf.
        let zeros = vec![0.0f32; HIDDEN];
        let mut z_rot = vec![1.0f32; HIDDEN];
        let mut z_i8 = vec![1i8; HIDDEN];
        let mut z_xq = new_quant_input_batch();
        quantizer.wht_and_quantize_parallel(&pool, &zeros, &signs_in, 1, &mut z_rot, &mut z_i8, &mut z_xq);
        assert_eq!(z_xq.inv_sc[0], 0.0);
        assert_eq!(z_xq.sum_x[0], 0);
        assert!(z_i8.iter().all(|&v| v == 0));
    }

    #[test]
    fn test_live_coding_hotmap_json_roundtrip_and_promotion() {
        let tracked_layers = [3usize, 4usize];
        let hotmap = LiveCodingHotmap::new("rust-coding-live", &tracked_layers, NUM_EXPERTS);
        let zipf = synthetic_coding_zipf_freqs(NUM_EXPERTS, 0.90);

        // Permute true coding-hot experts away from naive 0..N indices!
        // Layer 3: hottest experts are 200, 201, ..., 287, 0, ... (shifted by +200 mod 288).
        // Layer 4: hottest experts are 120, 121, ... (shifted by +120 mod 288).
        let shifts = [(3usize, 200usize), (4usize, 120usize)];
        for &(lid, shift) in &shifts {
            // Synthesize deterministic coding-domain Zipf activations (total ~5000 hits/layer)
            for (rank, &freq) in zipf.iter().enumerate().take(NUM_EXPERTS) {
                let eid = (rank + shift) % NUM_EXPERTS;
                let hits = (freq * 5000.0).round() as usize;
                let w = 0.25 + 0.50 * (1.0 - (rank as f32 / NUM_EXPERTS as f32));
                for _ in 0..hits {
                    hotmap.record_token_routes(lid, &[(eid, w)]);
                }
            }
        }

        // 1. Export JSON and verify exact round-trip with `flact_compile::backbone_compile::CodingHotmap::parse`!
        let n_q4 = 6usize;
        let n_q3 = 24usize;
        let json = hotmap.export_json(n_q4, n_q3);
        let parsed = CodingHotmap::parse(&json).expect("CodingHotmap::parse must accept exported JSON");
        assert_eq!(parsed.profile, "rust-coding-live");
        assert_eq!(parsed.layers.len(), 2);

        for &(lid, shift) in &shifts {
            let tiers = parsed.tiers_for_layer(lid);
            assert_eq!(tiers.q4_experts.len(), n_q4);
            assert_eq!(tiers.q3_experts.len(), n_q3);

            let expected_q4: Vec<usize> = (0..n_q4).map(|r| (r + shift) % NUM_EXPERTS).collect();
            let expected_q3: Vec<usize> = (n_q4..n_q4 + n_q3)
                .map(|r| (r + shift) % NUM_EXPERTS)
                .collect();
            assert_eq!(tiers.q4_experts, expected_q4, "layer {lid} q4 mismatch");
            assert_eq!(tiers.q3_experts, expected_q3, "layer {lid} q3 mismatch");

            // Ensure Q4 and Q3 sets are strictly disjoint.
            for &e in &tiers.q4_experts {
                assert!(!tiers.q3_experts.contains(&e), "q4/q3 overlap on expert {e}");
            }
        }

        // 2. Compute live promotion plan against naive initial LayerResidency (0..86 fast, 86..288 cold SSD)!
        let budget = TierBudget::new(6, 0, 24, 56); // 86 fast experts/layer
        let mut current = LayerResidency::new_uniform(NUM_EXPERTS, ExpertTier::SsdQ2);
        for s in 0..budget.vram_q4 {
            current.set_tier(s, ExpertTier::VramQ4, s as u32);
        }
        for s in 0..budget.ram_q3 {
            current.set_tier(budget.vram_q4 + s, ExpertTier::RamQ3, s as u32);
        }
        for s in 0..budget.ram_q2 {
            current.set_tier(budget.vram_q4 + budget.ram_q3 + s, ExpertTier::RamQ2, s as u32);
        }

        let plan = hotmap.compute_promotion_plan(3, &current, budget, 1);
        assert!(!plan.is_noop(), "naive layout must require promotions");
        assert!(
            plan.after_fast_hit_rate() > plan.before_fast_hit_rate() + 0.30,
            "expected big fast-tier hit-rate gain: before={:.3}, after={:.3}",
            plan.before_fast_hit_rate(),
            plan.after_fast_hit_rate()
        );
        assert!(
            plan.after_fast_hit_rate() > 0.75,
            "promoted top-86 Zipf experts should capture >75% hits, got {:.3}",
            plan.after_fast_hit_rate()
        );

        // Top-6 shifted experts (200..206) must all be promoted into VramQ4!
        for r in 0..budget.vram_q4 {
            let hot_eid = (200 + r) % NUM_EXPERTS;
            assert_eq!(plan.target_tiers[hot_eid], ExpertTier::VramQ4);
            assert!(
                plan.promotions
                    .iter()
                    .any(|m| m.expert_id == hot_eid && m.to_tier == ExpertTier::VramQ4),
                "hot expert {hot_eid} missing from VramQ4 promotions"
            );
        }
        // Next 24 (206..230) must move into RamQ3, next 56 (230..286) into RamQ2!
        for r in budget.vram_q4..budget.vram_q4 + budget.ram_q3 {
            assert_eq!(plan.target_tiers[(200 + r) % NUM_EXPERTS], ExpertTier::RamQ3);
        }
        for r in budget.vram_q4 + budget.ram_q3..budget.total_fast() {
            assert_eq!(plan.target_tiers[(200 + r) % NUM_EXPERTS], ExpertTier::RamQ2);
        }

        // Apply plan and verify exact budget conservation + fixed-point idempotence!
        apply_promotion_plan_to_residency(&plan, &mut current);
        assert_eq!(
            current.tier_counts(),
            [
                budget.vram_q4,
                budget.ram_q4,
                budget.ram_q3,
                budget.ram_q2,
                NUM_EXPERTS - budget.total_fast()
            ]
        );
        let plan_after = hotmap.compute_promotion_plan(3, &current, budget, 1);
        assert!(
            plan_after.is_noop(),
            "applying promotion plan must reach a fixed point"
        );
    }

    #[test]
    fn test_pinned_buf_portable_alloc_and_copy() {
        // Empty buffer edge case
        let empty = PinnedHostBuf::<f32>::new(0).expect("alloc empty PinnedHostBuf");
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.byte_len(), 0);
        assert_eq!(empty.as_slice(), &[] as &[f32]);

        // Standard 4-token HIDDEN buffer (64 KiB)
        let n = MAX_BATCH * HIDDEN;
        let mut buf = PinnedHostBuf::<f32>::new(n).expect("alloc 64 KiB PinnedHostBuf<f32>");
        assert_eq!(buf.len(), n);
        assert_eq!(buf.byte_len(), n * std::mem::size_of::<f32>());
        assert!(buf.as_slice().iter().all(|&v| v == 0.0));

        #[cfg(flact_cuda)]
        assert!(buf.is_pinned());
        #[cfg(not(flact_cuda))]
        assert!(!buf.is_pinned());

        // Copy in via slice, mutate via DerefMut, copy out, and round-trip via `from_slice`
        let src: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.125) - 100.0).collect();
        buf.copy_from_slice(&src);
        assert_eq!(buf.as_slice(), src.as_slice());

        buf[0] = 42.5;
        buf[n - 1] = -99.25;
        let mut dst = vec![0.0f32; n];
        buf.copy_to_slice(&mut dst);
        assert_eq!(dst[0], 42.5);
        assert_eq!(dst[n - 1], -99.25);
        assert_eq!(&dst[1..n - 1], &src[1..n - 1]);

        let cloned = PinnedHostBuf::from_slice(&dst).expect("from_slice");
        assert_eq!(cloned.as_slice(), dst.as_slice());

        buf.fill(3.25);
        assert!(buf.iter().all(|&v| v == 3.25));

        // Verify CudaStreamPair + OverlappedLayerPipeline construct cleanly on this host
        let pool = Arc::new(CpuSpinPool::new(4));
        let mut pipe = OverlappedLayerPipeline::new(pool).expect("OverlappedLayerPipeline::new");
        let x4_in = vec![1.5f32; 2 * HC_DIM];
        let mut x4_out = vec![0.0f32; 2 * HC_DIM];
        pipe.upload_x4(&x4_in, 2).expect("upload_x4");
        pipe.download_x4(2, &mut x4_out).expect("download_x4");
        assert_eq!(x4_out, x4_in);
        pipe.sync_all().expect("sync_all");
    }
}
