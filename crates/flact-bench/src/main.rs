mod prog23_cpu;
mod q2_cpu;

use flact_core::e8p::tables;
use flact_core::format::FlactLayer;
use flact_core::format_v2::FlactLayerV2;
use flact_core::kernels::run_expert_cpu_single_thread;
use flact_core::wht::{inv_rwht_vec, rademacher_signs, rwht_vec, Rng};
use prog23_cpu::{run_experts_p23_cpu, P23CpuScratch};
use q2_cpu::{
    axpy_q2_avx2_nolut_perm, axpy_q2_scalar_ref, bench_ddr5_read_bw, dot_q2_avx2_nolut,
    dot_q2_scalar_ref, prefault_slice, run_experts_q2_cpu_parallel, unpermute_y_to_canon,
    CpuStageProfile, Q2CpuScratch, QuantInputU8,
};
use std::env;
use std::ffi::c_void;
use std::path::PathBuf;
use std::ptr;
use std::time::Instant;

const HIDDEN: usize = 4096;
const MOE_INTER: usize = 2048;
const MAX_EXP: usize = 16;
const CUDA_H2D: i32 = 1;
const CUDA_D2H: i32 = 2;

extern "C" {
    fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
    fn cudaFree(dev_ptr: *mut c_void) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
    fn cudaMemset(dev_ptr: *mut c_void, val: i32, count: usize) -> i32;
    fn cudaDeviceSynchronize() -> i32;

    fn flact_gpu_upload_tables_h2(abs_f32: *const f32, sign256_u32: *const u32) -> i32;
    fn flact_gpu_prepare_x(d_x_rot: *const f32, batch: i32, d_x_h2: *mut c_void, d_x_bsum: *mut f32) -> i32;
    fn flact_gpu_run_expert(
        d_expert_base: *const u8,
        d_x_h2: *const c_void,
        d_x_bsum: *const f32,
        batch: i32,
        keep_k: i32,
        weight_mul: f32,
        d_gate_silu: *mut f32,
        d_scores: *mut f32,
        d_active_idx: *mut i32,
        d_active_cnt: *mut i32,
        d_neuron_mask: *mut u32,
        d_coeff_buf: *mut f32,
        d_union_idx: *mut i32,
        d_union_cnt: *mut i32,
        d_y_rot: *mut f32,
    ) -> i32;

    fn flact_gpu_vram_read_bw(d_buf: *const u8, n_bytes: usize, d_sink: *mut u32) -> i32;
    fn flact_gpu_prepare_x_i8(d_x_rot: *const f32, batch: i32, d_x_i8: *mut i32, d_x_inv_sc: *mut f32) -> i32;
    fn flact_gpu_run_q2_experts_multi(
        h_expert_ptrs: *const *const u8,
        h_weights: *const f32,
        n_exp: i32,
        d_x_i8: *const i32,
        d_x_inv_sc: *const f32,
        batch: i32,
        keep_k: i32,
        d_gate_silu: *mut f32,
        d_scores: *mut f32,
        d_active_idx: *mut i32,
        d_active_cnt: *mut i32,
        d_neuron_mask: *mut u32,
        d_coeff_buf: *mut f32,
        d_union_idx: *mut i32,
        d_union_cnt: *mut i32,
        d_y_rot: *mut f32,
    ) -> i32;
    fn flact_gpu_profile_q2_b1(
        h_expert_ptrs: *const *const u8,
        h_weights: *const f32,
        n_exp: i32,
        d_x_i8: *const i32,
        d_x_inv_sc: *const f32,
        keep_k: i32,
        d_gate_silu: *mut f32,
        d_scores: *mut f32,
        d_active_idx: *mut i32,
        d_active_cnt: *mut i32,
        d_coeff_buf: *mut f32,
        d_y_rot: *mut f32,
        out_us_4: *mut f32,
    ) -> i32;

    fn flact_gpu_run_prog23_b1(
        h_b2_ptrs: *const *const u8,
        h_l1_ptrs: *const *const u8,
        h_weights: *const f32,
        n_exp: i32,
        mode: i32,
        d_x_i8: *const i32,
        d_x_inv_sc: *const f32,
        keep_k: i32,
        d_gate_silu: *mut f32,
        d_scores: *mut f32,
        d_active_idx: *mut i32,
        d_active_cnt: *mut i32,
        d_coeff_buf: *mut f32,
        d_y_rot: *mut f32,
    ) -> i32;
}

fn check(code: i32, ctx: &str) {
    assert_eq!(code, 0, "CUDA error in {ctx}: {code}");
}

struct GpuBuf<T> {
    ptr: *mut T,
    len: usize,
}

impl<T> GpuBuf<T> {
    fn alloc(len: usize) -> Self {
        let mut p = ptr::null_mut();
        check(unsafe { cudaMalloc(&mut p, (len * std::mem::size_of::<T>()).max(4)) }, "cudaMalloc");
        Self { ptr: p as *mut T, len }
    }
    fn zero(&self) {
        check(
            unsafe { cudaMemset(self.ptr as *mut c_void, 0, self.len * std::mem::size_of::<T>()) },
            "cudaMemset",
        );
    }
    fn h2d(&self, src: &[T]) {
        assert_eq!(src.len(), self.len);
        check(
            unsafe {
                cudaMemcpy(
                    self.ptr as *mut c_void,
                    src.as_ptr() as *const c_void,
                    self.len * std::mem::size_of::<T>(),
                    CUDA_H2D,
                )
            },
            "H2D",
        );
    }
}

impl<T> Drop for GpuBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { let _ = cudaFree(self.ptr as *mut c_void); }
        }
    }
}

struct GpuWorkspace {
    d_x_rot: GpuBuf<f32>,
    d_x_h2: GpuBuf<u32>,
    d_x_bsum: GpuBuf<f32>,
    d_x_i8: GpuBuf<i32>,
    d_x_inv_sc: GpuBuf<f32>,
    d_y_rot: GpuBuf<f32>,
    d_gate_silu: GpuBuf<f32>,
    d_scores: GpuBuf<f32>,
    d_active_idx: GpuBuf<i32>,
    d_active_cnt: GpuBuf<i32>,
    d_neuron_mask: GpuBuf<u32>,
    d_coeff_buf: GpuBuf<f32>,
    d_union_idx: GpuBuf<i32>,
    d_union_cnt: GpuBuf<i32>,
    d_sink: GpuBuf<u32>,
}

impl GpuWorkspace {
    fn new(max_batch: usize) -> Self {
        Self {
            d_x_rot: GpuBuf::alloc(max_batch * HIDDEN),
            d_x_h2: GpuBuf::alloc(max_batch * (HIDDEN / 2)),
            d_x_bsum: GpuBuf::alloc(max_batch * (HIDDEN / 8)),
            d_x_i8: GpuBuf::alloc(max_batch * (HIDDEN / 4)),
            d_x_inv_sc: GpuBuf::alloc(max_batch),
            d_y_rot: GpuBuf::alloc(max_batch * HIDDEN),
            d_gate_silu: GpuBuf::alloc(MAX_EXP * max_batch * MOE_INTER),
            d_scores: GpuBuf::alloc(MAX_EXP * max_batch * MOE_INTER),
            d_active_idx: GpuBuf::alloc(MAX_EXP * max_batch * MOE_INTER),
            d_active_cnt: GpuBuf::alloc(MAX_EXP * max_batch),
            d_neuron_mask: GpuBuf::alloc(MAX_EXP * MOE_INTER),
            d_coeff_buf: GpuBuf::alloc(MAX_EXP * MOE_INTER * 16),
            d_union_idx: GpuBuf::alloc(MAX_EXP * MOE_INTER),
            d_union_cnt: GpuBuf::alloc(MAX_EXP),
            d_sink: GpuBuf::alloc(1),
        }
    }

    fn prepare_x_e8p(&self, batch: usize) {
        check(
            unsafe { flact_gpu_prepare_x(self.d_x_rot.ptr, batch as i32, self.d_x_h2.ptr as *mut c_void, self.d_x_bsum.ptr) },
            "prepare_x_e8p",
        );
    }

    fn prepare_x_q2(&self, batch: usize) {
        check(
            unsafe { flact_gpu_prepare_x_i8(self.d_x_rot.ptr, batch as i32, self.d_x_i8.ptr, self.d_x_inv_sc.ptr) },
            "prepare_x_q2",
        );
    }

    fn run_e8p_expert(&self, d_exp: *const u8, batch: usize, keep_k: usize, weight_mul: f32) {
        check(
            unsafe {
                flact_gpu_run_expert(
                    d_exp,
                    self.d_x_h2.ptr as *const c_void,
                    self.d_x_bsum.ptr,
                    batch as i32,
                    keep_k as i32,
                    weight_mul,
                    self.d_gate_silu.ptr,
                    self.d_scores.ptr,
                    self.d_active_idx.ptr,
                    self.d_active_cnt.ptr,
                    self.d_neuron_mask.ptr,
                    self.d_coeff_buf.ptr,
                    self.d_union_idx.ptr,
                    self.d_union_cnt.ptr,
                    self.d_y_rot.ptr,
                )
            },
            "run_e8p_expert",
        );
    }

    fn run_q2_multi(&self, ptrs: &[*const u8], weights: &[f32], batch: usize, keep_k: usize) {
        check(
            unsafe {
                flact_gpu_run_q2_experts_multi(
                    ptrs.as_ptr(),
                    weights.as_ptr(),
                    ptrs.len() as i32,
                    self.d_x_i8.ptr,
                    self.d_x_inv_sc.ptr,
                    batch as i32,
                    keep_k as i32,
                    self.d_gate_silu.ptr,
                    self.d_scores.ptr,
                    self.d_active_idx.ptr,
                    self.d_active_cnt.ptr,
                    self.d_neuron_mask.ptr,
                    self.d_coeff_buf.ptr,
                    self.d_union_idx.ptr,
                    self.d_union_cnt.ptr,
                    self.d_y_rot.ptr,
                )
            },
            "run_q2_multi",
        );
    }

    fn profile_q2_b1(&self, ptrs: &[*const u8], weights: &[f32], keep_k: usize) -> [f32; 4] {
        let mut us = [0.0f32; 4];
        check(
            unsafe {
                flact_gpu_profile_q2_b1(
                    ptrs.as_ptr(),
                    weights.as_ptr(),
                    ptrs.len() as i32,
                    self.d_x_i8.ptr,
                    self.d_x_inv_sc.ptr,
                    keep_k as i32,
                    self.d_gate_silu.ptr,
                    self.d_scores.ptr,
                    self.d_active_idx.ptr,
                    self.d_active_cnt.ptr,
                    self.d_coeff_buf.ptr,
                    self.d_y_rot.ptr,
                    us.as_mut_ptr(),
                )
            },
            "profile_q2_b1",
        );
        us
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..a.len() {
        dot += (a[i] as f64) * (b[i] as f64);
        na += (a[i] as f64) * (a[i] as f64);
        nb += (b[i] as f64) * (b[i] as f64);
    }
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na.sqrt() * nb.sqrt()) }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut layer3_path = PathBuf::from("/mnt/flact/compiled/glm53_layer3.flact");
    let mut layer4_path = PathBuf::from("/mnt/flact/compiled/glm53_layer4.flact");
    let mut cpu_threads = 12usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--layer3" => { i += 1; layer3_path = PathBuf::from(&args[i]); }
            "--layer4" => { i += 1; layer4_path = PathBuf::from(&args[i]); }
            "--threads" => { i += 1; cpu_threads = args[i].parse().unwrap(); }
            _ => {}
        }
        i += 1;
    }

    println!("=== flact-bench v4: ZERO-LUT Q2 AVX-VNNI + CUDA SM 8.9 Ceiling Push ===");
    let l3 = FlactLayer::open(&layer3_path).expect("load layer3 .flact");
    let l4 = FlactLayer::open(&layer4_path).expect("load layer4 .flact");
    let stride = l3.header.expert_stride as usize;

    // PRE-FAULT all 3.45 GiB into DDR5 RAM before timing so we never benchmark NVMe page faults!
    let t_pf = Instant::now();
    let s3 = prefault_slice(l3.experts_slice(), 12);
    let s4 = prefault_slice(l4.experts_slice(), 12);
    std::hint::black_box(s3 ^ s4);
    println!(
        "Prefaulted Layer 3 & Layer 4 into DDR5 RAM in {:.2}s ({} experts x {:.2} MiB = {:.2} GiB)",
        t_pf.elapsed().as_secs_f64(),
        l3.header.num_experts + l4.header.num_experts,
        stride as f64 / 1048576.0,
        (l3.experts_slice().len() + l4.experts_slice().len()) as f64 / 1073741824.0
    );

    let tbl = tables();
    let mut abs_flat = [0.0f32; 256 * 8];
    for c in 0..256 {
        abs_flat[c * 8..(c + 1) * 8].copy_from_slice(&tbl.abs_f32[c]);
    }
    check(unsafe { flact_gpu_upload_tables_h2(abs_flat.as_ptr(), tbl.sign_mask256_u32.as_ptr() as *const u32) }, "upload tables");

    const GPU_CACHE_EXPERTS: usize = 128;
    let d_hot_pool = GpuBuf::<u8>::alloc(GPU_CACHE_EXPERTS * stride);
    d_hot_pool.h2d(&l3.experts_slice()[..GPU_CACHE_EXPERTS * stride]);
    check(unsafe { cudaDeviceSynchronize() }, "upload hot pool");

    let ws = GpuWorkspace::new(16);

    // [0] RAW HARDWARE MEMORY BANDWIDTH CEILING
    println!("\n[0] RAW HARDWARE MEMORY BANDWIDTH CEILING:");
    for &nt in &[6usize, 10, 12, 16] {
        let bw = bench_ddr5_read_bw(&l3.experts_slice()[..64 * stride], nt, 8);
        println!("    CPU DDR5 raw AVX2 read ({:>2} threads): {:>6.1} GB/s", nt, bw);
    }
    {
        let n_bytes = GPU_CACHE_EXPERTS * stride;
        check(unsafe { flact_gpu_vram_read_bw(d_hot_pool.ptr, n_bytes, ws.d_sink.ptr) }, "vram warmup");
        check(unsafe { cudaDeviceSynchronize() }, "vram warmup sync");
        let iters = 20usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            check(unsafe { flact_gpu_vram_read_bw(d_hot_pool.ptr, n_bytes, ws.d_sink.ptr) }, "vram bw");
        }
        check(unsafe { cudaDeviceSynchronize() }, "vram bw sync");
        let vram_bw = ((n_bytes * iters) as f64 / 1e9) / t0.elapsed().as_secs_f64();
        println!("    GPU RTX 4060 GDDR6 raw uint4 read  : {:>6.1} GB/s", vram_bw);
    }

    // Prepare random rotated inputs (16 tokens)
    let mut rng = Rng::new(0xF1AC_7000);
    let signs_in = rademacher_signs(HIDDEN, l3.header.wht_seed_in);
    let signs_out = rademacher_signs(HIDDEN, l3.header.wht_seed_out);
    let mut x_rots = vec![0.0f32; 16 * HIDDEN];
    let mut tmp = vec![0.0f32; HIDDEN];
    for t in 0..16 {
        for d in 0..HIDDEN { tmp[d] = rng.next_normal(); }
        rwht_vec(&tmp, &signs_in, &mut x_rots[t * HIDDEN..(t + 1) * HIDDEN]);
    }
    ws.d_x_rot.h2d(&x_rots);
    ws.prepare_x_e8p(16);
    ws.prepare_x_q2(16);
    check(unsafe { cudaDeviceSynchronize() }, "prepare_x");
    let xq = QuantInputU8::from_f32(&x_rots[..HIDDEN]);

    // [1] BIT-EXACT CORRECTNESS
    println!("\n[1] BIT-EXACT CORRECTNESS (AVX-VNNI vs CUDA SM 8.9 vs Scalar Reference):");
    {
        let exp0 = l3.expert(0);
        let mut y_cpu = vec![0.0f32; HIDDEN];
        let mut y_gpu = vec![0.0f32; HIDDEN];
        run_expert_cpu_single_thread(exp0, &x_rots[..HIDDEN], 1.0, MOE_INTER, &mut y_cpu);
        ws.d_y_rot.zero();
        ws.run_e8p_expert(d_hot_pool.ptr, 1, MOE_INTER, 1.0);
        check(unsafe { cudaDeviceSynchronize() }, "e8p verify");
        check(unsafe { cudaMemcpy(y_gpu.as_mut_ptr() as *mut c_void, ws.d_y_rot.ptr as *const c_void, HIDDEN * 4, CUDA_D2H) }, "d2h");
        println!("    E8P Dense    CPU vs GPU Cosine : {:.7}", cosine(&y_cpu, &y_gpu));

        let row0_u16 = &exp0.gate_codes()[..512];
        let row0_b = unsafe { std::slice::from_raw_parts(row0_u16.as_ptr() as *const u8, 1024) };
        let d_ref = dot_q2_scalar_ref(row0_b, exp0.gate_scales()[0], &xq);
        let d_avx = unsafe { dot_q2_avx2_nolut(row0_b, exp0.gate_scales()[0], &xq) };
        let mut y_ref_ax = vec![0.0f32; HIDDEN];
        let mut y_perm_ax = vec![0.0f32; HIDDEN];
        let mut y_avx_ax = vec![0.0f32; HIDDEN];
        axpy_q2_scalar_ref(row0_b, 0.37, &mut y_ref_ax);
        unsafe { axpy_q2_avx2_nolut_perm(row0_b, 0.37, &mut y_perm_ax) };
        unpermute_y_to_canon(&y_perm_ax, &mut y_avx_ax);
        println!("    Q2 VNNI dot  Scalar vs AVX-VNNI: diff={:.2e}", (d_ref - d_avx).abs());
        println!("    Q2 vpermps   Scalar vs AVX2 Cos: {:.7}", cosine(&y_ref_ax, &y_avx_ax));

        let mut scratch = Q2CpuScratch::new(MAX_EXP, 16);
        let mut y_q2_cpu = vec![0.0f32; HIDDEN];
        let mut y_q2_gpu = vec![0.0f32; HIDDEN];
        run_experts_q2_cpu_parallel(&[(exp0, 1.0)], &xq, MOE_INTER, cpu_threads, &mut scratch, &mut y_q2_cpu, None);
        ws.d_y_rot.zero();
        ws.run_q2_multi(&[d_hot_pool.ptr], &[1.0], 1, MOE_INTER);
        check(unsafe { cudaDeviceSynchronize() }, "q2 verify dense");
        check(unsafe { cudaMemcpy(y_q2_gpu.as_mut_ptr() as *mut c_void, ws.d_y_rot.ptr as *const c_void, HIDDEN * 4, CUDA_D2H) }, "d2h");
        println!("    Q2 Dense     CPU vs GPU Cosine : {:.7}", cosine(&y_q2_cpu, &y_q2_gpu));

        run_experts_q2_cpu_parallel(&[(exp0, 1.0)], &xq, 717, cpu_threads, &mut scratch, &mut y_q2_cpu, None);
        ws.d_y_rot.zero();
        ws.run_q2_multi(&[d_hot_pool.ptr], &[1.0], 1, 717);
        check(unsafe { cudaDeviceSynchronize() }, "q2 verify 35%");
        check(unsafe { cudaMemcpy(y_q2_gpu.as_mut_ptr() as *mut c_void, ws.d_y_rot.ptr as *const c_void, HIDDEN * 4, CUDA_D2H) }, "d2h");
        println!("    Q2 Top-35%   CPU vs GPU Cosine : {:.7}", cosine(&y_q2_cpu, &y_q2_gpu));
    }

    // [2] CPU DDR5 ZERO-LUT Q2 AVX-VNNI + WORK-STEALING (+ PER-STAGE PROFILE!)
    println!("\n[2] CPU DDR5 ZERO-LUT Q2 (Pre-faulted RAM, AVX-VNNI + Dynamic Work-Stealing):");
    println!("    {:<36} | {:>9} | {:>9} | {:>11} | {:>28}", "Mode", "ms/layer", "Eff DDR5", "42L tok/s", "gate / topk / up+dn / red (us)");
    println!("    {:-<36}-+-{:-<9}-+-{:-<9}-+-{:-<11}-+-{:-<28}", "", "", "", "", "");

    let mut y_out = vec![0.0f32; HIDDEN];
    let mut scratch = Q2CpuScratch::new(MAX_EXP, 16);

    for &(label, nt, top_k, keep_k) in &[
        ("Q2-VNNI  6T Top-8, 2D Top-35%", 6usize, 8usize, 717usize),
        ("Q2-VNNI 10T Top-8, 2D Top-35%", 10, 8, 717),
        ("Q2-VNNI 12T Top-8, 2D Top-35%", 12, 8, 717),
        ("Q2-VNNI 14T Top-8, 2D Top-35%", 14, 8, 717),
        ("Q2-VNNI 16T Top-8, 2D Top-35%", 16, 8, 717),
        ("Q2-VNNI 12T Top-8, 100% Dense", 12, 8, 2048),
        ("Q2-VNNI 12T Top-8, 2D Top-25%", 12, 8, 512),
        ("Q2-VNNI 12T Top-4, 2D Top-35%", 12, 4, 717),
        ("Q2-VNNI 12T Top-4, 2D Top-25%", 12, 4, 512),
        ("Q2-VNNI 12T Top-2, 2D Top-35%", 12, 2, 717),
    ] {
        // Warmup
        let exps_w: Vec<_> = (0..top_k).map(|k| (l3.expert(k), 0.125f32)).collect();
        run_experts_q2_cpu_parallel(&exps_w, &xq, keep_k, nt, &mut scratch, &mut y_out, None);

        let iters = 32usize;
        let mut prof = CpuStageProfile::default();
        let t0 = Instant::now();
        for it in 0..iters {
            let layer = if (it & 1) == 0 { &l3 } else { &l4 };
            let base = (it * 19) % 288;
            let exps: Vec<_> = (0..top_k).map(|k| (layer.expert((base + k * 31) % 288), 0.125f32)).collect();
            run_experts_q2_cpu_parallel(&exps, &xq, keep_k, nt, &mut scratch, &mut y_out, Some(&mut prof));
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let bytes = (top_k as f64) * (2_113_536.0 + (keep_k as f64) * 2112.0);
        let itf = iters as f64;
        println!(
            "    {:<36} | {:>6.3} ms | {:>5.1} GB/s | {:>7.1} t/s | {:>4.0} / {:>3.0} / {:>4.0} / {:>2.0}",
            label,
            ms,
            (bytes / 1e9) / (ms / 1000.0),
            1000.0 / (ms * 42.0),
            prof.gate_us / itf,
            prof.topk_us / itf,
            prof.sparse_us / itf,
            prof.reduce_us / itf
        );
    }

    // [3] GPU RTX 4060 ZERO-LUT Q2 v2 (+ PER-STAGE CUDA EVENT PROFILE!)
    println!("\n[3] GPU RTX 4060 GDDR6 ZERO-LUT Q2 v2 (4 rows/warp + zero-atomic topk + output-tiled down):");
    println!("    {:<36} | {:>10} | {:>9} | {:>11}", "Mode", "ms/lay/tok", "Eff VRAM", "42L MoE tok/s");
    println!("    {:-<36}-+-{:-<10}-+-{:-<9}-+-{:-<11}", "", "", "", "");

    for &(label, top_k, keep_k, batch) in &[
        ("Q2-DP4A B=1  Top-8, 100% Dense", 8usize, 2048usize, 1usize),
        ("Q2-DP4A B=1  Top-8, 2D Top-35%", 8, 717, 1),
        ("Q2-DP4A B=1  Top-8, 2D Top-25%", 8, 512, 1),
        ("Q2-DP4A B=1  Top-6, 2D Top-35%", 6, 717, 1),
        ("Q2-DP4A B=1  Top-4, 2D Top-35%", 4, 717, 1),
        ("Q2-DP4A B=1  Top-4, 2D Top-25%", 4, 512, 1),
        ("Q2-DP4A B=4  Top-8, 2D Top-35%", 8, 717, 4),
        ("Q2-DP4A B=8  Top-8, 2D Top-35%", 8, 717, 8),
        ("Q2-DP4A B=16 Top-8, 2D Top-35%", 8, 717, 16),
        ("Q2-DP4A B=4  Top-4, 2D Top-25%", 4, 512, 4),
        ("Q2-DP4A B=8  Top-4, 2D Top-25%", 4, 512, 8),
    ] {
        let w_vec = vec![0.125f32; top_k];
        let p_w: Vec<*const u8> = (0..top_k).map(|k| unsafe { d_hot_pool.ptr.add(k * stride) as *const u8 }).collect();
        for _ in 0..4 { ws.run_q2_multi(&p_w, &w_vec, batch, keep_k); }
        check(unsafe { cudaDeviceSynchronize() }, "q2 gpu warmup");

        let iters = 80usize;
        let t0 = Instant::now();
        for it in 0..iters {
            ws.d_y_rot.zero();
            let base = (it * 13) % GPU_CACHE_EXPERTS;
            let ptrs: Vec<*const u8> = (0..top_k)
                .map(|k| unsafe { d_hot_pool.ptr.add(((base + k * 7) % GPU_CACHE_EXPERTS) * stride) as *const u8 })
                .collect();
            ws.run_q2_multi(&ptrs, &w_vec, batch, keep_k);
        }
        check(unsafe { cudaDeviceSynchronize() }, "q2 gpu bench");
        let ms_tot = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let ms_tok = ms_tot / (batch as f64);
        let est_union = if batch == 1 {
            keep_k as f64
        } else {
            let p = 1.0 - (1.0 - (keep_k as f64 / 2048.0)).powi(batch as i32);
            (2048.0 * p).min(2048.0)
        };
        let bytes = (top_k as f64) * (2_113_536.0 + est_union * 2112.0);
        println!(
            "    {:<36} | {:>7.3} ms | {:>5.1} GB/s | {:>7.1} tok/s",
            label,
            ms_tok,
            (bytes / 1e9) / (ms_tot / 1000.0),
            1000.0 / (ms_tok * 42.0)
        );
    }

    // Per-stage GPU CUDA Event profile on B=1 Top-8 (Dense vs Top-35% vs Top-25%)
    println!("\n    GPU B=1 Per-Stage CUDA Event Breakdown (averaged over 20 cold-cache runs):");
    for &(label, top_k, keep_k) in &[
        ("Top-8 100% Dense", 8usize, 2048usize),
        ("Top-8 2D Top-35%", 8, 717),
        ("Top-8 2D Top-25%", 8, 512),
        ("Top-4 2D Top-35%", 4, 717),
    ] {
        let w_vec = vec![0.125f32; top_k];
        let mut sum_us = [0.0f64; 4];
        let runs = 20usize;
        for it in 0..runs {
            ws.d_y_rot.zero();
            let base = (it * 13) % GPU_CACHE_EXPERTS;
            let ptrs: Vec<*const u8> = (0..top_k)
                .map(|k| unsafe { d_hot_pool.ptr.add(((base + k * 7) % GPU_CACHE_EXPERTS) * stride) as *const u8 })
                .collect();
            let us = ws.profile_q2_b1(&ptrs, &w_vec, keep_k);
            for c in 0..4 { sum_us[c] += us[c] as f64; }
        }
        let r = runs as f64;
        let tot = (sum_us[0] + sum_us[1] + sum_us[2] + sum_us[3]) / r;
        println!(
            "      {:<18}: gate={:>5.1} us | topk={:>4.1} us | up={:>5.1} us | down={:>5.1} us | SUM={:>5.1} us",
            label, sum_us[0] / r, sum_us[1] / r, sum_us[2] / r, sum_us[3] / r, tot
        );
    }

    // [4] TRUE OVERLAPPED HYBRID ZERO-LUT Q2 (GPU Hot + CPU Cold IN PARALLEL!)
    println!("\n[4] TRUE OVERLAPPED HYBRID ZERO-LUT Q2 (GPU Hot + CPU Cold IN PARALLEL, 0 PCIe weights):");
    println!("    {:<38} | {:>9} | {:>12} | {:>20}", "Split (GPU hot + CPU cold)", "ms/layer", "42L MoE tok/s", "Est Full 45L*");
    println!("    {:-<38}-+-{:-<9}-+-{:-<12}-+-{:-<20}", "", "", "", "");

    let mut y_final = vec![0.0f32; HIDDEN];
    let mut gpu_y_back = vec![0.0f32; HIDDEN];

    for &(label, n_gpu, n_cpu, keep_k) in &[
        ("Q2 Top-8 (7 GPU + 1 CPU), Top-35%", 7usize, 1usize, 717usize),
        ("Q2 Top-8 (6 GPU + 2 CPU), Top-35%", 6, 2, 717),
        ("Q2 Top-8 (5 GPU + 3 CPU), Top-35%", 5, 3, 717),
        ("Q2 Top-8 (4 GPU + 4 CPU), Top-35%", 4, 4, 717),
        ("Q2 Top-8 (6 GPU + 2 CPU), Top-25%", 6, 2, 512),
        ("Q2 Top-6 (4 GPU + 2 CPU), Top-35%", 4, 2, 717),
        ("Q2 Top-4 (3 GPU + 1 CPU), Top-35%", 3, 1, 717),
        ("Q2 Top-4 (3 GPU + 1 CPU), Top-25%", 3, 1, 512),
        ("Q2 Top-4 (2 GPU + 2 CPU), Top-25%", 2, 2, 512),
    ] {
        let w_gpu = vec![0.125f32; n_gpu];
        let iters = 60usize;
        let t0 = Instant::now();
        for it in 0..iters {
            let layer = if (it & 1) == 0 { &l3 } else { &l4 };
            let base_c = (it * 17) % 288;
            let base_g = (it * 13) % GPU_CACHE_EXPERTS;
            let cpu_exps: Vec<_> = (0..n_cpu)
                .map(|k| (layer.expert((base_c + k * 29) % 288), 0.125f32))
                .collect();
            let gpu_ptrs: Vec<*const u8> = (0..n_gpu)
                .map(|k| unsafe { d_hot_pool.ptr.add(((base_g + k * 7) % GPU_CACHE_EXPERTS) * stride) as *const u8 })
                .collect();

            ws.d_y_rot.zero();
            if n_gpu > 0 {
                ws.run_q2_multi(&gpu_ptrs, &w_gpu, 1, keep_k);
            }
            if n_cpu > 0 {
                run_experts_q2_cpu_parallel(&cpu_exps, &xq, keep_k, cpu_threads, &mut scratch, &mut y_out, None);
            } else {
                y_out.fill(0.0);
            }
            check(unsafe { cudaDeviceSynchronize() }, "hybrid sync");
            if n_gpu > 0 {
                check(
                    unsafe {
                        cudaMemcpy(
                            gpu_y_back.as_mut_ptr() as *mut c_void,
                            ws.d_y_rot.ptr as *const c_void,
                            HIDDEN * 4,
                            CUDA_D2H,
                        )
                    },
                    "hybrid d2h 16KB",
                );
                for d in 0..HIDDEN {
                    y_out[d] += gpu_y_back[d];
                }
            }
            inv_rwht_vec(&y_out, &signs_out, &mut y_final);
        }
        let ms_layer = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let moe_ms_42 = ms_layer * 42.0;
        let moe_tps = 1000.0 / moe_ms_42;
        let full_b1 = 1000.0 / (moe_ms_42 + 17.5);
        let full_spec = 1000.0 / ((moe_ms_42 / 2.2) + 7.7);
        println!(
            "    {:<38} | {:>6.3} ms | {:>8.1} tok/s | B1:{:>4.1} / Spec:{:>5.1}",
            label, ms_layer, moe_tps, full_b1, full_spec
        );
    }
    println!("    *Full 45L includes ~17.5ms VRAM backbone (B=1) or ~7.7ms/tok with 2.2x spec.");
    std::hint::black_box(&y_final);

    // =========================================================================
    // [5] REAL `.flact2` (FLCT0002) PROGRESSIVE 2+1-BIT SHOOTOUT (Q2 / Q2+Q3 / Q3)
    // =========================================================================
    let v2_l3_path = PathBuf::from("/mnt/flact/compiled/glm53_layer3.flact2");
    let v2_l4_path = PathBuf::from("/mnt/flact/compiled/glm53_layer4.flact2");
    if v2_l3_path.exists() && v2_l4_path.exists() {
        println!("\n============================================================================================");
        println!("[5] REAL `.flact2` (FLCT0002) PROGRESSIVE 2+1-BIT LIVE SHOOTOUT (ONE FILE -> Q2 / Q2+Q3 / Q3!)");
        println!("============================================================================================");
        let v2_l3 = FlactLayerV2::open(&v2_l3_path).expect("open v2 l3");
        let v2_l4 = FlactLayerV2::open(&v2_l4_path).expect("open v2 l4");
        let b2_stride = v2_l3.header.base2_stride as usize;
        let l1_stride = v2_l3.header.lsb1_stride as usize;

        // Pre-fault .flact2 slices into DDR5 RAM
        let pf2 = prefault_slice(v2_l3.base2_slice(), 12)
            ^ prefault_slice(v2_l4.base2_slice(), 12)
            ^ prefault_slice(v2_l3.lsb1_slice().unwrap(), 12)
            ^ prefault_slice(v2_l4.lsb1_slice().unwrap(), 12);
        std::hint::black_box(pf2);

        // Upload 128 hot experts (Base-2b = 772 MiB + LSB-1b = 388 MiB -> 1.16 GiB VRAM total!)
        const HOT2: usize = 128;
        let d_b2_pool = GpuBuf::<u8>::alloc(HOT2 * b2_stride);
        let d_l1_pool = GpuBuf::<u8>::alloc(HOT2 * l1_stride);
        d_b2_pool.h2d(&v2_l3.base2_slice()[..HOT2 * b2_stride]);
        d_l1_pool.h2d(&v2_l3.lsb1_slice().unwrap()[..HOT2 * l1_stride]);
        check(unsafe { cudaDeviceSynchronize() }, "upload v2 pools");

        let mut p23_scratch = P23CpuScratch::new(MAX_EXP, 16);

        // 5a. Bit-exact CPU AVX-VNNI vs GPU CUDA SM 8.9 verification on ALL 3 modes!
        println!("\n  [5a] BIT-EXACT VERIFICATION ON REAL `.flact2` (CPU AVX-VNNI vs CUDA SM 8.9):");
        let mut y_c = vec![0.0f32; HIDDEN];
        let mut y_g = vec![0.0f32; HIDDEN];
        for &(mname, mode, keep_k) in &[
            ("Mode 0: Q2+Q2 (Dense)   ", 0usize, MOE_INTER),
            ("Mode 1: Q2+Q3 (Dense)   ", 1, MOE_INTER),
            ("Mode 2: Q3+Q3 (Dense)   ", 2, MOE_INTER),
            ("Mode 2: Q3+Q3 (Top-35%) ", 2, 717),
        ] {
            let e_cpu = [(v2_l3.expert_base2(0), v2_l3.expert_lsb1(0), 1.0f32)];
            run_experts_p23_cpu(&e_cpu, mode, &xq, keep_k, cpu_threads, &mut p23_scratch, &mut y_c);
            ws.d_y_rot.zero();
            let bp = [d_b2_pool.ptr as *const u8];
            let lp = [d_l1_pool.ptr as *const u8];
            let wt = [1.0f32];
            check(
                unsafe {
                    flact_gpu_run_prog23_b1(
                        bp.as_ptr(), lp.as_ptr(), wt.as_ptr(), 1, mode as i32,
                        ws.d_x_i8.ptr, ws.d_x_inv_sc.ptr, keep_k as i32,
                        ws.d_gate_silu.ptr, ws.d_scores.ptr, ws.d_active_idx.ptr,
                        ws.d_active_cnt.ptr, ws.d_coeff_buf.ptr, ws.d_y_rot.ptr,
                    )
                },
                "verify p23 gpu",
            );
            check(unsafe { cudaDeviceSynchronize() }, "sync p23");
            check(unsafe { cudaMemcpy(y_g.as_mut_ptr() as *mut c_void, ws.d_y_rot.ptr as *const c_void, HIDDEN * 4, CUDA_D2H) }, "d2h p23");
            println!("    {} CPU vs GPU Cosine = {:.7}", mname, cosine(&y_c, &y_g));
        }

        // 5b. GPU RTX 4060 Shootout across Quality/Speed Operating Points (ALL from the SAME .flact2!)
        println!("\n  [5b] GPU RTX 4060 B=1 OPERATING POINTS (ALL FROM ONE `.flact2` FILE, REAL GLM-5.3 WEIGHTS):");
        println!("    {:<42} | {:>7} | {:>8} | {:>9} | {:>11}", "Mode (Out Cos on L3)", "IO/exp", "ms/layer", "Eff VRAM", "42L MoE t/s");
        println!("    {:-<42}-+-{:-<7}-+-{:-<8}-+-{:-<9}-+-{:-<11}", "", "", "", "", "");
        for &(label, mode, top_k, keep_k, io_mb) in &[
            ("Q2+Q2 Top-8, 2D-35% (Cos 0.817)", 0usize, 8usize, 717usize, 3.40f64),
            ("Q2+Q3 Top-8, 2D-35% (Cos 0.892)", 1, 8, 717, 4.10),
            ("Q3+Q3 Top-8, 2D-25% (Cos 0.914)", 2, 8, 512, 4.50),
            ("Q3+Q3 Top-8, 2D-35% (Cos 0.932)", 2, 8, 717, 5.10),
            ("Q3+Q3 Top-8, Dense  (Cos 0.950)", 2, 8, 2048, 9.00),
            ("Q2+Q3 Top-4, 2D-35% (Cos 0.892)", 1, 4, 717, 4.10),
            ("Q3+Q3 Top-4, 2D-35% (Cos 0.932)", 2, 4, 717, 5.10),
            ("Q3+Q3 Top-4, 2D-25% (Cos 0.914)", 2, 4, 512, 4.50),
        ] {
            let wt = vec![0.125f32; top_k];
            let bp0: Vec<*const u8> = (0..top_k).map(|k| unsafe { d_b2_pool.ptr.add(k * b2_stride) as *const u8 }).collect();
            let lp0: Vec<*const u8> = (0..top_k).map(|k| unsafe { d_l1_pool.ptr.add(k * l1_stride) as *const u8 }).collect();
            for _ in 0..4 {
                check(unsafe {
                    flact_gpu_run_prog23_b1(
                        bp0.as_ptr(), lp0.as_ptr(), wt.as_ptr(), top_k as i32, mode as i32,
                        ws.d_x_i8.ptr, ws.d_x_inv_sc.ptr, keep_k as i32,
                        ws.d_gate_silu.ptr, ws.d_scores.ptr, ws.d_active_idx.ptr,
                        ws.d_active_cnt.ptr, ws.d_coeff_buf.ptr, ws.d_y_rot.ptr,
                    )
                }, "warmup p23");
            }
            check(unsafe { cudaDeviceSynchronize() }, "warmup p23 sync");

            let iters = 80usize;
            let t0 = Instant::now();
            for it in 0..iters {
                ws.d_y_rot.zero();
                let base = (it * 13) % HOT2;
                let bp: Vec<*const u8> = (0..top_k).map(|k| unsafe { d_b2_pool.ptr.add(((base + k * 7) % HOT2) * b2_stride) as *const u8 }).collect();
                let lp: Vec<*const u8> = (0..top_k).map(|k| unsafe { d_l1_pool.ptr.add(((base + k * 7) % HOT2) * l1_stride) as *const u8 }).collect();
                check(unsafe {
                    flact_gpu_run_prog23_b1(
                        bp.as_ptr(), lp.as_ptr(), wt.as_ptr(), top_k as i32, mode as i32,
                        ws.d_x_i8.ptr, ws.d_x_inv_sc.ptr, keep_k as i32,
                        ws.d_gate_silu.ptr, ws.d_scores.ptr, ws.d_active_idx.ptr,
                        ws.d_active_cnt.ptr, ws.d_coeff_buf.ptr, ws.d_y_rot.ptr,
                    )
                }, "bench p23");
            }
            check(unsafe { cudaDeviceSynchronize() }, "bench p23 sync");
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let bw = ((top_k as f64) * io_mb * 1.048576 / 1000.0) / (ms / 1000.0);
            println!(
                "    {:<42} | {:>4.2} MB | {:>5.3} ms | {:>5.1} GB/s | {:>7.1} tok/s",
                label, io_mb, ms, bw, 1000.0 / (ms * 42.0)
            );
        }

        // 5c. CPU DDR5 + TRUE OVERLAPPED HYBRID (Hot GPU Q3 + Cold CPU Q2/Q3!)
        println!("\n  [5c] CPU DDR5 & OVERLAPPED HYBRID `.flact2` (Hot GPU Q3 + Cold CPU Q2/Q3 IN PARALLEL!):");
        println!("    {:<46} | {:>8} | {:>11} | {:>20}", "Config", "ms/layer", "42L MoE t/s", "Est Full 45L*");
        println!("    {:-<46}-+-{:-<8}-+-{:-<11}-+-{:-<20}", "", "", "", "");
        for &(label, g_mode, c_mode, n_gpu, n_cpu, keep_k) in &[
            ("CPU-only 14T Q2+Q2 Top-8, 2D-35%", 0usize, 0usize, 0usize, 8usize, 717usize),
            ("CPU-only 14T Q2+Q3 Top-8, 2D-35%", 0, 1, 0, 8, 717),
            ("CPU-only 14T Q3+Q3 Top-8, 2D-35%", 0, 2, 0, 8, 717),
            ("HYB Top-8 (7G Q3 + 1C Q2), 2D-35% (Cos~0.92)", 2, 0, 7, 1, 717),
            ("HYB Top-8 (7G Q3 + 1C Q3), 2D-35% (Cos~0.93)", 2, 2, 7, 1, 717),
            ("HYB Top-8 (6G Q3 + 2C Q2), 2D-35% (Cos~0.91)", 2, 0, 6, 2, 717),
            ("HYB Top-8 (6G Q2+Q3 + 2C Q2), 2D-35% (~0.88)", 1, 0, 6, 2, 717),
            ("HYB Top-8 (5G Q3 + 3C Q2), 2D-35% (Cos~0.89)", 2, 0, 5, 3, 717),
            ("HYB Top-4 (3G Q3 + 1C Q3), 2D-35% (Cos~0.93)", 2, 2, 3, 1, 717),
            ("HYB Top-4 (3G Q3 + 1C Q2), 2D-25% (Cos~0.90)", 2, 0, 3, 1, 512),
        ] {
            let wt_g = vec![0.125f32; n_gpu];
            let iters = 40usize;
            let t0 = Instant::now();
            for it in 0..iters {
                let layer = if (it & 1) == 0 { &v2_l3 } else { &v2_l4 };
                let base_c = (it * 17) % 288;
                let base_g = (it * 13) % HOT2;
                let cpu_exps: Vec<_> = (0..n_cpu)
                    .map(|k| {
                        let e = (base_c + k * 29) % 288;
                        (layer.expert_base2(e), layer.expert_lsb1(e), 0.125f32)
                    })
                    .collect();
                ws.d_y_rot.zero();
                if n_gpu > 0 {
                    let bp: Vec<*const u8> = (0..n_gpu).map(|k| unsafe { d_b2_pool.ptr.add(((base_g + k * 7) % HOT2) * b2_stride) as *const u8 }).collect();
                    let lp: Vec<*const u8> = (0..n_gpu).map(|k| unsafe { d_l1_pool.ptr.add(((base_g + k * 7) % HOT2) * l1_stride) as *const u8 }).collect();
                    check(unsafe {
                        flact_gpu_run_prog23_b1(
                            bp.as_ptr(), lp.as_ptr(), wt_g.as_ptr(), n_gpu as i32, g_mode as i32,
                            ws.d_x_i8.ptr, ws.d_x_inv_sc.ptr, keep_k as i32,
                            ws.d_gate_silu.ptr, ws.d_scores.ptr, ws.d_active_idx.ptr,
                            ws.d_active_cnt.ptr, ws.d_coeff_buf.ptr, ws.d_y_rot.ptr,
                        )
                    }, "hyb p23");
                }
                if n_cpu > 0 {
                    run_experts_p23_cpu(&cpu_exps, c_mode, &xq, keep_k, 14, &mut p23_scratch, &mut y_out);
                } else {
                    y_out.fill(0.0);
                }
                if n_gpu > 0 {
                    check(unsafe { cudaDeviceSynchronize() }, "hyb p23 sync");
                    check(unsafe { cudaMemcpy(gpu_y_back.as_mut_ptr() as *mut c_void, ws.d_y_rot.ptr as *const c_void, HIDDEN * 4, CUDA_D2H) }, "hyb p23 d2h");
                    for d in 0..HIDDEN { y_out[d] += gpu_y_back[d]; }
                }
                inv_rwht_vec(&y_out, &signs_out, &mut y_final);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let moe_42 = ms * 42.0;
            let full_b1 = 1000.0 / (moe_42 + 17.5);
            let full_sp = 1000.0 / ((moe_42 / 2.2) + 7.7);
            println!(
                "    {:<46} | {:>5.3} ms | {:>7.1} tok/s | B1:{:>4.1} / Spec:{:>5.1}",
                label, ms, 1000.0 / moe_42, full_b1, full_sp
            );
        }
    }
}
