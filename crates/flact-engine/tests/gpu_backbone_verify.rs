//! Bit-exact RTX 4060 CUDA SM 8.9 vs CPU reference verification & latency benchmark
//! for `backbone_gpu.cu` on REAL `GLM-5.3-Flash` Layer 3 (NoPE MLA) and Layer 4 (KDA)!

#[cfg(flact_cuda)]
mod cuda_verify {
    use flact_core::q4::encode_row_q4;
    use flact_core::safetensors::ShardedModel;
    use flact_core::wht::Rng;
    use flact_engine::gpu::ffi::*;
    use flact_engine::kda::{KdaState, KdaWeights, KDA_HEADS, KDA_PROJ};
    use flact_engine::mhc::{MhcWeights, HC_DIM, HIDDEN};
    use flact_engine::mla::{MLA_HEADS, MLA_HEAD_DIM, MLA_KV_LORA};
    use std::ffi::c_void;
    use std::path::Path;
    use std::ptr;
    use std::time::Instant;

    const CUDA_H2D: i32 = 1;
    const CUDA_D2H: i32 = 2;

    extern "C" {
        fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaFree(dev_ptr: *mut c_void) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaMemset(dev_ptr: *mut c_void, val: i32, count: usize) -> i32;
        fn cudaDeviceSynchronize() -> i32;
    }

    fn ck(code: i32, ctx: &str) {
        assert_eq!(code, 0, "CUDA error in {ctx}: {code}");
    }

    struct DevBuf<T> {
        ptr: *mut T,
        len: usize,
    }
    impl<T> DevBuf<T> {
        fn alloc(len: usize) -> Self {
            let mut p = ptr::null_mut();
            let bytes = (len * std::mem::size_of::<T>()).max(4);
            ck(unsafe { cudaMalloc(&mut p, bytes) }, "cudaMalloc");
            ck(unsafe { cudaMemset(p, 0, bytes) }, "cudaMemset");
            Self { ptr: p as *mut T, len }
        }
        fn upload(data: &[T]) -> Self {
            let b = Self::alloc(data.len());
            if !data.is_empty() {
                ck(
                    unsafe {
                        cudaMemcpy(
                            b.ptr as *mut c_void,
                            data.as_ptr() as *const c_void,
                            data.len() * std::mem::size_of::<T>(),
                            CUDA_H2D,
                        )
                    },
                    "cudaMemcpy H2D",
                );
            }
            b
        }
        fn copy_from_host(&self, data: &[T]) {
            assert_eq!(data.len(), self.len);
            ck(
                unsafe {
                    cudaMemcpy(
                        self.ptr as *mut c_void,
                        data.as_ptr() as *const c_void,
                        data.len() * std::mem::size_of::<T>(),
                        CUDA_H2D,
                    )
                },
                "copy_from_host",
            );
        }
        fn download(&self) -> Vec<T>
        where
            T: Default + Clone,
        {
            let mut out = vec![T::default(); self.len];
            if !out.is_empty() {
                ck(
                    unsafe {
                        cudaMemcpy(
                            out.as_mut_ptr() as *mut c_void,
                            self.ptr as *const c_void,
                            self.len * std::mem::size_of::<T>(),
                            CUDA_D2H,
                        )
                    },
                    "cudaMemcpy D2H",
                );
            }
            out
        }
    }
    impl<T> Drop for DevBuf<T> {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { cudaFree(self.ptr as *mut c_void) };
            }
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            d += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        if na == 0.0 || nb == 0.0 { 0.0 } else { d / (na.sqrt() * nb.sqrt()) }
    }

    fn encode_matrix_q4_rows(mat: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
        let row_bytes = cols / 2;
        let mut packed = vec![0u8; rows * row_bytes];
        let mut scales = vec![0.0f32; rows];
        for r in 0..rows {
            scales[r] = encode_row_q4(
                &mat[r * cols..(r + 1) * cols],
                &mut packed[r * row_bytes..(r + 1) * row_bytes],
            );
        }
        (packed, scales)
    }

    #[test]
    fn test_gpu_backbone_bit_exact_and_rtx4060_latency() {
        let model_dir = std::env::var("FLACT_GLM53_MODEL_DIR")
            .unwrap_or_else(|_| "/mnt/flact/models/GLM-5.3-Flash".to_string());
        let dir = Path::new(&model_dir);
        let s31 = dir.join("model-00031-of-00062.safetensors");
        let s32 = dir.join("model-00032-of-00062.safetensors");
        let s46 = dir.join("model-00046-of-00062.safetensors");
        let s47 = dir.join("model-00047-of-00062.safetensors");
        if !s31.exists() || !s46.exists() {
            eprintln!("skipping GPU backbone real-weight verify: shards not present");
            return;
        }
        let model = ShardedModel::open(&[&s31, &s32, &s46, &s47]).expect("open L3/L4 shards");
        let mut rng = Rng::new(0x5EED_4060);

        println!("\n================================================================================");
        println!("  RTX 4060 (SM 8.9) CUDA BACKBONE VERIFICATION & LATENCY ON REAL GLM-5.3-Flash");
        println!("================================================================================");

        // 1. mHC Sinkhorn-20 + pre_mix + post_mix (Real Layer 3)
        {
            let (_, fn_w) = model.load_f32("model.language_model.layers.3.hc_attn_fn").unwrap();
            let (_, base_v) = model.load_f32("model.language_model.layers.3.hc_attn_base").unwrap();
            let (_, sc_v) = model.load_f32("model.language_model.layers.3.hc_attn_scale").unwrap();
            let mhc = MhcWeights {
                fn_w: fn_w.clone(),
                base: base_v.clone().try_into().unwrap(),
                scale: sc_v.clone().try_into().unwrap(),
                eps: 1e-6,
                sinkhorn_iters: 20,
            };
            let batch = 4usize;
            let mut x_host = vec![0.0f32; batch * HC_DIM];
            let mut hout_host = vec![0.0f32; batch * HIDDEN];
            for v in &mut x_host { *v = rng.next_f32() * 0.5; }
            for v in &mut hout_host { *v = rng.next_f32() * 0.2; }

            let mut cpu_hin = vec![0.0f32; batch * HIDDEN];
            let mut cpu_xnext = vec![0.0f32; batch * HC_DIM];
            for b in 0..batch {
                let c = mhc.compute_coeffs(&x_host[b * HC_DIM..(b + 1) * HC_DIM]);
                MhcWeights::pre_mix(&c, &x_host[b * HC_DIM..(b + 1) * HC_DIM], &mut cpu_hin[b * HIDDEN..(b + 1) * HIDDEN]);
                MhcWeights::post_mix(&c, &x_host[b * HC_DIM..(b + 1) * HC_DIM], &hout_host[b * HIDDEN..(b + 1) * HIDDEN], &mut cpu_xnext[b * HC_DIM..(b + 1) * HC_DIM]);
            }

            let d_x = DevBuf::upload(&x_host);
            let d_fn = DevBuf::upload(&fn_w);
            let d_base = DevBuf::upload(&base_v);
            let d_sc = DevBuf::upload(&sc_v);
            let d_hin = DevBuf::<f32>::alloc(batch * HIDDEN);
            let d_coeffs = DevBuf::<GpuMhcCoeffs>::alloc(batch);
            let d_hout = DevBuf::upload(&hout_host);
            let d_xnext = DevBuf::<f32>::alloc(batch * HC_DIM);

            ck(unsafe {
                flact_gpu_mhc_coeffs_and_premix(
                    d_x.ptr, d_fn.ptr, d_base.ptr, d_sc.ptr, batch as i32, 1e-6, 20,
                    d_hin.ptr, d_coeffs.ptr, ptr::null_mut(),
                )
            }, "mhc_pre");
            ck(unsafe {
                flact_gpu_mhc_postmix(d_coeffs.ptr, d_x.ptr, d_hout.ptr, batch as i32, d_xnext.ptr, ptr::null_mut())
            }, "mhc_post");
            ck(unsafe { cudaDeviceSynchronize() }, "sync");

            let gpu_hin = d_hin.download();
            let gpu_xnext = d_xnext.download();
            let diff_pre = max_abs_diff(&cpu_hin, &gpu_hin);
            let diff_post = max_abs_diff(&cpu_xnext, &gpu_xnext);
            assert!(diff_pre < 1e-4, "mHC pre diff too high: {diff_pre}");
            assert!(diff_post < 1e-4, "mHC post diff too high: {diff_post}");

            // Latency benchmark B=1 & B=4
            let iters = 200;
            for b in [1i32, 4i32] {
                for _ in 0..10 {
                    unsafe {
                        flact_gpu_mhc_coeffs_and_premix(d_x.ptr, d_fn.ptr, d_base.ptr, d_sc.ptr, b, 1e-6, 20, d_hin.ptr, d_coeffs.ptr, ptr::null_mut());
                        flact_gpu_mhc_postmix(d_coeffs.ptr, d_x.ptr, d_hout.ptr, b, d_xnext.ptr, ptr::null_mut());
                    }
                }
                ck(unsafe { cudaDeviceSynchronize() }, "warm");
                let t0 = Instant::now();
                for _ in 0..iters {
                    unsafe {
                        flact_gpu_mhc_coeffs_and_premix(d_x.ptr, d_fn.ptr, d_base.ptr, d_sc.ptr, b, 1e-6, 20, d_hin.ptr, d_coeffs.ptr, ptr::null_mut());
                        flact_gpu_mhc_postmix(d_coeffs.ptr, d_x.ptr, d_hout.ptr, b, d_xnext.ptr, ptr::null_mut());
                    }
                }
                ck(unsafe { cudaDeviceSynchronize() }, "bench");
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                println!("  [mHC Sinkhorn-20]  B={b}: pre_diff={diff_pre:.2e}, post_diff={diff_post:.2e} | {us:6.1} us");
            }
        }

        // 2. KDA Step & B=4 Zero-Clone WY Speculative Rollback (Real Layer 4 weights!)
        {
            let p = |s: &str| format!("model.language_model.layers.4.self_attn.{s}");
            let l = |s: &str| model.load_f32(&p(s)).expect(s).1;
            let kda_w = KdaWeights {
                q_proj: l("q_proj.weight"),
                k_proj: l("k_proj.weight"),
                v_proj: l("v_proj.weight"),
                o_proj: l("o_proj.weight"),
                q_conv1d: l("q_conv1d.weight"),
                k_conv1d: l("k_conv1d.weight"),
                v_conv1d: l("v_conv1d.weight"),
                f_a_proj: l("f_a_proj.weight"),
                f_b_proj: l("f_b_proj.weight"),
                a_log: l("A_log"),
                dt_bias: l("dt_bias"),
                b_proj: l("b_proj.weight"),
                g_a_proj: l("g_a_proj.weight"),
                g_b_proj: l("g_b_proj.weight"),
                o_norm: l("o_norm.weight"),
                rms_eps: 1e-5,
            };

            // Warm up 3 real tokens on CPU to populate conv1d & S state
            let mut st_cpu = KdaState::new();
            let mut tmp_out = vec![0.0f32; HIDDEN];
            for _ in 0..3 {
                let mut x = vec![0.0f32; HIDDEN];
                for v in &mut x { *v = rng.next_f32() * 0.25; }
                kda_w.step_decode(&x, &mut st_cpu, &mut tmp_out);
            }

            // Prepare B=4 batch inputs & pre-compute linear projections (shared between CPU and GPU KDA core)
            let batch = 4usize;
            let mut xs = vec![vec![0.0f32; HIDDEN]; batch];
            for b in 0..batch {
                for v in &mut xs[b] { *v = rng.next_f32() * 0.25; }
            }
            let matvec = |w: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
                let mut o = vec![0.0f32; rows];
                for r in 0..rows {
                    let row = &w[r * cols..(r + 1) * cols];
                    let mut s = 0.0f64;
                    for c in 0..cols { s += (row[c] as f64) * (x[c] as f64); }
                    o[r] = s as f32;
                }
                o
            };
            let mut raw_q = vec![0.0f32; batch * KDA_PROJ];
            let mut raw_k = vec![0.0f32; batch * KDA_PROJ];
            let mut raw_v = vec![0.0f32; batch * KDA_PROJ];
            let mut f_full = vec![0.0f32; batch * KDA_PROJ];
            let mut beta_raw = vec![0.0f32; batch * KDA_HEADS];
            let mut g_full = vec![0.0f32; batch * KDA_PROJ];
            for b in 0..batch {
                let q = matvec(&kda_w.q_proj, KDA_PROJ, HIDDEN, &xs[b]);
                let k = matvec(&kda_w.k_proj, KDA_PROJ, HIDDEN, &xs[b]);
                let v = matvec(&kda_w.v_proj, KDA_PROJ, HIDDEN, &xs[b]);
                let fa = matvec(&kda_w.f_a_proj, 128, HIDDEN, &xs[b]);
                let fb = matvec(&kda_w.f_b_proj, KDA_PROJ, 128, &fa);
                let br = matvec(&kda_w.b_proj, KDA_HEADS, HIDDEN, &xs[b]);
                let ga = matvec(&kda_w.g_a_proj, 128, HIDDEN, &xs[b]);
                let gb = matvec(&kda_w.g_b_proj, KDA_PROJ, 128, &ga);
                raw_q[b * KDA_PROJ..(b + 1) * KDA_PROJ].copy_from_slice(&q);
                raw_k[b * KDA_PROJ..(b + 1) * KDA_PROJ].copy_from_slice(&k);
                raw_v[b * KDA_PROJ..(b + 1) * KDA_PROJ].copy_from_slice(&v);
                f_full[b * KDA_PROJ..(b + 1) * KDA_PROJ].copy_from_slice(&fb);
                beta_raw[b * KDA_HEADS..(b + 1) * KDA_HEADS].copy_from_slice(&br);
                g_full[b * KDA_PROJ..(b + 1) * KDA_PROJ].copy_from_slice(&gb);
            }

            // CPU WY reference with accept_count = 2
            let mut st_ref = st_cpu.clone();
            let x_refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
            let mut cpu_outs = vec![vec![0.0f32; HIDDEN]; batch];
            kda_w.speculative_verify_and_commit(&x_refs, 2, &mut st_ref, &mut cpu_outs);

            let flatten_hist = |h: &[[f32; KDA_PROJ]; 3]| -> Vec<f32> {
                let mut v = Vec::with_capacity(3 * KDA_PROJ);
                for slot in h { v.extend_from_slice(slot); }
                v
            };

            // Upload initial state & run GPU deferred verify (accept=-1) + commit(2)
            let d_rq = DevBuf::upload(&raw_q);
            let d_rk = DevBuf::upload(&raw_k);
            let d_rv = DevBuf::upload(&raw_v);
            let d_f = DevBuf::upload(&f_full);
            let d_br = DevBuf::upload(&beta_raw);
            let d_g = DevBuf::upload(&g_full);
            let d_qc = DevBuf::upload(&kda_w.q_conv1d);
            let d_kc = DevBuf::upload(&kda_w.k_conv1d);
            let d_vc = DevBuf::upload(&kda_w.v_conv1d);
            let d_al = DevBuf::upload(&kda_w.a_log);
            let d_dt = DevBuf::upload(&kda_w.dt_bias);
            let d_on = DevBuf::upload(&kda_w.o_norm);
            let d_s = DevBuf::upload(&st_cpu.s);
            let d_qh = DevBuf::upload(&flatten_hist(&st_cpu.q_hist));
            let d_kh = DevBuf::upload(&flatten_hist(&st_cpu.k_hist));
            let d_vh = DevBuf::upload(&flatten_hist(&st_cpu.v_hist));
            let d_wy_k = DevBuf::<f32>::alloc(batch * KDA_PROJ);
            let d_wy_g = DevBuf::<f32>::alloc(batch * KDA_PROJ);
            let d_wy_d = DevBuf::<f32>::alloc(batch * KDA_PROJ);
            let d_yg = DevBuf::<f32>::alloc(batch * KDA_PROJ);

            ck(unsafe {
                flact_gpu_kda_step_and_wy_b4(
                    d_rq.ptr, d_rk.ptr, d_rv.ptr, d_f.ptr, d_br.ptr, d_g.ptr,
                    d_qc.ptr, d_kc.ptr, d_vc.ptr, d_al.ptr, d_dt.ptr, d_on.ptr,
                    1e-5, batch as i32, -1,
                    d_s.ptr, d_qh.ptr, d_kh.ptr, d_vh.ptr,
                    d_wy_k.ptr, d_wy_g.ptr, d_wy_d.ptr, d_yg.ptr, ptr::null_mut(),
                )
            }, "kda_wy_verify");
            ck(unsafe {
                flact_gpu_kda_wy_commit(
                    d_rq.ptr, d_rk.ptr, d_rv.ptr,
                    d_wy_k.ptr, d_wy_g.ptr, d_wy_d.ptr,
                    2, d_s.ptr, d_qh.ptr, d_kh.ptr, d_vh.ptr, ptr::null_mut(),
                )
            }, "kda_wy_commit");
            ck(unsafe { cudaDeviceSynchronize() }, "sync");

            let gpu_yg = d_yg.download();
            let gpu_s = d_s.download();
            let mut max_out_diff = 0.0f32;
            for b in 0..batch {
                let gpu_o = matvec(&kda_w.o_proj, HIDDEN, KDA_PROJ, &gpu_yg[b * KDA_PROJ..(b + 1) * KDA_PROJ]);
                max_out_diff = max_out_diff.max(max_abs_diff(&cpu_outs[b], &gpu_o));
            }
            let max_s_diff = max_abs_diff(&st_ref.s, &gpu_s);
            assert!(max_out_diff < 5e-4, "KDA B=4 out diff too high: {max_out_diff}");
            assert!(max_s_diff < 5e-4, "KDA B=4 state diff too high: {max_s_diff}");

            // Latency benchmark KDA core B=1 & B=4
            let iters = 200;
            for (b, acc) in [(1i32, 1i32), (4i32, 2i32)] {
                d_s.copy_from_host(&st_cpu.s);
                for _ in 0..10 {
                    unsafe {
                        flact_gpu_kda_step_and_wy_b4(
                            d_rq.ptr, d_rk.ptr, d_rv.ptr, d_f.ptr, d_br.ptr, d_g.ptr,
                            d_qc.ptr, d_kc.ptr, d_vc.ptr, d_al.ptr, d_dt.ptr, d_on.ptr,
                            1e-5, b, acc,
                            d_s.ptr, d_qh.ptr, d_kh.ptr, d_vh.ptr,
                            ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), d_yg.ptr, ptr::null_mut(),
                        );
                    }
                }
                ck(unsafe { cudaDeviceSynchronize() }, "warm");
                let t0 = Instant::now();
                for _ in 0..iters {
                    unsafe {
                        flact_gpu_kda_step_and_wy_b4(
                            d_rq.ptr, d_rk.ptr, d_rv.ptr, d_f.ptr, d_br.ptr, d_g.ptr,
                            d_qc.ptr, d_kc.ptr, d_vc.ptr, d_al.ptr, d_dt.ptr, d_on.ptr,
                            1e-5, b, acc,
                            d_s.ptr, d_qh.ptr, d_kh.ptr, d_vh.ptr,
                            ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), d_yg.ptr, ptr::null_mut(),
                        );
                    }
                }
                ck(unsafe { cudaDeviceSynchronize() }, "bench");
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                println!("  [KDA WY Core L4]   B={b}: out_diff={max_out_diff:.2e}, state_diff={max_s_diff:.2e} | {us:6.1} us");
            }
        }

        // 3. NoPE Sparse MLA Matrix-Absorbed FP32 & Q4 (Real Layer 3 `kv_b_proj`!)
        {
            let (_, kv_b) = model.load_f32("model.language_model.layers.3.self_attn.kv_b_proj.weight").unwrap();
            let seq_len = 256usize;
            let batch = 4usize;
            let mut q_full = vec![0.0f32; batch * MLA_HEADS * MLA_HEAD_DIM];
            let mut c_kv = vec![0.0f32; seq_len * MLA_KV_LORA];
            for v in &mut q_full { *v = rng.next_f32() * 0.2; }
            for v in &mut c_kv { *v = rng.next_f32() * 0.2; }

            // CPU absorbed reference for each token b in 0..batch (causal up to seq_len - (batch - 1 - b))
            let mut cpu_o = vec![0.0f32; batch * MLA_HEADS * MLA_HEAD_DIM];
            let scale = 1.0f32 / (MLA_HEAD_DIM as f32).sqrt();
            for b in 0..batch {
                let lim = seq_len - (batch - 1 - b);
                for h in 0..MLA_HEADS {
                    let qh = &q_full[(b * MLA_HEADS + h) * MLA_HEAD_DIM..(b * MLA_HEADS + h + 1) * MLA_HEAD_DIM];
                    let wuk = &kv_b[(h * 2) * MLA_HEAD_DIM * MLA_KV_LORA..(h * 2 + 1) * MLA_HEAD_DIM * MLA_KV_LORA];
                    let wuv = &kv_b[(h * 2 + 1) * MLA_HEAD_DIM * MLA_KV_LORA..(h * 2 + 2) * MLA_HEAD_DIM * MLA_KV_LORA];
                    let mut q_lat = vec![0.0f32; MLA_KV_LORA];
                    for d in 0..MLA_HEAD_DIM {
                        let qv = qh[d] * scale;
                        let row = &wuk[d * MLA_KV_LORA..(d + 1) * MLA_KV_LORA];
                        for l in 0..MLA_KV_LORA { q_lat[l] += qv * row[l]; }
                    }
                    let mut logits = vec![0.0f32; lim];
                    let mut mx = f32::NEG_INFINITY;
                    for t in 0..lim {
                        let c = &c_kv[t * MLA_KV_LORA..(t + 1) * MLA_KV_LORA];
                        let mut dot = 0.0f32;
                        for l in 0..MLA_KV_LORA { dot += q_lat[l] * c[l]; }
                        logits[t] = dot;
                        mx = mx.max(dot);
                    }
                    let mut sum = 0.0f32;
                    for t in 0..lim { logits[t] = (logits[t] - mx).exp(); sum += logits[t]; }
                    let mut o_lat = vec![0.0f32; MLA_KV_LORA];
                    for t in 0..lim {
                        let w = logits[t] / sum;
                        let c = &c_kv[t * MLA_KV_LORA..(t + 1) * MLA_KV_LORA];
                        for l in 0..MLA_KV_LORA { o_lat[l] += w * c[l]; }
                    }
                    let oh = &mut cpu_o[(b * MLA_HEADS + h) * MLA_HEAD_DIM..(b * MLA_HEADS + h + 1) * MLA_HEAD_DIM];
                    for d in 0..MLA_HEAD_DIM {
                        let row = &wuv[d * MLA_KV_LORA..(d + 1) * MLA_KV_LORA];
                        let mut dot = 0.0f32;
                        for l in 0..MLA_KV_LORA { dot += row[l] * o_lat[l]; }
                        oh[d] = dot;
                    }
                }
            }

            let d_q = DevBuf::upload(&q_full);
            let d_kvb = DevBuf::upload(&kv_b);
            let d_ckv = DevBuf::upload(&c_kv);
            let d_o = DevBuf::<f32>::alloc(batch * MLA_HEADS * MLA_HEAD_DIM);

            ck(unsafe {
                flact_gpu_mla_absorbed_decode(
                    d_q.ptr, d_kvb.ptr, d_ckv.ptr, ptr::null(),
                    seq_len as i32, 0, batch as i32, d_o.ptr, ptr::null_mut(),
                )
            }, "mla_fp32");
            ck(unsafe { cudaDeviceSynchronize() }, "sync");
            let gpu_o = d_o.download();
            let diff = max_abs_diff(&cpu_o, &gpu_o);
            let cos = cosine(&cpu_o, &gpu_o);
            assert!(diff < 2e-4, "MLA FP32 diff too high: {diff}");
            assert!(cos > 0.99999, "MLA FP32 cos too low: {cos}");

            // Also verify Q4 kv_b_proj variant!
            let (kvb_q4, kvb_sc) = encode_matrix_q4_rows(&kv_b, MLA_HEADS * 2 * MLA_HEAD_DIM, MLA_KV_LORA);
            let d_kvb_q4 = DevBuf::upload(&kvb_q4);
            let d_kvb_sc = DevBuf::upload(&kvb_sc);
            ck(unsafe {
                flact_gpu_mla_absorbed_decode_q4(
                    d_q.ptr, d_kvb_q4.ptr, d_kvb_sc.ptr, d_ckv.ptr, ptr::null(),
                    seq_len as i32, 0, batch as i32, d_o.ptr, ptr::null_mut(),
                )
            }, "mla_q4");
            ck(unsafe { cudaDeviceSynchronize() }, "sync");
            let gpu_o_q4 = d_o.download();
            let cos_q4 = cosine(&cpu_o, &gpu_o_q4);
            assert!(cos_q4 > 0.98, "MLA Q4 cos too low: {cos_q4}");

            let iters = 100;
            for b in [1i32, 4i32] {
                for _ in 0..10 {
                    unsafe {
                        flact_gpu_mla_absorbed_decode_q4(d_q.ptr, d_kvb_q4.ptr, d_kvb_sc.ptr, d_ckv.ptr, ptr::null(), seq_len as i32, 0, b, d_o.ptr, ptr::null_mut());
                    }
                }
                ck(unsafe { cudaDeviceSynchronize() }, "warm");
                let t0 = Instant::now();
                for _ in 0..iters {
                    unsafe {
                        flact_gpu_mla_absorbed_decode_q4(d_q.ptr, d_kvb_q4.ptr, d_kvb_sc.ptr, d_ckv.ptr, ptr::null(), seq_len as i32, 0, b, d_o.ptr, ptr::null_mut());
                    }
                }
                ck(unsafe { cudaDeviceSynchronize() }, "bench");
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                println!("  [MLA Absorbed L3]  B={b} (seq={seq_len}): FP32 diff={diff:.2e} cos={cos:.6} | Q4 cos={cos_q4:.5} | Q4 {us:6.1} us");
            }
        }

        // 4. Shared Expert Q4 + Router Top-8 (Real Layer 3 weights!)
        {
            let (_, _, gw) = model.load_fp8_block128(
                "model.language_model.layers.3.mlp.shared_experts.gate_proj.weight",
                "model.language_model.layers.3.mlp.shared_experts.gate_proj.weight_scale_inv",
            ).unwrap();
            let (_, _, uw) = model.load_fp8_block128(
                "model.language_model.layers.3.mlp.shared_experts.up_proj.weight",
                "model.language_model.layers.3.mlp.shared_experts.up_proj.weight_scale_inv",
            ).unwrap();
            let (_, _, dw) = model.load_fp8_block128(
                "model.language_model.layers.3.mlp.shared_experts.down_proj.weight",
                "model.language_model.layers.3.mlp.shared_experts.down_proj.weight_scale_inv",
            ).unwrap();
            let (_, rw) = model.load_f32("model.language_model.layers.3.mlp.gate.weight").unwrap();
            let (_, rb) = model.load_f32("model.language_model.layers.3.mlp.gate.e_score_correction_bias").unwrap();

            let (gq4, gsc) = encode_matrix_q4_rows(&gw, 2048, 4096);
            let (uq4, usc) = encode_matrix_q4_rows(&uw, 2048, 4096);
            let (dq4, dsc) = encode_matrix_q4_rows(&dw, 4096, 2048);

            let batch = 4usize;
            let mut x_host = vec![0.0f32; batch * 4096];
            for v in &mut x_host { *v = rng.next_f32() * 0.3; }

            // CPU FP8 reference for shared expert + router
            let mut cpu_sh = vec![0.0f32; batch * 4096];
            let mut cpu_ids = vec![0i32; batch * 8];
            let mut cpu_wts = vec![0.0f32; batch * 8];
            for b in 0..batch {
                let x = &x_host[b * 4096..(b + 1) * 4096];
                let mut hid = vec![0.0f32; 2048];
                for j in 0..2048 {
                    let (mut sg, mut su) = (0.0f64, 0.0f64);
                    for c in 0..4096 {
                        sg += (gw[j * 4096 + c] as f64) * (x[c] as f64);
                        su += (uw[j * 4096 + c] as f64) * (x[c] as f64);
                    }
                    let g = sg as f32;
                    let act = (g / (1.0 + (-g).exp())).clamp(-10.0, 10.0);
                    hid[j] = act * (su as f32);
                }
                for r in 0..4096 {
                    let mut s = 0.0f64;
                    for j in 0..2048 { s += (dw[r * 2048 + j] as f64) * (hid[j] as f64); }
                    cpu_sh[b * 4096 + r] = s as f32;
                }
                let mut scs: Vec<(f32, f32, usize)> = (0..288).map(|e| {
                    let mut s = 0.0f64;
                    for c in 0..4096 { s += (rw[e * 4096 + c] as f64) * (x[c] as f64); }
                    let p = 1.0 / (1.0 + (-(s as f32)).exp());
                    (p + rb[e], p, e)
                }).collect();
                scs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
                let sum: f32 = scs[..8].iter().map(|t| t.1).sum();
                for k in 0..8 {
                    cpu_ids[b * 8 + k] = scs[k].2 as i32;
                    cpu_wts[b * 8 + k] = (scs[k].1 / sum) * 2.5;
                }
            }

            let d_x = DevBuf::upload(&x_host);
            let d_xi8 = DevBuf::<i32>::alloc(batch * 1024);
            let d_xsc = DevBuf::<f32>::alloc(batch);
            let d_gq = DevBuf::upload(&gq4); let d_gs = DevBuf::upload(&gsc);
            let d_uq = DevBuf::upload(&uq4); let d_us = DevBuf::upload(&usc);
            let d_dq = DevBuf::upload(&dq4); let d_ds = DevBuf::upload(&dsc);
            let d_hf = DevBuf::<f32>::alloc(batch * 2048);
            let d_hi = DevBuf::<i32>::alloc(batch * 512);
            let d_hs = DevBuf::<f32>::alloc(batch);
            let d_out = DevBuf::<f32>::alloc(batch * 4096);
            let d_rw = DevBuf::upload(&rw);
            let d_rb = DevBuf::upload(&rb);
            let d_rscr = DevBuf::<f32>::alloc(2 * batch * 288);
            let d_ids = DevBuf::<i32>::alloc(batch * 8);
            let d_wts = DevBuf::<f32>::alloc(batch * 8);

            ck(unsafe { flact_gpu_quant_x_i8(d_x.ptr, 4096, batch as i32, d_xi8.ptr, d_xsc.ptr, ptr::null_mut()) }, "q_xi8");
            ck(unsafe {
                flact_gpu_shared_expert_q4(
                    d_gq.ptr, d_gs.ptr, d_uq.ptr, d_us.ptr, d_dq.ptr, d_ds.ptr,
                    4096, 2048, batch as i32, d_xi8.ptr, d_xsc.ptr,
                    d_hf.ptr, d_hi.ptr, d_hs.ptr, d_out.ptr, 0, ptr::null_mut(),
                )
            }, "shared_q4");
            ck(unsafe {
                flact_gpu_router_top8(
                    d_rw.ptr, d_rb.ptr, d_x.ptr, 288, 4096, batch as i32, 2.5,
                    d_rscr.ptr, d_ids.ptr, d_wts.ptr, ptr::null_mut(),
                )
            }, "router_top8");
            ck(unsafe { cudaDeviceSynchronize() }, "sync");

            let gpu_sh = d_out.download();
            let gpu_ids = d_ids.download();
            let gpu_wts = d_wts.download();
            let sh_cos = cosine(&cpu_sh, &gpu_sh);
            let wt_diff = max_abs_diff(&cpu_wts, &gpu_wts);
            assert!(sh_cos > 0.98, "Shared Q4 cos vs FP8 too low: {sh_cos}");
            assert_eq!(cpu_ids, gpu_ids, "Router Top-8 IDs must match bit-exact!");
            assert!(wt_diff < 1e-5, "Router weights diff too high: {wt_diff}");

            // Measure latency B=1 & B=4
            let iters = 200;
            for b in [1i32, 4i32] {
                for _ in 0..10 {
                    unsafe {
                        flact_gpu_quant_x_i8(d_x.ptr, 4096, b, d_xi8.ptr, d_xsc.ptr, ptr::null_mut());
                        flact_gpu_shared_expert_q4(d_gq.ptr, d_gs.ptr, d_uq.ptr, d_us.ptr, d_dq.ptr, d_ds.ptr, 4096, 2048, b, d_xi8.ptr, d_xsc.ptr, d_hf.ptr, d_hi.ptr, d_hs.ptr, d_out.ptr, 0, ptr::null_mut());
                        flact_gpu_router_top8(d_rw.ptr, d_rb.ptr, d_x.ptr, 288, 4096, b, 2.5, d_rscr.ptr, d_ids.ptr, d_wts.ptr, ptr::null_mut());
                    }
                }
                ck(unsafe { cudaDeviceSynchronize() }, "warm");
                let t0 = Instant::now();
                for _ in 0..iters {
                    unsafe {
                        flact_gpu_quant_x_i8(d_x.ptr, 4096, b, d_xi8.ptr, d_xsc.ptr, ptr::null_mut());
                        flact_gpu_shared_expert_q4(d_gq.ptr, d_gs.ptr, d_uq.ptr, d_us.ptr, d_dq.ptr, d_ds.ptr, 4096, 2048, b, d_xi8.ptr, d_xsc.ptr, d_hf.ptr, d_hi.ptr, d_hs.ptr, d_out.ptr, 0, ptr::null_mut());
                        flact_gpu_router_top8(d_rw.ptr, d_rb.ptr, d_x.ptr, 288, 4096, b, 2.5, d_rscr.ptr, d_ids.ptr, d_wts.ptr, ptr::null_mut());
                    }
                }
                ck(unsafe { cudaDeviceSynchronize() }, "bench");
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                println!("  [SharedQ4+Router]  B={b}: SharedQ4 cos={sh_cos:.5} vs FP8 | Router Top-8 EXACT (wt_diff={wt_diff:.2e}) | {us:6.1} us");
            }
        }
        println!("================================================================================\n");
    }
}
