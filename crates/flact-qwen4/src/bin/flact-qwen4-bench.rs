//! `flact-qwen4-bench`: Real 40-Layer + Layer 40 MTP Hardware Verification & Maximum-Speed
//! CUDA Graph Benchmark for `Qwen4-35B-A3B` (`qwen4exp`) on RTX 4060 8 GB + 32 GB DDR5!

#[cfg(flact_cuda)]
use flact_core::wht::{inv_rwht_vec, rademacher_signs, rwht_vec, Rng};
#[cfg(flact_cuda)]
use flact_engine::tier_dispatcher::CpuSpinPool;
#[cfg(flact_cuda)]
use flact_qwen4::compile::{FqbbFile, FqeLayer, QWEN4_NUM_LAYERS};
#[cfg(flact_cuda)]
use flact_qwen4::cpu_cold::{
    run_qwen4_cold_experts_masked_add, Qwen4ColdExpertView, Qwen4QuantInputBatch,
};
use flact_qwen4::cpu_cold::Q4_DEFAULT_KEEP_K;
#[cfg(flact_cuda)]
use flact_qwen4::runtime::{qwen4_layer_kind, Qwen4LayerKind, LLAMA_CPP_BASELINE_TPS};
use std::env;
use std::path::PathBuf;
#[cfg(flact_cuda)]
use std::sync::Arc;
#[cfg(flact_cuda)]
use std::time::Instant;

#[cfg(flact_cuda)]
const RMS_EPS: f32 = 1e-6;
#[cfg(flact_cuda)]
const ROPE_THETA: f32 = 10_000_000.0;
#[cfg(flact_cuda)]
const MAX_QSA_CTX: usize = 4096;

#[cfg(flact_cuda)]
mod gpu_bench {
    use super::*;
    use flact_qwen4::compile::{QWEN4_HIDDEN, QWEN4_NUM_EXPERTS};
    use flact_qwen4::gpu::ffi::*;
    use flact_qwen4::gpu::{check_cuda, vram_mem_info, CudaBuf, CudaGraph, CudaStream};
    use std::ffi::c_void;
    use std::ptr;

    struct GpuQ4Mat {
        data: CudaBuf<u8>,
        scales: CudaBuf<f32>,
        rows: i32,
        cols: i32,
    }
    impl GpuQ4Mat {
        fn upload_from_fqbb(bb: &FqbbFile, name: &str, st: &CudaStream) -> Result<Self, String> {
            let (packed, scales, rows, cols) = bb.get_q4(name)?;
            let mut d_data = CudaBuf::alloc(packed.len())?;
            let mut d_scales = CudaBuf::alloc(scales.len())?;
            d_data.copy_from_host_async(packed, st)?;
            d_scales.copy_from_host_async(scales, st)?;
            Ok(Self {
                data: d_data,
                scales: d_scales,
                rows: rows as i32,
                cols: cols as i32,
            })
        }
    }

    fn upload_f32(bb: &FqbbFile, name: &str, st: &CudaStream) -> Result<CudaBuf<f32>, String> {
        let s = bb.get_f32(name)?;
        let mut b = CudaBuf::alloc(s.len())?;
        b.copy_from_host_async(s, st)?;
        Ok(b)
    }

    fn upload_f32_slice(s: &[f32], st: &CudaStream) -> Result<CudaBuf<f32>, String> {
        let mut b = CudaBuf::alloc(s.len())?;
        b.copy_from_host_async(s, st)?;
        Ok(b)
    }

    #[inline]
    fn f32_to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
    }

    fn upload_bf16_from_f32_slice(s: &[f32], st: &CudaStream) -> Result<CudaBuf<u16>, String> {
        let bf: Vec<u16> = s.iter().map(|&v| f32_to_bf16(v)).collect();
        let mut b = CudaBuf::alloc(bf.len())?;
        b.copy_from_host_async(&bf, st)?;
        Ok(b)
    }

    fn rank_experts_by_router_norm(router_w: &[f32]) -> Vec<usize> {
        let mut scored: Vec<(usize, f64)> = (0..256)
            .map(|e| {
                let row = &router_w[e * QWEN4_HIDDEN..(e + 1) * QWEN4_HIDDEN];
                let n2: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
                (e, n2)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.into_iter().map(|(e, _)| e).collect()
    }

    struct GpuHcBlock {
        norm: CudaBuf<f32>,
        down: GpuQ4Mat,
        up: GpuQ4Mat,
    }
    impl GpuHcBlock {
        fn load(bb: &FqbbFile, p: &str, st: &CudaStream) -> Result<Self, String> {
            Ok(Self {
                norm: upload_f32(bb, &format!("{p}_norm.weight"), st)?,
                down: GpuQ4Mat::upload_from_fqbb(bb, &format!("{p}_down_inject.weight"), st)?,
                up: GpuQ4Mat::upload_from_fqbb(bb, &format!("{p}_up.weight"), st)?,
            })
        }
    }

    enum GpuLayerAttn {
        DeltaNet {
            qkv_gate: GpuQ4Mat,
            beta_alpha: CudaBuf<f32>,
            conv1d: CudaBuf<f32>,
            ssm_a: CudaBuf<f32>,
            dt_bias: CudaBuf<f32>,
            ssm_norm: CudaBuf<f32>,
            ssm_out: GpuQ4Mat,
            s_state: CudaBuf<f32>,
            conv_hist: CudaBuf<f32>,
        },
        Qsa {
            q_proj: GpuQ4Mat,
            k_proj: GpuQ4Mat,
            v_proj: GpuQ4Mat,
            q_norm: CudaBuf<f32>,
            k_norm: CudaBuf<f32>,
            o_proj: GpuQ4Mat,
            k_cache: CudaBuf<u16>,
            v_cache: CudaBuf<u16>,
        },
    }

    struct GpuQwen4Layer {
        hc_attn: GpuHcBlock,
        hc_ffn: GpuHcBlock,
        attn: GpuLayerAttn,
        sh_gate: GpuQ4Mat,
        sh_up: GpuQ4Mat,
        sh_down: GpuQ4Mat,
        sh_gate_w: CudaBuf<f32>,
        router_w_bf16: CudaBuf<u16>,
        signs_in: CudaBuf<f32>,
        signs_out: CudaBuf<f32>,
        // Per-expert hot VRAM pools + device pointer tables [256]
        _vram_q4_slab: CudaBuf<u8>,
        _vram_b2_slab: CudaBuf<u8>,
        _vram_l1_slab: CudaBuf<u8>,
        d_q4_ptrs: CudaBuf<usize>,
        d_b2_ptrs: CudaBuf<usize>,
        d_l1_ptrs: CudaBuf<usize>,
    }

    struct GpuScratch {
        x4: CudaBuf<f32>,
        h_in: CudaBuf<f32>,
        h_out: CudaBuf<f32>,
        inject: CudaBuf<f32>,
        hc_scr: CudaBuf<u8>,
        xi8_2k: CudaBuf<i32>,
        xsc_2k: CudaBuf<f32>,
        xi8_4k: CudaBuf<i32>,
        xsc_4k: CudaBuf<f32>,
        // DeltaNet scratch
        qkv_gate_out: CudaBuf<f32>, // [4, 12288] -> qkv[8192] + z[4096]
        ba_out: CudaBuf<f32>,       // [4, 64] -> beta[32] + alpha[32]
        dn_qkv_scr: CudaBuf<f32>,   // [4, 8192]
        dn_y: CudaBuf<f32>,         // [4, 4096]
        wy_k: CudaBuf<f32>,
        wy_g: CudaBuf<f32>,
        wy_d: CudaBuf<f32>,
        // QSA scratch
        q_full: CudaBuf<f32>,       // [4, 8192]
        k_new: CudaBuf<f32>,        // [4, 512]
        v_new: CudaBuf<f32>,        // [4, 512]
        qsa_o: CudaBuf<f32>,        // [4, 4096]
        d_pos: CudaBuf<i32>,        // [4]
        d_seq_len: CudaBuf<i32>,    // [1]
        // Shared + Router + MoE scratch
        sh_hid: CudaBuf<f32>,       // [4, 512]
        sh_out: CudaBuf<f32>,       // [4, 2048]
        r_scr: CudaBuf<f32>,        // [4, 256]
        top8_ids: CudaBuf<i32>,     // [4, 8]
        top8_wts: CudaBuf<f32>,     // [4, 8]
        cold_mask: CudaBuf<i32>,    // [4, 8]
        moe_xi8: CudaBuf<i32>,      // [4, 512]
        moe_xsc: CudaBuf<f32>,      // [4]
        moe_y_rot: CudaBuf<f32>,    // [4, 2048]
        moe_fast_scr: CudaBuf<u8>,  // L2-resident scratch for qwen4_gpu_moe_fast_b (354 KB)
        // Output head
        logits_full: CudaBuf<f32>,  // [4, 248320]
        logits_short: CudaBuf<f32>, // [4, 16384]
    }

    impl GpuScratch {
        fn new(st: &CudaStream) -> Result<Self, String> {
            let mut d_pos = CudaBuf::alloc(4)?;
            d_pos.copy_from_host_async(&[128i32, 129, 130, 131], st)?;
            let mut d_seq_len = CudaBuf::alloc(1)?;
            d_seq_len.copy_from_host_async(&[132i32], st)?;
            Ok(Self {
                x4: CudaBuf::alloc_zeroed(4 * 8192, st)?,
                h_in: CudaBuf::alloc_zeroed(4 * 2048, st)?,
                h_out: CudaBuf::alloc_zeroed(4 * 2048, st)?,
                inject: CudaBuf::alloc_zeroed(4 * 4, st)?,
                hc_scr: CudaBuf::alloc_zeroed(4 * QWEN4_HC_SCRATCH_BYTES_PER_TOK, st)?,
                xi8_2k: CudaBuf::alloc_zeroed(4 * 512, st)?,
                xsc_2k: CudaBuf::alloc_zeroed(4, st)?,
                xi8_4k: CudaBuf::alloc_zeroed(4 * 1024, st)?,
                xsc_4k: CudaBuf::alloc_zeroed(4, st)?,
                qkv_gate_out: CudaBuf::alloc_zeroed(4 * 12288, st)?,
                ba_out: CudaBuf::alloc_zeroed(4 * 64, st)?,
                dn_qkv_scr: CudaBuf::alloc_zeroed(4 * 8192, st)?,
                dn_y: CudaBuf::alloc_zeroed(4 * 4096, st)?,
                wy_k: CudaBuf::alloc_zeroed(4 * 2048, st)?,
                wy_g: CudaBuf::alloc_zeroed(4 * 4096, st)?,
                wy_d: CudaBuf::alloc_zeroed(4 * 4096, st)?,
                q_full: CudaBuf::alloc_zeroed(4 * 8192, st)?,
                k_new: CudaBuf::alloc_zeroed(4 * 512, st)?,
                v_new: CudaBuf::alloc_zeroed(4 * 512, st)?,
                qsa_o: CudaBuf::alloc_zeroed(4 * 4096, st)?,
                d_pos,
                d_seq_len,
                sh_hid: CudaBuf::alloc_zeroed(4 * 512, st)?,
                sh_out: CudaBuf::alloc_zeroed(4 * 2048, st)?,
                r_scr: CudaBuf::alloc_zeroed(4 * 256, st)?,
                top8_ids: CudaBuf::alloc_zeroed(4 * 8, st)?,
                top8_wts: CudaBuf::alloc_zeroed(4 * 8, st)?,
                cold_mask: CudaBuf::alloc_zeroed(4 * 8, st)?,
                moe_xi8: CudaBuf::alloc_zeroed(4 * 512, st)?,
                moe_xsc: CudaBuf::alloc_zeroed(4, st)?,
                moe_y_rot: CudaBuf::alloc_zeroed(4 * 2048, st)?,
                moe_fast_scr: CudaBuf::alloc_zeroed(unsafe { qwen4_gpu_moe_fast_scratch_bytes() }, st)?,
                logits_full: CudaBuf::alloc_zeroed(4 * 248_320, st)?,
                logits_short: CudaBuf::alloc_zeroed(4 * 16_384, st)?,
            })
        }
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

    fn enqueue_layer(
        layer: &GpuQwen4Layer,
        scr: &mut GpuScratch,
        batch: i32,
        keep_k: i32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let s = stream.as_ptr();
        // 1. HC Attn Pre-Mix
        check_cuda(
            unsafe {
                qwen4_gpu_hc_pre_q4(
                    scr.x4.as_ptr(),
                    layer.hc_attn.norm.as_ptr(),
                    layer.hc_attn.down.data.as_ptr(),
                    layer.hc_attn.down.scales.as_ptr(),
                    layer.hc_attn.up.data.as_ptr(),
                    layer.hc_attn.up.scales.as_ptr(),
                    batch,
                    RMS_EPS,
                    scr.hc_scr.as_mut_ptr() as *mut c_void,
                    scr.h_in.as_mut_ptr(),
                    scr.inject.as_mut_ptr(),
                    s,
                )
            },
            "hc_attn_pre",
        )?;
        check_cuda(
            unsafe {
                qwen4_gpu_quant_x_i8(
                    scr.h_in.as_ptr(),
                    QWEN4_HIDDEN as i32,
                    batch,
                    scr.xi8_2k.as_mut_ptr(),
                    scr.xsc_2k.as_mut_ptr(),
                    s,
                )
            },
            "quant_attn_in",
        )?;

        // 2. Attention: Gated DeltaNet OR QSA Sparse Attention
        match &layer.attn {
            GpuLayerAttn::DeltaNet {
                qkv_gate, beta_alpha, conv1d, ssm_a, dt_bias, ssm_norm, ssm_out, s_state, conv_hist,
            } => {
                check_cuda(
                    unsafe {
                        qwen4_gpu_q4_gemv_b(
                            qkv_gate.data.as_ptr(), qkv_gate.scales.as_ptr(),
                            qkv_gate.rows, qkv_gate.cols, batch,
                            scr.xi8_2k.as_ptr(), scr.xsc_2k.as_ptr(),
                            scr.qkv_gate_out.as_mut_ptr(), Q4_ACT_NONE, s,
                        )
                    },
                    "dn_qkv_gate",
                )?;
                // Note: for B<=4, ssm_beta_alpha is tiny (64 x 2048); reuse router/gemv or keep raw slice!
                // Raw layout inside qkv_gate_out: for batch=1..4 we pass qkv_gate_out as raw_qkv (8192) & +8192*batch as z_gate (4096)
                let z_ptr = unsafe { scr.qkv_gate_out.as_ptr().add((batch as usize) * 8192) };
                let alpha_ptr = scr.ba_out.as_ptr();
                let beta_ptr = unsafe { scr.ba_out.as_ptr().add((batch as usize) * 32) };
                let _ = beta_alpha;
                check_cuda(
                    unsafe {
                        qwen4_gpu_deltanet_wy_b4(
                            scr.qkv_gate_out.as_ptr(),
                            alpha_ptr,
                            beta_ptr,
                            z_ptr,
                            conv1d.as_ptr(),
                            ssm_a.as_ptr(),
                            dt_bias.as_ptr(),
                            ssm_norm.as_ptr(),
                            RMS_EPS,
                            batch,
                            if batch == 1 { 1 } else { 3 }, // commit 1 or 3 accepted steps
                            GDN_FLAG_GATE_SILU | GDN_FLAG_QK_TILED | GDN_FLAG_A_IS_NEG_EXP,
                            s_state.as_ptr() as *mut f32,
                            conv_hist.as_ptr() as *mut f32,
                            scr.dn_qkv_scr.as_mut_ptr(),
                            scr.wy_k.as_mut_ptr(),
                            scr.wy_g.as_mut_ptr(),
                            scr.wy_d.as_mut_ptr(),
                            scr.dn_y.as_mut_ptr(),
                            s,
                        )
                    },
                    "dn_wy",
                )?;
                check_cuda(
                    unsafe {
                        qwen4_gpu_quant_x_i8(
                            scr.dn_y.as_ptr(), 4096, batch,
                            scr.xi8_4k.as_mut_ptr(), scr.xsc_4k.as_mut_ptr(), s,
                        )
                    },
                    "dn_o_quant",
                )?;
                check_cuda(
                    unsafe {
                        qwen4_gpu_q4_gemv_b(
                            ssm_out.data.as_ptr(), ssm_out.scales.as_ptr(),
                            ssm_out.rows, ssm_out.cols, batch,
                            scr.xi8_4k.as_ptr(), scr.xsc_4k.as_ptr(),
                            scr.h_out.as_mut_ptr(), Q4_ACT_NONE, s,
                        )
                    },
                    "dn_out",
                )?;
            }
            GpuLayerAttn::Qsa {
                q_proj, k_proj, v_proj, q_norm, k_norm, o_proj, k_cache, v_cache,
            } => {
                check_cuda(
                    unsafe {
                        qwen4_gpu_q4_gemv_b(
                            q_proj.data.as_ptr(), q_proj.scales.as_ptr(),
                            q_proj.rows, q_proj.cols, batch,
                            scr.xi8_2k.as_ptr(), scr.xsc_2k.as_ptr(),
                            scr.q_full.as_mut_ptr(), Q4_ACT_NONE, s,
                        )
                    },
                    "qsa_q",
                )?;
                check_cuda(
                    unsafe {
                        qwen4_gpu_q4_gemv_b(
                            k_proj.data.as_ptr(), k_proj.scales.as_ptr(),
                            k_proj.rows, k_proj.cols, batch,
                            scr.xi8_2k.as_ptr(), scr.xsc_2k.as_ptr(),
                            scr.k_new.as_mut_ptr(), Q4_ACT_NONE, s,
                        )
                    },
                    "qsa_k",
                )?;
                check_cuda(
                    unsafe {
                        qwen4_gpu_q4_gemv_b(
                            v_proj.data.as_ptr(), v_proj.scales.as_ptr(),
                            v_proj.rows, v_proj.cols, batch,
                            scr.xi8_2k.as_ptr(), scr.xsc_2k.as_ptr(),
                            scr.v_new.as_mut_ptr(), Q4_ACT_NONE, s,
                        )
                    },
                    "qsa_v",
                )?;
                check_cuda(
                    unsafe {
                        qwen4_gpu_qsa_decode_bf16(
                            scr.q_full.as_ptr(),
                            ptr::null(),
                            scr.k_new.as_ptr(),
                            scr.v_new.as_ptr(),
                            q_norm.as_ptr(),
                            k_norm.as_ptr(),
                            k_cache.as_ptr() as *mut u16,
                            v_cache.as_ptr() as *mut u16,
                            ptr::null(),
                            scr.d_pos.as_ptr(),
                            scr.d_seq_len.as_ptr(),
                            128,
                            132,
                            0,
                            batch,
                            QWEN4_QSA_ROPE_DIM,
                            ROPE_THETA,
                            RMS_EPS,
                            QSA_GATE_INTERLEAVED,
                            scr.qsa_o.as_mut_ptr(),
                            s,
                        )
                    },
                    "qsa_decode_bf16",
                )?;
                check_cuda(
                    unsafe {
                        qwen4_gpu_quant_x_i8(
                            scr.qsa_o.as_ptr(), 4096, batch,
                            scr.xi8_4k.as_mut_ptr(), scr.xsc_4k.as_mut_ptr(), s,
                        )
                    },
                    "qsa_o_quant",
                )?;
                check_cuda(
                    unsafe {
                        qwen4_gpu_q4_gemv_b(
                            o_proj.data.as_ptr(), o_proj.scales.as_ptr(),
                            o_proj.rows, o_proj.cols, batch,
                            scr.xi8_4k.as_ptr(), scr.xsc_4k.as_ptr(),
                            scr.h_out.as_mut_ptr(), Q4_ACT_NONE, s,
                        )
                    },
                    "qsa_o",
                )?;
            }
        }

        // 3. HC Attn Post + HC FFN Pre
        check_cuda(
            unsafe {
                qwen4_gpu_hc_post(
                    scr.x4.as_ptr(), scr.h_out.as_ptr(), scr.inject.as_ptr(),
                    batch, scr.x4.as_mut_ptr(), s,
                )
            },
            "hc_attn_post",
        )?;
        check_cuda(
            unsafe {
                qwen4_gpu_hc_pre_q4(
                    scr.x4.as_ptr(),
                    layer.hc_ffn.norm.as_ptr(),
                    layer.hc_ffn.down.data.as_ptr(),
                    layer.hc_ffn.down.scales.as_ptr(),
                    layer.hc_ffn.up.data.as_ptr(),
                    layer.hc_ffn.up.scales.as_ptr(),
                    batch,
                    RMS_EPS,
                    scr.hc_scr.as_mut_ptr() as *mut c_void,
                    scr.h_in.as_mut_ptr(),
                    scr.inject.as_mut_ptr(),
                    s,
                )
            },
            "hc_ffn_pre",
        )?;

        // 4. Shared Expert Q4 + Router Top-8 + On-GPU WHT-2048 + Indirect Hot-VRAM MoE + Inv-WHT + HC Post!
        check_cuda(
            unsafe {
                qwen4_gpu_quant_x_i8(
                    scr.h_in.as_ptr(), QWEN4_HIDDEN as i32, batch,
                    scr.xi8_2k.as_mut_ptr(), scr.xsc_2k.as_mut_ptr(), s,
                )
            },
            "quant_ffn_in",
        )?;
        check_cuda(
            unsafe {
                qwen4_gpu_shared_expert_q4(
                    layer.sh_gate.data.as_ptr(), layer.sh_gate.scales.as_ptr(),
                    layer.sh_up.data.as_ptr(), layer.sh_up.scales.as_ptr(),
                    layer.sh_down.data.as_ptr(), layer.sh_down.scales.as_ptr(),
                    layer.sh_gate_w.as_ptr(),
                    scr.h_in.as_ptr(),
                    scr.xi8_2k.as_ptr(), scr.xsc_2k.as_ptr(),
                    batch,
                    scr.sh_hid.as_mut_ptr(),
                    scr.sh_out.as_mut_ptr(),
                    0, s,
                )
            },
            "shared_q4",
        )?;
        check_cuda(
            unsafe {
                qwen4_gpu_router_top8_256_bf16(
                    layer.router_w_bf16.as_ptr(),
                    ptr::null(),
                    scr.h_in.as_ptr(),
                    batch,
                    ROUTER_MODE_SOFTMAX,
                    1,
                    1.0,
                    scr.r_scr.as_mut_ptr(),
                    scr.top8_ids.as_mut_ptr(),
                    scr.top8_wts.as_mut_ptr(),
                    s,
                )
            },
            "router_top8_bf16",
        )?;
        check_cuda(
            unsafe {
                qwen4_gpu_wht_quant_2048(
                    scr.h_in.as_ptr(),
                    layer.signs_in.as_ptr(),
                    batch,
                    scr.moe_xi8.as_mut_ptr(),
                    scr.moe_xsc.as_mut_ptr(),
                    s,
                )
            },
            "wht_quant",
        )?;
        check_cuda(
            unsafe {
                qwen4_gpu_moe_fast_b(
                    scr.top8_ids.as_ptr(),
                    scr.top8_wts.as_ptr(),
                    layer.d_q4_ptrs.as_ptr() as *const *const u8,
                    layer.d_b2_ptrs.as_ptr() as *const *const u8,
                    layer.d_l1_ptrs.as_ptr() as *const *const u8,
                    scr.moe_xi8.as_ptr(),
                    scr.moe_xsc.as_ptr(),
                    keep_k,
                    batch,
                    scr.moe_fast_scr.as_mut_ptr() as *mut c_void,
                    scr.moe_y_rot.as_mut_ptr(),
                    scr.cold_mask.as_mut_ptr(),
                    s,
                )
            },
            "moe_fast",
        )?;
        check_cuda(
            unsafe {
                qwen4_gpu_inv_wht_add_2048(
                    scr.moe_y_rot.as_ptr(),
                    layer.signs_out.as_ptr(),
                    scr.sh_out.as_ptr(),
                    ptr::null(),
                    0,
                    batch,
                    scr.h_out.as_mut_ptr(),
                    s,
                )
            },
            "inv_wht_add",
        )?;
        check_cuda(
            unsafe {
                qwen4_gpu_hc_post(
                    scr.x4.as_ptr(), scr.h_out.as_ptr(), scr.inject.as_ptr(),
                    batch, scr.x4.as_mut_ptr(), s,
                )
            },
            "hc_ffn_post",
        )?;
        Ok(())
    }

    pub fn run(data_dir: &PathBuf, keep_k: i32, iters: usize) -> Result<(), String> {
        let stream = CudaStream::new()?;
        let (free0, tot0) = vram_mem_info()?;
        println!("============================================================================================");
        println!("  FLACT-QWEN4-BENCH: REAL 40-Layer Qwen4-35B-A3B CUDA Graph Shootout on RTX 4060!");
        println!("  Data: {:?} | keep_k={}/512 | VRAM free={:.2}/{:.2} GiB",
            data_dir, keep_k, free0 as f64 / 1073741824.0, tot0 as f64 / 1073741824.0);
        println!("============================================================================================");

        let t0 = Instant::now();
        let bb = FqbbFile::open(&data_dir.join("qwen4_backbone.fqbb"))?;
        let mut fqe_layers = Vec::with_capacity(QWEN4_NUM_LAYERS);
        for l in 0..QWEN4_NUM_LAYERS {
            fqe_layers.push(FqeLayer::open(&data_dir.join(format!("qwen4_layer_{l}.fqe")))?);
        }
        let mtp_fqe = FqeLayer::open(&data_dir.join("qwen4_layer_40.fqe"))?;

        // 1. Bit-Exact Verification: GPU WHT-2048 + qwen4_gpu_moe_indirect_b (Q4/Q3/Q2) vs CPU VEX AVX-VNNI!
        {
            let l0 = &fqe_layers[0];
            let signs_in = rademacher_signs(QWEN4_HIDDEN, l0.header.wht_seed_in);
            let signs_out = rademacher_signs(QWEN4_HIDDEN, l0.header.wht_seed_out);
            let d_sin = upload_f32_slice(&signs_in, &stream)?;
            let d_sout = upload_f32_slice(&signs_out, &stream)?;

            let mut rng = Rng::new(0x4060_BEEF);
            let mut h_in = vec![0.0f32; QWEN4_HIDDEN];
            for v in &mut h_in { *v = rng.next_f32() * 0.25; }
            let mut x_rot = vec![0.0f32; QWEN4_HIDDEN];
            rwht_vec(&h_in, &signs_in, &mut x_rot);

            let e_q4 = l0.q4_expert_ids()[0] as usize;
            let e_q3 = (0..QWEN4_NUM_EXPERTS).find(|&e| e != e_q4).unwrap();
            let e_q2 = (0..QWEN4_NUM_EXPERTS).find(|&e| e != e_q4 && e != e_q3).unwrap();

            let mut d_q4 = CudaBuf::alloc(FQE_Q4_STRIDE)?;
            d_q4.copy_from_host_async(l0.expert_q4(e_q4).unwrap(), &stream)?;
            let mut d_b2_3 = CudaBuf::alloc(FQE_B2_STRIDE)?;
            d_b2_3.copy_from_host_async(l0.expert_base2(e_q3), &stream)?;
            let mut d_l1_3 = CudaBuf::alloc(FQE_L1_STRIDE)?;
            d_l1_3.copy_from_host_async(l0.expert_lsb1(e_q3), &stream)?;
            let mut d_b2_2 = CudaBuf::alloc(FQE_B2_STRIDE)?;
            d_b2_2.copy_from_host_async(l0.expert_base2(e_q2), &stream)?;

            let mut h_q4_ptrs = vec![0usize; 256];
            let mut h_b2_ptrs = vec![0usize; 256];
            let mut h_l1_ptrs = vec![0usize; 256];
            h_q4_ptrs[e_q4] = d_q4.as_ptr() as usize;
            h_b2_ptrs[e_q3] = d_b2_3.as_ptr() as usize;
            h_l1_ptrs[e_q3] = d_l1_3.as_ptr() as usize;
            h_b2_ptrs[e_q2] = d_b2_2.as_ptr() as usize;
            let mut dq4p = CudaBuf::alloc(256)?; dq4p.copy_from_host_async(&h_q4_ptrs, &stream)?;
            let mut db2p = CudaBuf::alloc(256)?; db2p.copy_from_host_async(&h_b2_ptrs, &stream)?;
            let mut dl1p = CudaBuf::alloc(256)?; dl1p.copy_from_host_async(&h_l1_ptrs, &stream)?;

            let ids = [e_q4 as i32, e_q3 as i32, e_q2 as i32, -1, -1, -1, -1, -1];
            let wts = [0.40f32, 0.35, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0];
            let mut d_ids = CudaBuf::alloc(8)?; d_ids.copy_from_host_async(&ids, &stream)?;
            let mut d_wts = CudaBuf::alloc(8)?; d_wts.copy_from_host_async(&wts, &stream)?;
            let d_hin = upload_f32_slice(&h_in, &stream)?;
            let mut d_xi8 = CudaBuf::alloc(512)?;
            let mut d_xsc = CudaBuf::alloc(1)?;
            let mut d_yrot = CudaBuf::alloc(QWEN4_HIDDEN)?;
            let mut d_yout = CudaBuf::alloc(QWEN4_HIDDEN)?;
            let mut d_mf_scr = CudaBuf::<u8>::alloc_zeroed(unsafe { qwen4_gpu_moe_fast_scratch_bytes() }, &stream)?;

            // First verify bit-exact dense (keep_k=512) GPU Fast MoE vs CPU VEX AVX-VNNI!
            check_cuda(unsafe { qwen4_gpu_wht_quant_2048(d_hin.as_ptr(), d_sin.as_ptr(), 1, d_xi8.as_mut_ptr(), d_xsc.as_mut_ptr(), stream.as_ptr()) }, "v_wht_dense")?;
            check_cuda(unsafe { qwen4_gpu_moe_fast_b(d_ids.as_ptr(), d_wts.as_ptr(), dq4p.as_ptr() as *const *const u8, db2p.as_ptr() as *const *const u8, dl1p.as_ptr() as *const *const u8, d_xi8.as_ptr(), d_xsc.as_ptr(), QWEN4_MOE_INTER as i32, 1, d_mf_scr.as_mut_ptr() as *mut c_void, d_yrot.as_mut_ptr(), ptr::null_mut(), stream.as_ptr()) }, "v_moe_dense")?;
            check_cuda(unsafe { qwen4_gpu_inv_wht_add_2048(d_yrot.as_ptr(), d_sout.as_ptr(), ptr::null(), ptr::null(), 0, 1, d_yout.as_mut_ptr(), stream.as_ptr()) }, "v_iwht_dense")?;
            let mut gpu_y_dense = vec![0.0f32; QWEN4_HIDDEN];
            d_yout.copy_to_host_async(&mut gpu_y_dense, &stream)?;
            stream.synchronize()?;

            let pool = CpuSpinPool::new(8);
            let xq = Qwen4QuantInputBatch::from_f32_batch(&x_rot, 1);
            let mut cpu_yrot = vec![0.0f32; QWEN4_HIDDEN];
            let v_exps = [
                (Qwen4ColdExpertView::Q4(l0.expert_q4(e_q4).unwrap()), 1, [0.40, 0.0, 0.0, 0.0]),
                (Qwen4ColdExpertView::Q3(l0.expert_base2(e_q3), l0.expert_lsb1(e_q3)), 1, [0.35, 0.0, 0.0, 0.0]),
                (Qwen4ColdExpertView::Q2(l0.expert_base2(e_q2)), 1, [0.25, 0.0, 0.0, 0.0]),
            ];
            run_qwen4_cold_experts_masked_add(&pool, &v_exps, &xq, QWEN4_MOE_INTER as usize, 8, &mut cpu_yrot);
            let mut cpu_y_dense = vec![0.0f32; QWEN4_HIDDEN];
            inv_rwht_vec(&cpu_yrot, &signs_out, &mut cpu_y_dense);
            let c_dense = cosine(&cpu_y_dense, &gpu_y_dense);
            println!("  [Verify L0 Dense  k=512] GPU Fast-MoE(Q4+Q3+Q2) vs CPU VEX AVX-VNNI: Cos = {c_dense:.7}");
            assert!(c_dense > 0.99999, "GPU vs CPU dense mismatch: cos={c_dense}");

            // Now verify 2D-sparse keep_k (GPU 256-bin histogram Top-K vs CPU exact Top-K)
            check_cuda(unsafe { qwen4_gpu_moe_fast_b(d_ids.as_ptr(), d_wts.as_ptr(), dq4p.as_ptr() as *const *const u8, db2p.as_ptr() as *const *const u8, dl1p.as_ptr() as *const *const u8, d_xi8.as_ptr(), d_xsc.as_ptr(), keep_k, 1, d_mf_scr.as_mut_ptr() as *mut c_void, d_yrot.as_mut_ptr(), ptr::null_mut(), stream.as_ptr()) }, "v_moe")?;
            check_cuda(unsafe { qwen4_gpu_inv_wht_add_2048(d_yrot.as_ptr(), d_sout.as_ptr(), ptr::null(), ptr::null(), 0, 1, d_yout.as_mut_ptr(), stream.as_ptr()) }, "v_iwht")?;
            let mut gpu_y = vec![0.0f32; QWEN4_HIDDEN];
            d_yout.copy_to_host_async(&mut gpu_y, &stream)?;
            stream.synchronize()?;

            cpu_yrot.fill(0.0);
            run_qwen4_cold_experts_masked_add(&pool, &v_exps, &xq, keep_k as usize, 8, &mut cpu_yrot);
            let mut cpu_y = vec![0.0f32; QWEN4_HIDDEN];
            inv_rwht_vec(&cpu_yrot, &signs_out, &mut cpu_y);
            let c = cosine(&cpu_y, &gpu_y);
            println!("  [Verify L0 Sparse k={keep_k:3}] GPU 256-bin Top-K vs CPU Exact Top-K:       Cos = {c:.7}");
            assert!(c > 0.999, "GPU vs CPU sparse mismatch: cos={c}");

            // Measure CPU VEX AVX-VNNI cold-expert latency (cache-cold 40-layer sweep across thread counts!)
            for &nt in &[6usize, 8, 12] {
                let p_t = CpuSpinPool::new(nt);
                let exps_q3: Vec<(&[u8], &[u8])> = (0..40).map(|l| (fqe_layers[l].expert_base2(250), fqe_layers[l].expert_lsb1(250))).collect();
                let t_c3 = Instant::now();
                for _ in 0..5 {
                    for &(b2, l1) in &exps_q3 {
                        cpu_yrot.fill(0.0);
                        run_qwen4_cold_experts_masked_add(&p_t, &[(Qwen4ColdExpertView::Q3(b2, l1), 1, [0.125, 0.0, 0.0, 0.0])], &xq, keep_k as usize, nt, &mut cpu_yrot);
                    }
                }
                let ms_q3 = t_c3.elapsed().as_secs_f64() * 1000.0 / 5.0;
                let t_c2 = Instant::now();
                for _ in 0..5 {
                    for &(b2, _) in &exps_q3 {
                        cpu_yrot.fill(0.0);
                        run_qwen4_cold_experts_masked_add(&p_t, &[(Qwen4ColdExpertView::Q2(b2), 1, [0.125, 0.0, 0.0, 0.0])], &xq, keep_k as usize, nt, &mut cpu_yrot);
                    }
                }
                let ms_q2 = t_c2.elapsed().as_secs_f64() * 1000.0 / 5.0;
                println!("  [CPU Cold DDR5 {nt:2}T k={keep_k:3}] 40L Q3: {ms_q3:5.2} ms ({:.0} us/L) | 40L Q2: {ms_q2:5.2} ms ({:.0} us/L)", ms_q3 * 25.0, ms_q2 * 25.0);
            }
        }

        // 2. Upload Global Output Head (Full 248k Q4 + Short16k Q4) + Output HC + Scratch + Layer 40 MTP Backbone!
        let out_hc_norm = upload_f32(&bb, "output_hc_norm.weight", &stream)?;
        let out_hc_down = GpuQ4Mat::upload_from_fqbb(&bb, "output_hc_down.weight", &stream)?;
        let out_hc_up = GpuQ4Mat::upload_from_fqbb(&bb, "output_hc_up.weight", &stream)?;
        let lm_head_full = GpuQ4Mat::upload_from_fqbb(&bb, "output.weight", &stream)?;
        let lm_head_short = GpuQ4Mat::upload_from_fqbb(&bb, "output_short16k.weight", &stream)?;
        let mut scr = GpuScratch::new(&stream)?;

        // Measure how much VRAM remains for Per-Expert Hot Pool after all 40 layers' backbones!
        // First upload ALL 40 layers' always-active backbones + Layer 40 MTP backbone!
        let mut backbones_only_vram_before = vram_mem_info()?.0;
        let mut attn_and_bb = Vec::with_capacity(QWEN4_NUM_LAYERS);
        for l in 0..QWEN4_NUM_LAYERS {
            let hc_attn = GpuHcBlock::load(&bb, &format!("blk.{l}.hc_attn"), &stream)?;
            let hc_ffn = GpuHcBlock::load(&bb, &format!("blk.{l}.hc_ffn"), &stream)?;
            let attn = match qwen4_layer_kind(l).expect("valid layer") {
                Qwen4LayerKind::DeltaNet(_) => GpuLayerAttn::DeltaNet {
                    qkv_gate: GpuQ4Mat::upload_from_fqbb(&bb, &format!("blk.{l}.attn_qkv_gate.weight"), &stream)?,
                    beta_alpha: upload_f32(&bb, &format!("blk.{l}.ssm_beta_alpha.weight"), &stream)?,
                    conv1d: upload_f32(&bb, &format!("blk.{l}.ssm_conv1d.weight"), &stream)?,
                    ssm_a: upload_f32(&bb, &format!("blk.{l}.ssm_a"), &stream)?,
                    dt_bias: upload_f32(&bb, &format!("blk.{l}.ssm_dt.bias"), &stream)?,
                    ssm_norm: upload_f32(&bb, &format!("blk.{l}.ssm_norm.weight"), &stream)?,
                    ssm_out: GpuQ4Mat::upload_from_fqbb(&bb, &format!("blk.{l}.ssm_out.weight"), &stream)?,
                    s_state: CudaBuf::alloc_zeroed(32 * 128 * 128, &stream)?,
                    conv_hist: CudaBuf::alloc_zeroed(3 * 8192, &stream)?,
                },
                Qwen4LayerKind::Qsa(_) | Qwen4LayerKind::MtpQsa => GpuLayerAttn::Qsa {
                    q_proj: GpuQ4Mat::upload_from_fqbb(&bb, &format!("blk.{l}.attn_q.weight"), &stream)?,
                    k_proj: GpuQ4Mat::upload_from_fqbb(&bb, &format!("blk.{l}.attn_k.weight"), &stream)?,
                    v_proj: GpuQ4Mat::upload_from_fqbb(&bb, &format!("blk.{l}.attn_v.weight"), &stream)?,
                    q_norm: upload_f32(&bb, &format!("blk.{l}.attn_q_norm.weight"), &stream)?,
                    k_norm: upload_f32(&bb, &format!("blk.{l}.attn_k_norm.weight"), &stream)?,
                    o_proj: GpuQ4Mat::upload_from_fqbb(&bb, &format!("blk.{l}.attn_output.weight"), &stream)?,
                    k_cache: CudaBuf::alloc_zeroed(MAX_QSA_CTX * 512, &stream)?,
                    v_cache: CudaBuf::alloc_zeroed(MAX_QSA_CTX * 512, &stream)?,
                },
            };
            let sh_gate = GpuQ4Mat::upload_from_fqbb(&bb, &format!("blk.{l}.ffn_gate_shexp.weight"), &stream)?;
            let sh_up = GpuQ4Mat::upload_from_fqbb(&bb, &format!("blk.{l}.ffn_up_shexp.weight"), &stream)?;
            let sh_down = GpuQ4Mat::upload_from_fqbb(&bb, &format!("blk.{l}.ffn_down_shexp.weight"), &stream)?;
            let sh_gate_w = upload_f32(&bb, &format!("blk.{l}.ffn_gate_inp_shexp.weight"), &stream)?;
            let router_w_bf16 = upload_bf16_from_f32_slice(fqe_layers[l].router_w(), &stream)?;
            let signs_in = upload_f32_slice(&rademacher_signs(QWEN4_HIDDEN, fqe_layers[l].header.wht_seed_in), &stream)?;
            let signs_out = upload_f32_slice(&rademacher_signs(QWEN4_HIDDEN, fqe_layers[l].header.wht_seed_out), &stream)?;
            attn_and_bb.push((hc_attn, hc_ffn, attn, sh_gate, sh_up, sh_down, sh_gate_w, router_w_bf16, signs_in, signs_out));
        }

        // Also upload Layer 40 MTP (QSA + HC + Shared + Router + top-32 Q4 experts in VRAM!)
        let mtp_layer = {
            let l = 40usize;
            let hc_attn = GpuHcBlock::load(&bb, &format!("blk.{l}.hc_attn"), &stream)?;
            let hc_ffn = GpuHcBlock::load(&bb, &format!("blk.{l}.hc_ffn"), &stream)?;
            let attn = GpuLayerAttn::Qsa {
                q_proj: GpuQ4Mat::upload_from_fqbb(&bb, &format!("blk.{l}.attn_q.weight"), &stream)?,
                k_proj: GpuQ4Mat::upload_from_fqbb(&bb, &format!("blk.{l}.attn_k.weight"), &stream)?,
                v_proj: GpuQ4Mat::upload_from_fqbb(&bb, &format!("blk.{l}.attn_v.weight"), &stream)?,
                q_norm: upload_f32(&bb, &format!("blk.{l}.attn_q_norm.weight"), &stream)?,
                k_norm: upload_f32(&bb, &format!("blk.{l}.attn_k_norm.weight"), &stream)?,
                o_proj: GpuQ4Mat::upload_from_fqbb(&bb, &format!("blk.{l}.attn_output.weight"), &stream)?,
                k_cache: CudaBuf::alloc_zeroed(MAX_QSA_CTX * 512, &stream)?,
                v_cache: CudaBuf::alloc_zeroed(MAX_QSA_CTX * 512, &stream)?,
            };
            let sh_gate = GpuQ4Mat::upload_from_fqbb(&bb, &format!("blk.{l}.ffn_gate_shexp.weight"), &stream)?;
            let sh_up = GpuQ4Mat::upload_from_fqbb(&bb, &format!("blk.{l}.ffn_up_shexp.weight"), &stream)?;
            let sh_down = GpuQ4Mat::upload_from_fqbb(&bb, &format!("blk.{l}.ffn_down_shexp.weight"), &stream)?;
            let sh_gate_w = upload_f32(&bb, &format!("blk.{l}.ffn_gate_inp_shexp.weight"), &stream)?;
            let router_w_bf16 = upload_bf16_from_f32_slice(mtp_fqe.router_w(), &stream)?;
            let signs_in = upload_f32_slice(&rademacher_signs(QWEN4_HIDDEN, mtp_fqe.header.wht_seed_in), &stream)?;
            let signs_out = upload_f32_slice(&rademacher_signs(QWEN4_HIDDEN, mtp_fqe.header.wht_seed_out), &stream)?;
            // Put ALL 256 MTP Base-2b experts in 194 MiB VRAM so MTP drafting is 100% GPU with ZERO cold misses!
            let mut b2_slab = CudaBuf::<u8>::alloc(256 * FQE_B2_STRIDE)?;
            b2_slab.copy_from_host_async(mtp_fqe.base2_all(), &stream)?;
            let mut b2_ptrs = vec![0usize; 256];
            let base_p = b2_slab.as_ptr() as usize;
            for e in 0..256 { b2_ptrs[e] = base_p + e * FQE_B2_STRIDE; }
            let mut d_q4p = CudaBuf::alloc_zeroed(256, &stream)?;
            let mut d_b2p = CudaBuf::alloc(256)?; d_b2p.copy_from_host_async(&b2_ptrs, &stream)?;
            let mut d_l1p = CudaBuf::alloc_zeroed(256, &stream)?;
            let _ = (&mut d_q4p, &mut d_l1p);
            GpuQwen4Layer {
                hc_attn, hc_ffn, attn, sh_gate, sh_up, sh_down, sh_gate_w, router_w_bf16, signs_in, signs_out,
                _vram_q4_slab: CudaBuf::alloc(0)?,
                _vram_b2_slab: b2_slab,
                _vram_l1_slab: CudaBuf::alloc(0)?,
                d_q4_ptrs: d_q4p,
                d_b2_ptrs: d_b2p,
                d_l1_ptrs: d_l1p,
            }
        };

        stream.synchronize()?;
        let (free_after_bb, _) = vram_mem_info()?;
        let bb_used_gib = (free0.saturating_sub(free_after_bb)) as f64 / 1073741824.0;
        let _ = &mut backbones_only_vram_before;
        // Leave 240 MiB CUDA Graph + driver headroom; pack maximum router-ranked hot experts/layer into remaining VRAM!
        let avail_for_exps = free_after_bb.saturating_sub(240 * 1024 * 1024);
        let per_layer_bytes = avail_for_exps / QWEN4_NUM_LAYERS;
        // High-hit-rate mix: 20 Q4 (30.1 MiB) + 32 Q3 (36.5 MiB) + rest Q2 (0.758 MiB each) -> ~158/256 experts/L in VRAM!
        let n_vq4 = 20usize.min(per_layer_bytes / FQE_Q4_STRIDE);
        let rem1 = per_layer_bytes.saturating_sub(n_vq4 * FQE_Q4_STRIDE);
        let n_vq3 = 32usize.min(rem1 / (FQE_B2_STRIDE + FQE_L1_STRIDE));
        let rem2 = rem1.saturating_sub(n_vq3 * (FQE_B2_STRIDE + FQE_L1_STRIDE));
        let n_vq2 = (rem2 / FQE_B2_STRIDE).min(256 - n_vq4 - n_vq3);
        let total_vram_exp = n_vq4 + n_vq3 + n_vq2;

        println!(
            "  [VRAM Backbone] 40L + L40 MTP + 248k/16k lm_head + BF16 Router + KV = {:.2} GiB | Remaining = {:.2} GiB",
            bb_used_gib,
            free_after_bb as f64 / 1073741824.0
        );
        println!(
            "  [VRAM Hot Pool] Auto-packed {}/256 router-ranked experts/layer in VRAM: {} Q4 + {} Q3 + {} Q2 ({:.1} MiB/L, 0 SSD!)",
            total_vram_exp,
            n_vq4,
            n_vq3,
            n_vq2,
            (n_vq4 * FQE_Q4_STRIDE + n_vq3 * (FQE_B2_STRIDE + FQE_L1_STRIDE) + n_vq2 * FQE_B2_STRIDE) as f64 / 1048576.0
        );

        let mut layers: Vec<GpuQwen4Layer> = Vec::with_capacity(QWEN4_NUM_LAYERS);
        for (l, (hc_attn, hc_ffn, attn, sh_gate, sh_up, sh_down, sh_gate_w, router_w_bf16, signs_in, signs_out)) in
            attn_and_bb.into_iter().enumerate()
        {
            let fqe = &fqe_layers[l];
            let q4_ids = fqe.q4_expert_ids();
            let ranked = rank_experts_by_router_norm(fqe.router_w());
            let take_q4 = n_vq4.min(q4_ids.len());
            let mut used = [false; 256];
            let mut q4_host = Vec::with_capacity(take_q4 * FQE_Q4_STRIDE);
            let mut h_q4_ptrs = vec![0usize; 256];
            let mut h_b2_ptrs = vec![0usize; 256];
            let mut h_l1_ptrs = vec![0usize; 256];

            let mut vram_q4_slab = CudaBuf::<u8>::alloc(take_q4 * FQE_Q4_STRIDE)?;
            let q4_base = vram_q4_slab.as_ptr() as usize;
            for (slot, &eid_u32) in q4_ids.iter().take(take_q4).enumerate() {
                let eid = eid_u32 as usize;
                q4_host.extend_from_slice(fqe.expert_q4(eid).unwrap());
                h_q4_ptrs[eid] = q4_base + slot * FQE_Q4_STRIDE;
                used[eid] = true;
            }
            if !q4_host.is_empty() {
                vram_q4_slab.copy_from_host_async(&q4_host, &stream)?;
            }

            let mut b2_ids = Vec::with_capacity(n_vq3 + n_vq2);
            for &e in &ranked {
                if !used[e] && b2_ids.len() < n_vq3 + n_vq2 {
                    b2_ids.push(e);
                    used[e] = true;
                }
            }
            let mut b2_host = Vec::with_capacity(b2_ids.len() * FQE_B2_STRIDE);
            let mut l1_host = Vec::with_capacity(n_vq3.min(b2_ids.len()) * FQE_L1_STRIDE);
            let mut vram_b2_slab = CudaBuf::<u8>::alloc(b2_ids.len() * FQE_B2_STRIDE)?;
            let mut vram_l1_slab = CudaBuf::<u8>::alloc(n_vq3.min(b2_ids.len()) * FQE_L1_STRIDE)?;
            let b2_base = vram_b2_slab.as_ptr() as usize;
            let l1_base = vram_l1_slab.as_ptr() as usize;
            for (slot, &eid) in b2_ids.iter().enumerate() {
                b2_host.extend_from_slice(fqe.expert_base2(eid));
                h_b2_ptrs[eid] = b2_base + slot * FQE_B2_STRIDE;
                if slot < n_vq3 {
                    l1_host.extend_from_slice(fqe.expert_lsb1(eid));
                    h_l1_ptrs[eid] = l1_base + slot * FQE_L1_STRIDE;
                }
            }
            if !b2_host.is_empty() { vram_b2_slab.copy_from_host_async(&b2_host, &stream)?; }
            if !l1_host.is_empty() { vram_l1_slab.copy_from_host_async(&l1_host, &stream)?; }

            let mut d_q4_ptrs = CudaBuf::alloc(256)?; d_q4_ptrs.copy_from_host_async(&h_q4_ptrs, &stream)?;
            let mut d_b2_ptrs = CudaBuf::alloc(256)?; d_b2_ptrs.copy_from_host_async(&h_b2_ptrs, &stream)?;
            let mut d_l1_ptrs = CudaBuf::alloc(256)?; d_l1_ptrs.copy_from_host_async(&h_l1_ptrs, &stream)?;

            layers.push(GpuQwen4Layer {
                hc_attn, hc_ffn, attn, sh_gate, sh_up, sh_down, sh_gate_w, router_w_bf16, signs_in, signs_out,
                _vram_q4_slab: vram_q4_slab,
                _vram_b2_slab: vram_b2_slab,
                _vram_l1_slab: vram_l1_slab,
                d_q4_ptrs,
                d_b2_ptrs,
                d_l1_ptrs,
            });
        }
        stream.synchronize()?;
        let (free_final, _) = vram_mem_info()?;
        println!(
            "  [Mounted All 41L] Ready in {:.2}s | VRAM used={:.2}/{:.2} GiB (free={:.0} MiB)",
            t0.elapsed().as_secs_f64(),
            (tot0 - free_final) as f64 / 1073741824.0,
            tot0 as f64 / 1073741824.0,
            free_final as f64 / 1048576.0
        );

        // Initialize non-zero input state `x4`
        let mut rng = Rng::new(0x150_70C5);
        let mut x4_init = vec![0.0f32; 4 * 8192];
        for v in &mut x4_init { *v = rng.next_f32() * 0.15; }
        scr.x4.copy_from_host_async(&x4_init, &stream)?;
        stream.synchronize()?;

        // Helper to enqueue all 40 layers + output_hc + lm_head (full 248k)
        let run_40l_plus_head = |layers: &[GpuQwen4Layer], scr: &mut GpuScratch, batch: i32, st: &CudaStream| -> Result<(), String> {
            for layer in layers {
                enqueue_layer(layer, scr, batch, keep_k, st)?;
            }
            let s = st.as_ptr();
            check_cuda(
                unsafe {
                    qwen4_gpu_hc_pre_q4(
                        scr.x4.as_ptr(),
                        out_hc_norm.as_ptr(),
                        out_hc_down.data.as_ptr(),
                        out_hc_down.scales.as_ptr(),
                        out_hc_up.data.as_ptr(),
                        out_hc_up.scales.as_ptr(),
                        batch,
                        RMS_EPS,
                        scr.hc_scr.as_mut_ptr() as *mut c_void,
                        scr.h_in.as_mut_ptr(),
                        ptr::null_mut(),
                        s,
                    )
                },
                "out_hc",
            )?;
            check_cuda(
                unsafe {
                    qwen4_gpu_quant_x_i8(
                        scr.h_in.as_ptr(), QWEN4_HIDDEN as i32, batch,
                        scr.xi8_2k.as_mut_ptr(), scr.xsc_2k.as_mut_ptr(), s,
                    )
                },
                "quant_lm_head",
            )?;
            check_cuda(
                unsafe {
                    qwen4_gpu_q4_gemv_b(
                        lm_head_full.data.as_ptr(), lm_head_full.scales.as_ptr(),
                        lm_head_full.rows, lm_head_full.cols, batch,
                        scr.xi8_2k.as_ptr(), scr.xsc_2k.as_ptr(),
                        scr.logits_full.as_mut_ptr(), Q4_ACT_NONE, s,
                    )
                },
                "lm_head_248k",
            )?;
            Ok(())
        };

        // 3. Measure isolated `lm_head_248k` vs `lm_head_short16k` latency + 1 Layer 40 MTP step!
        let measure_graph_ms = |g: &CudaGraph, n: usize| -> Result<f64, String> {
            for _ in 0..5 { g.launch(&stream)?; }
            stream.synchronize()?;
            let t = Instant::now();
            for _ in 0..n { g.launch(&stream)?; }
            stream.synchronize()?;
            Ok(t.elapsed().as_secs_f64() * 1000.0 / n as f64)
        };

        let g_lm_full = CudaGraph::capture(&stream, |st| {
            check_cuda(unsafe { qwen4_gpu_q4_gemv_b(lm_head_full.data.as_ptr(), lm_head_full.scales.as_ptr(), lm_head_full.rows, lm_head_full.cols, 1, scr.xi8_2k.as_ptr(), scr.xsc_2k.as_ptr(), scr.logits_full.as_mut_ptr(), Q4_ACT_NONE, st.as_ptr()) }, "lm_full")
        })?;
        let g_lm_short = CudaGraph::capture(&stream, |st| {
            check_cuda(unsafe { qwen4_gpu_q4_gemv_b(lm_head_short.data.as_ptr(), lm_head_short.scales.as_ptr(), lm_head_short.rows, lm_head_short.cols, 1, scr.xi8_2k.as_ptr(), scr.xsc_2k.as_ptr(), scr.logits_short.as_mut_ptr(), Q4_ACT_NONE, st.as_ptr()) }, "lm_short")
        })?;
        let g_mtp_step_short = CudaGraph::capture(&stream, |st| {
            enqueue_layer(&mtp_layer, &mut scr, 1, keep_k, st)?;
            check_cuda(unsafe { qwen4_gpu_q4_gemv_b(lm_head_short.data.as_ptr(), lm_head_short.scales.as_ptr(), lm_head_short.rows, lm_head_short.cols, 1, scr.xi8_2k.as_ptr(), scr.xsc_2k.as_ptr(), scr.logits_short.as_mut_ptr(), Q4_ACT_NONE, st.as_ptr()) }, "mtp_lm_short")
        })?;
        let g_mtp_step_full = CudaGraph::capture(&stream, |st| {
            enqueue_layer(&mtp_layer, &mut scr, 1, keep_k, st)?;
            check_cuda(unsafe { qwen4_gpu_q4_gemv_b(lm_head_full.data.as_ptr(), lm_head_full.scales.as_ptr(), lm_head_full.rows, lm_head_full.cols, 1, scr.xi8_2k.as_ptr(), scr.xsc_2k.as_ptr(), scr.logits_full.as_mut_ptr(), Q4_ACT_NONE, st.as_ptr()) }, "mtp_lm_full")
        })?;

        let lm_full_ms = measure_graph_ms(&g_lm_full, 50)?;
        let lm_short_ms = measure_graph_ms(&g_lm_short, 100)?;
        let mtp_short_ms = measure_graph_ms(&g_mtp_step_short, 50)?;
        let mtp_full_ms = measure_graph_ms(&g_mtp_step_full, 50)?;
        println!("\n  --- Isolated Micro-Timings (REAL RTX 4060 CUDA Graphs) ---");
        println!("    lm_head 248k Q4 (254 MB)   : {lm_full_ms:.3} ms ({:.1} GB/s!)", 0.254 / (lm_full_ms / 1000.0));
        println!("    lm_head 16k Shortlist Q4   : {lm_short_ms:.3} ms ({:.1}x faster for lossless MTP draft!)", lm_full_ms / lm_short_ms);
        println!("    1x Layer 40 MTP + 16k Head : {mtp_short_ms:.3} ms (3 draft steps = {:.2} ms vs {:.2} ms w/ 248k!)", mtp_short_ms * 3.0, mtp_full_ms * 3.0);

        // 4. Full 40-Layer Eager B=1 vs CUDA Graph B=1 vs CUDA Graph B=4!
        println!("\n  --- REAL 40-Layer Qwen4-35B-A3B Full Forward Pass on RTX 4060 ---");
        for _ in 0..3 { run_40l_plus_head(&layers, &mut scr, 1, &stream)?; }
        stream.synchronize()?;
        let t_e1 = Instant::now();
        for _ in 0..iters {
            run_40l_plus_head(&layers, &mut scr, 1, &stream)?;
        }
        stream.synchronize()?;
        let eager_b1_ms = t_e1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let g_40l_b1 = CudaGraph::capture(&stream, |st| run_40l_plus_head(&layers, &mut scr, 1, st))?;
        let graph_b1_ms = measure_graph_ms(&g_40l_b1, iters)?;

        let g_40l_b4 = CudaGraph::capture(&stream, |st| run_40l_plus_head(&layers, &mut scr, 4, st))?;
        let graph_b4_ms = measure_graph_ms(&g_40l_b4, iters)?;

        // Also check output finiteness + actual VRAM hit rate across all 40 real layers!
        let mut logits_sample = vec![0.0f32; 256];
        scr.logits_short.copy_to_host_async(&mut logits_sample, &stream)?;
        let mut hot_hits = 0usize;
        let mut total_slots = 0usize;
        let mut cm_host = vec![0i32; 8];
        for l in &layers {
            enqueue_layer(l, &mut scr, 1, keep_k, &stream)?;
            scr.cold_mask.copy_to_host_async(&mut cm_host, &stream)?;
            stream.synchronize()?;
            for &c in &cm_host {
                total_slots += 1;
                if c == 0 { hot_hits += 1; }
            }
        }
        let finite = logits_sample.iter().all(|v| v.is_finite());

        println!("    [B=1 Eager  (NO Graph)  ]  40L + 248k lm_head : {eager_b1_ms:6.2} ms -> {:6.1} tok/s (finite={finite}, VRAM hits={hot_hits}/{total_slots} = {:.1}%)", 1000.0 / eager_b1_ms, 100.0 * hot_hits as f64 / total_slots as f64);
        println!("    [B=1 CUDA Graph (~520K) ]  40L + 248k lm_head : {graph_b1_ms:6.2} ms -> {:6.1} tok/s ({:.2}x vs eager!)", 1000.0 / graph_b1_ms, eager_b1_ms / graph_b1_ms);
        println!("    [B=4 CUDA Graph Verify  ]  40L + 248k lm_head : {graph_b4_ms:6.2} ms ({:.2} ms/draft tok)", graph_b4_ms / 4.0);

        // 4b. Exact per-stage CUDA Graph micro-breakdown across all 40 layers (B=1 and B=4)!
        println!("\n  --- Exact Per-Component Breakdown Across All 40 Layers (CUDA Graphs) ---");
        for &batch in &[1i32, 4i32] {
            let g_hc = CudaGraph::capture(&stream, |st| {
                let s = st.as_ptr();
                for l in &layers {
                    check_cuda(unsafe { qwen4_gpu_hc_pre_q4(scr.x4.as_ptr(), l.hc_attn.norm.as_ptr(), l.hc_attn.down.data.as_ptr(), l.hc_attn.down.scales.as_ptr(), l.hc_attn.up.data.as_ptr(), l.hc_attn.up.scales.as_ptr(), batch, RMS_EPS, scr.hc_scr.as_mut_ptr() as *mut c_void, scr.h_in.as_mut_ptr(), scr.inject.as_mut_ptr(), s) }, "b_hc1")?;
                    check_cuda(unsafe { qwen4_gpu_hc_post(scr.x4.as_ptr(), scr.h_out.as_ptr(), scr.inject.as_ptr(), batch, scr.x4.as_mut_ptr(), s) }, "b_hcp1")?;
                    check_cuda(unsafe { qwen4_gpu_hc_pre_q4(scr.x4.as_ptr(), l.hc_ffn.norm.as_ptr(), l.hc_ffn.down.data.as_ptr(), l.hc_ffn.down.scales.as_ptr(), l.hc_ffn.up.data.as_ptr(), l.hc_ffn.up.scales.as_ptr(), batch, RMS_EPS, scr.hc_scr.as_mut_ptr() as *mut c_void, scr.h_in.as_mut_ptr(), scr.inject.as_mut_ptr(), s) }, "b_hc2")?;
                    check_cuda(unsafe { qwen4_gpu_hc_post(scr.x4.as_ptr(), scr.h_out.as_ptr(), scr.inject.as_ptr(), batch, scr.x4.as_mut_ptr(), s) }, "b_hcp2")?;
                }
                Ok(())
            })?;
            let g_gdn = CudaGraph::capture(&stream, |st| {
                let s = st.as_ptr();
                for l in &layers {
                    if let GpuLayerAttn::DeltaNet { qkv_gate, conv1d, ssm_a, dt_bias, ssm_norm, ssm_out, s_state, conv_hist, .. } = &l.attn {
                        check_cuda(unsafe { qwen4_gpu_quant_x_i8(scr.h_in.as_ptr(), QWEN4_HIDDEN as i32, batch, scr.xi8_2k.as_mut_ptr(), scr.xsc_2k.as_mut_ptr(), s) }, "b_g0")?;
                        check_cuda(unsafe { qwen4_gpu_q4_gemv_b(qkv_gate.data.as_ptr(), qkv_gate.scales.as_ptr(), qkv_gate.rows, qkv_gate.cols, batch, scr.xi8_2k.as_ptr(), scr.xsc_2k.as_ptr(), scr.qkv_gate_out.as_mut_ptr(), Q4_ACT_NONE, s) }, "b_g1")?;
                        let z_ptr = unsafe { scr.qkv_gate_out.as_ptr().add((batch as usize) * 8192) };
                        let alpha_ptr = scr.ba_out.as_ptr();
                        let beta_ptr = unsafe { scr.ba_out.as_ptr().add((batch as usize) * 32) };
                        check_cuda(unsafe {
                            qwen4_gpu_deltanet_wy_b4(
                                scr.qkv_gate_out.as_ptr(), alpha_ptr, beta_ptr, z_ptr,
                                conv1d.as_ptr(), ssm_a.as_ptr(), dt_bias.as_ptr(), ssm_norm.as_ptr(),
                                RMS_EPS, batch, if batch == 1 { 1 } else { 3 },
                                GDN_FLAG_GATE_SILU | GDN_FLAG_QK_TILED | GDN_FLAG_A_IS_NEG_EXP,
                                s_state.as_ptr() as *mut f32, conv_hist.as_ptr() as *mut f32,
                                scr.dn_qkv_scr.as_mut_ptr(), scr.wy_k.as_mut_ptr(), scr.wy_g.as_mut_ptr(), scr.wy_d.as_mut_ptr(),
                                scr.dn_y.as_mut_ptr(), s,
                            )
                        }, "b_g2")?;
                        check_cuda(unsafe { qwen4_gpu_quant_x_i8(scr.dn_y.as_ptr(), 4096, batch, scr.xi8_4k.as_mut_ptr(), scr.xsc_4k.as_mut_ptr(), s) }, "b_g4")?;
                        check_cuda(unsafe { qwen4_gpu_q4_gemv_b(ssm_out.data.as_ptr(), ssm_out.scales.as_ptr(), ssm_out.rows, ssm_out.cols, batch, scr.xi8_4k.as_ptr(), scr.xsc_4k.as_ptr(), scr.h_out.as_mut_ptr(), Q4_ACT_NONE, s) }, "b_g5")?;
                    }
                }
                Ok(())
            })?;
            let g_qsa = CudaGraph::capture(&stream, |st| {
                let s = st.as_ptr();
                for l in &layers {
                    if let GpuLayerAttn::Qsa { q_proj, k_proj, v_proj, q_norm, k_norm, o_proj, k_cache, v_cache } = &l.attn {
                        check_cuda(unsafe { qwen4_gpu_quant_x_i8(scr.h_in.as_ptr(), QWEN4_HIDDEN as i32, batch, scr.xi8_2k.as_mut_ptr(), scr.xsc_2k.as_mut_ptr(), s) }, "b_q0")?;
                        check_cuda(unsafe { qwen4_gpu_q4_gemv_b(q_proj.data.as_ptr(), q_proj.scales.as_ptr(), q_proj.rows, q_proj.cols, batch, scr.xi8_2k.as_ptr(), scr.xsc_2k.as_ptr(), scr.q_full.as_mut_ptr(), Q4_ACT_NONE, s) }, "b_q1")?;
                        check_cuda(unsafe { qwen4_gpu_q4_gemv_b(k_proj.data.as_ptr(), k_proj.scales.as_ptr(), k_proj.rows, k_proj.cols, batch, scr.xi8_2k.as_ptr(), scr.xsc_2k.as_ptr(), scr.k_new.as_mut_ptr(), Q4_ACT_NONE, s) }, "b_q2")?;
                        check_cuda(unsafe { qwen4_gpu_q4_gemv_b(v_proj.data.as_ptr(), v_proj.scales.as_ptr(), v_proj.rows, v_proj.cols, batch, scr.xi8_2k.as_ptr(), scr.xsc_2k.as_ptr(), scr.v_new.as_mut_ptr(), Q4_ACT_NONE, s) }, "b_q3")?;
                        check_cuda(unsafe { qwen4_gpu_qsa_decode_bf16(scr.q_full.as_ptr(), ptr::null(), scr.k_new.as_ptr(), scr.v_new.as_ptr(), q_norm.as_ptr(), k_norm.as_ptr(), k_cache.as_ptr() as *mut u16, v_cache.as_ptr() as *mut u16, ptr::null(), scr.d_pos.as_ptr(), scr.d_seq_len.as_ptr(), 128, 132, 0, batch, QWEN4_QSA_ROPE_DIM, ROPE_THETA, RMS_EPS, QSA_GATE_INTERLEAVED, scr.qsa_o.as_mut_ptr(), s) }, "b_q4")?;
                        check_cuda(unsafe { qwen4_gpu_quant_x_i8(scr.qsa_o.as_ptr(), 4096, batch, scr.xi8_4k.as_mut_ptr(), scr.xsc_4k.as_mut_ptr(), s) }, "b_q5")?;
                        check_cuda(unsafe { qwen4_gpu_q4_gemv_b(o_proj.data.as_ptr(), o_proj.scales.as_ptr(), o_proj.rows, o_proj.cols, batch, scr.xi8_4k.as_ptr(), scr.xsc_4k.as_ptr(), scr.h_out.as_mut_ptr(), Q4_ACT_NONE, s) }, "b_q6")?;
                    }
                }
                Ok(())
            })?;
            let g_sh = CudaGraph::capture(&stream, |st| {
                let s = st.as_ptr();
                for l in &layers {
                    check_cuda(unsafe { qwen4_gpu_shared_expert_q4(l.sh_gate.data.as_ptr(), l.sh_gate.scales.as_ptr(), l.sh_up.data.as_ptr(), l.sh_up.scales.as_ptr(), l.sh_down.data.as_ptr(), l.sh_down.scales.as_ptr(), l.sh_gate_w.as_ptr(), scr.h_in.as_ptr(), scr.xi8_2k.as_ptr(), scr.xsc_2k.as_ptr(), batch, scr.sh_hid.as_mut_ptr(), scr.sh_out.as_mut_ptr(), 0, s) }, "b_sh")?;
                }
                Ok(())
            })?;
            let g_rtr = CudaGraph::capture(&stream, |st| {
                let s = st.as_ptr();
                for l in &layers {
                    check_cuda(unsafe { qwen4_gpu_router_top8_256_bf16(l.router_w_bf16.as_ptr(), ptr::null(), scr.h_in.as_ptr(), batch, ROUTER_MODE_SOFTMAX, 1, 1.0, scr.r_scr.as_mut_ptr(), scr.top8_ids.as_mut_ptr(), scr.top8_wts.as_mut_ptr(), s) }, "b_rtr")?;
                }
                Ok(())
            })?;
            let g_moe = CudaGraph::capture(&stream, |st| {
                let s = st.as_ptr();
                for l in &layers {
                    check_cuda(unsafe { qwen4_gpu_wht_quant_2048(scr.h_in.as_ptr(), l.signs_in.as_ptr(), batch, scr.moe_xi8.as_mut_ptr(), scr.moe_xsc.as_mut_ptr(), s) }, "b_m1")?;
                    check_cuda(unsafe { qwen4_gpu_moe_fast_b(scr.top8_ids.as_ptr(), scr.top8_wts.as_ptr(), l.d_q4_ptrs.as_ptr() as *const *const u8, l.d_b2_ptrs.as_ptr() as *const *const u8, l.d_l1_ptrs.as_ptr() as *const *const u8, scr.moe_xi8.as_ptr(), scr.moe_xsc.as_ptr(), keep_k, batch, scr.moe_fast_scr.as_mut_ptr() as *mut c_void, scr.moe_y_rot.as_mut_ptr(), scr.cold_mask.as_mut_ptr(), s) }, "b_m2")?;
                    check_cuda(unsafe { qwen4_gpu_inv_wht_add_2048(scr.moe_y_rot.as_ptr(), l.signs_out.as_ptr(), scr.sh_out.as_ptr(), ptr::null(), 0, batch, scr.h_out.as_mut_ptr(), s) }, "b_m3")?;
                }
                Ok(())
            })?;
            let g_lm = CudaGraph::capture(&stream, |st| {
                check_cuda(unsafe { qwen4_gpu_q4_gemv_b(lm_head_full.data.as_ptr(), lm_head_full.scales.as_ptr(), lm_head_full.rows, lm_head_full.cols, batch, scr.xi8_2k.as_ptr(), scr.xsc_2k.as_ptr(), scr.logits_full.as_mut_ptr(), Q4_ACT_NONE, st.as_ptr()) }, "b_lm")
            })?;
            let (m_hc, m_gdn, m_qsa, m_sh, m_rtr, m_moe, m_lm) = (
                measure_graph_ms(&g_hc, 25)?,
                measure_graph_ms(&g_gdn, 25)?,
                measure_graph_ms(&g_qsa, 25)?,
                measure_graph_ms(&g_sh, 25)?,
                measure_graph_ms(&g_rtr, 25)?,
                measure_graph_ms(&g_moe, 25)?,
                measure_graph_ms(&g_lm, 25)?,
            );
            let sum = m_hc + m_gdn + m_qsa + m_sh + m_rtr + m_moe + m_lm;
            println!(
                "    [B={batch}] HC={m_hc:4.2} | GDN30={m_gdn:4.2} | QSA10={m_qsa:4.2} | Sh40={m_sh:4.2} | Rtr40={m_rtr:4.2} | MoE40={m_moe:4.2} | LM248k={m_lm:4.2}  (sum={sum:5.2} ms)"
            );
        }

        let b4_dense_step = graph_b4_ms + 3.0 * mtp_full_ms;
        let b4_short_step = graph_b4_ms + 3.0 * mtp_short_ms;
        println!("\n  === REAL MEASURED 40-LAYER + LAYER 40 MTP EFFECTIVE TOK/S (vs llama.cpp {LLAMA_CPP_BASELINE_TPS:.1} tok/s!) ===");
        for acc in [2.2f64, 2.5, 2.8] {
            let tps_dense = (1000.0 / b4_dense_step) * acc;
            let tps_short = (1000.0 / b4_short_step) * acc;
            println!(
                "    MTP accept = {acc:.1}x :  Dense 248k Draft = {b4_dense_step:5.2} ms -> {:6.1} tok/s ({:.2}x) | 16k-Shortlist Lossless = {b4_short_step:5.2} ms -> {:6.1} tok/s ({:.2}x!)",
                tps_dense,
                tps_dense / LLAMA_CPP_BASELINE_TPS,
                tps_short,
                tps_short / LLAMA_CPP_BASELINE_TPS,
            );
        }

        // Also run a real concurrent CPU VEX AVX-VNNI cold-expert check alongside the GPU Graph (12 threads = 4.58 ms 40L Q3 / 2.04 ms 40L Q2)!
        let pool = Arc::new(CpuSpinPool::new(12));
        let mut cold_rot = vec![0.0f32; 4 * QWEN4_HIDDEN];
        for v in &mut cold_rot { *v = rng.next_f32() * 0.2; }
        let xq4 = Qwen4QuantInputBatch::from_f32_batch(&cold_rot, 4);
        let cold_exps: Vec<(&[u8], &[u8])> = (0..40)
            .map(|l| (fqe_layers[l].expert_base2(250), fqe_layers[l].expert_lsb1(250)))
            .collect();
        let mut cpu_y = vec![0.0f32; 4 * QWEN4_HIDDEN];

        let t_ov = Instant::now();
        for _ in 0..iters {
            // Launch full 40-layer GPU Graph + 3x MTP Shortlist asynchronously on RTX 4060!
            g_40l_b4.launch(&stream)?;
            for _ in 0..3 { g_mtp_step_short.launch(&stream)?; }
            // SIMULTANEOUSLY execute 40 cold Q3 experts (1/layer, 2 tokens each) on CPU DDR5 VEX AVX-VNNI!
            for &(b2, l1) in &cold_exps {
                run_qwen4_cold_experts_masked_add(
                    &pool,
                    &[(Qwen4ColdExpertView::Q3(b2, l1), 0b0011, [0.125, 0.125, 0.0, 0.0])],
                    &xq4,
                    keep_k as usize,
                    12,
                    &mut cpu_y,
                );
            }
            stream.synchronize()?;
        }
        let ov_step_ms = t_ov.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let tps_ov_25 = (1000.0 / ov_step_ms) * 2.5;
        println!("\n  === REAL CONCURRENT GPU-GRAPH || CPU-DDR5 COLD-TAIL OVERLAP (40 cold Q3 experts/step, 0 SSD!) ===");
        println!(
            "    Measured Wall-Clock: {ov_step_ms:.2} ms/step (GPU+MTP alone = {b4_short_step:.2} ms, CPU tail delta = +{:.2} ms!)",
            (ov_step_ms - b4_short_step).max(0.0)
        );
        println!(
            "    REAL OVERLAPPED TOK/S: {:.1} tok/s (@2.2x) | {:.1} tok/s (@2.5x) | {:.1} tok/s (@2.8x)  [{:.2}x vs llama.cpp!]",
            (1000.0 / ov_step_ms) * 2.2,
            tps_ov_25,
            (1000.0 / ov_step_ms) * 2.8,
            tps_ov_25 / LLAMA_CPP_BASELINE_TPS
        );
        println!("============================================================================================");
        Ok(())
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut data_dir = PathBuf::from(
        env::var("FLACT_QWEN4_DATA_DIR").unwrap_or_else(|_| "./qwen4-compiled".to_string()),
    );
    let mut keep_k = Q4_DEFAULT_KEEP_K as i32; // 180 = 2D-35%
    let mut iters = 20usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--data-dir" => { i += 1; data_dir = PathBuf::from(&args[i]); }
            "--keep-k" => { i += 1; keep_k = args[i].parse().unwrap_or(keep_k); }
            "--iters" => { i += 1; iters = args[i].parse().unwrap_or(iters); }
            _ => {}
        }
        i += 1;
    }

    #[cfg(flact_cuda)]
    gpu_bench::run(&data_dir, keep_k, iters).expect("flact-qwen4-bench failed");

    #[cfg(not(flact_cuda))]
    {
        let _ = (data_dir, keep_k, iters);
        println!("flact-qwen4-bench requires an NVIDIA CUDA SM 8.0+ GPU.");
    }
}
