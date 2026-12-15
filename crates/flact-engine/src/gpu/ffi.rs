//! Raw C FFI bindings to `backbone_gpu.cu`, `moe_vram_gpu.cu`, and `tier4_gpu.cu`
//! (RTX 4060 SM 8.9 always-active `GLM-5.3-Flash` backbone + unified Q4/Q2 VRAM MoE kernels).
//!
//! All `d_*` pointers are CUDA device pointers. `stream` is an opaque `cudaStream_t`
//! (`std::ptr::null_mut()` selects the default CUDA stream 0). Every wrapper returns `0`
//! on success (`cudaSuccess`), `-1` on invalid arguments, or the non-zero `cudaError_t` code.

use crate::mhc::MhcCoeffs;
use std::ffi::c_void;

/// C-ABI mirror of `MhcCoeffsC` in `backbone_gpu.cu` (`24` floats = `96` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuMhcCoeffs {
    pub h_pre: [f32; 4],
    pub h_post: [f32; 4],
    pub h_res: [[f32; 4]; 4],
}

impl From<GpuMhcCoeffs> for MhcCoeffs {
    #[inline]
    fn from(c: GpuMhcCoeffs) -> Self {
        Self {
            h_pre: c.h_pre,
            h_post: c.h_post,
            h_res: c.h_res,
        }
    }
}

impl From<MhcCoeffs> for GpuMhcCoeffs {
    #[inline]
    fn from(c: MhcCoeffs) -> Self {
        Self {
            h_pre: c.h_pre,
            h_post: c.h_post,
            h_res: c.h_res,
        }
    }
}

/// Epilogue activation modes for [`flact_gpu_q4_gemv_b`].
pub const Q4_ACT_NONE: i32 = 0;
pub const Q4_ACT_SILU_CLAMPED: i32 = 1;
pub const Q4_ACT_MUL_GATE: i32 = 2;
pub const Q4_ACT_ADD: i32 = 3;

extern "C" {
    /// Fused mHC dynamic coefficient projection + Sinkhorn-20 + pre-contraction (2-stage 96-block Split-K across all 24 SMs).
    ///
    /// - `d_x`: `[batch, 16384]` (4 streams x 4096)
    /// - `d_fn_w`: `[24, 16384]`
    /// - `d_base`: `[24]` (`[pre(4), post(4), res(16)]`)
    /// - `d_scale`: `[3]` (`[alpha_pre, alpha_post, alpha_res]`)
    /// - `batch`: `1..=8`
    /// - `eps`: `1e-6` (`HC_EPS`)
    /// - `sinkhorn_iters`: `20`
    /// - `d_h_in`: `[batch, 4096]`
    /// - `d_coeffs_out`: `[batch]` of [`GpuMhcCoeffs`]
    pub fn flact_gpu_mhc_coeffs_and_premix(
        d_x: *const f32,
        d_fn_w: *const f32,
        d_base: *const f32,
        d_scale: *const f32,
        batch: i32,
        eps: f32,
        sinkhorn_iters: i32,
        d_h_in: *mut f32,
        d_coeffs_out: *mut GpuMhcCoeffs,
        stream: *mut c_void,
    ) -> i32;

    /// BF16-weight variant of [`flact_gpu_mhc_coeffs_and_premix`] (`d_fn_w_bf16`: `[24, 16384]` raw `u16` BF16 bits, `batch = 1..=8`).
    pub fn flact_gpu_mhc_coeffs_and_premix_bf16(
        d_x: *const f32,
        d_fn_w_bf16: *const u16,
        d_base: *const f32,
        d_scale: *const f32,
        batch: i32,
        eps: f32,
        sinkhorn_iters: i32,
        d_h_in: *mut f32,
        d_coeffs_out: *mut GpuMhcCoeffs,
        stream: *mut c_void,
    ) -> i32;

    /// Fused mHC dynamic coefficient projection + Sinkhorn-20 + register-resident pre-mix
    /// + `RMSNorm(4096)` + symmetric per-token `int8` activation quantization (`batch = 1..=8`).
    ///
    /// Bit-exact equivalent to calling [`flact_gpu_mhc_coeffs_and_premix`] followed by
    /// [`flact_gpu_rmsnorm_quant_i8`] (`N = 4096`), eliminating 1 kernel launch and the
    /// `[batch, 4096]` global memory round-trip of `h_in`.
    /// - `d_partials_scratch`: `[batch, 4096]` Stage 1->2 partials scratch (only `[0..831]/tok` used)
    /// - `d_coeffs_out`: `[batch]` of [`GpuMhcCoeffs`] (`h_pre`, `h_post`, `h_res`)
    /// - `d_norm_w`: `[4096]` RMSNorm weight, `rms_eps`: `1e-5` (`RMS_EPS`)
    /// - `d_norm_out`: nullable `[batch, 4096]` optional FP32 RMSNorm output (safe to alias `d_partials_scratch`)
    /// - `d_x_i8`: `[batch, 1024]` packed `i8x4`, `d_x_inv_sc`: `[batch]` (`max_abs / 127.0`)
    pub fn flact_gpu_mhc_premix_rmsnorm_quant_i8(
        d_x: *const f32,
        d_fn_w: *const f32,
        d_base: *const f32,
        d_scale: *const f32,
        batch: i32,
        hc_eps: f32,
        sinkhorn_iters: i32,
        d_partials_scratch: *mut f32,
        d_coeffs_out: *mut GpuMhcCoeffs,
        d_norm_w: *const f32,
        rms_eps: f32,
        d_norm_out: *mut f32,
        d_x_i8: *mut i32,
        d_x_inv_sc: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// BF16-weight variant of [`flact_gpu_mhc_premix_rmsnorm_quant_i8`] (`d_fn_w_bf16`: `[24, 16384]` raw `u16` BF16 bits, `batch = 1..=8`).
    pub fn flact_gpu_mhc_premix_rmsnorm_quant_i8_bf16(
        d_x: *const f32,
        d_fn_w_bf16: *const u16,
        d_base: *const f32,
        d_scale: *const f32,
        batch: i32,
        hc_eps: f32,
        sinkhorn_iters: i32,
        d_partials_scratch: *mut f32,
        d_coeffs_out: *mut GpuMhcCoeffs,
        d_norm_w: *const f32,
        rms_eps: f32,
        d_norm_out: *mut f32,
        d_x_i8: *mut i32,
        d_x_inv_sc: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Fused mHC post-expansion + doubly-stochastic residual mix: `x_next = H_res @ x + H_post^T @ h_out`.
    ///
    /// - `d_coeffs`: `[batch]` of [`GpuMhcCoeffs`]
    /// - `d_x`: `[batch, 16384]`
    /// - `d_h_out`: `[batch, 4096]`
    /// - `batch`: `1..=8`
    /// - `d_x_next`: `[batch, 16384]` (may alias `d_x` for safe in-place update)
    pub fn flact_gpu_mhc_postmix(
        d_coeffs: *const GpuMhcCoeffs,
        d_x: *const f32,
        d_h_out: *const f32,
        batch: i32,
        d_x_next: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Fused warp-reduced RMSNorm (single-pass specialized for `N = 4096, 1536, 512, 128`, general fallback for any `N`).
    ///
    /// - `d_x`: `[batch, n]`
    /// - `d_weight`: `[n]`
    /// - `eps`: `1e-5` (`RMS_EPS`)
    /// - `d_out`: `[batch, n]` (may alias `d_x` for in-place)
    pub fn flact_gpu_rmsnorm(
        d_x: *const f32,
        d_weight: *const f32,
        n: i32,
        batch: i32,
        eps: f32,
        d_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Fused single-pass `RMSNorm(n)` + symmetric per-token `int8` activation quantization.
    ///
    /// - `d_x`: `[batch, n]`
    /// - `d_weight`: `[n]`
    /// - `n`: divisible by `4` (register-cached single-pass for `4096, 1536, 512, 128`)
    /// - `eps`: `1e-5` (`RMS_EPS`)
    /// - `d_norm_out`: nullable `[batch, n]` (if non-null, also writes normalized FP32; may alias `d_x`)
    /// - `d_x_i8`: `[batch, n / 4]` packed `i8x4`
    /// - `d_x_inv_sc`: `[batch]` (`max_abs / 127.0`)
    pub fn flact_gpu_rmsnorm_quant_i8(
        d_x: *const f32,
        d_weight: *const f32,
        n: i32,
        batch: i32,
        eps: f32,
        d_norm_out: *mut f32,
        d_x_i8: *mut i32,
        d_x_inv_sc: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Single-warp `LayerNorm(128)` for MLA Lightning Indexer `k_norm`.
    ///
    /// - `d_x`, `d_out`: `[batch, 128]` (may alias)
    /// - `d_weight`, `d_bias`: `[128]`
    pub fn flact_gpu_layernorm_128(
        d_x: *const f32,
        d_weight: *const f32,
        d_bias: *const f32,
        batch: i32,
        eps: f32,
        d_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Fused KDA Linear Attention core (`64` blocks = 1 block/head, `128` threads/block):
    /// causal depthwise `conv1d` (`k=4` + SiLU) + per-head L2 norm (`q, k`) + channel-wise decay (`>= -5.0`)
    /// + `B=1` fast recurrent step OR exact `B<=4` zero-clone WY speculative verify + conditional commit
    /// + gated `o_norm` (`RMSNorm(128) * sigmoid(g)`).
    ///
    /// - `d_raw_q`, `d_raw_k`, `d_raw_v`, `d_f_full`, `d_g`: `[batch, 8192]`
    /// - `d_beta_raw`: `[batch, 64]` (raw pre-sigmoid)
    /// - `d_q_conv1d`, `d_k_conv1d`, `d_v_conv1d`: `[8192, 4]`
    /// - `d_a_log`: `[64]`, `d_dt_bias`: `[8192]`, `d_o_norm`: `[128]`
    /// - `rms_eps`: `1e-5`
    /// - `batch`: `1..=8`
    /// - `accept_count`:
    ///   - `-1`: verify-only (leaves `d_s_state` & `*_hist` immutable; writes WY factors to `d_wy_*` for later [`flact_gpu_kda_wy_commit`])
    ///   - `0..=batch`: verify + immediately commit `accept_count` steps (`0` = O(1) rollback; `d_wy_*` may be null)
    /// - `d_s_state`: `[64, 128, 128]` (`4.00 MiB`)
    /// - `d_q_hist`, `d_k_hist`, `d_v_hist`: `[3, 8192]`
    /// - `d_wy_k`, `d_wy_cum_g`, `d_wy_deltas`: optional `[batch, 8192]` scratch (needed only when `accept_count < 0`)
    /// - `d_y_gated_out`: `[batch, 8192]` (ready for `o_proj`)
    pub fn flact_gpu_kda_step_and_wy_b4(
        d_raw_q: *const f32,
        d_raw_k: *const f32,
        d_raw_v: *const f32,
        d_f_full: *const f32,
        d_beta_raw: *const f32,
        d_g: *const f32,
        d_q_conv1d: *const f32,
        d_k_conv1d: *const f32,
        d_v_conv1d: *const f32,
        d_a_log: *const f32,
        d_dt_bias: *const f32,
        d_o_norm: *const f32,
        rms_eps: f32,
        batch: i32,
        accept_count: i32,
        d_s_state: *mut f32,
        d_q_hist: *mut f32,
        d_k_hist: *mut f32,
        d_v_hist: *mut f32,
        d_wy_k: *mut f32,
        d_wy_cum_g: *mut f32,
        d_wy_deltas: *mut f32,
        d_y_gated_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Deferred commit for KDA speculative decoding after LM head determines `accept_count in 0..=8`.
    /// When `accept_count == 0`, returns `0` immediately with zero GPU work (O(1) rollback).
    pub fn flact_gpu_kda_wy_commit(
        d_raw_q: *const f32,
        d_raw_k: *const f32,
        d_raw_v: *const f32,
        d_wy_k: *const f32,
        d_wy_cum_g: *const f32,
        d_wy_deltas: *const f32,
        accept_count: i32,
        d_s_state: *mut f32,
        d_q_hist: *mut f32,
        d_k_hist: *mut f32,
        d_v_hist: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// FP16-state variant of [`flact_gpu_kda_step_and_wy_b4`]: stores `d_s_state_f16` (`[64, 128, 128]`)
    /// as raw IEEE-754 FP16 `u16` bits (`2.00 MiB/layer` vs `4.00 MiB/layer`, `-68 MiB` across 34 KDA layers)
    /// while keeping ALL internal dot products, WY low-rank math, and updates in exact FP32
    /// (clamped finite to `[-65504.0, 65504.0]` before RN FP16 store).
    pub fn flact_gpu_kda_step_and_wy_b4_f16(
        d_raw_q: *const f32,
        d_raw_k: *const f32,
        d_raw_v: *const f32,
        d_f_full: *const f32,
        d_beta_raw: *const f32,
        d_g: *const f32,
        d_q_conv1d: *const f32,
        d_k_conv1d: *const f32,
        d_v_conv1d: *const f32,
        d_a_log: *const f32,
        d_dt_bias: *const f32,
        d_o_norm: *const f32,
        rms_eps: f32,
        batch: i32,
        accept_count: i32,
        d_s_state_f16: *mut u16,
        d_q_hist: *mut f32,
        d_k_hist: *mut f32,
        d_v_hist: *mut f32,
        d_wy_k: *mut f32,
        d_wy_cum_g: *mut f32,
        d_wy_deltas: *mut f32,
        d_y_gated_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// FP16-state variant of [`flact_gpu_kda_wy_commit`]: deferred commit (`accept_count in 0..=8`)
    /// updating `d_s_state_f16` (`[64, 128, 128]` raw IEEE-754 FP16 bits) via exact FP32 WY math
    /// + finite clamp `[-65504.0, 65504.0]` + RN FP16 store.
    pub fn flact_gpu_kda_wy_commit_f16(
        d_raw_q: *const f32,
        d_raw_k: *const f32,
        d_raw_v: *const f32,
        d_wy_k: *const f32,
        d_wy_cum_g: *const f32,
        d_wy_deltas: *const f32,
        accept_count: i32,
        d_s_state_f16: *mut u16,
        d_q_hist: *mut f32,
        d_k_hist: *mut f32,
        d_v_hist: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Matrix-Absorbed NoPE Sparse MLA decode (`64` blocks/token = 1 block/head, `256` threads/block, FP32 weights & cache).
    ///
    /// - `d_q_full`: `[batch, 64, 256]`
    /// - `d_kv_b_proj`: `[64, 2, 256, 512]` (per head: `W_uk[256, 512]` followed by `W_uv[256, 512]`)
    /// - `d_c_kv`: `[seq_len, 512]`
    /// - `d_active_pos`: nullable `[batch, n_active]` sparse position indices (entries `< 0` masked);
    ///   when null, performs dense causal attention up to `seq_len - (batch - 1 - b)` for token `b`
    /// - `d_o_full`: `[batch, 64, 256]` (ready for `o_proj`)
    pub fn flact_gpu_mla_absorbed_decode(
        d_q_full: *const f32,
        d_kv_b_proj: *const f32,
        d_c_kv: *const f32,
        d_active_pos: *const i32,
        seq_len: i32,
        n_active: i32,
        batch: i32,
        d_o_full: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// BF16 variant of [`flact_gpu_mla_absorbed_decode`] (BF16 `kv_b_proj` & `c_kv` passed as raw `u16` bits; FP32 `q`/`o`).
    pub fn flact_gpu_mla_absorbed_decode_bf16(
        d_q_full: *const f32,
        d_kv_b_bf16: *const u16,
        d_c_kv_bf16: *const u16,
        d_active_pos: *const i32,
        seq_len: i32,
        n_active: i32,
        batch: i32,
        d_o_full: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Zero-LUT 3-PRMT Q4 variant of [`flact_gpu_mla_absorbed_decode`] (`8 MiB` `kv_b_q4` per MLA layer, `batch = 1..=8`).
    ///
    /// - `d_kv_b_q4`: `[32768, 256]` bytes (nibble-packed Q4 over 512 cols)
    /// - `d_kv_b_scales`: `[32768]` per-row Q4 scales
    /// - `d_c_kv`: `[seq_len, 512]` FP32
    pub fn flact_gpu_mla_absorbed_decode_q4(
        d_q_full: *const f32,
        d_kv_b_q4: *const u8,
        d_kv_b_scales: *const f32,
        d_c_kv: *const f32,
        d_active_pos: *const i32,
        seq_len: i32,
        n_active: i32,
        batch: i32,
        d_o_full: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Native `Q4LloydGroup (g=256)` FP16-scale variant of [`flact_gpu_mla_absorbed_decode`] (`batch = 1..=8`).
    ///
    /// - `d_kv_b_q4`: `[32768, 256]` bytes (nibble-packed Q4 over 512 cols)
    /// - `d_kv_b_scales_f16`: `[32768, 2]` IEEE FP16 scales (`[0]` for cols `0..255`, `[1]` for cols `256..511`)
    /// - `d_c_kv`: `[seq_len, 512]` FP32
    pub fn flact_gpu_mla_absorbed_decode_q4g256(
        d_q_full: *const f32,
        d_kv_b_q4: *const u8,
        d_kv_b_scales_f16: *const u16,
        d_c_kv: *const f32,
        d_active_pos: *const i32,
        seq_len: i32,
        n_active: i32,
        batch: i32,
        d_o_full: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// MLA Lightning Indexer ReLU-weighted scoring: `scores[b, t] = sum_{h=0..31} iw[b, h] * ReLU(iq[b, h] . idx_k[t])`.
    ///
    /// - `d_iq`: `[batch, 32, 128]`, `d_iw`: `[batch, 32]`, `d_idx_k`: `[seq_len, 128]`
    /// - `d_scores_out`: `[batch, seq_len]`
    pub fn flact_gpu_mla_indexer_scores(
        d_iq: *const f32,
        d_iw: *const f32,
        d_idx_k: *const f32,
        seq_len: i32,
        batch: i32,
        d_scores_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Symmetric per-token `f32 -> packed int8` activation quantization for any `k` divisible by 4.
    ///
    /// - `d_x`: `[batch, k]`
    /// - `d_x_i8`: `[batch, k / 4]` (`i32`, 4 little-endian `i8` lanes per word)
    /// - `d_x_inv_sc`: `[batch]` (`max_abs / 127.0`)
    pub fn flact_gpu_quant_x_i8(
        d_x: *const f32,
        k: i32,
        batch: i32,
        d_x_i8: *mut i32,
        d_x_inv_sc: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Zero-LUT 3-PRMT Q4 matrix-vector / small-batch (`batch = 1..=4`) GEMV with `__dp4a`.
    ///
    /// Covers all backbone projections (`q_a_proj`, `q_b_proj`, `kv_a_proj`, `o_proj`,
    /// `shared_expert` gate/up/down, KDA `q/k/v/o/f_a/f_b/g_a/g_b/b_proj`).
    ///
    /// - `d_w_q4`: `[m, k / 2]` bytes (nibble-packed via `flact_core::q4::encode_row_q4`)
    /// - `d_w_scales`: `[m]` per-row Q4 scales
    /// - `m`: output rows (`> 0`), `k`: input cols (divisible by `8`)
    /// - `batch`: `1..=4`
    /// - `d_x_i8`: `[batch, k / 4]`, `d_x_inv_sc`: `[batch]`
    /// - `d_out`: `[batch, m]`
    /// - `act_mode`: [`Q4_ACT_NONE`], [`Q4_ACT_SILU_CLAMPED`], [`Q4_ACT_MUL_GATE`], or [`Q4_ACT_ADD`]
    pub fn flact_gpu_q4_gemv_b(
        d_w_q4: *const u8,
        d_w_scales: *const f32,
        m: i32,
        k: i32,
        batch: i32,
        d_x_i8: *const i32,
        d_x_inv_sc: *const f32,
        d_out: *mut f32,
        act_mode: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Native `Q4LloydGroup` FP16-scale GEMV (`group_size` = `128` or `256`, `batch = 1..=8`).
    ///
    /// - `d_w_q4`: `[m, k / 2]` bytes (nibble-packed `LLOYD_Q4_I8`)
    /// - `d_scales_f16`: `[m, k / group_size]` IEEE FP16 scales (`u16` bits)
    /// - `m`: output rows (`> 0`), `k`: input cols (divisible by `group_size`)
    /// - `group_size`: `128` or `256`
    /// - `batch`: `1..=8`
    /// - `d_x_i8`: `[batch, k / 4]`, `d_x_inv_sc`: `[batch]`
    /// - `d_out`: `[batch, m]`
    /// - `act_mode`: [`Q4_ACT_NONE`], [`Q4_ACT_SILU_CLAMPED`], [`Q4_ACT_MUL_GATE`], or [`Q4_ACT_ADD`]
    pub fn flact_gpu_q4g256_gemv_b(
        d_w_q4: *const u8,
        d_scales_f16: *const u16,
        m: i32,
        k: i32,
        group_size: i32,
        batch: i32,
        d_x_i8: *const i32,
        d_x_inv_sc: *const f32,
        d_out: *mut f32,
        act_mode: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Fused FP32-input `Q4LloydGroup (group_size = 128)` GEMV (`batch = 1..=8`, specialized for
    /// KDA `f_b`/`g_b` `[8192, 128]` with general `k % 128 == 0` fallback).
    ///
    /// Quantizes `d_x_f32` (`[batch, k]`) per-token symmetrically to `i8x4` inside SMEM in the
    /// GEMV prologue (zero global round-trip of `xi8`/`xsc`), eliminating 68 tiny `quant_x_i8`
    /// launches per target forward.
    pub fn flact_gpu_q4g128_gemv_f32in_b(
        d_w_q4: *const u8,
        d_scales_f16: *const u16,
        m: i32,
        k: i32,
        batch: i32,
        d_x_f32: *const f32,
        d_out_f32: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Fused multi-output (up to 3 matrices) `Q4LloydGroup` FP16-scale GEMV sharing a single
    /// quantized input `(d_x_i8, d_x_sc)` (`batch = 1..=8`, `group_size = 128` or `256`).
    ///
    /// Eliminates redundant `s_x` SMEM loads, kernel launches, and small-grid SM under-utilization
    /// for fused projection groups (KDA `[q, k, v]`, KDA `[f_a, g_a, b_proj]`, MLA `[q_a, kv_a, idx_wk]`).
    /// - `w0/s0/out0`: `[rows0, cols/2]`, `[rows0, cols/group_size]`, `[batch, rows0]` (`rows0 > 0`)
    /// - `w1/s1/out1`: nullable if `rows1 == 0`
    /// - `w2/s2/out2`: nullable if `rows2 == 0`
    pub fn flact_gpu_q4g256_gemv_multi3_b(
        w0: *const u8,
        s0: *const u16,
        rows0: i32,
        out0: *mut f32,
        w1: *const u8,
        s1: *const u16,
        rows1: i32,
        out1: *mut f32,
        w2: *const u8,
        s2: *const u16,
        rows2: i32,
        out2: *mut f32,
        cols: i32,
        group_size: i32,
        batch: i32,
        d_x_i8: *const i32,
        d_x_sc: *const f32,
        stream: *mut c_void,
    ) -> i32;

    /// Fused Zero-LUT Q4 Shared Expert SwiGLU (`silu_clamped(gate(x)) * up(x) -> down`, clamp `+-10.0`, `batch = 1..=8`).
    ///
    /// When `hidden == 4096`, fuses `gate_proj` and `up_proj` into a single SMEM-shared pass over `d_x_i8`.
    /// - `d_hid_f32`: scratch `[batch, inter_dim]`
    /// - `d_hid_i8`: scratch `[batch, inter_dim / 4]`
    /// - `d_hid_inv_sc`: scratch `[batch]`
    /// - `d_out`: `[batch, hidden]` (`add_to_out != 0` accumulates into `d_out`)
    pub fn flact_gpu_shared_expert_q4(
        d_gate_q4: *const u8,
        d_gate_scales: *const f32,
        d_up_q4: *const u8,
        d_up_scales: *const f32,
        d_down_q4: *const u8,
        d_down_scales: *const f32,
        hidden: i32,
        inter_dim: i32,
        batch: i32,
        d_x_i8: *const i32,
        d_x_inv_sc: *const f32,
        d_hid_f32: *mut f32,
        d_hid_i8: *mut i32,
        d_hid_inv_sc: *mut f32,
        d_out: *mut f32,
        add_to_out: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Native `Q4LloydGroup (g=256)` FP16-scale fused Shared/Dense Expert SwiGLU (`batch = 1..=8`,
    /// `hidden = 4096`, `inter_dim = 2048` shared or `12288` dense L0..L2, official clamp `+-10.0`).
    pub fn flact_gpu_shared_expert_q4g256(
        d_gate_q4: *const u8,
        d_gate_sc_f16: *const u16,
        d_up_q4: *const u8,
        d_up_sc_f16: *const u16,
        d_down_q4: *const u8,
        d_down_sc_f16: *const u16,
        hidden: i32,
        inter_dim: i32,
        batch: i32,
        d_x_i8: *const i32,
        d_x_inv_sc: *const f32,
        d_hid_f32: *mut f32,
        d_hid_i8: *mut i32,
        d_hid_inv_sc: *mut f32,
        d_out: *mut f32,
        add_to_out: i32,
        stream: *mut c_void,
    ) -> i32;

    /// On-GPU exact 2-iteration Lloyd-Max `BF16 -> Q4LloydGroup` quantizer (`group_size` = `128` or `256`).
    ///
    /// - `d_bf16`: `[rows, cols]` raw `u16` BF16 bits
    /// - `d_q4_out`: `[rows, cols / 2]` nibble-packed Q4 bytes (bit-exact with `flact_core::q4`)
    /// - `d_scales_f16_out`: `[rows, cols / group_size]` IEEE FP16 scales
    pub fn flact_gpu_quantize_bf16_to_q4g(
        d_bf16: *const u16,
        rows: i32,
        cols: i32,
        group_size: i32,
        d_q4_out: *mut u8,
        d_scales_f16_out: *mut u16,
        stream: *mut c_void,
    ) -> i32;

    /// Peak-bandwidth row-major BF16-weight x FP32-input GEMV (`batch = 1..=8`, e.g., Layer 45 MTP `eh_proj` `[4096, 8192]`).
    ///
    /// Uses coalesced 128-bit `uint4` BF16 loads (8 weights/lane = 256 weights/warp step) with
    /// XOR-swizzled bank-conflict-free `float4` SMEM (`<= 16 KiB`) when `k % 256 == 0` and 16B-aligned,
    /// and a vectorized `uint4` / exact scalar fallback for any `k >= 1`.
    /// - `d_w_bf16`: `[m, k]` row-major raw `u16` BF16 weights
    /// - `m`: output rows (`>= 1`), `k`: input cols (`>= 1`; fast 128-bit paths for `k % 256 == 0` / `k % 8 == 0`)
    /// - `batch`: `1..=8`
    /// - `d_x_f32`: `[batch, k]` FP32 inputs
    /// - `d_out_f32`: `[batch, m]` FP32 outputs
    pub fn flact_gpu_bf16_gemv_b(
        d_w_bf16: *const u16,
        m: i32,
        k: i32,
        batch: i32,
        d_x_f32: *const f32,
        d_out_f32: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Exact Top-8 Sigmoid No-Aux-Loss Router: selects Top-8 by `sigmoid(x @ router_w^T) + router_bias`
    /// and normalizes unbiased `sigmoid` probabilities to sum to `routed_scaling_factor` (`2.5`).
    ///
    /// - `d_router_w`: `[num_experts, hidden]` FP32 (e.g., `[288, 4096]`)
    /// - `d_router_bias`: `[num_experts]` FP32
    /// - `d_x`: `[batch, hidden]` FP32
    /// - `num_experts`: `>= 8` (288 for GLM-5.3-Flash)
    /// - `hidden`: divisible by 4 (4096)
    /// - `batch`: `1..=8`
    /// - `routed_scaling_factor`: `2.5`
    /// - `d_scratch`: optional `[2 * batch * num_experts]` floats;
    ///   recommended for full 24-SM throughput; `null` uses 1-block fallback (`num_experts <= 1024`)
    /// - `d_top8_ids`: `[batch, 8]` (sorted descending by biased score)
    /// - `d_top8_weights`: `[batch, 8]` (normalized probs summing to `routed_scaling_factor`)
    pub fn flact_gpu_router_top8(
        d_router_w: *const f32,
        d_router_bias: *const f32,
        d_x: *const f32,
        num_experts: i32,
        hidden: i32,
        batch: i32,
        routed_scaling_factor: f32,
        d_scratch: *mut f32,
        d_top8_ids: *mut i32,
        d_top8_weights: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// BF16-weight variant of [`flact_gpu_router_top8`] (`d_router_w_bf16`: `[num_experts, hidden]` raw `u16` BF16 bits, `batch = 1..=8`).
    pub fn flact_gpu_router_top8_bf16(
        d_router_w_bf16: *const u16,
        d_router_bias: *const f32,
        d_x: *const f32,
        num_experts: i32,
        hidden: i32,
        batch: i32,
        scaling_factor: f32,
        d_scratch: *mut f32,
        d_top8_ids: *mut i32,
        d_top8_wts: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// On-GPU exact per-row symmetric `BF16 -> Q8_0 (int8)` quantizer (`cols` divisible by 4,
    /// fast single-pass register-cached path for `cols = 4096`).
    ///
    /// Computes `d_scales_out[r] = max_abs(row r) / 127.0` and `d_q8_out[r, c] = round(w / scale)`.
    /// Compresses `[288, 4096]` router weights from `2.25 MiB` (BF16) to `1.125 MiB` (`-47.25 MiB` across 42 layers).
    pub fn flact_gpu_quantize_bf16_to_q8_rows(
        d_w_bf16: *const u16,
        rows: i32,
        cols: i32,
        d_q8_out: *mut i8,
        d_scales_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Q8_0 Int8 `__dp4a` Top-8 Sigmoid No-Aux-Loss Router (`batch = 1..=8`, `hidden` divisible by 4).
    ///
    /// Consumes already-quantized `d_x_i8` (`[batch, hidden / 4]`) and `d_x_inv_sc` (`[batch]`) directly
    /// with per-row Q8_0 weights (`d_router_q8`: `[num_experts, hidden]`, `d_router_scales`: `[num_experts]`),
    /// then reuses `router_select_top8_kernel` (sigmoid + `d_router_bias` + Top-8 + `routed_scaling` norm).
    pub fn flact_gpu_router_top8_q8(
        d_router_q8: *const i8,
        d_router_scales: *const f32,
        d_router_bias: *const f32,
        d_x_i8: *const i32,
        d_x_inv_sc: *const f32,
        num_experts: i32,
        hidden: i32,
        batch: i32,
        routed_scaling: f32,
        d_scores_scratch: *mut f32,
        d_top8_ids: *mut i32,
        d_top8_wts: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Q8_0 Int8 `__dp4a` Top-K (`1 <= active_k <= 8`) Sigmoid No-Aux-Loss Router (`batch = 1..=8`,
    /// `hidden` divisible by 4).
    ///
    /// Clamps `eff_k = active_k.clamp(1, 8)`, selects the top `eff_k` experts by `sigmoid(dot) + bias`,
    /// normalizes their unbiased `sigmoid` probabilities to sum to `routed_scaling`, and writes
    /// `(id = 0, wt = 0.0)` into trailing slots `[eff_k..8)` so `flact_gpu_moe_indirect_b` skips them.
    /// Bit-identical to [`flact_gpu_router_top8_q8`] when `active_k == 8`.
    pub fn flact_gpu_router_topk_q8(
        d_router_q8: *const i8,
        d_router_scales: *const f32,
        d_router_bias: *const f32,
        d_x_i8: *const i32,
        d_x_inv_sc: *const f32,
        num_experts: i32,
        hidden: i32,
        batch: i32,
        active_k: i32,
        routed_scaling: f32,
        d_scores_scratch: *mut f32,
        d_top8_ids: *mut i32,
        d_top8_wts: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Exact 12-stage FWHT (`H = 4096`, scale `1/64`) + fused symmetric int8 quantization (`1` block of `1024` threads/token).
    ///
    /// - `d_x`: `[batch, 4096]`
    /// - `d_signs_in`: optional `[4096]` Rademacher sign mask (nullable)
    /// - `d_x_i8`: `[batch, 1024]` packed `i8x4` canonical WHT-rotated activations
    /// - `d_x_inv_sc`: `[batch]` (`max_abs / 127.0`)
    pub fn flact_gpu_wht_quant_4096(
        d_x: *const f32,
        d_signs_in: *const f32,
        batch: i32,
        d_x_i8: *mut i32,
        d_x_inv_sc: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Fused sum (`d_vram_y_rot + d_cpu_y_rot`) + exact 12-stage inverse FWHT (`1/64`) * `d_signs_out` + `d_sh_out` -> `d_h_out`.
    ///
    /// Any of `d_vram_y_rot`, `d_cpu_y_rot`, `d_signs_out`, or `d_sh_out` may be null.
    pub fn flact_gpu_inv_wht_add_4096(
        d_vram_y_rot: *const f32,
        d_cpu_y_rot: *const f32,
        d_signs_out: *const f32,
        d_sh_out: *const f32,
        batch: i32,
        d_h_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Scaled variant of [`flact_gpu_inv_wht_add_4096`] that multiplies `d_vram_y_rot[b]` by host
    /// scalar `h_vram_scale[b]` (nullable -> `1.0`) so Adaptive-K / `--max-ssd` renormalization
    /// applies identically to both GPU VRAM and CPU RAM/SSD experts with zero H2D overhead.
    pub fn flact_gpu_inv_wht_add_4096_scaled(
        d_vram_y_rot: *const f32,
        d_cpu_y_rot: *const f32,
        d_signs_out: *const f32,
        d_sh_out: *const f32,
        batch: i32,
        h_vram_scale: *const f32,
        d_h_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Fused 4-stream mean reduction (`0.25 * (s0 + s1 + s2 + s3)`) + final `RMSNorm(4096)`.
    ///
    /// - `d_x4`: `[batch, 16384]`
    /// - `d_final_norm_w`: `[4096]`
    /// - `d_out_normed`: `[batch, 4096]`
    pub fn flact_gpu_reduce_4stream_rmsnorm(
        d_x4: *const f32,
        d_final_norm_w: *const f32,
        batch: i32,
        eps: f32,
        d_out_normed: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Vectorized elementwise addition `d_out[i] = d_a[i] + d_b[i]` (`0 <= i < n`, safe for in-place aliasing).
    pub fn flact_gpu_vec_add_f32(
        d_a: *const f32,
        d_b: *const f32,
        n: i32,
        d_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Deterministic GPU argmax + optional exact softmax probability (`d_out_prob` nullable) over `[batch, vocab_size]`.
    pub fn flact_gpu_argmax_conf_f32(
        d_logits: *const f32,
        vocab_size: i32,
        batch: i32,
        d_out_id: *mut i32,
        d_out_prob: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Exact zero-scratch GPU Top-K (`1 <= k <= 64`) over `[batch, vocab_size]`, sorted descending with smallest-id tie-break.
    pub fn flact_gpu_topk_f32(
        d_logits: *const f32,
        vocab_size: i32,
        batch: i32,
        k: i32,
        d_out_ids: *mut i32,
        d_out_vals: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Race-free Keskar/HuggingFace repetition penalty in-place over `[batch, vocab_size]` (deduplicates `d_seen_ids` automatically).
    pub fn flact_gpu_apply_rep_penalty(
        d_logits: *mut f32,
        vocab_size: i32,
        batch: i32,
        d_seen_ids: *const i32,
        n_seen: i32,
        rep_pen: f32,
        stream: *mut c_void,
    ) -> i32;

    /// Required device workspace bytes for [`flact_gpu_moe_indirect_b`] (`~1.26 MiB`, 256B aligned).
    pub fn flact_gpu_moe_indirect_workspace_bytes() -> usize;

    /// Unified GPU-indirect multi-tier VRAM `Q4 + Q2` MoE (`moe_vram_gpu.cu`, `H=4096, I=2048, E=288, Top-8, batch=1..=8`).
    ///
    /// - `d_vram_q4_ptrs`: nullable `[288]` device pointer table (`NULL` entry if not `VramQ4`)
    /// - `d_vram_q2_ptrs`: nullable `[288]` device pointer table (`NULL` entry if not `VramQ2`)
    /// - `d_top8_ids`: `[batch, 8]` expert IDs
    /// - `d_top8_wts`: `[batch, 8]` router weights
    /// - `d_x_i8`: `[batch, 1024]` canonical WHT-rotated `i8x4` activations
    /// - `d_x_inv_sc`: `[batch]` activation scales
    /// - `batch`: `1..=8`
    /// - `keep_k`: 2D-sparse neuron budget (`0..=2048`, e.g., `717`, `512`, or `2048`)
    /// - `d_workspace`, `workspace_bytes`: reusable device scratch (`>= flact_gpu_moe_indirect_workspace_bytes()`)
    /// - `d_y_rot_out`: `[batch, 4096]` rotated MoE output (zeroed in-kernel!)
    pub fn flact_gpu_moe_indirect_b(
        d_vram_q4_ptrs: *const *const u8,
        d_vram_q2_ptrs: *const *const u8,
        d_top8_ids: *const i32,
        d_top8_wts: *const f32,
        d_x_i8: *const i32,
        d_x_inv_sc: *const f32,
        batch: i32,
        keep_k: i32,
        d_workspace: *mut c_void,
        workspace_bytes: usize,
        d_y_rot_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    // MoE Q4 kernel from `tier4_gpu.cu` (compiled into `libflact_engine_gpu.a`)
    pub fn flact_gpu_run_q4_experts(
        h_ptrs: *const *const u8,
        h_weights: *const f32,
        n_exp: i32,
        batch: i32,
        keep_k: i32,
        d_x_i8: *const i32,
        d_x_inv_sc: *const f32,
        d_gate_silu: *mut f32,
        d_scores: *mut f32,
        d_active_idx: *mut i32,
        d_active_cnt: *mut i32,
        d_coeff_buf: *mut f32,
        d_y_rot: *mut f32,
    ) -> i32;
}
