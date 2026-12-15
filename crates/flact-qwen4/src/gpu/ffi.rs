//! Raw C FFI bindings to `qwen4_gpu.cu` (RTX 4060 SM 8.9 ultra-fast `Qwen4-35B-A3B` kernels).
//!
//! All `d_*` pointers are CUDA device pointers. `stream` is an opaque `cudaStream_t`
//! (`std::ptr::null_mut()` selects the default stream 0; CUDA Graph capture requires a
//! non-null non-blocking stream created via [`qwen4_gpu_stream_create`]).
//!
//! Every function returns `0` on success (`cudaSuccess`), `-1` on invalid arguments,
//! or the non-zero `cudaError_t` code.

use std::ffi::c_void;

// ============================================================================
// Architecture, `.fqe` Binary Layout & Mode Constants
// ============================================================================

pub const QWEN4_HIDDEN: i32 = 2048;
pub const QWEN4_MOE_INTER: i32 = 512;
pub const QWEN4_SH_INTER: i32 = 512;
pub const QWEN4_NUM_EXPERTS: i32 = 256;
pub const QWEN4_TOP_K: i32 = 8;

pub const QWEN4_HC_MULT: i32 = 4;
pub const QWEN4_HC_DIM: i32 = 8192;
pub const QWEN4_HC_LR: i32 = 256;
pub const QWEN4_HC_DOWN_INJECT: i32 = 260;
/// Minimum scratch bytes per token for [`qwen4_gpu_hc_pre_q4`] / [`qwen4_gpu_hc_pre_f32`].
pub const QWEN4_HC_SCRATCH_BYTES_PER_TOK: usize = 45_056;

pub const QWEN4_GDN_K_HEADS: i32 = 16;
pub const QWEN4_GDN_V_HEADS: i32 = 32;
pub const QWEN4_GDN_HEAD_DIM: i32 = 128;
pub const QWEN4_GDN_KEY_DIM: i32 = 2048;
pub const QWEN4_GDN_VAL_DIM: i32 = 4096;
pub const QWEN4_GDN_CONV_DIM: i32 = 8192;
pub const QWEN4_GDN_CONV_K: i32 = 4;

pub const QWEN4_QSA_Q_HEADS: i32 = 16;
pub const QWEN4_QSA_KV_HEADS: i32 = 2;
pub const QWEN4_QSA_HEAD_DIM: i32 = 256;
pub const QWEN4_QSA_ROPE_DIM: i32 = 64;

/// Exact `.fqe` binary offsets & record strides for `H=2048, I=512`.
pub const FQE_HDR_BYTES: usize = 8_192;
pub const FQE_B2_NEURONS_OFF: usize = 270_336;
pub const FQE_B2_STRIDE: usize = 794_624;
pub const FQE_L1_NEURONS_OFF: usize = 139_264;
pub const FQE_L1_STRIDE: usize = 401_408;
pub const FQE_Q4_NEURONS_OFF: usize = 532_480;
pub const FQE_Q4_STRIDE: usize = 1_581_056;

/// Epilogue activation modes for [`qwen4_gpu_q4_gemv_b`].
pub const Q4_ACT_NONE: i32 = 0;
pub const Q4_ACT_SILU: i32 = 1;
pub const Q4_ACT_MUL_GATE: i32 = 2;
pub const Q4_ACT_ADD: i32 = 3;
pub const Q4_ACT_SILU_CLAMPED: i32 = 4;

/// Mode selectors for [`qwen4_gpu_hc_pre_and_post`].
pub const HC_MODE_PRE_Q4: i32 = 0;
pub const HC_MODE_PRE_F32: i32 = 1;
pub const HC_MODE_POST: i32 = 2;

/// Bitflags for [`qwen4_gpu_deltanet_wy_b4`] and [`qwen4_gpu_deltanet_wy_commit`].
pub const GDN_FLAG_GATE_SILU: u32 = 0;
pub const GDN_FLAG_GATE_SIGMOID: u32 = 1 << 0;
pub const GDN_FLAG_QK_TILED: u32 = 0;
pub const GDN_FLAG_QK_INTERLEAVED: u32 = 1 << 1;
pub const GDN_FLAG_A_IS_NEG_EXP: u32 = 0;
pub const GDN_FLAG_A_IS_LOG: u32 = 1 << 2;

/// Output gate layout modes for [`qwen4_gpu_qsa_decode`], [`qwen4_gpu_qsa_decode_bf16`], and
/// [`qwen4_gpu_qsa_decode_quant`].
pub const QSA_GATE_INTERLEAVED: i32 = 0;
pub const QSA_GATE_SEPARATE: i32 = 1;
pub const QSA_GATE_NONE: i32 = 2;

/// Quantized Group-32 QSA KV-cache formats (`head_dim = 256`, `kv_heads = 2`, 8 groups of 32).
pub const QWEN4_KV_FMT_BF16: i32 = 0; // 512 B/head: `uint16_t[256]`
pub const QWEN4_KV_FMT_Q8_0: i32 = 1; // 272 B/head: `int8_t[256]` + `uint16_t[8]` fp16 scales (16B aligned)
pub const QWEN4_KV_FMT_Q4_0: i32 = 2; // 144 B/head: `uint8_t[128]` + `uint16_t[8]` fp16 scales (16B aligned)
pub const QWEN4_KV_HEAD_BYTES_BF16: usize = 512;
pub const QWEN4_KV_HEAD_BYTES_Q8_0: usize = 272;
pub const QWEN4_KV_HEAD_BYTES_Q4_0: usize = 144;

/// Router gating modes for [`qwen4_gpu_router_top8_256`] and [`qwen4_gpu_router_top8_256_bf16`].
pub const ROUTER_MODE_SOFTMAX: i32 = 0;
pub const ROUTER_MODE_SIGMOID: i32 = 1;

extern "C" {
    /// GPU-driven per-expert hot-VRAM indirect MoE (`H=2048, I=512, E=256, Top-8`).
    ///
    /// Executes Gate(512) -> SMEM Top-K(`keep_k`/512) -> Up -> Down inside ONE single
    /// CUDA-Graph-capturable launch with ZERO host-device synchronization.
    /// Dispatches each active expert `(b, k)` transparently across `Q4` (`d_vram_q4_ptrs`),
    /// `Q3` (`d_vram_b2_ptrs` + `d_vram_l1_ptrs`), `Q2` (`d_vram_b2_ptrs` only), or cold
    /// (`d_cold_mask[b * 8 + k] = 1`).
    ///
    /// - `d_top8_ids`: `[batch, 8]` device expert IDs written by router
    /// - `d_top8_wts`: `[batch, 8]` device router weights
    /// - `d_vram_q4_ptrs`: `[256]` device pointer table (nullable)
    /// - `d_vram_b2_ptrs`: `[256]` device pointer table (nullable)
    /// - `d_vram_l1_ptrs`: `[256]` device pointer table (nullable)
    /// - `d_x_i8`: `[batch, 512]` packed int8 WHT-rotated activations
    /// - `d_x_inv_sc`: `[batch]` activation dequant scale (`max_abs / 127.0`)
    /// - `keep_k`: active neurons per expert (`180` = 2D-35%, `512` = dense)
    /// - `batch`: `1..=4`
    /// - `d_y_rot`: `[batch, 2048]` zeroed & accumulated on GPU
    /// - `d_cold_mask`: optional `[batch, 8]` (`1` = cold/NULL in VRAM, `0` = handled on GPU)
    pub fn qwen4_gpu_moe_indirect_b(
        d_top8_ids: *const i32,
        d_top8_wts: *const f32,
        d_vram_q4_ptrs: *const *const u8,
        d_vram_b2_ptrs: *const *const u8,
        d_vram_l1_ptrs: *const *const u8,
        d_x_i8: *const i32,
        d_x_inv_sc: *const f32,
        keep_k: i32,
        batch: i32,
        d_y_rot: *mut f32,
        d_cold_mask: *mut i32,
        stream: *mut c_void,
    ) -> i32;

    /// Required L2-resident scratch bytes for [`qwen4_gpu_moe_fast_b`] (`362,496 B`).
    pub fn qwen4_gpu_moe_fast_scratch_bytes() -> usize;

    /// Accelerated 24-SM Split-CTA (`B=1`) & Unique-Expert Deduplicated (`B=2..4`) Indirect MoE
    /// (`qwen4_moe_fast.cu`). Drop-in CUDA-Graph-capturable upgrade over [`qwen4_gpu_moe_indirect_b`].
    pub fn qwen4_gpu_moe_fast_b(
        d_top8_ids: *const i32,
        d_top8_wts: *const f32,
        d_vram_q4_ptrs: *const *const u8,
        d_vram_b2_ptrs: *const *const u8,
        d_vram_l1_ptrs: *const *const u8,
        d_x_i8: *const i32,
        d_x_inv_sc: *const f32,
        keep_k: i32,
        batch: i32,
        d_scratch: *mut c_void,
        d_y_rot: *mut f32,
        d_cold_mask: *mut i32,
        stream: *mut c_void,
    ) -> i32;

    /// Fused 100% on-GPU 11-stage FWHT (`H=2048`) + Rademacher sign multiply + `1/sqrt(2048)`
    /// + symmetric `int8` quantization (`~3.5 us`, 1 block of 512 threads per token).
    ///
    /// - `d_x`: `[batch, 2048]` FP32
    /// - `d_signs`: optional `[2048]` FP32 (`+1.0` / `-1.0`; null skips sign multiply)
    /// - `d_x_i8`: `[batch, 512]` packed int8
    /// - `d_x_inv_sc`: `[batch]`
    pub fn qwen4_gpu_wht_quant_2048(
        d_x: *const f32,
        d_signs: *const f32,
        batch: i32,
        d_x_i8: *mut i32,
        d_x_inv_sc: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Fused 100% on-GPU 11-stage inverse FWHT (`H=2048`) + sign multiply + optional residual
    /// adds (`d_shared_out` + `d_cpu_cold_y`, `~3.5 us`).
    ///
    /// - `d_y_rot`: `[batch, 2048]` rotated MoE output
    /// - `d_signs_out`: optional `[2048]` FP32 (`+1.0` / `-1.0`; null skips sign multiply)
    /// - `d_shared_out`: optional `[batch, 2048]` unrotated shared expert output (nullable)
    /// - `d_cpu_cold_y`: optional `[batch, 2048]` CPU cold expert sum (nullable)
    /// - `cold_is_rotated`: `0` to add `d_cpu_cold_y` post-inv-WHT, `1` to add pre-inv-WHT
    /// - `d_out`: `[batch, 2048]` (may alias `d_y_rot` or `d_shared_out`)
    pub fn qwen4_gpu_inv_wht_add_2048(
        d_y_rot: *const f32,
        d_signs_out: *const f32,
        d_shared_out: *const f32,
        d_cpu_cold_y: *const f32,
        cold_is_rotated: i32,
        batch: i32,
        d_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Fast warp-reduced RMSNorm (`eps = 1e-6`, in-place safe).
    /// Specialized single-pass `float4` paths for `N = 8192, 2048, 512, 256, 128`.
    pub fn qwen4_gpu_rmsnorm(
        d_x: *const f32,
        d_weight: *const f32,
        n: i32,
        batch: i32,
        eps: f32,
        d_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Grouped RMSNorm across `[batch, groups, dim]` with per-group weights `[groups, dim]`.
    pub fn qwen4_gpu_grouped_rmsnorm(
        d_x: *const f32,
        d_weight: *const f32,
        groups: i32,
        dim: i32,
        batch: i32,
        eps: f32,
        d_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Symmetric per-token `f32 -> packed int8` activation quantization for any `k % 4 == 0`.
    pub fn qwen4_gpu_quant_x_i8(
        d_x: *const f32,
        k: i32,
        batch: i32,
        d_x_i8: *mut i32,
        d_x_inv_sc: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Zero-LUT 3-PRMT `__dp4a` Q4 GEMV (`batch = 1..=4`, `k % 8 == 0`).
    /// Includes a dedicated `K == 2048` register-unrolled fast path (`>= 180-200 GB/s` on RTX 4060).
    pub fn qwen4_gpu_q4_gemv_b(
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

    /// Per-32-element group symmetric `f32 -> packed int8` activation quantization (`k % 32 == 0`).
    /// Writes packed `d_x_i8[batch, k / 4]`, `d_x_g32_sc[batch, k / 32]`, and `d_x_g32_sum[batch, k / 32]`.
    pub fn qwen4_gpu_quant_x_g32(
        d_x: *const f32,
        k: i32,
        batch: i32,
        d_x_i8: *mut i32,
        d_x_g32_sc: *mut f32,
        d_x_g32_sum: *mut i32,
        stream: *mut c_void,
    ) -> i32;

    /// Group-32 (`Q4_G32`) `__dp4a` GEMV (`batch = 1..=4`, `k % 32 == 0`, FP16 group scales).
    /// Specialized fast paths for `K == 2048` and `K == 4096` + general tiled path (`K_TILE = 4096`).
    pub fn qwen4_gpu_q4g32_gemv_b(
        d_w_q4: *const u8,
        d_w_scales_f16: *const u16,
        m: i32,
        k: i32,
        batch: i32,
        d_x_i8: *const i32,
        d_x_g32_sc: *const f32,
        d_x_g32_sum: *const i32,
        d_out: *mut f32,
        act_mode: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Zero-VRAM-duplication indexed `Q4_G32` GEMV (`K = 2048`, `B = 1`) evaluating only the
    /// `k_rows` rows listed in `d_row_ids` directly from the full 248k `output.weight` matrix.
    pub fn qwen4_gpu_q4g32_gemv_indexed_b1(
        d_w_q4: *const u8,
        d_w_scales_f16: *const u16,
        d_row_ids: *const u32,
        k_rows: i32,
        d_x_i8: *const i32,
        d_x_g32_sc: *const f32,
        d_x_g32_sum: *const i32,
        d_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Fused single-launch DeltaNet `qkv_gate` (`M = 12288 = 8192 qkv + 4096 z`, `K = 2048`, `Q4_G32`).
    /// Bit-exact with two calls to [`qwen4_gpu_q4g32_gemv_b`] (`rows 0..8192 -> d_out_qkv`, `8192..12288 -> d_out_z`).
    pub fn qwen4_gpu_qkv_gate_split_q4g32_b(
        d_w_q4: *const u8,
        d_w_scales_f16: *const u16,
        batch: i32,
        d_x_i8: *const i32,
        d_x_g32_sc: *const f32,
        d_x_g32_sum: *const i32,
        d_out_qkv: *mut f32,
        d_out_z: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Group-32 (`Q8_G32`) zero-unpack `__dp4a` GEMV (`batch = 1..=4`, `k % 32 == 0`, FP16 group scales).
    /// Specialized fast paths for `K == 2048` and `K == 4096` + general tiled path (`K_TILE = 4096`).
    pub fn qwen4_gpu_q8g32_gemv_b(
        d_w_q8: *const u8,
        d_w_scales_f16: *const u16,
        m: i32,
        k: i32,
        batch: i32,
        d_x_i8: *const i32,
        d_x_g32_sc: *const f32,
        d_out: *mut f32,
        act_mode: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Fused 4-stream Hyper-Connection Pre-Mix (`Q4` weights, `< 15 us` on RTX 4060):
    /// `hc_norm(4 x 2048)` -> `hc_down_inject(8192 -> 260|256) * 0.25` -> `silu(lo)`
    /// -> `hc_up(256 -> 8192)` -> `mean_s(xn[s] * sigmoid(gate[s]))`.
    ///
    /// Pass `d_inject_out == null` for final `hc_head` (`256` rows).
    /// `d_scratch` must have at least `batch * QWEN4_HC_SCRATCH_BYTES_PER_TOK` bytes.
    pub fn qwen4_gpu_hc_pre_q4(
        d_x: *const f32,
        d_w_norm: *const f32,
        d_w_down_q4: *const u8,
        d_w_down_scales: *const f32,
        d_w_up_q4: *const u8,
        d_w_up_scales: *const f32,
        batch: i32,
        eps: f32,
        d_scratch: *mut c_void,
        d_mixed_out: *mut f32,
        d_inject_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Group-32 (`Q4_G32`) variant of [`qwen4_gpu_hc_pre_q4`] with FP16 per-32-element scales.
    /// Uses the exact same `batch * QWEN4_HC_SCRATCH_BYTES_PER_TOK` scratch buffer (`44,032 <= 45,056 B/tok`).
    pub fn qwen4_gpu_hc_pre_q4g32(
        d_x: *const f32,
        d_w_norm: *const f32,
        d_w_down_q4: *const u8,
        d_w_down_scales_f16: *const u16,
        d_w_up_q4: *const u8,
        d_w_up_scales_f16: *const u16,
        batch: i32,
        eps: f32,
        d_scratch: *mut c_void,
        d_mixed_out: *mut f32,
        d_inject_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Exact FP32 variant of [`qwen4_gpu_hc_pre_q4`].
    pub fn qwen4_gpu_hc_pre_f32(
        d_x: *const f32,
        d_w_norm: *const f32,
        d_w_down_f32: *const f32,
        d_w_up_f32: *const f32,
        batch: i32,
        eps: f32,
        d_scratch: *mut c_void,
        d_mixed_out: *mut f32,
        d_inject_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Fused 4-stream Hyper-Connection Post-Combine (`< 2 us`, in-place safe):
    /// `x_next[b, s, d] = residual[b, s, d] + (2 * sigmoid(inject[b, s])) * block_out[b, d]`.
    pub fn qwen4_gpu_hc_post(
        d_residual: *const f32,
        d_block_out: *const f32,
        d_inject: *const f32,
        batch: i32,
        d_x_next: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Unified 4-stream Hyper-Connection dispatcher (`HC_MODE_PRE_Q4`, `HC_MODE_PRE_F32`, `HC_MODE_POST`).
    pub fn qwen4_gpu_hc_pre_and_post(
        mode: i32,
        d_x: *const f32,
        d_w_norm: *const f32,
        d_w_down: *const c_void,
        d_w_down_scales: *const f32,
        d_w_up: *const c_void,
        d_w_up_scales: *const f32,
        d_block_out: *const f32,
        batch: i32,
        eps: f32,
        d_scratch: *mut c_void,
        d_mixed_or_x_next: *mut f32,
        d_inject_inout: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Exact `Qwen4` Gated DeltaNet (`32` V-heads x `128`, `16` Q/K groups tiled 2x):
    /// causal `conv1d(k=4)` + SiLU on `8192 = q(2048)+k(2048)+v(4096)` + Q/K L2 norm +
    /// fast `B=1` step OR exact `B<=4` Zero-Clone WY verify + fused `ssm_norm(128) * {silu|sigmoid}(z)`.
    ///
    /// - `accept_count`: `-1` for verify-only (writes `d_wy_*`, leaves `d_s_state` & `d_conv_hist` untouched),
    ///   or `0..=batch` for immediate commit (`0` = O(1) rollback).
    /// - `d_qkv_scratch`: `[batch, 8192]` reusable workspace (`128 KB` max for `B=4`).
    pub fn qwen4_gpu_deltanet_wy_b4(
        d_raw_qkv: *const f32,
        d_alpha_raw: *const f32,
        d_beta_raw: *const f32,
        d_z_gate: *const f32,
        d_conv_w: *const f32,
        d_ssm_a: *const f32,
        d_dt_bias: *const f32,
        d_ssm_norm: *const f32,
        rms_eps: f32,
        batch: i32,
        accept_count: i32,
        flags: u32,
        d_s_state: *mut f32,
        d_conv_hist: *mut f32,
        d_qkv_scratch: *mut f32,
        d_wy_k: *mut f32,
        d_wy_cum_g: *mut f32,
        d_wy_deltas: *mut f32,
        d_y_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Deferred WY state + conv history commit for speculative decoding (`accept_count in 0..=4`).
    /// When `accept_count == 0`, returns `0` immediately with zero GPU work (O(1) rollback).
    pub fn qwen4_gpu_deltanet_wy_commit(
        d_raw_qkv: *const f32,
        d_wy_k: *const f32,
        d_wy_cum_g: *const f32,
        d_wy_deltas: *const f32,
        accept_count: i32,
        flags: u32,
        d_s_state: *mut f32,
        d_conv_hist: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Qwen Sparse Attention decode (`16` Q / `2` KV heads, `head_dim=256`, RoPE `64`,
    /// Q/K RMSNorm `256`, FP32 KV cache append + online FlashDecoding + `sigmoid(q_gate)`).
    ///
    /// Pass non-null device pointers `d_pos` (`[batch]`) and `d_seq_len` (`[1]`) so the
    /// exact same captured CUDA Graph replays across decode steps with zero re-capture!
    pub fn qwen4_gpu_qsa_decode(
        d_q: *const f32,
        d_q_gate: *const f32,
        d_k_new: *const f32,
        d_v_new: *const f32,
        d_q_norm: *const f32,
        d_k_norm: *const f32,
        d_k_cache: *mut f32,
        d_v_cache: *mut f32,
        d_active_pos: *const i32,
        d_pos: *const i32,
        d_seq_len: *const i32,
        start_pos: i32,
        seq_len: i32,
        n_active: i32,
        batch: i32,
        rope_dim: i32,
        rope_theta: f32,
        rms_eps: f32,
        q_gate_mode: i32,
        d_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// BF16 KV-cache variant of [`qwen4_gpu_qsa_decode`] (halves KV VRAM & bandwidth).
    pub fn qwen4_gpu_qsa_decode_bf16(
        d_q: *const f32,
        d_q_gate: *const f32,
        d_k_new: *const f32,
        d_v_new: *const f32,
        d_q_norm: *const f32,
        d_k_norm: *const f32,
        d_k_cache_bf16: *mut u16,
        d_v_cache_bf16: *mut u16,
        d_active_pos: *const i32,
        d_pos: *const i32,
        d_seq_len: *const i32,
        start_pos: i32,
        seq_len: i32,
        n_active: i32,
        batch: i32,
        rope_dim: i32,
        rope_theta: f32,
        rms_eps: f32,
        q_gate_mode: i32,
        d_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Quantized Group-32 KV-cache variant of [`qwen4_gpu_qsa_decode`] supporting ANY
    /// `(k_fmt, v_fmt)` in `{QWEN4_KV_FMT_BF16, QWEN4_KV_FMT_Q8_0, QWEN4_KV_FMT_Q4_0}`
    /// (including `Q8_0`, `K8V4`, `Q4_0`, `BF16`), optional sliding-window ring buffer
    /// (`kv_ring_cap > 0`), and 24-SM GQA-8 Split-K FlashDecoding for long contexts.
    pub fn qwen4_gpu_qsa_decode_quant(
        d_q: *const f32,
        d_q_gate: *const f32,
        d_k_new: *const f32,
        d_v_new: *const f32,
        d_q_norm: *const f32,
        d_k_norm: *const f32,
        d_k_cache: *mut c_void,
        d_v_cache: *mut c_void,
        k_fmt: i32,
        v_fmt: i32,
        kv_ring_cap: i32,
        d_active_pos: *const i32,
        d_pos: *const i32,
        d_seq_len: *const i32,
        start_pos: i32,
        seq_len: i32,
        n_active: i32,
        batch: i32,
        rope_dim: i32,
        rope_theta: f32,
        rms_eps: f32,
        q_gate_mode: i32,
        d_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Fused `2048 -> 512 -> 2048` Q4 Shared Expert (`silu` + optional `sigmoid(shexp_gate)` scaling, `< 12 us`).
    ///
    /// - `d_shexp_gate_w`: optional `[2048]` FP32 (`ffn_gate_inp_shexp`; null disables scalar sigmoid gate)
    /// - `d_x_f32`: optional `[batch, 2048]` FP32 (used for exact gate dot; falls back to `d_x_i8` if null)
    /// - `d_hid_f32`: `[batch, 512]` scratch (`8 KB` max for `B=4`)
    pub fn qwen4_gpu_shared_expert_q4(
        d_gate_q4: *const u8,
        d_gate_scales: *const f32,
        d_up_q4: *const u8,
        d_up_scales: *const f32,
        d_down_q4: *const u8,
        d_down_scales: *const f32,
        d_shexp_gate_w: *const f32,
        d_x_f32: *const f32,
        d_x_i8: *const i32,
        d_x_inv_sc: *const f32,
        batch: i32,
        d_hid_f32: *mut f32,
        d_out: *mut f32,
        add_to_out: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Group-32 (`Q8_G32`) fused `2048 -> 512 -> 2048` Shared Expert (`silu` + optional `sigmoid(shexp_gate)`).
    pub fn qwen4_gpu_shared_expert_q8g32(
        d_gate_q8: *const u8,
        d_gate_scales_f16: *const u16,
        d_up_q8: *const u8,
        d_up_scales_f16: *const u16,
        d_down_q8: *const u8,
        d_down_scales_f16: *const u16,
        d_shexp_gate_w: *const f32,
        d_x_f32: *const f32,
        d_x_i8: *const i32,
        d_x_g32_sc: *const f32,
        batch: i32,
        d_hid_f32: *mut f32,
        d_out: *mut f32,
        add_to_out: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Fast Softmax / Sigmoid Top-8 Router over `256` experts (`H=2048`, `B=1..=4`, `< 12 us`).
    ///
    /// - `d_router_w`: `[256, 2048]` FP32
    /// - `d_router_bias`: optional `[256]` FP32 (nullable)
    /// - `d_scratch`: optional `[batch, 256]` FP32 (`4 KB` for `B=4`) for 24-SM fast path; null uses 1-blk fallback
    /// - `d_top8_ids`: `[batch, 8]` written directly in VRAM
    /// - `d_top8_wts`: `[batch, 8]` written directly in VRAM
    pub fn qwen4_gpu_router_top8_256(
        d_router_w: *const f32,
        d_router_bias: *const f32,
        d_x: *const f32,
        batch: i32,
        use_sigmoid: i32,
        norm_topk: i32,
        routed_scaling_factor: f32,
        d_scratch: *mut f32,
        d_top8_ids: *mut i32,
        d_top8_wts: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// BF16 weights variant of [`qwen4_gpu_router_top8_256`] (`1 MiB` -> `~5.5 us`).
    pub fn qwen4_gpu_router_top8_256_bf16(
        d_router_w_bf16: *const u16,
        d_router_bias: *const f32,
        d_x: *const f32,
        batch: i32,
        use_sigmoid: i32,
        norm_topk: i32,
        routed_scaling_factor: f32,
        d_scratch: *mut f32,
        d_top8_ids: *mut i32,
        d_top8_wts: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    // ========================================================================
    // Live Inference Auxiliary Kernels (`qwen4_live_ops.cu`)
    // ========================================================================

    /// Replicate `d_embd[batch, 2048]` 4x into 4-stream `d_x4[batch, 8192]`.
    pub fn qwen4_gpu_embed_init_x4(
        d_embd: *const f32,
        batch: i32,
        d_x4: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Exact DeltaNet `ssm_beta_alpha` FP32 GEMV (`[64, 2048]` -> `beta[batch, 32]` & `alpha[batch, 32]`).
    pub fn qwen4_gpu_beta_alpha_f32_b(
        d_w_f32: *const f32,
        d_x: *const f32,
        batch: i32,
        d_beta_raw: *mut f32,
        d_alpha_raw: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Scratch bytes required by [`qwen4_gpu_ple_block_b`] (`299,008 B`).
    pub fn qwen4_gpu_ple_scratch_bytes() -> usize;

    /// Exact `blk.1` Engram PLE block (`qwen4exp.cpp` lines 1738-1823).
    pub fn qwen4_gpu_ple_block_b(
        d_ple_emb: *const f32,
        d_ple_key_bf16: *const u16,
        d_ple_val_bf16: *const u16,
        d_norm_key: *const f32,
        d_norm_query: *const f32,
        d_norm_conv: *const f32,
        d_conv_w: *const f32,
        batch: i32,
        accept_count: i32,
        eps: f32,
        d_conv_hist: *mut f32,
        d_scratch: *mut c_void,
        d_ple_norm_out: *mut f32,
        d_x4_inout: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Deferred speculative commit for `blk.1` PLE dilated conv history (`accept_count in 0..=4`).
    pub fn qwen4_gpu_ple_commit_hist(
        d_ple_norm_out: *const f32,
        accept_count: i32,
        d_conv_hist: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Exact Layer 40 MTP `nextn.eh_proj` (`global 8192 hnorm` + `2048 enorm` -> `[2048, 4096]` Q4).
    pub fn qwen4_gpu_mtp_eh_proj_b(
        d_tok_embd: *const f32,
        d_h_x4: *const f32,
        d_enorm: *const f32,
        d_hnorm: *const f32,
        d_eh_q4: *const u8,
        d_eh_scales: *const f32,
        batch: i32,
        eps: f32,
        d_scratch: *mut c_void,
        d_x4_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Group-32 (`Q4_G32`) variant of [`qwen4_gpu_mtp_eh_proj_b`] with FP16 per-32-element scales.
    /// Uses the exact same `batch * 32768 B` scratch buffer (`batch * 20480 <= batch * 32768`).
    pub fn qwen4_gpu_mtp_eh_proj_q4g32_b(
        d_tok_embd: *const f32,
        d_h_x4: *const f32,
        d_enorm: *const f32,
        d_hnorm: *const f32,
        d_eh_q4: *const u8,
        d_eh_scales_f16: *const u16,
        batch: i32,
        eps: f32,
        d_scratch: *mut c_void,
        d_x4_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Fast deterministic GPU argmax over `[batch, vocab]` FP32 logits (`24.5 us` @ 248k).
    pub fn qwen4_gpu_argmax_f32(
        d_logits: *const f32,
        vocab: i32,
        batch: i32,
        d_out_ids: *mut i32,
        stream: *mut c_void,
    ) -> i32;

    /// Single-read deterministic GPU argmax + exact softmax confidence `p(argmax) = 1 / sum exp(x - max)`
    /// over `[batch, vocab]` FP32 logits (`batch = 1..=4`).
    pub fn qwen4_gpu_argmax_conf_f32(
        d_logits: *const f32,
        vocab: i32,
        batch: i32,
        d_out_ids: *mut i32,
        d_out_probs: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Exact 2-stage deterministic GPU Top-K (`1 <= k <= 64`, `batch = 1..=4`, smallest-ID tie-break)
    /// over `[batch, vocab]` FP32 logits, writing descending `(d_out_ids, d_out_vals)` `[batch, k]`.
    pub fn qwen4_gpu_topk_f32(
        d_logits: *const f32,
        vocab: i32,
        batch: i32,
        k: i32,
        d_out_ids: *mut i32,
        d_out_vals: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    // ========================================================================
    // Full CUDA Graph Lifecycle & Runtime Stream/Memory Wrappers
    // ========================================================================

    /// Begin thread-local CUDA stream capture on a non-null non-blocking stream.
    pub fn qwen4_gpu_graph_begin_capture(stream: *mut c_void) -> i32;

    /// End stream capture, instantiate `cudaGraphExec_t` via `cudaGraphInstantiateWithFlags`,
    /// destroy the intermediate `cudaGraph_t`, and return the executable graph handle.
    pub fn qwen4_gpu_graph_end_and_instantiate(
        stream: *mut c_void,
        out_graph_exec: *mut *mut c_void,
    ) -> i32;

    /// Pre-upload an instantiated `cudaGraphExec_t` to the GPU ahead of first launch.
    pub fn qwen4_gpu_graph_upload(graph_exec: *mut c_void, stream: *mut c_void) -> i32;

    /// Launch an instantiated `cudaGraphExec_t` on `stream` (replays all ~480 kernels in 1 CPU call).
    pub fn qwen4_gpu_graph_launch(graph_exec: *mut c_void, stream: *mut c_void) -> i32;

    /// Destroy an instantiated `cudaGraphExec_t` (no-op if null).
    pub fn qwen4_gpu_graph_destroy(graph_exec: *mut c_void) -> i32;

    /// Create a non-blocking `cudaStream_t` (`cudaStreamNonBlocking`, CUDA-Graph-ready).
    pub fn qwen4_gpu_stream_create(out_stream: *mut *mut c_void) -> i32;
    pub fn qwen4_gpu_stream_destroy(stream: *mut c_void) -> i32;
    pub fn qwen4_gpu_stream_sync(stream: *mut c_void) -> i32;

    pub fn qwen4_gpu_malloc(out_ptr: *mut *mut c_void, bytes: usize) -> i32;
    pub fn qwen4_gpu_free(ptr: *mut c_void) -> i32;
    pub fn qwen4_gpu_memcpy_h2d_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    pub fn qwen4_gpu_memcpy_d2h_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    pub fn qwen4_gpu_memcpy_d2d_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    pub fn qwen4_gpu_memset_async(
        dst: *mut c_void,
        val: i32,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    pub fn qwen4_gpu_mem_info(free_bytes: *mut usize, total_bytes: *mut usize) -> i32;

    pub fn qwen4_gpu_host_alloc_pinned(out_ptr: *mut *mut c_void, bytes: usize) -> i32;
    pub fn qwen4_gpu_host_free_pinned(ptr: *mut c_void) -> i32;
    pub fn qwen4_gpu_event_create(out_event: *mut *mut c_void) -> i32;
    pub fn qwen4_gpu_event_destroy(event: *mut c_void) -> i32;
    pub fn qwen4_gpu_event_record(event: *mut c_void, stream: *mut c_void) -> i32;
    pub fn qwen4_gpu_stream_wait_event(stream: *mut c_void, event: *mut c_void) -> i32;
    pub fn qwen4_gpu_event_sync(event: *mut c_void) -> i32;

    // ========================================================================
    // Chunked Tensor Core + Double-Buffered PCIe Prefill (`qwen4_prefill.cu`)
    // ========================================================================

    pub fn qwen4_pf_cublas_create(out_handle: *mut *mut c_void) -> i32;
    pub fn qwen4_pf_cublas_destroy(handle: *mut c_void) -> i32;
    pub fn qwen4_pf_cublas_set_stream(handle: *mut c_void, stream: *mut c_void) -> i32;

    pub fn qwen4_pf_f32_to_fp16(
        d_in: *const f32,
        n: usize,
        d_out_fp16: *mut u16,
        stream: *mut c_void,
    ) -> i32;
    pub fn qwen4_pf_f32_to_bf16(
        d_in: *const f32,
        n: usize,
        d_out_bf16: *mut u16,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_q4_gemm(
        cublas_handle: *mut c_void,
        d_w_q4: *const u8,
        d_w_scales: *const f32,
        m: i32,
        k: i32,
        t: i32,
        d_x_fp16: *const u16,
        d_w_fp16_tile: *mut u16,
        tile_rows: i32,
        d_out_f32: *mut f32,
        ld_out: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_q4g32_gemm(
        cublas_handle: *mut c_void,
        d_w_q4: *const u8,
        d_w_scales_fp16: *const u16,
        m: i32,
        k: i32,
        t: i32,
        d_x_fp16: *const u16,
        d_w_fp16_tile: *mut u16,
        tile_rows: i32,
        d_out_f32: *mut f32,
        ld_out: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_q8g32_gemm(
        cublas_handle: *mut c_void,
        d_w_q8: *const i8,
        d_w_scales_fp16: *const u16,
        m: i32,
        k: i32,
        t: i32,
        d_x_fp16: *const u16,
        d_w_fp16_tile: *mut u16,
        tile_rows: i32,
        d_out_f32: *mut f32,
        ld_out: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_beta_alpha_f32(
        d_w_f32: *const f32,
        d_x_f32: *const f32,
        t: i32,
        d_beta_raw: *mut f32,
        d_alpha_raw: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_hc_pre_q4(
        cublas_handle: *mut c_void,
        d_x4: *const f32,
        d_w_norm: *const f32,
        d_w_down_q4: *const u8,
        d_w_down_sc: *const f32,
        d_w_up_q4: *const u8,
        d_w_up_sc: *const f32,
        t: i32,
        eps: f32,
        d_xn_f32: *mut f32,
        d_xn_fp16: *mut u16,
        d_lo_f32: *mut f32,
        d_lo_fp16: *mut u16,
        d_gate_f32: *mut f32,
        d_w_fp16_tile: *mut u16,
        d_mixed_out: *mut f32,
        d_inject_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_hc_pre_q4g32(
        cublas_handle: *mut c_void,
        d_x4: *const f32,
        d_w_norm: *const f32,
        d_w_down_q4: *const u8,
        d_w_down_sc_fp16: *const u16,
        d_w_up_q4: *const u8,
        d_w_up_sc_fp16: *const u16,
        t: i32,
        eps: f32,
        d_xn_f32: *mut f32,
        d_xn_fp16: *mut u16,
        d_lo_f32: *mut f32,
        d_lo_fp16: *mut u16,
        d_gate_f32: *mut f32,
        d_w_fp16_tile: *mut u16,
        d_mixed_out: *mut f32,
        d_inject_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_hc_post(
        d_x4_inout: *mut f32,
        d_block_out: *const f32,
        d_inject: *const f32,
        t: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_deltanet_chunked(
        d_raw_qkv: *const f32,
        d_alpha_raw: *const f32,
        d_beta_raw: *const f32,
        d_z_gate: *const f32,
        d_conv_w: *const f32,
        d_ssm_a: *const f32,
        d_dt_bias: *const f32,
        d_ssm_norm: *const f32,
        t: i32,
        rms_eps: f32,
        d_s_state: *mut f32,
        d_conv_hist: *mut f32,
        d_qkv_conv_scr: *mut f32,
        d_y_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_qsa_prefill_bf16(
        d_q_full: *const f32,
        d_k_new: *const f32,
        d_v_new: *const f32,
        d_q_norm: *const f32,
        d_k_norm: *const f32,
        d_k_cache_bf16: *mut u16,
        d_v_cache_bf16: *mut u16,
        start_pos: i32,
        t: i32,
        rope_dim: i32,
        rope_theta: f32,
        rms_eps: f32,
        d_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_qsa_flash_attn_quant(
        d_q_full: *const f32,
        d_k_new: *const f32,
        d_v_new: *const f32,
        d_q_norm: *const f32,
        d_k_norm: *const f32,
        d_k_cache: *mut c_void,
        d_v_cache: *mut c_void,
        k_fmt: i32,
        v_fmt: i32,
        start_pos: i32,
        t: i32,
        rope_dim: i32,
        rope_theta: f32,
        rms_eps: f32,
        d_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_qsa_prefill_quant(
        d_q_full: *const f32,
        d_k_new: *const f32,
        d_v_new: *const f32,
        d_q_norm: *const f32,
        d_k_norm: *const f32,
        d_k_cache: *mut c_void,
        d_v_cache: *mut c_void,
        k_fmt: i32,
        v_fmt: i32,
        start_pos: i32,
        t: i32,
        rope_dim: i32,
        rope_theta: f32,
        rms_eps: f32,
        d_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_qsa_kv_append_only_bf16(
        d_k_new: *const f32,
        d_v_new: *const f32,
        d_k_norm: *const f32,
        start_pos: i32,
        t: i32,
        rope_dim: i32,
        rope_theta: f32,
        rms_eps: f32,
        d_k_cache_bf16: *mut u16,
        d_v_cache_bf16: *mut u16,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_qsa_kv_append_only_quant(
        d_k_new: *const f32,
        d_v_new: *const f32,
        d_k_norm: *const f32,
        start_pos: i32,
        t: i32,
        rope_dim: i32,
        rope_theta: f32,
        rms_eps: f32,
        d_k_cache: *mut c_void,
        d_v_cache: *mut c_void,
        k_fmt: i32,
        v_fmt: i32,
        kv_ring_cap: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_ple_block(
        cublas_handle: *mut c_void,
        d_ple_emb: *const f32,
        d_ple_key_bf16: *const u16,
        d_ple_val_bf16: *const u16,
        d_norm_key: *const f32,
        d_norm_query: *const f32,
        d_norm_conv: *const f32,
        d_conv_w: *const f32,
        t: i32,
        eps: f32,
        d_conv_hist: *mut f32,
        d_emb_bf16_scr: *mut u16,
        d_key_scr: *mut f32,
        d_val_scr: *mut f32,
        d_gated_scr: *mut f32,
        d_norm_scr: *mut f32,
        d_x4_inout: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_shared_expert_q4(
        cublas_handle: *mut c_void,
        d_gate_q4: *const u8,
        d_gate_sc: *const f32,
        d_up_q4: *const u8,
        d_up_sc: *const f32,
        d_down_q4: *const u8,
        d_down_sc: *const f32,
        d_shexp_gate_w: *const f32,
        d_x_f32: *const f32,
        d_x_fp16: *const u16,
        t: i32,
        d_w_fp16_tile: *mut u16,
        d_gate_scr: *mut f32,
        d_up_scr: *mut f32,
        d_hid_fp16_scr: *mut u16,
        d_out_f32: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_shared_expert_q8g32(
        cublas_handle: *mut c_void,
        d_gate_q8: *const i8,
        d_gate_sc_fp16: *const u16,
        d_up_q8: *const i8,
        d_up_sc_fp16: *const u16,
        d_down_q8: *const i8,
        d_down_sc_fp16: *const u16,
        d_shexp_gate_w: *const f32,
        d_x_f32: *const f32,
        d_x_fp16: *const u16,
        t: i32,
        d_w_fp16_tile: *mut u16,
        d_gate_scr: *mut f32,
        d_up_scr: *mut f32,
        d_hid_fp16_scr: *mut u16,
        d_out_f32: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_router_top8_bf16(
        cublas_handle: *mut c_void,
        d_router_bf16: *const u16,
        d_x_f32: *const f32,
        d_x_bf16_scr: *mut u16,
        d_scores_scr: *mut f32,
        t: i32,
        d_top8_ids: *mut i32,
        d_top8_wts: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_wht_2048_to_fp16(
        d_x_f32: *const f32,
        d_signs_in: *const f32,
        t: i32,
        d_x_rot_fp16: *mut u16,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_inv_wht_add_2048(
        d_y_rot_f32: *const f32,
        d_signs_out: *const f32,
        d_shared_out: *const f32,
        t: i32,
        d_out_f32: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_moe_run_expert(
        cublas_handle: *mut c_void,
        tier: i32,
        d_q4_or_b2: *const u8,
        d_l1_opt: *const u8,
        d_x_rot_fp16: *const u16,
        d_tok_ids: *const i32,
        d_tok_wts: *const f32,
        cnt: i32,
        d_w_fp16_buf: *mut u16,
        d_x_gather_fp16: *mut u16,
        d_gate_f32: *mut f32,
        d_up_f32: *mut f32,
        d_hid_fp16: *mut u16,
        d_y_e_f32: *mut f32,
        d_y_rot_f32: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_embed_init_x4(
        d_embd: *const f32,
        t: i32,
        d_x4: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn qwen4_pf_mtp_eh_norm_fp16(
        d_tok_embd: *const f32,
        d_h_x4: *const f32,
        d_enorm: *const f32,
        d_hnorm: *const f32,
        t: i32,
        eps: f32,
        d_eh_in_fp16: *mut u16,
        stream: *mut c_void,
    ) -> i32;
}
