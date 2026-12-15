//! Native `GLM-5.3-Flash` Multi-Token Prediction (Layer 45) + Cache-Aware Lossless Speculative Decoding!
//!
//! Verified directly from `/mnt/flact/models/GLM-5.3-Flash/{config.json, model.safetensors.index.json}`:
//!   - **Layer 45 (`model.language_model.layers.45.*`)**: `1,760` tensors across shards 1 & 2 (`num_nextn_predict_layers = 1`):
//!     * **Single-Stream (NO mHC!)**: Unlike Layers 0..44 (4-stream mHC), Layer 45 operates on a single `[4096]` stream.
//!     * **MTP Input Fusion**:
//!       - `layers.45.enorm.weight` (`BF16 [4096]`): RMSNorm on candidate token embedding `e`
//!       - `layers.45.hnorm.weight` (`BF16 [4096]`): RMSNorm on previous hidden state `h`
//!       - `layers.45.eh_proj.weight` (`BF16 [4096, 8192]`): linear projection of `concat(enorm(e), hnorm(h))` -> `[4096]`
//!     * **Attention (`deepseek_sparse_attention` — NoPE Sparse MLA, NOT KDA!)**:
//!       - `layers.45.input_layernorm.weight` (`BF16 [4096]`)
//!       - `layers.45.self_attn.{q_a_proj, q_a_layernorm, q_b_proj, kv_a_proj_with_mqa, kv_a_layernorm, kv_b_proj, o_proj}`
//!       - Lightning Indexer (`32` heads x `128`, `topk = 2048`, `index_share_for_mtp_iteration = true`):
//!         `wq_b` `[4096, 1536]`, `wk` `[128, 4096]`, `k_norm.{weight,bias}` `[128]`, `weights_proj` `[32, 4096]`,
//!         `index_kpool_compress_ape` `[4, 128]`, `index_kpool_compress_gate` `[128, 4096]`
//!     * **MoE FFN (`288` routed experts + `1` shared expert, `top_k = 8`, `moe_intermediate_size = 2048`)**:
//!       - `layers.45.post_attention_layernorm.weight` (`BF16 [4096]`)
//!       - `layers.45.mlp.gate.{weight, e_score_correction_bias}` (`sigmoid` + `noaux_tc`, `routed_scaling_factor = 2.5`)
//!       - `layers.45.mlp.shared_experts.{gate_proj, up_proj, down_proj}` (`FP8` block-128, `swiglu_limit = 10.0`)
//!       - `layers.45.mlp.experts.{0..287}.{gate_proj, up_proj, down_proj}` (`1,728` tensors, `FP8` block-128)
//!     * **Shared Output Head**:
//!       - `layers.45.shared_head.norm.weight` (`BF16 [4096]`) -> shared top-level `lm_head.weight` (`[154880, 4096]`)
//!
//!   - **Main Target Model Hybrid Layout (`45` layers = `34` KDA + `11` NoPE Sparse MLA)**:
//!     * 34 KDA linear-attention layers: `[0,1,2, 4,5,6, 8,9,10, ..., 40,41,42, 44]`
//!     * 11 Sparse MLA layers: `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43]`
//!     * Atomic rollback commits ONLY `accept_count in 0..=B` steps across ALL 34 KDA states (via zero-clone WY rollback),
//!       ALL 11 Sparse MLA caches (`MlaKvCache::truncate`), AND Layer 45's own MTP `MlaKvCache`!
//!
//!   - **Lossless Cache-Aware Speculative Decoding**:
//!     * Draft logits/probabilities are gently steered toward candidate tokens whose predicted Layer 0..44 experts hit
//!       the 124-expert RAM+VRAM cache (`cache_bonus_lambda`).
//!     * Modified rejection sampling (`accept if u < min(1, p_target(x) / q_steered(x))`, residual resample
//!       `norm(max(0, p_target - q_steered))`) guarantees **100% mathematically identical target distribution `P`**
//!       regardless of `cache_bonus_lambda`!

use crate::coding_profile::CodingAllocationSummary;
use crate::kda::{KdaState, KdaWeights};
use crate::mhc::{rms_norm, HIDDEN};
use crate::mla::{
    MlaKvCache, MlaWeights, MLA_HEADS, MLA_HEAD_DIM, MLA_HIDDEN, MLA_IDX_DIM, MLA_IDX_HEADS,
    MLA_IDX_TOPK, MLA_KV_LORA, MLA_Q_LORA,
};
use flact_core::safetensors::ShardedModel;
use flact_core::wht::Rng;

// ============================================================================
// Verified GLM-5.3-Flash Hybrid + Layer 45 MTP Architecture Constants
// ============================================================================

pub const GLM5_NUM_LAYERS: usize = 45;
pub const GLM5_NUM_KDA_LAYERS: usize = 34;
pub const GLM5_NUM_MLA_LAYERS: usize = 11;
pub const GLM5_MTP_LAYER: usize = 45;

pub const MTP_HIDDEN: usize = HIDDEN; // 4096
pub const MTP_MOE_INTER: usize = 2048;
pub const MTP_NUM_EXPERTS: usize = 288;
pub const MTP_TOP_K: usize = 8;
pub const MTP_ROUTED_SCALING: f32 = 2.5;
pub const MTP_SWIGLU_LIMIT: f32 = 10.0;
pub const MTP_RMS_EPS: f32 = 1e-5;
pub const MTP_INDEX_KPOOL: usize = 4;
pub const MTP_INDEX_SHARE_FOR_ITERATION: bool = true;
pub const DEFAULT_CACHED_EXPERTS_PER_LAYER: usize = 124;

/// Exact 34 KDA linear-attention layer indices in `GLM-5.3-Flash` (`config.json`).
pub const GLM5_KDA_LAYERS: [usize; GLM5_NUM_KDA_LAYERS] = [
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30, 32,
    33, 34, 36, 37, 38, 40, 41, 42, 44,
];

/// Exact 11 NoPE Sparse MLA layer indices in `GLM-5.3-Flash` (`config.json`).
pub const GLM5_MLA_LAYERS: [usize; GLM5_NUM_MLA_LAYERS] =
    [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43];

/// Exact verified Layer 45 non-expert tensor names in `model.safetensors.index.json`.
pub const LAYER45_TENSOR_ENORM: &str = "model.language_model.layers.45.enorm.weight";
pub const LAYER45_TENSOR_HNORM: &str = "model.language_model.layers.45.hnorm.weight";
pub const LAYER45_TENSOR_EH_PROJ: &str = "model.language_model.layers.45.eh_proj.weight";
pub const LAYER45_TENSOR_INPUT_LN: &str = "model.language_model.layers.45.input_layernorm.weight";
pub const LAYER45_TENSOR_POST_ATTN_LN: &str =
    "model.language_model.layers.45.post_attention_layernorm.weight";
pub const LAYER45_TENSOR_SHARED_HEAD_NORM: &str =
    "model.language_model.layers.45.shared_head.norm.weight";
pub const LAYER45_TENSOR_GATE_W: &str = "model.language_model.layers.45.mlp.gate.weight";
pub const LAYER45_TENSOR_GATE_BIAS: &str =
    "model.language_model.layers.45.mlp.gate.e_score_correction_bias";
pub const TENSOR_EMBED_TOKENS: &str = "model.language_model.embed_tokens.weight";
pub const TENSOR_LM_HEAD: &str = "lm_head.weight";

// ============================================================================
// Low-level math helpers
// ============================================================================

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_clamped(x: f32, limit: f32) -> f32 {
    (x / (1.0 + (-x).exp())).clamp(-limit, limit)
}

fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut s = 0.0f64;
        for c in 0..cols {
            s += (row[c] as f64) * (x[c] as f64);
        }
        out[r] = s as f32;
    }
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mean = (x.iter().map(|&v| v as f64).sum::<f64>() / n as f64) as f32;
    let var = (x
        .iter()
        .map(|&v| ((v - mean) as f64).powi(2))
        .sum::<f64>()
        / n as f64) as f32;
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

/// High-precision 53-bit uniform `f64` in `[0.0, 1.0)` from `flact_core::wht::Rng`.
#[inline]
fn next_uniform_f64(rng: &mut Rng) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Convert logits to a normalized probability distribution with `temperature` and nucleus `top_p`.
/// When `temperature <= 0.0`, produces a deterministic one-hot argmax distribution.
pub fn softmax_with_temperature_and_top_p(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
) -> Vec<f32> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }
    if temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        let mut out = vec![0.0f32; n];
        out[best_i] = 1.0;
        return out;
    }

    let inv_t = 1.0 / (temperature as f64);
    let mut max_z = f64::NEG_INFINITY;
    for &z in logits {
        let s = (z as f64) * inv_t;
        if s > max_z {
            max_z = s;
        }
    }
    let mut probs = vec![0.0f64; n];
    let mut sum = 0.0f64;
    for i in 0..n {
        let e = ((logits[i] as f64) * inv_t - max_z).exp();
        probs[i] = e;
        sum += e;
    }
    let inv_sum = 1.0 / sum.max(1e-30);
    for p in &mut probs {
        *p *= inv_sum;
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        let mut cum = 0.0f64;
        let mut keep = vec![false; n];
        for idx in order {
            keep[idx] = true;
            cum += probs[idx];
            if cum >= top_p as f64 {
                break;
            }
        }
        let mut kept_sum = 0.0f64;
        for i in 0..n {
            if keep[i] {
                kept_sum += probs[i];
            } else {
                probs[i] = 0.0;
            }
        }
        let inv_k = 1.0 / kept_sum.max(1e-30);
        for p in &mut probs {
            *p *= inv_k;
        }
    }

    probs.into_iter().map(|p| p as f32).collect()
}

/// Sample a categorical token index from a normalized probability distribution `probs`.
pub fn sample_categorical(probs: &[f32], rng: &mut Rng) -> u32 {
    debug_assert!(!probs.is_empty());
    let sum: f64 = probs.iter().map(|&p| (p.max(0.0)) as f64).sum();
    if sum <= 0.0 {
        return 0;
    }
    let u = next_uniform_f64(rng) * sum;
    let mut acc = 0.0f64;
    let mut last_nonzero = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        let pf = (p.max(0.0)) as f64;
        if pf > 0.0 {
            last_nonzero = i;
            acc += pf;
            if u < acc {
                return i as u32;
            }
        }
    }
    last_nonzero as u32
}

// ============================================================================
// Layer 45 Native MTP Weights & Forward Pass (`Glm5MtpDrafter`)
// ============================================================================

/// Layer 45 MTP input fusion weights: `eh_proj(concat(enorm(e), hnorm(h)))`.
pub struct MtpFusionWeights {
    pub hidden: usize,
    pub enorm: Vec<f32>,   // [hidden]
    pub hnorm: Vec<f32>,   // [hidden]
    pub eh_proj: Vec<f32>, // [hidden, 2 * hidden]
    pub rms_eps: f32,
}

impl MtpFusionWeights {
    /// Fuse token embedding `token_embed[hidden]` with previous hidden state `prev_hidden[hidden]`:
    /// `out = eh_proj @ concat(rms_norm(token_embed, enorm), rms_norm(prev_hidden, hnorm))`.
    pub fn fuse(&self, token_embed: &[f32], prev_hidden: &[f32], out: &mut [f32]) {
        let h = self.hidden;
        debug_assert_eq!(token_embed.len(), h);
        debug_assert_eq!(prev_hidden.len(), h);
        debug_assert_eq!(out.len(), h);

        let mut concat = vec![0.0f32; 2 * h];
        rms_norm(token_embed, &self.enorm, self.rms_eps, &mut concat[..h]);
        rms_norm(prev_hidden, &self.hnorm, self.rms_eps, &mut concat[h..]);
        matvec(&self.eh_proj, h, 2 * h, &concat, out);
    }
}

/// Layer 45 MoE router (`noaux_tc`: `sigmoid` scoring + `e_score_correction_bias`, `routed_scaling_factor = 2.5`).
pub struct MtpRouterWeights {
    pub num_experts: usize,
    pub hidden: usize,
    pub top_k: usize,
    pub routed_scaling_factor: f32,
    pub gate_w: Vec<f32>,                  // [num_experts, hidden]
    pub e_score_correction_bias: Vec<f32>, // [num_experts]
}

impl MtpRouterWeights {
    /// Route hidden state `x[hidden]` to exact `top_k` `(expert_id, normalized_weight)` pairs.
    pub fn route(&self, x: &[f32]) -> Vec<(usize, f32)> {
        debug_assert_eq!(x.len(), self.hidden);
        let mut scored: Vec<(f32, f32, usize)> = Vec::with_capacity(self.num_experts);
        for e in 0..self.num_experts {
            let row = &self.gate_w[e * self.hidden..(e + 1) * self.hidden];
            let mut dot = 0.0f64;
            for c in 0..self.hidden {
                dot += (row[c] as f64) * (x[c] as f64);
            }
            let prob = sigmoid(dot as f32);
            scored.push((prob + self.e_score_correction_bias[e], prob, e));
        }
        let k = self.top_k.min(self.num_experts);
        scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let sum_p: f32 = scored[..k].iter().map(|t| t.1).sum();
        let inv = self.routed_scaling_factor / sum_p.max(1e-12);
        scored[..k]
            .iter()
            .map(|&(_, prob, e)| (e, prob * inv))
            .collect()
    }
}

/// Dense SwiGLU MLP expert (used for Layer 45's shared expert and reference routed experts).
pub struct MtpSwiGluExpert {
    pub hidden: usize,
    pub inter: usize,
    pub gate_proj: Vec<f32>, // [inter, hidden]
    pub up_proj: Vec<f32>,   // [inter, hidden]
    pub down_proj: Vec<f32>, // [hidden, inter]
    pub swiglu_limit: f32,
}

impl MtpSwiGluExpert {
    pub fn eval(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.hidden);
        debug_assert_eq!(out.len(), self.hidden);
        let mut hid = vec![0.0f32; self.inter];
        for j in 0..self.inter {
            let gr = &self.gate_proj[j * self.hidden..(j + 1) * self.hidden];
            let ur = &self.up_proj[j * self.hidden..(j + 1) * self.hidden];
            let (mut gv, mut uv) = (0.0f64, 0.0f64);
            for c in 0..self.hidden {
                gv += (gr[c] as f64) * (x[c] as f64);
                uv += (ur[c] as f64) * (x[c] as f64);
            }
            hid[j] = silu_clamped(gv as f32, self.swiglu_limit) * (uv as f32);
        }
        matvec(&self.down_proj, self.hidden, self.inter, &hid, out);
    }
}

/// Pluggable provider for Layer 45's 288 routed MoE experts (e.g. `.flact2` VRAM/RAM cache or FP8).
pub trait MtpExpertProvider {
    fn eval_routed(&self, x: &[f32], top_k: &[(usize, f32)], out: &mut [f32]);
}

/// Zero-op routed expert provider (useful for testing shared-expert-only fast drafting or unit tests).
pub struct ZeroRoutedExperts;

impl MtpExpertProvider for ZeroRoutedExperts {
    fn eval_routed(&self, _x: &[f32], _top_k: &[(usize, f32)], out: &mut [f32]) {
        out.fill(0.0);
    }
}

/// Pluggable shared embedding table (`embed_tokens.weight`) & language-model head (`lm_head.weight`).
pub trait MtpTokenHead {
    fn vocab_size(&self) -> usize;
    fn hidden_size(&self) -> usize;
    fn embed_token(&self, token_id: u32, out: &mut [f32]);
    fn project_lm_head(&self, normed_hidden: &[f32], logits_out: &mut [f32]);
}

/// Complete non-expert weights for `GLM-5.3-Flash` Layer 45 (`Glm5Next` native MTP module).
pub struct Glm5MtpLayerWeights {
    pub fusion: MtpFusionWeights,
    pub input_layernorm: Vec<f32>,           // [4096]
    pub self_attn: MlaWeights,               // NoPE Sparse MLA (exact Layer 3/7/../43 layout)
    pub index_kpool_compress_ape: Vec<f32>,  // [4, 128]
    pub index_kpool_compress_gate: Vec<f32>, // [128, 4096]
    pub post_attention_layernorm: Vec<f32>,  // [4096]
    pub router: MtpRouterWeights,            // [288, 4096] + [288] bias
    pub shared_expert: MtpSwiGluExpert,      // [2048, 4096] / [4096, 2048]
    pub shared_head_norm: Vec<f32>,          // [4096]
    pub index_share_for_mtp_iteration: bool, // true in GLM-5.3-Flash
    pub rms_eps: f32,
}

impl Glm5MtpLayerWeights {
    /// Load ALL non-expert Layer 45 weights directly from `model-00001-of-00062.safetensors`
    /// and `model-00002-of-00062.safetensors` using verified exact tensor keys.
    pub fn load_from_sharded(model: &ShardedModel) -> Result<Self, String> {
        let (_, enorm) = model.load_f32(LAYER45_TENSOR_ENORM)?;
        let (_, hnorm) = model.load_f32(LAYER45_TENSOR_HNORM)?;
        let (_, eh_proj) = model.load_f32(LAYER45_TENSOR_EH_PROJ)?;
        let (_, input_layernorm) = model.load_f32(LAYER45_TENSOR_INPUT_LN)?;
        let (_, post_attention_layernorm) = model.load_f32(LAYER45_TENSOR_POST_ATTN_LN)?;
        let (_, shared_head_norm) = model.load_f32(LAYER45_TENSOR_SHARED_HEAD_NORM)?;
        let (_, gate_w) = model.load_f32(LAYER45_TENSOR_GATE_W)?;
        let (_, e_score_correction_bias) = model.load_f32(LAYER45_TENSOR_GATE_BIAS)?;

        let p_attn = |s: &str| format!("model.language_model.layers.45.self_attn.{s}");
        let (_, _, q_a_proj) =
            model.load_fp8_block128(&p_attn("q_a_proj.weight"), &p_attn("q_a_proj.weight_scale_inv"))?;
        let (_, q_a_norm) = model.load_f32(&p_attn("q_a_layernorm.weight"))?;
        let (_, _, q_b_proj) =
            model.load_fp8_block128(&p_attn("q_b_proj.weight"), &p_attn("q_b_proj.weight_scale_inv"))?;
        let (_, _, kv_a_proj) = model.load_fp8_block128(
            &p_attn("kv_a_proj_with_mqa.weight"),
            &p_attn("kv_a_proj_with_mqa.weight_scale_inv"),
        )?;
        let (_, kv_a_norm) = model.load_f32(&p_attn("kv_a_layernorm.weight"))?;
        let (_, kv_b_proj) = model.load_f32(&p_attn("kv_b_proj.weight"))?;
        let (_, _, o_proj) =
            model.load_fp8_block128(&p_attn("o_proj.weight"), &p_attn("o_proj.weight_scale_inv"))?;
        let (_, idx_wq_b) = model.load_f32(&p_attn("indexer.wq_b.weight"))?;
        let (_, idx_wk) = model.load_f32(&p_attn("indexer.wk.weight"))?;
        let (_, idx_k_norm_w) = model.load_f32(&p_attn("indexer.k_norm.weight"))?;
        let (_, idx_k_norm_b) = model.load_f32(&p_attn("indexer.k_norm.bias"))?;
        let (_, idx_weights_proj) = model.load_f32(&p_attn("indexer.weights_proj.weight"))?;
        let (_, index_kpool_compress_ape) =
            model.load_f32(&p_attn("indexer.index_kpool_compress_ape"))?;
        let (_, index_kpool_compress_gate) =
            model.load_f32(&p_attn("indexer.index_kpool_compress_gate"))?;

        let p_sh = |s: &str| format!("model.language_model.layers.45.mlp.shared_experts.{s}");
        let (_, _, sh_gate) =
            model.load_fp8_block128(&p_sh("gate_proj.weight"), &p_sh("gate_proj.weight_scale_inv"))?;
        let (_, _, sh_up) =
            model.load_fp8_block128(&p_sh("up_proj.weight"), &p_sh("up_proj.weight_scale_inv"))?;
        let (_, _, sh_down) =
            model.load_fp8_block128(&p_sh("down_proj.weight"), &p_sh("down_proj.weight_scale_inv"))?;

        Ok(Self {
            fusion: MtpFusionWeights {
                hidden: MTP_HIDDEN,
                enorm,
                hnorm,
                eh_proj,
                rms_eps: MTP_RMS_EPS,
            },
            input_layernorm,
            self_attn: MlaWeights {
                q_a_proj,
                q_a_norm,
                q_b_proj,
                kv_a_proj,
                kv_a_norm,
                kv_b_proj,
                o_proj,
                idx_wq_b,
                idx_wk,
                idx_k_norm_w,
                idx_k_norm_b,
                idx_weights_proj,
                rms_eps: MTP_RMS_EPS,
            },
            index_kpool_compress_ape,
            index_kpool_compress_gate,
            post_attention_layernorm,
            router: MtpRouterWeights {
                num_experts: MTP_NUM_EXPERTS,
                hidden: MTP_HIDDEN,
                top_k: MTP_TOP_K,
                routed_scaling_factor: MTP_ROUTED_SCALING,
                gate_w,
                e_score_correction_bias,
            },
            shared_expert: MtpSwiGluExpert {
                hidden: MTP_HIDDEN,
                inter: MTP_MOE_INTER,
                gate_proj: sh_gate,
                up_proj: sh_up,
                down_proj: sh_down,
                swiglu_limit: MTP_SWIGLU_LIMIT,
            },
            shared_head_norm,
            index_share_for_mtp_iteration: MTP_INDEX_SHARE_FOR_ITERATION,
            rms_eps: MTP_RMS_EPS,
        })
    }
}

/// Matrix-absorbed NoPE Sparse MLA step with `index_share_for_mtp_iteration = true` support:
/// Computes Lightning Indexer Top-K positions ONCE on the first MTP iteration (`shared_anchor_positions`),
/// then reuses those sparse anchor positions + newly appended draft positions on iterations `1..B-1`.
fn mla_step_with_shared_index(
    attn: &MlaWeights,
    x: &[f32],
    cache: &mut MlaKvCache,
    shared_anchor_positions: &mut Option<Vec<usize>>,
    is_first_mtp_iter: bool,
    share_index: bool,
    out: &mut [f32],
) {
    // When index sharing is disabled OR sequence fits inside full Top-K (<= 2048),
    // delegate directly to `MlaWeights::step_decode_absorbed` for bit-exact parity.
    if !share_index || cache.len() + 1 <= MLA_IDX_TOPK {
        attn.step_decode_absorbed(x, cache, out);
        if is_first_mtp_iter {
            *shared_anchor_positions = None;
        }
        return;
    }

    // 1. Compress Q, KV, and Indexer K
    let mut qa = [0.0f32; MLA_Q_LORA];
    let mut c_q = [0.0f32; MLA_Q_LORA];
    matvec(&attn.q_a_proj, MLA_Q_LORA, MLA_HIDDEN, x, &mut qa);
    rms_norm(&qa, &attn.q_a_norm, attn.rms_eps, &mut c_q);

    let mut kva = [0.0f32; MLA_KV_LORA];
    let mut c_kv = [0.0f32; MLA_KV_LORA];
    matvec(&attn.kv_a_proj, MLA_KV_LORA, MLA_HIDDEN, x, &mut kva);
    rms_norm(&kva, &attn.kv_a_norm, attn.rms_eps, &mut c_kv);
    cache.c_kv.push(c_kv);

    let mut ik_raw = [0.0f32; MLA_IDX_DIM];
    let mut ik_norm = [0.0f32; MLA_IDX_DIM];
    matvec(&attn.idx_wk, MLA_IDX_DIM, MLA_HIDDEN, x, &mut ik_raw);
    layer_norm(
        &ik_raw,
        &attn.idx_k_norm_w,
        &attn.idx_k_norm_b,
        attn.rms_eps,
        &mut ik_norm,
    );
    cache.idx_k.push(ik_norm);

    let new_pos = cache.len() - 1;

    // 2. Select or reuse Lightning Indexer Top-K sparse positions (`index_share_for_mtp_iteration = true`)
    let active_pos: Vec<usize> = if is_first_mtp_iter || shared_anchor_positions.is_none() {
        let mut iq = vec![0.0f32; MLA_IDX_HEADS * MLA_IDX_DIM];
        let mut iw = [0.0f32; MLA_IDX_HEADS];
        matvec(&attn.idx_wq_b, MLA_IDX_HEADS * MLA_IDX_DIM, MLA_Q_LORA, &c_q, &mut iq);
        matvec(&attn.idx_weights_proj, MLA_IDX_HEADS, MLA_HIDDEN, x, &mut iw);

        let seq_len = cache.len();
        let mut scored: Vec<(f32, usize)> = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let kt = &cache.idx_k[t];
            let mut total_s = 0.0f32;
            for h in 0..MLA_IDX_HEADS {
                let qh = &iq[h * MLA_IDX_DIM..(h + 1) * MLA_IDX_DIM];
                let mut dot = 0.0f32;
                for d in 0..MLA_IDX_DIM {
                    dot += qh[d] * kt[d];
                }
                if dot > 0.0 {
                    total_s += iw[h] * dot;
                }
            }
            scored.push((total_s, t));
        }
        scored.select_nth_unstable_by(MLA_IDX_TOPK, |a, b| b.0.total_cmp(&a.0));
        let mut idxs: Vec<usize> = scored[..MLA_IDX_TOPK].iter().map(|&(_, t)| t).collect();
        if !idxs.contains(&new_pos) {
            idxs.push(new_pos);
        }
        idxs.sort_unstable();
        *shared_anchor_positions = Some(idxs.clone());
        idxs
    } else {
        // Reuse anchor's sparse index positions + append this draft iteration's newly added position!
        let anchor = shared_anchor_positions.as_mut().unwrap();
        if anchor.last().copied() != Some(new_pos) {
            anchor.push(new_pos);
        }
        anchor.clone()
    };

    // 3. Matrix-Absorbed Latent Attention over `active_pos`
    let mut q_full = vec![0.0f32; MLA_HEADS * MLA_HEAD_DIM];
    matvec(&attn.q_b_proj, MLA_HEADS * MLA_HEAD_DIM, MLA_Q_LORA, &c_q, &mut q_full);

    let scale = 1.0 / (MLA_HEAD_DIM as f32).sqrt();
    let mut o_full = vec![0.0f32; MLA_HEADS * MLA_HEAD_DIM];
    let mut q_lat = [0.0f32; MLA_KV_LORA];
    let mut scores = vec![0.0f32; active_pos.len()];
    let mut o_lat = [0.0f32; MLA_KV_LORA];

    for h in 0..MLA_HEADS {
        let qh = &q_full[h * MLA_HEAD_DIM..(h + 1) * MLA_HEAD_DIM];
        let w_uk_base = (h * 2 * MLA_HEAD_DIM) * MLA_KV_LORA;
        let w_uv_base = (h * 2 * MLA_HEAD_DIM + MLA_HEAD_DIM) * MLA_KV_LORA;

        q_lat.fill(0.0);
        for d in 0..MLA_HEAD_DIM {
            let qd = qh[d] * scale;
            let row =
                &attn.kv_b_proj[w_uk_base + d * MLA_KV_LORA..w_uk_base + (d + 1) * MLA_KV_LORA];
            for l in 0..MLA_KV_LORA {
                q_lat[l] += qd * row[l];
            }
        }

        let mut max_s = f32::NEG_INFINITY;
        for (pi, &t) in active_pos.iter().enumerate() {
            let c_t = &cache.c_kv[t];
            let mut dot = 0.0f32;
            for l in 0..MLA_KV_LORA {
                dot += q_lat[l] * c_t[l];
            }
            scores[pi] = dot;
            max_s = max_s.max(dot);
        }
        let mut sum_e = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_e += *s;
        }
        let inv_s = 1.0 / sum_e.max(1e-30);
        o_lat.fill(0.0);
        for (pi, &t) in active_pos.iter().enumerate() {
            let p = scores[pi] * inv_s;
            let c_t = &cache.c_kv[t];
            for l in 0..MLA_KV_LORA {
                o_lat[l] += p * c_t[l];
            }
        }

        let oh = &mut o_full[h * MLA_HEAD_DIM..(h + 1) * MLA_HEAD_DIM];
        for d in 0..MLA_HEAD_DIM {
            let row =
                &attn.kv_b_proj[w_uv_base + d * MLA_KV_LORA..w_uv_base + (d + 1) * MLA_KV_LORA];
            let mut dot = 0.0f32;
            for l in 0..MLA_KV_LORA {
                dot += row[l] * o_lat[l];
            }
            oh[d] = dot;
        }
    }

    matvec(&attn.o_proj, MLA_HIDDEN, MLA_HEADS * MLA_HEAD_DIM, &o_full, out);
}

/// Output of a `B`-token iterative MTP drafting pass.
#[derive(Clone, Debug)]
pub struct DraftBatch {
    /// Drafted candidate token IDs `[d_0, ..., d_{B-1}]`.
    pub tokens: Vec<u32>,
    /// Final (possibly cache-steered) proposal distributions `q[0..B]` used to sample `tokens`.
    pub steered_probs: Vec<Vec<f32>>,
    /// Average predicted RAM+VRAM expert cache hit rate of the drafted tokens.
    pub mean_predicted_cache_hit: f32,
    /// Layer 45 `MlaKvCache::len()` captured BEFORE drafting (for O(1) rollback!).
    pub mtp_base_kv_len: usize,
}

/// Stateful native `GLM-5.3-Flash` Layer 45 Multi-Token Prediction (MTP) drafter.
pub struct Glm5MtpDrafter {
    /// Layer 45's own NoPE Sparse MLA KV cache (`1.25 KB/token` in BF16/F32 latent space).
    pub kv_cache: MlaKvCache,
    /// Anchor sparse positions reused across iterative MTP steps (`index_share_for_mtp_iteration = true`).
    shared_anchor_positions: Option<Vec<usize>>,
}

impl Glm5MtpDrafter {
    pub fn new() -> Self {
        Self {
            kv_cache: MlaKvCache::new(),
            shared_anchor_positions: None,
        }
    }

    pub fn kv_len(&self) -> usize {
        self.kv_cache.len()
    }

    /// O(1) rollback of Layer 45's KV cache and shared indexer anchor after verification.
    pub fn rollback_kv(&mut self, committed_len: usize) {
        self.kv_cache.truncate(committed_len);
        self.shared_anchor_positions = None;
    }

    /// Execute one exact Layer 45 forward step given `(token_embed, prev_hidden)`:
    /// Returns `(h_mtp_raw, h_mtp_normed)` where `h_mtp_raw` feeds the next iterative MTP step
    /// and `h_mtp_normed` feeds shared `lm_head.weight`!
    pub fn step_layer45<E: MtpExpertProvider>(
        &mut self,
        weights: &Glm5MtpLayerWeights,
        experts: &E,
        token_embed: &[f32],
        prev_hidden: &[f32],
        is_first_mtp_iter: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        let h = weights.fusion.hidden;
        // 1. MTP fusion: eh_proj(concat(enorm(e), hnorm(h)))
        let mut x0 = vec![0.0f32; h];
        weights.fusion.fuse(token_embed, prev_hidden, &mut x0);

        // 2. Single-stream pre-norm NoPE Sparse MLA + residual
        let mut attn_in = vec![0.0f32; h];
        rms_norm(&x0, &weights.input_layernorm, weights.rms_eps, &mut attn_in);
        let mut attn_out = vec![0.0f32; h];
        mla_step_with_shared_index(
            &weights.self_attn,
            &attn_in,
            &mut self.kv_cache,
            &mut self.shared_anchor_positions,
            is_first_mtp_iter,
            weights.index_share_for_mtp_iteration,
            &mut attn_out,
        );
        let mut x1 = vec![0.0f32; h];
        for i in 0..h {
            x1[i] = x0[i] + attn_out[i];
        }

        // 3. Single-stream pre-norm MoE (1 shared + top-8 of 288 routed experts) + residual
        let mut ffn_in = vec![0.0f32; h];
        rms_norm(
            &x1,
            &weights.post_attention_layernorm,
            weights.rms_eps,
            &mut ffn_in,
        );
        let mut shared_out = vec![0.0f32; h];
        weights.shared_expert.eval(&ffn_in, &mut shared_out);

        let top_k = weights.router.route(&ffn_in);
        let mut routed_out = vec![0.0f32; h];
        experts.eval_routed(&ffn_in, &top_k, &mut routed_out);

        let mut h_mtp = vec![0.0f32; h];
        for i in 0..h {
            h_mtp[i] = x1[i] + shared_out[i] + routed_out[i];
        }

        // 4. Shared output head RMSNorm (`layers.45.shared_head.norm.weight`)
        let mut h_normed = vec![0.0f32; h];
        rms_norm(&h_mtp, &weights.shared_head_norm, weights.rms_eps, &mut h_normed);

        (h_mtp, h_normed)
    }

    /// Autoregressively draft `draft_len` (`B`) candidate tokens using Layer 45, optionally applying
    /// Cache-Aware Draft Steering (`cache_bonus_lambda` + per-token cache hit predictor `token_hit_scores`).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_sequence<E: MtpExpertProvider, H: MtpTokenHead, F>(
        &mut self,
        weights: &Glm5MtpLayerWeights,
        experts: &E,
        head: &H,
        anchor_token: u32,
        anchor_hidden: &[f32],
        draft_len: usize,
        temperature: f32,
        top_p: f32,
        cache_bonus_lambda: f32,
        mut cache_hit_scores_for_step: F,
        rng: &mut Rng,
    ) -> DraftBatch
    where
        F: FnMut(usize) -> Option<Vec<f32>>,
    {
        let mtp_base_kv_len = self.kv_cache.len();
        let h_dim = head.hidden_size();
        let vocab = head.vocab_size();

        let mut tokens = Vec::with_capacity(draft_len);
        let mut steered_probs = Vec::with_capacity(draft_len);
        let mut hit_sum = 0.0f32;
        let mut hit_cnt = 0usize;

        let mut cur_tok = anchor_token;
        let mut cur_hidden = anchor_hidden.to_vec();
        let mut embed_buf = vec![0.0f32; h_dim];
        let mut logits_buf = vec![0.0f32; vocab];

        for step in 0..draft_len {
            head.embed_token(cur_tok, &mut embed_buf);
            let (next_hidden, h_normed) = self.step_layer45(
                weights,
                experts,
                &embed_buf,
                &cur_hidden,
                step == 0,
            );
            head.project_lm_head(&h_normed, &mut logits_buf);

            let raw_probs = softmax_with_temperature_and_top_p(&logits_buf, temperature, top_p);
            let q = if cache_bonus_lambda > 0.0 {
                if let Some(hits) = cache_hit_scores_for_step(step) {
                    let steered = steer_draft_probs(&raw_probs, &hits, cache_bonus_lambda);
                    let sampled = sample_categorical(&steered, rng);
                    if (sampled as usize) < hits.len() {
                        hit_sum += hits[sampled as usize];
                        hit_cnt += 1;
                    }
                    tokens.push(sampled);
                    cur_tok = sampled;
                    cur_hidden = next_hidden;
                    steered_probs.push(steered);
                    continue;
                } else {
                    raw_probs
                }
            } else {
                raw_probs
            };

            let sampled = sample_categorical(&q, rng);
            tokens.push(sampled);
            steered_probs.push(q);
            cur_tok = sampled;
            cur_hidden = next_hidden;
        }

        DraftBatch {
            tokens,
            steered_probs,
            mean_predicted_cache_hit: if hit_cnt > 0 {
                hit_sum / (hit_cnt as f32)
            } else {
                0.0
            },
            mtp_base_kv_len,
        }
    }
}

// ============================================================================
// Cache-Aware Expert Residency Map & Draft Steering (`cache_bonus_lambda`)
// ============================================================================

/// Compact L1-cache-resident bitset tracking which of the 288 experts in each Layer `0..45`
/// sit in the fast VRAM + DDR5 RAM cache (e.g. top-124 coding experts from `coding_profile.rs`).
#[derive(Clone, Debug)]
pub struct ExpertCacheMap {
    /// `[num_layers][5]` bitmask (`5 * 64 = 320 >= 288` bits per layer -> 1.8 KB total for 45 layers!).
    bits: Vec<[u64; 5]>,
}

impl ExpertCacheMap {
    /// Create an empty cache map for `num_layers` layers (`45` for `GLM-5.3-Flash`).
    pub fn new(num_layers: usize) -> Self {
        Self {
            bits: vec![[0u64; 5]; num_layers],
        }
    }

    /// Mark experts `0..cached_per_layer` as RAM+VRAM cached in every sparse MoE layer (`3..45`),
    /// matching `coding_profile.rs`'s sorted frequency layout (e.g., `124` hot experts!).
    pub fn new_glm5_top_k_cached(cached_per_layer: usize) -> Self {
        let mut map = Self::new(GLM5_NUM_LAYERS);
        let k = cached_per_layer.min(MTP_NUM_EXPERTS);
        for layer in 3..GLM5_NUM_LAYERS {
            for e in 0..k {
                map.mark_cached(layer, e);
            }
        }
        map
    }

    /// Build directly from a `CodingAllocationSummary` (`coding_profile.rs`) and per-layer
    /// descending expert frequency orderings `hot_order_per_layer` (len 42 for layers 3..45, or 45).
    pub fn from_coding_allocation(
        summary: &CodingAllocationSummary,
        hot_order_per_layer: &[Vec<usize>],
    ) -> Self {
        let cached_count = summary.vram_q4_per_layer
            + summary.ram_q4_per_layer
            + summary.ram_q3_per_layer
            + summary.ram_q2_per_layer;
        let mut map = Self::new(GLM5_NUM_LAYERS);
        let start_layer = if hot_order_per_layer.len() == 42 { 3 } else { 0 };
        for (i, order) in hot_order_per_layer.iter().enumerate() {
            let layer = start_layer + i;
            if layer >= GLM5_NUM_LAYERS {
                break;
            }
            for &expert_id in order.iter().take(cached_count) {
                map.mark_cached(layer, expert_id);
            }
        }
        map
    }

    #[inline]
    pub fn mark_cached(&mut self, layer: usize, expert_id: usize) {
        debug_assert!(layer < self.bits.len() && expert_id < 320);
        self.bits[layer][expert_id >> 6] |= 1u64 << (expert_id & 63);
    }

    #[inline]
    pub fn is_cached(&self, layer: usize, expert_id: usize) -> bool {
        if layer >= self.bits.len() || expert_id >= 320 {
            return false;
        }
        ((self.bits[layer][expert_id >> 6] >> (expert_id & 63)) & 1) != 0
    }

    pub fn cached_count(&self, layer: usize) -> usize {
        if layer >= self.bits.len() {
            return 0;
        }
        self.bits[layer]
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum()
    }

    /// Compute the fraction `[0.0, 1.0]` of predicted `(layer, expert_ids)` activations that hit
    /// the fast RAM+VRAM cache across Layers 0..44.
    pub fn predicted_hit_rate(&self, predicted_per_layer: &[(usize, &[usize])]) -> f32 {
        let mut hits = 0usize;
        let mut total = 0usize;
        for &(layer, experts) in predicted_per_layer {
            for &e in experts {
                total += 1;
                if self.is_cached(layer, e) {
                    hits += 1;
                }
            }
        }
        if total == 0 {
            1.0
        } else {
            (hits as f32) / (total as f32)
        }
    }
}

/// Cache-Aware Draft Steering on a probability distribution:
/// `q_steered[v] ∝ raw_probs[v] * exp(cache_bonus_lambda * cache_hit_scores[v])`.
///
/// Zero-probability tokens stay strictly `0.0`. Because exact modified rejection sampling compares
/// `p_target` against `q_steered`, ANY `cache_bonus_lambda >= 0` introduces **ZERO bias** into the
/// accepted output distribution!
pub fn steer_draft_probs(
    raw_probs: &[f32],
    cache_hit_scores: &[f32],
    cache_bonus_lambda: f32,
) -> Vec<f32> {
    assert_eq!(raw_probs.len(), cache_hit_scores.len());
    let n = raw_probs.len();
    if n == 0 {
        return Vec::new();
    }
    if cache_bonus_lambda <= 0.0 {
        let sum: f64 = raw_probs.iter().map(|&p| (p.max(0.0)) as f64).sum();
        if sum <= 0.0 {
            return vec![0.0; n];
        }
        return raw_probs
            .iter()
            .map(|&p| ((p.max(0.0) as f64) / sum) as f32)
            .collect();
    }

    let lam = cache_bonus_lambda as f64;
    let mut max_bonus = f64::NEG_INFINITY;
    for i in 0..n {
        if raw_probs[i] > 0.0 {
            let b = lam * (cache_hit_scores[i] as f64);
            if b > max_bonus {
                max_bonus = b;
            }
        }
    }
    if !max_bonus.is_finite() {
        return vec![0.0; n];
    }

    let mut unnorm = vec![0.0f64; n];
    let mut sum = 0.0f64;
    for i in 0..n {
        let p = raw_probs[i] as f64;
        if p > 0.0 {
            let w = p * (lam * (cache_hit_scores[i] as f64) - max_bonus).exp();
            unnorm[i] = w;
            sum += w;
        }
    }
    let inv = 1.0 / sum.max(1e-30);
    unnorm.into_iter().map(|w| (w * inv) as f32).collect()
}

/// Cache-Aware Draft Steering directly in logit space prior to temperature + top-p softmax:
/// `z'[v] = raw_logits[v] + cache_bonus_lambda * cache_hit_scores[v]`.
pub fn steer_draft_logits(
    raw_logits: &[f32],
    cache_hit_scores: &[f32],
    cache_bonus_lambda: f32,
    temperature: f32,
    top_p: f32,
) -> Vec<f32> {
    assert_eq!(raw_logits.len(), cache_hit_scores.len());
    if cache_bonus_lambda <= 0.0 {
        return softmax_with_temperature_and_top_p(raw_logits, temperature, top_p);
    }
    let adjusted: Vec<f32> = raw_logits
        .iter()
        .zip(cache_hit_scores.iter())
        .map(|(&z, &h)| z + cache_bonus_lambda * h)
        .collect();
    softmax_with_temperature_and_top_p(&adjusted, temperature, top_p)
}

// ============================================================================
// Exact Lossless Speculative Rejection Sampling (Leviathan et al. / Chen et al.)
// ============================================================================

/// Result of one lossless speculative verification round over `B` draft tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeculativeVerifyResult {
    /// Number of consecutive draft tokens accepted (`0..=B`).
    pub accept_count: usize,
    /// Exact accepted prefix `draft_tokens[0..accept_count]`.
    pub accepted_tokens: Vec<u32>,
    /// Final exact target token: residual-resampled from `norm(max(0, p_k - q_k))` if `accept_count < B`,
    /// or bonus token sampled from `p_B` if `accept_count == B`.
    pub final_token: u32,
    /// Complete emitted sequence `[accepted_tokens..., final_token]` (`accept_count + 1` exact tokens!).
    pub emitted_tokens: Vec<u32>,
}

/// Exact **Lossless Speculative Rejection Sampling** (Leviathan et al. 2023 / Chen et al. 2023).
///
/// Given:
/// - `draft_tokens[0..B]`: candidate tokens sampled from `draft_probs[0..B]`
/// - `draft_probs[0..B]`: proposal distributions `Q_i` (may be arbitrarily cache-steered!)
/// - `target_probs_with_bonus[0..=B]`: target distributions `P_0..P_{B-1}` verifying `draft_tokens[0..B]`,
///   plus bonus distribution `P_B` sampled when all `B` draft tokens are accepted.
///
/// Guarantee: For EVERY `Q_i`, each emitted token follows the EXACT target distribution `P_i`
/// with zero distribution bias:
///   `Pr(emit = v) = q(v) * min(1, p(v)/q(v)) + (1 - sum_w min(p(w), q(w))) * max(0, p(v) - q(v)) / Z = p(v)`.
pub fn lossless_rejection_sample(
    draft_tokens: &[u32],
    draft_probs: &[Vec<f32>],
    target_probs_with_bonus: &[Vec<f32>],
    rng: &mut Rng,
) -> SpeculativeVerifyResult {
    let b = draft_tokens.len();
    assert_eq!(draft_probs.len(), b, "draft_probs len must equal draft_tokens len");
    assert_eq!(
        target_probs_with_bonus.len(),
        b + 1,
        "target_probs_with_bonus must have B + 1 distributions (B verify + 1 bonus)"
    );

    let mut accepted_tokens = Vec::with_capacity(b);

    for i in 0..b {
        let x = draft_tokens[i] as usize;
        let p = &target_probs_with_bonus[i];
        let q = &draft_probs[i];
        assert_eq!(p.len(), q.len(), "vocab mismatch between target and draft at step {i}");
        assert!(x < p.len(), "draft token {x} out of vocab bounds {}", p.len());

        let px = (p[x].max(0.0)) as f64;
        let qx = (q[x].max(0.0)) as f64;
        let accept_prob = if qx <= 0.0 {
            if px > 0.0 { 1.0 } else { 0.0 }
        } else {
            (px / qx).min(1.0)
        };

        let u = next_uniform_f64(rng);
        if u < accept_prob {
            accepted_tokens.push(draft_tokens[i]);
        } else {
            // Rejected at step `i`: resample from exact residual `norm(max(0, p - q))`!
            let final_token = sample_residual_f64(p, q, rng);
            let mut emitted_tokens = accepted_tokens.clone();
            emitted_tokens.push(final_token);
            return SpeculativeVerifyResult {
                accept_count: i,
                accepted_tokens,
                final_token,
                emitted_tokens,
            };
        }
    }

    // All `B` draft tokens accepted -> sample bonus token directly from `P_B`!
    let final_token = sample_categorical(&target_probs_with_bonus[b], rng);
    let mut emitted_tokens = accepted_tokens.clone();
    emitted_tokens.push(final_token);
    SpeculativeVerifyResult {
        accept_count: b,
        accepted_tokens,
        final_token,
        emitted_tokens,
    }
}

/// Sample from the exact normalized residual distribution `r(v) = max(0, p(v) - q(v)) / Z` in `f64`.
fn sample_residual_f64(p: &[f32], q: &[f32], rng: &mut Rng) -> u32 {
    let mut sum_res = 0.0f64;
    for i in 0..p.len() {
        let diff = (p[i].max(0.0) as f64) - (q[i].max(0.0) as f64);
        if diff > 0.0 {
            sum_res += diff;
        }
    }
    if sum_res <= 1e-15 {
        // Numerical guard when `p` and `q` are identical up to FP rounding.
        return sample_categorical(p, rng);
    }
    let u = next_uniform_f64(rng) * sum_res;
    let mut acc = 0.0f64;
    let mut last_pos = 0usize;
    for i in 0..p.len() {
        let diff = (p[i].max(0.0) as f64) - (q[i].max(0.0) as f64);
        if diff > 0.0 {
            last_pos = i;
            acc += diff;
            if u < acc {
                return i as u32;
            }
        }
    }
    last_pos as u32
}

// ============================================================================
// Integrated Atomic State Rollback Coordinator (34 KDA + 11 Sparse MLA + MTP)
// ============================================================================

/// Active speculative verification transaction ensuring ALL KDA layers, ALL Sparse MLA layers,
/// and Layer 45 MTP commit or roll back atomically on `accept_count in 0..=B`.
pub struct SpeculativeTx {
    pub draft_len: usize,
    pub base_committed_len: usize,
    pub base_mtp_kv_len: usize,
    /// Saved pre-attention inputs `[kda_layer_idx][step][4096]` so KDA `state.s` stays 100% immutable
    /// during verification and commits ONLY the accepted `0..accept_count` steps cleanly via WY!
    saved_kda_inputs: Vec<Option<Vec<Vec<f32>>>>,
    mla_verified: Vec<bool>,
}

/// Coordinates recurrent states across ALL 34 KDA linear-attention layers, ALL 11 NoPE Sparse MLA
/// layers, and Layer 45's native MTP `MlaKvCache` atomically during speculative verify & rollback.
pub struct HybridStateCoordinator {
    pub kda_states: Vec<KdaState>,
    pub mla_caches: Vec<MlaKvCache>,
    pub mtp_cache: MlaKvCache,
    pub committed_len: usize,
}

impl HybridStateCoordinator {
    /// Allocate full `GLM-5.3-Flash` runtime state: `34` KDA states (`136 MiB` fixed!)
    /// + `11` Sparse MLA KV caches + `1` Layer 45 MTP KV cache.
    pub fn new_glm5_flash() -> Self {
        Self::new(GLM5_NUM_KDA_LAYERS, GLM5_NUM_MLA_LAYERS)
    }

    /// Allocate a custom hybrid state slice (`num_kda` KDA layers + `num_mla` Sparse MLA layers + MTP).
    pub fn new(num_kda: usize, num_mla: usize) -> Self {
        Self {
            kda_states: (0..num_kda).map(|_| KdaState::new()).collect(),
            mla_caches: (0..num_mla).map(|_| MlaKvCache::new()).collect(),
            mtp_cache: MlaKvCache::new(),
            committed_len: 0,
        }
    }

    /// Advance all layers by one committed (non-speculative) decode step (e.g. prompt prefill / warmup).
    pub fn step_committed_token(
        &mut self,
        kda_weights: &[&KdaWeights],
        kda_xs: &[&[f32]],
        kda_outs: &mut [Vec<f32>],
        mla_weights: &[&MlaWeights],
        mla_xs: &[&[f32]],
        mla_outs: &mut [Vec<f32>],
    ) {
        assert_eq!(kda_weights.len(), self.kda_states.len());
        assert_eq!(kda_xs.len(), self.kda_states.len());
        assert_eq!(kda_outs.len(), self.kda_states.len());
        assert_eq!(mla_weights.len(), self.mla_caches.len());
        assert_eq!(mla_xs.len(), self.mla_caches.len());
        assert_eq!(mla_outs.len(), self.mla_caches.len());

        for i in 0..self.kda_states.len() {
            kda_outs[i].resize(HIDDEN, 0.0);
            kda_weights[i].step_decode(kda_xs[i], &mut self.kda_states[i], &mut kda_outs[i]);
        }
        for i in 0..self.mla_caches.len() {
            mla_outs[i].resize(MLA_HIDDEN, 0.0);
            mla_weights[i].step_decode_absorbed(
                mla_xs[i],
                &mut self.mla_caches[i],
                &mut mla_outs[i],
            );
        }
        self.committed_len += 1;
    }

    /// Begin a 2-phase atomic speculative verification transaction for `draft_len` (`<= 4`) tokens.
    pub fn begin_speculative_verify(
        &self,
        draft_len: usize,
        mtp_base_kv_len: Option<usize>,
    ) -> SpeculativeTx {
        assert!(draft_len <= 4, "KDA WY rollback supports draft_len <= 4, got {draft_len}");
        for (i, c) in self.mla_caches.iter().enumerate() {
            assert_eq!(
                c.len(),
                self.committed_len,
                "MLA cache {i} drifted: len={} != committed_len={}",
                c.len(),
                self.committed_len
            );
        }
        SpeculativeTx {
            draft_len,
            base_committed_len: self.committed_len,
            base_mtp_kv_len: mtp_base_kv_len.unwrap_or_else(|| self.mtp_cache.len()),
            saved_kda_inputs: vec![None; self.kda_states.len()],
            mla_verified: vec![false; self.mla_caches.len()],
        }
    }

    /// Verify `B` draft tokens on KDA layer `kda_idx` using zero-clone WY evaluation (`accept_count = 0`),
    /// leaving `kda_states[kda_idx]` completely immutable until `commit_or_rollback`!
    pub fn verify_kda_layer(
        &mut self,
        tx: &mut SpeculativeTx,
        kda_idx: usize,
        weights: &KdaWeights,
        xs: &[&[f32]],
        outs: &mut [Vec<f32>],
    ) {
        assert_eq!(xs.len(), tx.draft_len);
        assert_eq!(outs.len(), tx.draft_len);
        weights.speculative_verify_and_commit(xs, 0, &mut self.kda_states[kda_idx], outs);
        tx.saved_kda_inputs[kda_idx] = Some(xs.iter().map(|x| x.to_vec()).collect());
    }

    /// Verify `B` draft tokens causally on Sparse MLA layer `mla_idx` (appends `B` latent KV entries;
    /// `commit_or_rollback` truncates back to `base_committed_len + accept_count` in O(1)!).
    pub fn verify_mla_layer(
        &mut self,
        tx: &mut SpeculativeTx,
        mla_idx: usize,
        weights: &MlaWeights,
        xs: &[&[f32]],
        outs: &mut [Vec<f32>],
    ) {
        assert_eq!(xs.len(), tx.draft_len);
        assert_eq!(outs.len(), tx.draft_len);
        for t in 0..tx.draft_len {
            outs[t].resize(MLA_HIDDEN, 0.0);
            weights.step_decode_absorbed(xs[t], &mut self.mla_caches[mla_idx], &mut outs[t]);
        }
        tx.mla_verified[mla_idx] = true;
    }

    /// Atomically commit `accept_count in 0..=B` steps across ALL KDA layers, ALL Sparse MLA layers,
    /// and Layer 45 MTP's KV cache (rolling back rejected draft steps `accept_count..B`!).
    pub fn commit_or_rollback(
        &mut self,
        tx: SpeculativeTx,
        kda_weights: &[&KdaWeights],
        accept_count: usize,
    ) {
        assert!(
            accept_count <= tx.draft_len,
            "accept_count ({accept_count}) > draft_len ({})",
            tx.draft_len
        );
        assert_eq!(kda_weights.len(), self.kda_states.len());

        // 1. KDA layers: commit ONLY `0..accept_count` via exact rank-k WY update!
        //    When `accept_count == 0`, KDA states were never mutated -> 0-FLOP rollback!
        if accept_count > 0 {
            let mut scratch_outs = vec![vec![0.0f32; HIDDEN]; accept_count];
            for (i, w) in kda_weights.iter().enumerate() {
                if let Some(ref saved) = tx.saved_kda_inputs[i] {
                    let refs: Vec<&[f32]> =
                        saved[..accept_count].iter().map(|v| v.as_slice()).collect();
                    w.speculative_verify_and_commit(
                        &refs,
                        accept_count,
                        &mut self.kda_states[i],
                        &mut scratch_outs,
                    );
                }
            }
        }

        // 2. Sparse MLA layers: O(1) rollback via `MlaKvCache::truncate(base + accept_count)`!
        let target_len = tx.base_committed_len + accept_count;
        for cache in &mut self.mla_caches {
            cache.truncate(target_len);
        }

        // 3. Layer 45 MTP cache: O(1) rollback via `MlaKvCache::truncate(mtp_base + accept_count)`!
        let mtp_target_len = tx.base_mtp_kv_len + accept_count;
        self.mtp_cache.truncate(mtp_target_len);

        self.committed_len = target_len;
    }

    /// Single-pass atomic verify + commit/rollback helper when all layer inputs and `accept_count`
    /// are available together (runs `speculative_verify_and_commit` ONCE per KDA layer!).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_and_commit_all(
        &mut self,
        kda_weights: &[&KdaWeights],
        kda_xs: &[Vec<&[f32]>],
        kda_outs: &mut [Vec<Vec<f32>>],
        mla_weights: &[&MlaWeights],
        mla_xs: &[Vec<&[f32]>],
        mla_outs: &mut [Vec<Vec<f32>>],
        mtp_base_kv_len: usize,
        accept_count: usize,
    ) {
        let b = if !kda_xs.is_empty() {
            kda_xs[0].len()
        } else if !mla_xs.is_empty() {
            mla_xs[0].len()
        } else {
            0
        };
        assert!(b <= 4 && accept_count <= b);
        let base_len = self.committed_len;

        for i in 0..self.kda_states.len() {
            kda_weights[i].speculative_verify_and_commit(
                &kda_xs[i],
                accept_count,
                &mut self.kda_states[i],
                &mut kda_outs[i],
            );
        }
        for i in 0..self.mla_caches.len() {
            for t in 0..b {
                mla_outs[i][t].resize(MLA_HIDDEN, 0.0);
                mla_weights[i].step_decode_absorbed(
                    mla_xs[i][t],
                    &mut self.mla_caches[i],
                    &mut mla_outs[i][t],
                );
            }
            self.mla_caches[i].truncate(base_len + accept_count);
        }
        self.mtp_cache.truncate(mtp_base_kv_len + accept_count);
        self.committed_len = base_len + accept_count;
    }

    /// Assert that all 11 Sparse MLA caches match `committed_len` and Layer 45 MTP cache is valid.
    pub fn assert_invariants(&self) {
        for (i, c) in self.mla_caches.iter().enumerate() {
            assert_eq!(
                c.len(),
                self.committed_len,
                "MLA cache {i} len {} != committed_len {}",
                c.len(),
                self.committed_len
            );
        }
    }
}

// ============================================================================
// High-Level Cache-Aware Speculative Decoder (`CacheAwareSpeculativeDecoder`)
// ============================================================================

/// Configuration for `CacheAwareSpeculativeDecoder`.
#[derive(Clone, Copy, Debug)]
pub struct SpeculativeConfig {
    /// Draft burst length `B` (`1..=4`, default `4` matching KDA WY rollback bound).
    pub draft_len: usize,
    /// Log-probability steering bonus for RAM+VRAM cached experts (`0.0` = disabled, typical `0.15..0.5`).
    pub cache_bonus_lambda: f32,
    /// Sampling temperature (`1.0` default in `GLM-5.3-Flash` `generation_config.json`).
    pub temperature: f32,
    /// Nucleus sampling threshold (`0.95` default in `GLM-5.3-Flash` `generation_config.json`).
    pub top_p: f32,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            draft_len: 4,
            cache_bonus_lambda: 0.25,
            temperature: 1.0,
            top_p: 0.95,
        }
    }
}

/// Cumulative runtime telemetry for speculative decoding efficiency & cache-steering behavior.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpeculativeStats {
    pub rounds: u64,
    pub total_drafted: u64,
    pub total_accepted: u64,
    pub total_emitted: u64,
    pub cumulative_cache_hit_rate: f64,
}

impl SpeculativeStats {
    pub fn acceptance_rate(&self) -> f64 {
        if self.total_drafted == 0 {
            0.0
        } else {
            (self.total_accepted as f64) / (self.total_drafted as f64)
        }
    }

    pub fn mean_tokens_per_round(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            (self.total_emitted as f64) / (self.rounds as f64)
        }
    }

    pub fn mean_draft_cache_hit_rate(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.cumulative_cache_hit_rate / (self.rounds as f64)
        }
    }
}

/// Complete Cache-Aware Lossless Speculative Decoder coordinating:
///   1. Native Layer 45 MTP Drafter (`Glm5MtpDrafter`)
///   2. 124-expert RAM+VRAM `ExpertCacheMap` + `cache_bonus_lambda` draft steering
///   3. Exact Lossless Speculative Rejection Sampling (0% target distribution bias)
///   4. Atomic 34-KDA + 11-Sparse-MLA + Layer-45-MTP State Rollback Coordinator!
pub struct CacheAwareSpeculativeDecoder {
    pub config: SpeculativeConfig,
    pub cache_map: ExpertCacheMap,
    pub drafter: Glm5MtpDrafter,
    pub state: HybridStateCoordinator,
    pub stats: SpeculativeStats,
}

impl CacheAwareSpeculativeDecoder {
    pub fn new(
        config: SpeculativeConfig,
        cache_map: ExpertCacheMap,
        state: HybridStateCoordinator,
    ) -> Self {
        assert!(
            (1..=4).contains(&config.draft_len),
            "draft_len must be in 1..=4 (KDA WY rollback bound)"
        );
        Self {
            config,
            cache_map,
            drafter: Glm5MtpDrafter::new(),
            state,
            stats: SpeculativeStats::default(),
        }
    }

    /// Construct a full 45-layer `GLM-5.3-Flash` decoder (34 KDA + 11 Sparse MLA + Layer 45 MTP)
    /// initialized with `DEFAULT_CACHED_EXPERTS_PER_LAYER = 124` cached hot experts per layer.
    pub fn new_glm5_flash(config: SpeculativeConfig) -> Self {
        Self::new(
            config,
            ExpertCacheMap::new_glm5_top_k_cached(DEFAULT_CACHED_EXPERTS_PER_LAYER),
            HybridStateCoordinator::new_glm5_flash(),
        )
    }

    /// Apply configured `cache_bonus_lambda` steering to raw draft probabilities.
    pub fn steer_draft_probs(&self, raw_probs: &[f32], cache_hit_scores: &[f32]) -> Vec<f32> {
        steer_draft_probs(raw_probs, cache_hit_scores, self.config.cache_bonus_lambda)
    }

    /// Apply configured `cache_bonus_lambda` steering to raw draft logits.
    pub fn steer_draft_logits(&self, raw_logits: &[f32], cache_hit_scores: &[f32]) -> Vec<f32> {
        steer_draft_logits(
            raw_logits,
            cache_hit_scores,
            self.config.cache_bonus_lambda,
            self.config.temperature,
            self.config.top_p,
        )
    }

    /// Execute lossless rejection sampling on a `DraftBatch`, update telemetry, and atomically commit
    /// or roll back ALL KDA layers, ALL Sparse MLA layers, AND `self.drafter.kv_cache`!
    pub fn verify_and_commit_round(
        &mut self,
        draft: &DraftBatch,
        tx: SpeculativeTx,
        kda_weights: &[&KdaWeights],
        target_probs_with_bonus: &[Vec<f32>],
        rng: &mut Rng,
    ) -> SpeculativeVerifyResult {
        let res = lossless_rejection_sample(
            &draft.tokens,
            &draft.steered_probs,
            target_probs_with_bonus,
            rng,
        );

        // Atomically commit `res.accept_count` across 34 KDA + 11 MLA + MTP KV cache!
        self.state.commit_or_rollback(tx, kda_weights, res.accept_count);
        self.drafter.rollback_kv(draft.mtp_base_kv_len + res.accept_count);

        self.stats.rounds += 1;
        self.stats.total_drafted += draft.tokens.len() as u64;
        self.stats.total_accepted += res.accept_count as u64;
        self.stats.total_emitted += res.emitted_tokens.len() as u64;
        self.stats.cumulative_cache_hit_rate += draft.mean_predicted_cache_hit as f64;

        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coding_profile::{optimize_coding_allocation, synthetic_coding_zipf_freqs};
    use crate::kda::{KDA_HEADS, KDA_HEAD_DIM, KDA_HIDDEN, KDA_PROJ};

    fn make_kda_weights(rng: &mut Rng) -> KdaWeights {
        let mut mk = |n: usize, s: f32| -> Vec<f32> {
            (0..n).map(|_| rng.next_normal() * s).collect()
        };
        KdaWeights {
            q_proj: mk(KDA_PROJ * KDA_HIDDEN, 0.01),
            k_proj: mk(KDA_PROJ * KDA_HIDDEN, 0.01),
            v_proj: mk(KDA_PROJ * KDA_HIDDEN, 0.01),
            o_proj: mk(KDA_HIDDEN * KDA_PROJ, 0.01),
            q_conv1d: mk(KDA_PROJ * 4, 0.2),
            k_conv1d: mk(KDA_PROJ * 4, 0.2),
            v_conv1d: mk(KDA_PROJ * 4, 0.2),
            f_a_proj: mk(KDA_HEAD_DIM * KDA_HIDDEN, 0.02),
            f_b_proj: mk(KDA_PROJ * KDA_HEAD_DIM, 0.02),
            a_log: vec![0.5; KDA_HEADS],
            dt_bias: vec![-1.0; KDA_PROJ],
            b_proj: mk(KDA_HEADS * KDA_HIDDEN, 0.02),
            g_a_proj: mk(KDA_HEAD_DIM * KDA_HIDDEN, 0.02),
            g_b_proj: mk(KDA_PROJ * KDA_HEAD_DIM, 0.02),
            o_norm: vec![1.0; KDA_HEAD_DIM],
            rms_eps: 1e-5,
        }
    }

    fn make_mla_weights(rng: &mut Rng) -> MlaWeights {
        let mut mk = |n: usize, s: f32| -> Vec<f32> {
            (0..n).map(|_| rng.next_normal() * s).collect()
        };
        MlaWeights {
            q_a_proj: mk(MLA_Q_LORA * MLA_HIDDEN, 0.01),
            q_a_norm: vec![1.0; MLA_Q_LORA],
            q_b_proj: mk(MLA_HEADS * MLA_HEAD_DIM * MLA_Q_LORA, 0.01),
            kv_a_proj: mk(MLA_KV_LORA * MLA_HIDDEN, 0.01),
            kv_a_norm: vec![1.0; MLA_KV_LORA],
            kv_b_proj: mk(MLA_HEADS * 2 * MLA_HEAD_DIM * MLA_KV_LORA, 0.01),
            o_proj: mk(MLA_HIDDEN * MLA_HEADS * MLA_HEAD_DIM, 0.01),
            idx_wq_b: mk(MLA_IDX_HEADS * MLA_IDX_DIM * MLA_Q_LORA, 0.01),
            idx_wk: mk(MLA_IDX_DIM * MLA_HIDDEN, 0.01),
            idx_k_norm_w: vec![1.0; MLA_IDX_DIM],
            idx_k_norm_b: vec![0.0; MLA_IDX_DIM],
            idx_weights_proj: mk(MLA_IDX_HEADS * MLA_HIDDEN, 0.01),
            rms_eps: 1e-5,
        }
    }

    #[test]
    fn test_glm5_hybrid_layer_partition_and_expert_cache_map() {
        // Verify exact 34 KDA + 11 Sparse MLA partition covers 0..45 with zero overlap.
        let mut seen = [false; GLM5_NUM_LAYERS];
        for &l in &GLM5_KDA_LAYERS {
            assert!(!seen[l], "duplicate layer {l}");
            seen[l] = true;
        }
        for &l in &GLM5_MLA_LAYERS {
            assert!(!seen[l], "duplicate layer {l}");
            seen[l] = true;
        }
        assert!(seen.iter().all(|&x| x), "must partition all 45 layers");

        // Verify integration with `coding_profile.rs` 124-expert cache allocation
        let freqs = synthetic_coding_zipf_freqs(MTP_NUM_EXPERTS, 0.85);
        let plan = optimize_coding_allocation("Test 32GB", &freqs, 42, 3.5, 26.5, 100);
        let hot_orders: Vec<Vec<usize>> = (0..42).map(|_| (0..MTP_NUM_EXPERTS).collect()).collect();
        let cmap = ExpertCacheMap::from_coding_allocation(&plan, &hot_orders);
        let expected_cached = plan.vram_q4_per_layer
            + plan.ram_q4_per_layer
            + plan.ram_q3_per_layer
            + plan.ram_q2_per_layer;
        assert_eq!(cmap.cached_count(3), expected_cached);
        assert_eq!(cmap.cached_count(44), expected_cached);
        assert_eq!(cmap.cached_count(0), 0); // Layer 0 is dense

        // 124-expert default map check
        let cmap124 = ExpertCacheMap::new_glm5_top_k_cached(DEFAULT_CACHED_EXPERTS_PER_LAYER);
        assert_eq!(cmap124.cached_count(3), 124);
        assert!(cmap124.is_cached(3, 123));
        assert!(!cmap124.is_cached(3, 124));
        let hit = cmap124.predicted_hit_rate(&[(3, &[0, 1, 200, 250]), (4, &[10, 20, 30, 280])]);
        assert!((hit - 5.0 / 8.0).abs() < 1e-6);
    }

    #[test]
    fn test_lossless_rejection_sampling_preserves_exact_target_under_heavy_cache_bias() {
        // Non-uniform target distribution P over 12 tokens
        let target_logits = [
            2.4f32, 1.8, 1.2, 0.9, 0.5, 0.1, -0.3, -0.6, -0.9, -1.2, -1.5, -2.0,
        ];
        let p = softmax_with_temperature_and_top_p(&target_logits, 1.0, 1.0);

        // Imperfect draft distribution Q_raw (different from P)
        let draft_logits = [
            1.6f32, 2.2, 0.8, 1.5, 0.2, 0.7, -0.1, -0.8, -0.2, -1.0, -0.5, -1.8,
        ];
        let q_raw = softmax_with_temperature_and_top_p(&draft_logits, 1.0, 1.0);

        // Cache hit scores strongly favor low-probability tail tokens (indices 5..12)
        // to stress-test extreme cache-bias distortion!
        let cache_hits = [
            0.05f32, 0.10, 0.15, 0.10, 0.20, 0.95, 1.00, 0.90, 0.95, 1.00, 0.85, 1.00,
        ];

        // Heavy cache steering: lambda = 3.0 -> exp(3.0) ≈ 20x boost on cached tokens!
        let q_steered = steer_draft_probs(&q_raw, &cache_hits, 3.0);

        // 1. Confirm steering genuinely increases draft cache hit rate AND heavily skews Q away from P!
        let raw_exp_hit: f64 = q_raw
            .iter()
            .zip(&cache_hits)
            .map(|(&q, &h)| (q as f64) * (h as f64))
            .sum();
        let steered_exp_hit: f64 = q_steered
            .iter()
            .zip(&cache_hits)
            .map(|(&q, &h)| (q as f64) * (h as f64))
            .sum();
        assert!(
            steered_exp_hit > raw_exp_hit + 0.45,
            "heavy cache steering should strongly boost draft cache hits: raw={raw_exp_hit:.3}, steered={steered_exp_hit:.3}"
        );
        let tv_pq: f64 = 0.5
            * p.iter()
                .zip(&q_steered)
                .map(|(&pv, &qv)| ((pv as f64) - (qv as f64)).abs())
                .sum::<f64>();
        assert!(
            tv_pq > 0.45,
            "expected heavy draft bias TV(P, Q_steered) > 0.45, got {tv_pq:.4}"
        );

        // 2. Exact analytical identity check:
        //    (a) Exact f64-normalized identity: Pr(emit = v) == P(v) to < 1e-12
        //    (b) Raw f32-vector identity: within f32 machine epsilon (< 1e-6)
        let p_sum: f64 = p.iter().map(|&v| v as f64).sum();
        let q_sum: f64 = q_steered.iter().map(|&v| v as f64).sum();
        let p64: Vec<f64> = p.iter().map(|&v| (v as f64) / p_sum).collect();
        let q64: Vec<f64> = q_steered.iter().map(|&v| (v as f64) / q_sum).collect();
        let sum_min: f64 = p64.iter().zip(&q64).map(|(&pv, &qv)| pv.min(qv)).sum();
        let reject_prob = 1.0 - sum_min;
        let sum_res: f64 = p64.iter().zip(&q64).map(|(&pv, &qv)| (pv - qv).max(0.0)).sum();
        for v in 0..p.len() {
            let pv = p64[v];
            let qv = q64[v];
            let exact_emit = qv * (pv / qv).min(1.0) + reject_prob * ((pv - qv).max(0.0) / sum_res);
            assert!(
                (exact_emit - pv).abs() < 1e-12,
                "analytical identity failed for token {v}: got {exact_emit}, expected {pv}"
            );
            assert!(
                (exact_emit - p[v] as f64).abs() < 1e-6,
                "f32 analytical tolerance failed for token {v}"
            );
        }

        // 3. Monte Carlo empirical verification over 250,000 trials!
        let n_trials = 250_000usize;
        let mut counts = vec![0usize; p.len()];
        let mut rng = Rng::new(0x5EC0_CAFE_1234);
        let dummy_bonus = p.clone();
        let target_pair = vec![p.clone(), dummy_bonus];
        let draft_pair = vec![q_steered.clone()];

        for _ in 0..n_trials {
            let d0 = sample_categorical(&q_steered, &mut rng);
            let res = lossless_rejection_sample(&[d0], &draft_pair, &target_pair, &mut rng);
            // Token 0 emitted is `d0` if accepted (accept_count == 1) or `final_token` if rejected (accept_count == 0)
            let tok0 = res.emitted_tokens[0] as usize;
            counts[tok0] += 1;
        }

        let mut max_abs_err = 0.0f64;
        let mut chi2 = 0.0f64;
        for v in 0..p.len() {
            let emp = (counts[v] as f64) / (n_trials as f64);
            let pv = p[v] as f64;
            max_abs_err = max_abs_err.max((emp - pv).abs());
            let exp_c = pv * (n_trials as f64);
            let diff = (counts[v] as f64) - exp_c;
            chi2 += (diff * diff) / exp_c;
        }
        assert!(
            max_abs_err < 0.004,
            "empirical distribution drifted from exact target P: max_abs_err={max_abs_err:.5}"
        );
        // 11 degrees of freedom: critical value at p=0.0001 is ~37.4; typical unbiased value is ~5..20.
        assert!(
            chi2 < 35.0,
            "Pearson chi-squared too large ({chi2:.2} on df=11): distribution biased!"
        );

        // 4. Multi-step B=4 joint distribution test on a 4-state Markov LM under heavy lambda=2.5 bias!
        // Target transitions P(next | prev)
        let target_trans: [[f32; 4]; 4] = [
            [0.50, 0.30, 0.15, 0.05],
            [0.10, 0.45, 0.35, 0.10],
            [0.20, 0.15, 0.40, 0.25],
            [0.35, 0.25, 0.20, 0.20],
        ];
        // Cache-biased draft transitions heavily favor tokens 2 & 3
        let markov_hits = [0.0f32, 0.1, 0.9, 1.0];
        let steered_trans: Vec<Vec<f32>> = target_trans
            .iter()
            .map(|row| steer_draft_probs(row, &markov_hits, 2.5))
            .collect();

        let mut pair_counts = [[0usize; 4]; 4];
        let mut total_pairs = 0usize;
        let mut rng2 = Rng::new(0xB4B4_9999);
        for _ in 0..60_000 {
            let start_tok = 0usize;
            // Draft B=4 tokens autoregressively using heavily biased `steered_trans`
            let mut d_toks = Vec::with_capacity(4);
            let mut d_probs = Vec::with_capacity(4);
            let mut prev = start_tok;
            for _ in 0..4 {
                let q = steered_trans[prev].clone();
                let tok = sample_categorical(&q, &mut rng2);
                d_toks.push(tok);
                d_probs.push(q);
                prev = tok as usize;
            }
            // Target distributions P_0..P_4 along the drafted path
            let mut t_probs = Vec::with_capacity(5);
            t_probs.push(target_trans[start_tok].to_vec());
            for &dt in &d_toks {
                t_probs.push(target_trans[dt as usize].to_vec());
            }
            let res = lossless_rejection_sample(&d_toks, &d_probs, &t_probs, &mut rng2);
            // Continue with exact target sampling if round emitted < 2 tokens so we measure exact P(x1, x2)
            let x1 = res.emitted_tokens[0] as usize;
            let x2 = if res.emitted_tokens.len() >= 2 {
                res.emitted_tokens[1] as usize
            } else {
                sample_categorical(&target_trans[x1], &mut rng2) as usize
            };
            pair_counts[x1][x2] += 1;
            total_pairs += 1;
        }
        for x1 in 0..4 {
            for x2 in 0..4 {
                let expected_joint = (target_trans[0][x1] as f64) * (target_trans[x1][x2] as f64);
                let empirical_joint = (pair_counts[x1][x2] as f64) / (total_pairs as f64);
                assert!(
                    (empirical_joint - expected_joint).abs() < 0.008,
                    "B=4 Markov joint P({x1},{x2}) mismatch: emp={empirical_joint:.4} vs exp={expected_joint:.4}"
                );
            }
        }
    }

    #[test]
    fn test_mtp_layer45_fusion_and_router_math() {
        let h = 16usize;
        let mut rng = Rng::new(0x4545_0001);
        let mut mk = |n: usize, s: f32| -> Vec<f32> {
            (0..n).map(|_| rng.next_normal() * s).collect()
        };

        // Verify `eh_proj(concat(enorm(e), hnorm(h)))`
        let fusion = MtpFusionWeights {
            hidden: h,
            enorm: vec![1.25; h],
            hnorm: vec![0.75; h],
            eh_proj: mk(h * 2 * h, 0.2),
            rms_eps: MTP_RMS_EPS,
        };
        let emb = mk(h, 1.0);
        let prev_h = mk(h, 1.0);
        let mut fused = vec![0.0f32; h];
        fusion.fuse(&emb, &prev_h, &mut fused);

        let mut e_n = vec![0.0f32; h];
        let mut h_n = vec![0.0f32; h];
        rms_norm(&emb, &fusion.enorm, MTP_RMS_EPS, &mut e_n);
        rms_norm(&prev_h, &fusion.hnorm, MTP_RMS_EPS, &mut h_n);
        for r in 0..h {
            let mut expected = 0.0f64;
            for c in 0..h {
                expected += (fusion.eh_proj[r * 2 * h + c] as f64) * (e_n[c] as f64);
                expected += (fusion.eh_proj[r * 2 * h + h + c] as f64) * (h_n[c] as f64);
            }
            assert!((fused[r] - expected as f32).abs() < 1e-5);
        }

        // Verify GLM-5 `noaux_tc` router: bias determines top-k selection, weights normalize raw sigmoid probs * 2.5
        let router = MtpRouterWeights {
            num_experts: 16,
            hidden: h,
            top_k: 4,
            routed_scaling_factor: MTP_ROUTED_SCALING,
            gate_w: mk(16 * h, 0.1),
            e_score_correction_bias: (0..16)
                .map(|i| if i >= 12 { 10.0 } else { -10.0 })
                .collect(),
        };
        let top4 = router.route(&fused);
        assert_eq!(top4.len(), 4);
        for &(eid, _) in &top4 {
            assert!(eid >= 12, "bias-boosted experts 12..16 must be selected, got {eid}");
        }
        let w_sum: f32 = top4.iter().map(|&(_, w)| w).sum();
        assert!(
            (w_sum - MTP_ROUTED_SCALING).abs() < 1e-5,
            "routed weights must sum to scaling factor 2.5, got {w_sum}"
        );
    }

    #[test]
    fn test_full_b4_draft_verify_rollback_all_accept_counts_0_to_4() {
        // Test complete B=4 draft -> verify -> atomic rollback/commit across BOTH KDA + Sparse MLA + MTP
        // for EVERY SINGLE `accept_count` in {0, 1, 2, 3, 4}, PLUS verify a follow-up decode step AFTER rollback!
        let mut rng = Rng::new(0xB400_53F1);
        let kda_w = make_kda_weights(&mut rng);
        let mla_w = make_mla_weights(&mut rng);

        // 7 token activations: [warmup_0, draft_0, draft_1, draft_2, draft_3, followup_next]
        let toks: Vec<Vec<f32>> = (0..6)
            .map(|_| (0..HIDDEN).map(|_| rng.next_normal() * 0.5).collect())
            .collect();

        // 1. Build exact sequential reference states after prefix `toks[0]` + `0..=4` draft tokens!
        let mut ref_kda = KdaState::new();
        let mut ref_mla = MlaKvCache::new();
        let mut tmp_k = vec![0.0f32; HIDDEN];
        let mut tmp_m = vec![0.0f32; MLA_HIDDEN];
        kda_w.step_decode(&toks[0], &mut ref_kda, &mut tmp_k);
        mla_w.step_decode_absorbed(&toks[0], &mut ref_mla, &mut tmp_m);

        let base_kda = ref_kda.clone();
        let base_mla = ref_mla.clone();

        let mut ref_kda_snaps = vec![base_kda.clone()];
        let mut ref_mla_snaps = vec![base_mla.clone()];
        let mut ref_kda_outs = vec![vec![0.0f32; HIDDEN]; 4];
        let mut ref_mla_outs = vec![vec![0.0f32; MLA_HIDDEN]; 4];

        for t in 0..4 {
            kda_w.step_decode(&toks[1 + t], &mut ref_kda, &mut ref_kda_outs[t]);
            mla_w.step_decode_absorbed(&toks[1 + t], &mut ref_mla, &mut ref_mla_outs[t]);
            ref_kda_snaps.push(ref_kda.clone());
            ref_mla_snaps.push(ref_mla.clone());
        }

        // 2. For EACH `accept_count` in 0..=4, execute full 2-phase Draft -> Verify -> Lossless Rejection -> Rollback!
        for accept_count in 0..=4usize {
            let mut state = HybridStateCoordinator::new(1, 1);
            state.kda_states[0] = base_kda.clone();
            state.mla_caches[0] = base_mla.clone();
            state.committed_len = 1;

            let mut decoder = CacheAwareSpeculativeDecoder::new(
                SpeculativeConfig {
                    draft_len: 4,
                    cache_bonus_lambda: 0.35,
                    temperature: 1.0,
                    top_p: 1.0,
                },
                ExpertCacheMap::new_glm5_top_k_cached(DEFAULT_CACHED_EXPERTS_PER_LAYER),
                state,
            );

            // Simulate Layer 45 MTP drafting B=4 tokens (pushes 4 latent entries onto MTP cache!)
            let mtp_base_len = 1usize;
            decoder.drafter.kv_cache.c_kv.push([0.25f32; MLA_KV_LORA]);
            decoder.drafter.kv_cache.idx_k.push([0.1f32; MLA_IDX_DIM]);
            for t in 0..4 {
                decoder.drafter.kv_cache.c_kv.push([(t + 1) as f32; MLA_KV_LORA]);
                decoder.drafter.kv_cache.idx_k.push([(t + 1) as f32; MLA_IDX_DIM]);
            }
            decoder.state.mtp_cache = decoder.drafter.kv_cache.clone();

            // Construct deterministic draft & target distributions so rejection happens at EXACTLY `accept_count`!
            // - For i < accept_count: P_i puts 1.0 on draft token 0 -> acceptance prob = 1.0 (guaranteed accept)
            // - For i == accept_count (if < 4): P_i puts 0.0 on draft token 0, 1.0 on token 1 -> guaranteed reject -> resamples 1!
            // - Bonus P_4 puts 1.0 on token 2.
            let draft_tokens = vec![0u32, 0, 0, 0];
            let draft_probs: Vec<Vec<f32>> = (0..4).map(|_| vec![1.0, 0.0, 0.0]).collect();
            let mut target_probs = Vec::with_capacity(5);
            for i in 0..4 {
                if i < accept_count {
                    target_probs.push(vec![1.0, 0.0, 0.0]);
                } else {
                    target_probs.push(vec![0.0, 1.0, 0.0]);
                }
            }
            target_probs.push(vec![0.0, 0.0, 1.0]);

            let draft = DraftBatch {
                tokens: draft_tokens,
                steered_probs: draft_probs,
                mean_predicted_cache_hit: 0.91,
                mtp_base_kv_len: mtp_base_len,
            };

            // Phase 1: Verify ALL B=4 draft tokens through KDA (zero-clone WY) and Sparse MLA!
            let mut tx = decoder.state.begin_speculative_verify(4, Some(mtp_base_len));
            let xs_refs: Vec<&[f32]> = toks[1..5].iter().map(|v| v.as_slice()).collect();
            let mut kda_verify_outs = vec![vec![0.0f32; HIDDEN]; 4];
            let mut mla_verify_outs = vec![vec![0.0f32; MLA_HIDDEN]; 4];

            decoder.state.verify_kda_layer(&mut tx, 0, &kda_w, &xs_refs, &mut kda_verify_outs);
            decoder.state.verify_mla_layer(&mut tx, 0, &mla_w, &xs_refs, &mut mla_verify_outs);

            // All 4 verification outputs MUST match sequential reference to < 1e-4!
            for t in 0..4 {
                let kd = kda_verify_outs[t]
                    .iter()
                    .zip(&ref_kda_outs[t])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let md = mla_verify_outs[t]
                    .iter()
                    .zip(&ref_mla_outs[t])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(kd < 1e-4, "accept={accept_count} KDA verify out[{t}] diff={kd}");
                assert!(md < 1e-4, "accept={accept_count} MLA verify out[{t}] diff={md}");
            }

            // Before commit, MLA tentatively holds 1 + 4 = 5 entries while KDA `s` is untouched!
            assert_eq!(decoder.state.mla_caches[0].len(), 5);

            // Phase 2: Lossless rejection sampling + Atomic Rollback/Commit!
            let res = decoder.verify_and_commit_round(
                &draft,
                tx,
                &[&kda_w],
                &target_probs,
                &mut rng,
            );

            assert_eq!(res.accept_count, accept_count);
            assert_eq!(res.accepted_tokens.len(), accept_count);
            assert_eq!(res.emitted_tokens.len(), accept_count + 1);
            assert_eq!(res.final_token, if accept_count < 4 { 1 } else { 2 });

            // Check atomic lengths across ALL state stores!
            let expected_len = 1 + accept_count;
            assert_eq!(decoder.state.committed_len, expected_len);
            assert_eq!(decoder.state.mla_caches[0].len(), expected_len);
            assert_eq!(decoder.drafter.kv_len(), mtp_base_len + accept_count);
            assert_eq!(decoder.state.mtp_cache.len(), mtp_base_len + accept_count);
            decoder.state.assert_invariants();

            // Check KDA `s` AND `conv1d` histories match exact sequential snapshot `ref_kda_snaps[accept_count]`!
            let max_s_diff = decoder.state.kda_states[0]
                .s
                .iter()
                .zip(&ref_kda_snaps[accept_count].s)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_s_diff < 1e-4,
                "accept={accept_count} KDA state.s rollback mismatch: {max_s_diff}"
            );
            for slot in 0..3 {
                for c in 0..KDA_PROJ {
                    assert!(
                        (decoder.state.kda_states[0].q_hist[slot][c]
                            - ref_kda_snaps[accept_count].q_hist[slot][c])
                            .abs()
                            < 1e-6,
                        "accept={accept_count} KDA q_hist mismatch"
                    );
                }
            }

            // Check MLA `c_kv` and `idx_k` match exact sequential snapshot `ref_mla_snaps[accept_count]`!
            assert_eq!(
                decoder.state.mla_caches[0].c_kv.len(),
                ref_mla_snaps[accept_count].c_kv.len()
            );
            for pos in 0..expected_len {
                for l in 0..MLA_KV_LORA {
                    assert!(
                        (decoder.state.mla_caches[0].c_kv[pos][l]
                            - ref_mla_snaps[accept_count].c_kv[pos][l])
                            .abs()
                            < 1e-6
                    );
                }
            }

            // 3. Post-rollback continuity proof: decode a fresh token `toks[5]` on BOTH rolled-back state
            //    and clean sequential snapshot, verifying identical outputs to < 1e-4!
            let mut post_kda_out = vec![0.0f32; HIDDEN];
            let mut post_mla_out = vec![0.0f32; MLA_HIDDEN];
            decoder.state.step_committed_token(
                &[&kda_w],
                &[toks[5].as_slice()],
                std::slice::from_mut(&mut post_kda_out),
                &[&mla_w],
                &[toks[5].as_slice()],
                std::slice::from_mut(&mut post_mla_out),
            );

            let mut ref_k_next = ref_kda_snaps[accept_count].clone();
            let mut ref_m_next = ref_mla_snaps[accept_count].clone();
            let mut ref_k_out = vec![0.0f32; HIDDEN];
            let mut ref_m_out = vec![0.0f32; MLA_HIDDEN];
            kda_w.step_decode(&toks[5], &mut ref_k_next, &mut ref_k_out);
            mla_w.step_decode_absorbed(&toks[5], &mut ref_m_next, &mut ref_m_out);

            let post_kd = post_kda_out
                .iter()
                .zip(&ref_k_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let post_md = post_mla_out
                .iter()
                .zip(&ref_m_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(post_kd < 1e-4, "accept={accept_count} post-rollback KDA continuity diff={post_kd}");
            assert!(post_md < 1e-4, "accept={accept_count} post-rollback MLA continuity diff={post_md}");
        }
    }

    #[test]
    fn test_full_45_layer_glm5_coordinator_mla_and_mtp_truncation() {
        // Instantiates the FULL 34-KDA + 11-MLA + 1-MTP GLM-5.3-Flash state layout and verifies
        // atomic rollback invariants across all 11 MLA caches + MTP cache for accept_count 0..=4!
        let mut coord = HybridStateCoordinator::new_glm5_flash();
        assert_eq!(coord.kda_states.len(), 34);
        assert_eq!(coord.mla_caches.len(), 11);

        // Seed 3 committed prefix positions across all 11 MLA layers + MTP
        for c in &mut coord.mla_caches {
            for t in 0..3 {
                c.c_kv.push([t as f32; MLA_KV_LORA]);
                c.idx_k.push([t as f32; MLA_IDX_DIM]);
            }
        }
        for t in 0..3 {
            coord.mtp_cache.c_kv.push([t as f32; MLA_KV_LORA]);
            coord.mtp_cache.idx_k.push([t as f32; MLA_IDX_DIM]);
        }
        coord.committed_len = 3;

        // Test atomic `commit_or_rollback` across ALL 34 KDA + 11 MLA + Layer 45 MTP for accept_count = 0..=4!
        let mut rng = Rng::new(0x4511_3400);
        let shared_kda_w = make_kda_weights(&mut rng);
        let kda_refs: Vec<&KdaWeights> = vec![&shared_kda_w; GLM5_NUM_KDA_LAYERS];

        for accept_count in 0..=4usize {
            let mut c_round = HybridStateCoordinator::new_glm5_flash();
            for c in &mut c_round.mla_caches {
                for t in 0..3 {
                    c.c_kv.push([t as f32; MLA_KV_LORA]);
                    c.idx_k.push([t as f32; MLA_IDX_DIM]);
                }
            }
            for t in 0..3 {
                c_round.mtp_cache.c_kv.push([t as f32; MLA_KV_LORA]);
                c_round.mtp_cache.idx_k.push([t as f32; MLA_IDX_DIM]);
            }
            c_round.committed_len = 3;

            let tx = c_round.begin_speculative_verify(4, Some(3));
            for c in &mut c_round.mla_caches {
                for t in 3..7 {
                    c.c_kv.push([t as f32; MLA_KV_LORA]);
                    c.idx_k.push([t as f32; MLA_IDX_DIM]);
                }
            }
            for t in 3..7 {
                c_round.mtp_cache.c_kv.push([t as f32; MLA_KV_LORA]);
                c_round.mtp_cache.idx_k.push([t as f32; MLA_IDX_DIM]);
            }

            c_round.commit_or_rollback(tx, &kda_refs, accept_count);
            assert_eq!(c_round.committed_len, 3 + accept_count);
            assert_eq!(c_round.mtp_cache.len(), 3 + accept_count);
            c_round.assert_invariants();
        }
        let _ = coord;
    }

    struct ToyTokenHead {
        vocab: usize,
        hidden: usize,
        embed_table: Vec<f32>,
        lm_head: Vec<f32>,
    }

    impl MtpTokenHead for ToyTokenHead {
        fn vocab_size(&self) -> usize {
            self.vocab
        }
        fn hidden_size(&self) -> usize {
            self.hidden
        }
        fn embed_token(&self, token_id: u32, out: &mut [f32]) {
            let base = (token_id as usize % self.vocab) * self.hidden;
            out.copy_from_slice(&self.embed_table[base..base + self.hidden]);
        }
        fn project_lm_head(&self, normed_hidden: &[f32], logits_out: &mut [f32]) {
            matvec(&self.lm_head, self.vocab, self.hidden, normed_hidden, logits_out);
        }
    }

    #[test]
    fn test_glm5_mtp_drafter_layer45_draft_sequence_and_rollback() {
        let mut rng = Rng::new(0x4545_BEEF);
        let self_attn = make_mla_weights(&mut rng);
        let mut mk = |n: usize, s: f32| -> Vec<f32> {
            (0..n).map(|_| rng.next_normal() * s).collect()
        };
        let weights = Glm5MtpLayerWeights {
            fusion: MtpFusionWeights {
                hidden: MTP_HIDDEN,
                enorm: vec![1.0; MTP_HIDDEN],
                hnorm: vec![1.0; MTP_HIDDEN],
                eh_proj: mk(MTP_HIDDEN * 2 * MTP_HIDDEN, 0.01),
                rms_eps: MTP_RMS_EPS,
            },
            input_layernorm: vec![1.0; MTP_HIDDEN],
            self_attn,
            index_kpool_compress_ape: vec![0.0; MTP_INDEX_KPOOL * MLA_IDX_DIM],
            index_kpool_compress_gate: vec![0.0; MLA_IDX_DIM * MTP_HIDDEN],
            post_attention_layernorm: vec![1.0; MTP_HIDDEN],
            router: MtpRouterWeights {
                num_experts: 16,
                hidden: MTP_HIDDEN,
                top_k: 4,
                routed_scaling_factor: MTP_ROUTED_SCALING,
                gate_w: mk(16 * MTP_HIDDEN, 0.01),
                e_score_correction_bias: vec![0.0; 16],
            },
            shared_expert: MtpSwiGluExpert {
                hidden: MTP_HIDDEN,
                inter: 16,
                gate_proj: mk(16 * MTP_HIDDEN, 0.02),
                up_proj: mk(16 * MTP_HIDDEN, 0.02),
                down_proj: mk(MTP_HIDDEN * 16, 0.02),
                swiglu_limit: MTP_SWIGLU_LIMIT,
            },
            shared_head_norm: vec![1.0; MTP_HIDDEN],
            index_share_for_mtp_iteration: true,
            rms_eps: MTP_RMS_EPS,
        };
        let head = ToyTokenHead {
            vocab: 16,
            hidden: MTP_HIDDEN,
            embed_table: mk(16 * MTP_HIDDEN, 0.2),
            lm_head: mk(16 * MTP_HIDDEN, 0.05),
        };
        let anchor_hidden = mk(MTP_HIDDEN, 0.5);
        let mut drafter = Glm5MtpDrafter::new();
        assert_eq!(drafter.kv_len(), 0);

        let cache_hits = vec![0.9f32, 0.85, 0.8, 0.75, 0.2, 0.2, 0.1, 0.1, 0.9, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1];
        let batch = drafter.draft_sequence(
            &weights,
            &ZeroRoutedExperts,
            &head,
            3,
            &anchor_hidden,
            4,
            1.0,
            0.95,
            0.4,
            |_| Some(cache_hits.clone()),
            &mut rng,
        );
        assert_eq!(batch.tokens.len(), 4);
        assert_eq!(batch.steered_probs.len(), 4);
        assert_eq!(batch.mtp_base_kv_len, 0);
        assert_eq!(drafter.kv_len(), 4);
        for q in &batch.steered_probs {
            let sum: f32 = q.iter().sum();
            assert!((sum - 1.0).abs() < 1e-4, "steered draft probs must sum to 1, got {sum}");
        }

        // Roll back to accept_count = 2 -> KV len must drop cleanly from 4 -> 2!
        drafter.rollback_kv(batch.mtp_base_kv_len + 2);
        assert_eq!(drafter.kv_len(), 2);
    }
}
