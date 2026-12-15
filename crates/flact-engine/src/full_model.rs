//! Complete 45-Layer + Layer 45 Native MTP Autoregressive & Speculative Generation Engine
//! for `GLM-5.3-Flash` (`Glm5Next`).
//!
//! Integrates all compiled FLACT artifacts from `/mnt/flact/glm53_compiled`:
//!   - `embed_head.flact_bb`: zero-copy single-row `embed_tokens` (`Q4LloydGroup` or `Bf16`, `< 1 µs`)
//!     + multi-threaded CPU / streaming RTX 4060 GPU `lm_head` (`~317 MB` VRAM, `< 50 MB` peak host RAM)
//!   - `final_norm.flact_bb`: final `RMSNorm(4096)` weight
//!   - **Dense KDA (`L0..=L2`, `inter = 12288`)**: `mHC(attn) -> RMSNorm -> KDA -> mHC -> mHC(ffn) -> RMSNorm -> Dense SwiGLU(+-10) -> mHC`
//!   - **MoE MLA (`L3,7,11,15,19,23,27,31,35,39,43`)**: `mHC(attn) -> RMSNorm -> NoPE Sparse MLA (Matrix-Absorbed + KV cache + Lightning Indexer top-2048) -> mHC -> mHC(ffn) -> RMSNorm -> Shared Q4 + 3-Tier Overlapped MoE -> mHC`
//!   - **MoE KDA (31 layers `L4..=L44` \ MLA)**: `mHC(attn) -> RMSNorm -> KDA (zero-clone WY B=4 verify + deferred commit) -> mHC -> mHC(ffn) -> RMSNorm -> Shared Q4 + 3-Tier Overlapped MoE -> mHC`
//!   - **Layer 45 Native MTP (`L45`)**: single-stream (NO mHC!) `concat(enorm(e), hnorm(h)) -> eh_proj -> RMSNorm -> NoPE Sparse MLA -> residual -> RMSNorm -> Shared Q4 + 3-Tier MoE -> residual -> shared_head.norm -> lm_head`
//!
//! Compiles and runs cleanly BOTH with `#[cfg(flact_cuda)]` (RTX 4060 SM 8.9 acceleration)
//! AND on portable CPU-only hosts (macOS / Linux without CUDA).

use crate::coding_profile::ExpertTier;
use crate::kda::{
    KdaState, GATE_LOWER_BOUND, KDA_CONV_K, KDA_HEADS, KDA_HEAD_DIM, KDA_HIDDEN, KDA_PROJ,
};
use crate::mhc::{rms_norm, MhcWeights, HC_DIM, HC_MULT, HIDDEN};
use crate::mla::{
    MlaKvCache, MLA_HEADS, MLA_HEAD_DIM, MLA_HIDDEN, MLA_IDX_DIM, MLA_IDX_HEADS, MLA_IDX_TOPK,
    MLA_KV_LORA, MLA_Q_LORA,
};
use crate::mtp::{
    lossless_rejection_sample, sample_categorical, steer_draft_probs, ExpertCacheMap,
    MtpTokenHead, GLM5_KDA_LAYERS, GLM5_MLA_LAYERS, GLM5_MTP_LAYER, GLM5_NUM_LAYERS,
};
use crate::tier_dispatcher::{
    extract_sign1_from_base2, AdaptiveKConfig, AlignedBounceBuf, CpuQ4Expert, CpuRamExpertStore,
    CpuSpinPool, DispatchedExpert, DispatcherConfig, HybridRankPolicy, LayerDispatchStats,
    LayerHeaderV1, ModelResidency, NvmeColdReader, OwnedBase2Expert, OwnedSign1Expert,
    SmartPrefetchRequest, TierDispatcher, BASE2_EXPERT_BYTES, DEFAULT_KEEP_K,
    DEFAULT_PREFETCH_BYTE_BUDGET, MAX_BATCH, SIGN1_EXPERT_BYTES,
};
use crate::tokenizer::{
    Glm5Tokenizer, ReasoningEffort, BASE_VOCAB_SIZE, EOS_TOKEN_IDS, VOCAB_SIZE,
};

use flact_compile::backbone_compile::{BbEncoding, BbLayerKind, FlactBackbone, FlactLayerQ4};
use flact_core::format_v2::{ExpertBase2View, FlactLayerV2, LayerHeaderV2, HEADER_V2_SIZE};
use flact_core::q4::{decode_row_q4_ref, LLOYD_Q4_F32};
use flact_core::wht::{inv_rwht_vec, rademacher_signs, rwht_vec, Rng};

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

// ============================================================================
// Architecture Constants & Core Stream / Activation Helpers
// ============================================================================

pub const GLM5_HIDDEN: usize = HIDDEN; // 4096
pub const GLM5_DENSE_INTER: usize = 12_288;
pub const GLM5_MOE_INTER: usize = 2048;
pub const GLM5_NUM_EXPERTS: usize = 288;
pub const GLM5_TOP_K: usize = 8;
pub const GLM5_ROUTED_SCALING: f32 = 2.5;
pub const GLM5_SWIGLU_LIMIT: f32 = 10.0;
pub const GLM5_RMS_EPS: f32 = 1e-5;
pub const GLM5_HC_EPS: f32 = 1e-6;
pub const GLM5_SINKHORN_ITERS: usize = 20;
pub const GLM5_VOCAB_SIZE: usize = VOCAB_SIZE; // 154_880
pub const GLM5_DENSE_LAYERS: usize = 3; // L0..=L2
pub const GLM5_TOTAL_UNITS: usize = 48; // embed_head + final_norm + L0..L44 (45) + L45 MTP (1)

/// Strategy used to collapse the 4-stream `mHC` residual tensor `[4, 4096]` back into a
/// single `[4096]` hidden vector after Layer 44.
///
/// In Hyper-Connections / `mHC` (`Glm5Next`), token embeddings are broadcast across all 4
/// streams (`[e, e, e, e]`, matching `x.unsqueeze(1).expand(-1, 4, -1)`), and after the last
/// transformer block the 4 streams are summed (`hidden_states.sum(dim=-2)`) before `final_norm`
/// (RMSNorm) and Layer 45 MTP `hnorm` (RMSNorm). Because RMSNorm is scale-invariant up to
/// `eps / 16` vs `eps`, `Sum` and `Mean` yield virtually identical normalized activations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MhcStreamReduce {
    /// `h[d] = x[0, d] + x[1, d] + x[2, d] + x[3, d]` (default Hyper-Connections / mHC collapse).
    Sum,
    /// `h[d] = 0.25 * (x[0, d] + x[1, d] + x[2, d] + x[3, d])`.
    Mean,
}

impl Default for MhcStreamReduce {
    fn default() -> Self {
        Self::Mean
    }
}

/// Initialize a 4-stream `mHC` hidden state (`[4 * 4096]`) from a single token embedding `[4096]`.
///
/// Matches `Glm5Next` / mHC `x.unsqueeze(1).expand(-1, 4, -1)` by replicating `embed` across all
/// 4 streams `[embed, embed, embed, embed]`. Layer 0's `hc_attn_base[0..4]` (`[-0.01, -8, -8, -8]`)
/// then weights stream 0 by `sigmoid(-0.01) ≈ 0.5` and streams 1..3 by `~0`, while `H_res`
/// preserves all 4 streams via doubly-stochastic Sinkhorn-20 mixing.
#[inline]
pub fn init_4stream_from_embed(embed: &[f32; GLM5_HIDDEN], x4_out: &mut [f32; HC_DIM]) {
    for s in 0..HC_MULT {
        x4_out[s * GLM5_HIDDEN..(s + 1) * GLM5_HIDDEN].copy_from_slice(embed);
    }
}

/// Generic-dimension slice variant of [`init_4stream_from_embed`].
#[inline]
pub fn init_4stream_slice(embed: &[f32], x4_out: &mut [f32]) {
    let h = embed.len();
    debug_assert_eq!(x4_out.len(), HC_MULT * h);
    for s in 0..HC_MULT {
        x4_out[s * h..(s + 1) * h].copy_from_slice(embed);
    }
}

/// Reduce a 4-stream `mHC` state (`[4 * 4096]`) into a single `[4096]` hidden state after Layer 44.
#[inline]
pub fn reduce_4stream_to_hidden(
    x4: &[f32; HC_DIM],
    mode: MhcStreamReduce,
    out: &mut [f32; GLM5_HIDDEN],
) {
    reduce_4stream_slice(x4, GLM5_HIDDEN, mode, out);
}

/// Generic-dimension slice variant of [`reduce_4stream_to_hidden`].
#[inline]
pub fn reduce_4stream_slice(x4: &[f32], hidden: usize, mode: MhcStreamReduce, out: &mut [f32]) {
    debug_assert_eq!(x4.len(), HC_MULT * hidden);
    debug_assert_eq!(out.len(), hidden);
    let scale = match mode {
        MhcStreamReduce::Sum => 1.0f32,
        MhcStreamReduce::Mean => 0.25f32,
    };
    let s0 = &x4[0..hidden];
    let s1 = &x4[hidden..2 * hidden];
    let s2 = &x4[2 * hidden..3 * hidden];
    let s3 = &x4[3 * hidden..4 * hidden];
    for d in 0..hidden {
        out[d] = (s0[d] + s1[d] + s2[d] + s3[d]) * scale;
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// GLM-5.3-Flash clamped SiLU activation (`gate.clamp(max=10.0)` then `silu(gate)`).
#[inline]
pub fn silu_clamped(x: f32) -> f32 {
    let g = x.min(GLM5_SWIGLU_LIMIT);
    g / (1.0 + (-g).exp())
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Exact IEEE-754 `f32 -> bf16` round-to-nearest-even conversion (preserves NaNs).
#[inline]
#[allow(dead_code)]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

/// Exact IEEE-754 `f32 -> binary16 (f16)` round-to-nearest-even conversion
/// (handles zero, signed subnormals, normal rounding, overflow to infinity, and NaNs).
#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        if frac == 0 {
            return sign | 0x7C00;
        }
        let payload = (frac >> 13) as u16;
        return sign | 0x7E00 | payload.max(1);
    }

    let shifted_exp = exp - 112; // (exp - 127) + 15
    if shifted_exp >= 31 {
        return sign | 0x7C00;
    }
    if shifted_exp <= 0 {
        if shifted_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - shifted_exp) as u32;
        let halfway = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = mant & mask;
        let mut sub = mant >> shift;
        if rem > halfway || (rem == halfway && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }

    let lsb = (frac >> 13) & 1;
    let rounded = frac + 0x0FFF + lsb;
    if (rounded & 0x0080_0000) != 0 {
        let new_exp = shifted_exp + 1;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((new_exp as u16) << 10);
    }
    sign | ((shifted_exp as u16) << 10) | ((rounded >> 13) as u16)
}

#[inline]
fn layer_norm_128(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mean = (x.iter().map(|&v| v as f64).sum::<f64>() / n as f64) as f32;
    let var = (x
        .iter()
        .map(|&v| {
            let d = (v - mean) as f64;
            d * d
        })
        .sum::<f64>()
        / n as f64) as f32;
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

/// Exact FP32 Dense SwiGLU (`gate`, `up`: `[inter, hidden]`, `down`: `[hidden, inter]`)
/// with GLM-5.3-Flash `swiglu_limit = 10.0`.
pub fn dense_swiglu_f32(
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    hidden: usize,
    inter: usize,
    x: &[f32],
    out: &mut [f32],
) {
    debug_assert_eq!(gate.len(), inter * hidden);
    debug_assert_eq!(up.len(), inter * hidden);
    debug_assert_eq!(down.len(), hidden * inter);
    debug_assert_eq!(x.len(), hidden);
    debug_assert_eq!(out.len(), hidden);

    let mut hid = vec![0.0f32; inter];
    for j in 0..inter {
        let gr = &gate[j * hidden..(j + 1) * hidden];
        let ur = &up[j * hidden..(j + 1) * hidden];
        let mut gv = 0.0f64;
        let mut uv = 0.0f64;
        for c in 0..hidden {
            let xc = x[c] as f64;
            gv += (gr[c] as f64) * xc;
            uv += (ur[c] as f64) * xc;
        }
        hid[j] = silu_clamped(gv as f32) * (uv as f32).clamp(-GLM5_SWIGLU_LIMIT, GLM5_SWIGLU_LIMIT);
    }
    for r in 0..hidden {
        let dr = &down[r * inter..(r + 1) * inter];
        let mut s = 0.0f64;
        for j in 0..inter {
            s += (dr[j] as f64) * (hid[j] as f64);
        }
        out[r] = s as f32;
    }
}

#[inline]
fn next_uniform_f64(rng: &mut Rng) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn is_mla_layer_idx(layer: usize) -> bool {
    GLM5_MLA_LAYERS.contains(&layer)
}

#[inline]
fn is_kda_layer_idx(layer: usize) -> bool {
    GLM5_KDA_LAYERS.contains(&layer)
}

// ============================================================================
// 1. Compiled Model Directory Inventory (`CompiledModelInventory`)
// ============================================================================

/// Status of one compiled unit (`embed_head`, `final_norm`, `L0..L44`, or `L45` MTP).
#[derive(Clone, Debug)]
pub struct CompiledUnitStatus {
    pub name: String,
    pub layer_idx: Option<usize>,
    pub expected_kind: BbLayerKind,
    pub bb_present: bool,
    pub bb_bytes: u64,
    pub flact2_present: bool,
    pub flact2_bytes: u64,
    pub flact4_present: bool,
    pub flact4_bytes: u64,
    pub ready: bool,
}

impl CompiledUnitStatus {
    pub fn total_bytes(&self) -> u64 {
        self.bb_bytes + self.flact2_bytes + self.flact4_bytes
    }
}

/// Complete inventory of a compiled `GLM-5.3-Flash` directory (all 48 units).
#[derive(Clone, Debug)]
pub struct CompiledModelInventory {
    pub compiled_dir: PathBuf,
    pub embed_head: CompiledUnitStatus,
    pub final_norm: CompiledUnitStatus,
    pub dense_layers: Vec<CompiledUnitStatus>, // L0..=L2
    pub moe_layers: Vec<CompiledUnitStatus>,   // L3..=L44
    pub mtp_layer: CompiledUnitStatus,         // L45
    pub ready_units: usize,
    pub total_units: usize,
    pub total_bytes: u64,
    pub total_gb: f64,
    pub full_45l_ready: bool,
    pub mtp_ready: bool,
}

fn file_size_if_exists(path: &Path) -> (bool, u64) {
    match fs::metadata(path) {
        Ok(meta) if meta.is_file() && meta.len() > 0 => (true, meta.len()),
        _ => (false, 0),
    }
}

impl CompiledModelInventory {
    /// Scan `compiled_dir` and report exact completion status of all 48 compilation units
    /// (`embed_head`, `final_norm`, `L0..L2` dense, `L3..L44` MoE, `L45` MTP).
    pub fn scan(compiled_dir: &Path) -> Self {
        let (eh_ok, eh_b) = file_size_if_exists(&compiled_dir.join("embed_head.flact_bb"));
        let embed_head = CompiledUnitStatus {
            name: "embed_head".to_string(),
            layer_idx: None,
            expected_kind: BbLayerKind::GlobalEmbedHead,
            bb_present: eh_ok,
            bb_bytes: eh_b,
            flact2_present: false,
            flact2_bytes: 0,
            flact4_present: false,
            flact4_bytes: 0,
            ready: eh_ok,
        };

        let (fn_ok, fn_b) = file_size_if_exists(&compiled_dir.join("final_norm.flact_bb"));
        let final_norm = CompiledUnitStatus {
            name: "final_norm".to_string(),
            layer_idx: None,
            expected_kind: BbLayerKind::GlobalFinalNorm,
            bb_present: fn_ok,
            bb_bytes: fn_b,
            flact2_present: false,
            flact2_bytes: 0,
            flact4_present: false,
            flact4_bytes: 0,
            ready: fn_ok,
        };

        let mut dense_layers = Vec::with_capacity(GLM5_DENSE_LAYERS);
        for l in 0..GLM5_DENSE_LAYERS {
            let (bb_ok, bb_b) =
                file_size_if_exists(&compiled_dir.join(format!("layer_{l}.flact_bb")));
            dense_layers.push(CompiledUnitStatus {
                name: format!("layer_{l}"),
                layer_idx: Some(l),
                expected_kind: BbLayerKind::DenseKda,
                bb_present: bb_ok,
                bb_bytes: bb_b,
                flact2_present: false,
                flact2_bytes: 0,
                flact4_present: false,
                flact4_bytes: 0,
                ready: bb_ok,
            });
        }

        let mut moe_layers = Vec::with_capacity(GLM5_NUM_LAYERS - GLM5_DENSE_LAYERS);
        for l in GLM5_DENSE_LAYERS..GLM5_NUM_LAYERS {
            let (bb_ok, bb_b) =
                file_size_if_exists(&compiled_dir.join(format!("layer_{l}.flact_bb")));
            let (v2_ok, v2_b) =
                file_size_if_exists(&compiled_dir.join(format!("layer_{l}.flact2")));
            let (q4_ok, q4_b) =
                file_size_if_exists(&compiled_dir.join(format!("layer_{l}_coding_q4.flact4")));
            let expected_kind = if is_mla_layer_idx(l) {
                BbLayerKind::MoeMla
            } else {
                BbLayerKind::MoeKda
            };
            moe_layers.push(CompiledUnitStatus {
                name: format!("layer_{l}"),
                layer_idx: Some(l),
                expected_kind,
                bb_present: bb_ok,
                bb_bytes: bb_b,
                flact2_present: v2_ok,
                flact2_bytes: v2_b,
                flact4_present: q4_ok,
                flact4_bytes: q4_b,
                ready: bb_ok && v2_ok,
            });
        }

        let (mtp_bb_ok, mtp_bb_b) =
            file_size_if_exists(&compiled_dir.join(format!("layer_{GLM5_MTP_LAYER}.flact_bb")));
        let (mtp_v2_ok, mtp_v2_b) =
            file_size_if_exists(&compiled_dir.join(format!("layer_{GLM5_MTP_LAYER}.flact2")));
        let (mtp_q4_ok, mtp_q4_b) = file_size_if_exists(
            &compiled_dir.join(format!("layer_{GLM5_MTP_LAYER}_coding_q4.flact4")),
        );
        let mtp_layer = CompiledUnitStatus {
            name: format!("layer_{GLM5_MTP_LAYER}"),
            layer_idx: Some(GLM5_MTP_LAYER),
            expected_kind: BbLayerKind::MtpMla,
            bb_present: mtp_bb_ok,
            bb_bytes: mtp_bb_b,
            flact2_present: mtp_v2_ok,
            flact2_bytes: mtp_v2_b,
            flact4_present: mtp_q4_ok,
            flact4_bytes: mtp_q4_b,
            ready: mtp_bb_ok && mtp_v2_ok,
        };

        let mut ready_units = 0usize;
        let mut total_bytes = 0u64;
        for u in std::iter::once(&embed_head)
            .chain(std::iter::once(&final_norm))
            .chain(dense_layers.iter())
            .chain(moe_layers.iter())
            .chain(std::iter::once(&mtp_layer))
        {
            if u.ready {
                ready_units += 1;
            }
            total_bytes += u.total_bytes();
        }

        let full_45l_ready = embed_head.ready
            && final_norm.ready
            && dense_layers.iter().all(|u| u.ready)
            && moe_layers.iter().all(|u| u.ready);
        let mtp_ready = mtp_layer.ready;

        Self {
            compiled_dir: compiled_dir.to_path_buf(),
            embed_head,
            final_norm,
            dense_layers,
            moe_layers,
            mtp_layer,
            ready_units,
            total_units: GLM5_TOTAL_UNITS,
            total_bytes,
            total_gb: (total_bytes as f64) / 1e9,
            full_45l_ready,
            mtp_ready,
        }
    }

    /// Names of all units that are not yet ready on disk.
    pub fn missing_units(&self) -> Vec<String> {
        let mut missing = Vec::new();
        for u in std::iter::once(&self.embed_head)
            .chain(std::iter::once(&self.final_norm))
            .chain(self.dense_layers.iter())
            .chain(self.moe_layers.iter())
            .chain(std::iter::once(&self.mtp_layer))
        {
            if !u.ready {
                missing.push(u.name.clone());
            }
        }
        missing
    }

    /// Compact one-line status report suitable for CLI logs.
    pub fn summary_line(&self) -> String {
        let d_ok = self.dense_layers.iter().filter(|u| u.ready).count();
        let m_ok = self.moe_layers.iter().filter(|u| u.ready).count();
        format!(
            "{}/{} units ({:.2} GB) | embed={} norm={} dense={}/3 moe={}/42 mtp={} | full_45l_ready={}",
            self.ready_units,
            self.total_units,
            self.total_gb,
            self.embed_head.ready,
            self.final_norm.ready,
            d_ok,
            m_ok,
            self.mtp_ready,
            self.full_45l_ready
        )
    }
}

// ============================================================================
// 2. Global Embedding & Output Head (`EmbedHeadStore`)
// ============================================================================

/// Zero-copy global embedding lookup (`embed_tokens.weight`), final RMSNorm (`norm.weight`),
/// and multi-threaded CPU / RTX 4060 streaming GPU language-model head (`lm_head.weight`).
pub struct EmbedHeadStore {
    embed_head_bb: FlactBackbone,
    final_norm_weight: Vec<f32>,
    vocab_size: usize,
    hidden_size: usize,
    embed_encoding: BbEncoding,
    lm_head_encoding: BbEncoding,
    cpu_threads: usize,
    #[cfg(flact_cuda)]
    gpu_lm_head: Option<cuda_backend::GpuLmHead>,
}

impl EmbedHeadStore {
    /// Load `embed_head.flact_bb` and `final_norm.flact_bb` from `compiled_dir` with default
    /// settings (uploads `lm_head` streamingly onto RTX 4060 when compiled with `flact_cuda`).
    pub fn load(compiled_dir: &Path) -> Result<Self, String> {
        let default_threads = thread::available_parallelism()
            .map(|n| n.get().min(14))
            .unwrap_or(8);
        Self::load_with_options(compiled_dir, cfg!(flact_cuda), default_threads)
    }

    /// Load `embed_head.flact_bb` and `final_norm.flact_bb` with explicit GPU/CPU options.
    pub fn load_with_options(
        compiled_dir: &Path,
        use_gpu_lm_head: bool,
        cpu_threads: usize,
    ) -> Result<Self, String> {
        let eh_path = compiled_dir.join("embed_head.flact_bb");
        let fn_path = compiled_dir.join("final_norm.flact_bb");
        let embed_head_bb = FlactBackbone::open(&eh_path)?;
        let final_norm_bb = FlactBackbone::open(&fn_path)?;

        let emb_entry = embed_head_bb
            .entry("embed_tokens.weight")
            .ok_or_else(|| format!("embed_tokens.weight missing in {:?}", eh_path))?;
        let head_entry = embed_head_bb
            .entry("lm_head.weight")
            .ok_or_else(|| format!("lm_head.weight missing in {:?}", eh_path))?;

        let emb_shape = emb_entry.shape_vec();
        let head_shape = head_entry.shape_vec();
        if emb_shape.len() != 2 || head_shape.len() != 2 {
            return Err(format!(
                "expected 2D embed/lm_head shapes, got embed={emb_shape:?} lm_head={head_shape:?}"
            ));
        }
        if emb_shape != head_shape {
            return Err(format!(
                "embed_tokens shape {emb_shape:?} != lm_head shape {head_shape:?}"
            ));
        }
        let vocab_size = emb_shape[0];
        let hidden_size = emb_shape[1];
        let embed_encoding = emb_entry.encoding;
        let lm_head_encoding = head_entry.encoding;

        let (_, final_norm_weight) = if final_norm_bb.entry("norm.weight").is_some() {
            final_norm_bb.read_f32("norm.weight")?
        } else if final_norm_bb
            .entry("model.language_model.norm.weight")
            .is_some()
        {
            final_norm_bb.read_f32("model.language_model.norm.weight")?
        } else {
            return Err(format!(
                "final norm tensor missing in {:?} (expected 'norm.weight')",
                fn_path
            ));
        };
        if final_norm_weight.len() != hidden_size {
            return Err(format!(
                "final_norm len {} != hidden_size {}",
                final_norm_weight.len(),
                hidden_size
            ));
        }

        #[cfg(flact_cuda)]
        let gpu_lm_head = if use_gpu_lm_head && (hidden_size % 128 == 0) {
            let head = cuda_backend::GpuLmHead::from_bb_native(
                &embed_head_bb,
                "lm_head.weight",
            )?;
            fadvise_dontneed_path(&eh_path);
            Some(head)
        } else {
            None
        };
        #[cfg(not(flact_cuda))]
        let _ = use_gpu_lm_head;

        Ok(Self {
            embed_head_bb,
            final_norm_weight,
            vocab_size,
            hidden_size,
            embed_encoding,
            lm_head_encoding,
            cpu_threads: cpu_threads.max(1),
            #[cfg(flact_cuda)]
            gpu_lm_head,
        })
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    #[inline]
    pub fn embed_encoding(&self) -> BbEncoding {
        self.embed_encoding
    }

    #[inline]
    pub fn lm_head_encoding(&self) -> BbEncoding {
        self.lm_head_encoding
    }

    #[inline]
    pub fn final_norm_weight(&self) -> &[f32] {
        &self.final_norm_weight
    }

    #[inline]
    pub fn is_lm_head_on_gpu(&self) -> bool {
        #[cfg(flact_cuda)]
        {
            self.gpu_lm_head.is_some()
        }
        #[cfg(not(flact_cuda))]
        {
            false
        }
    }

    #[cfg(flact_cuda)]
    #[inline]
    pub(crate) fn gpu_lm_head(&self) -> Option<&cuda_backend::GpuLmHead> {
        self.gpu_lm_head.as_ref()
    }

    /// Zero-allocation single-row embedding lookup directly from mmap'd `embed_head.flact_bb`
    /// (`< 1 µs` for 4096-dim `Q4LloydGroup` or `Bf16`, never materializing the `[154880, 4096]` table).
    #[inline]
    pub fn lookup_embed(&self, token_id: u32, out: &mut [f32; GLM5_HIDDEN]) {
        self.lookup_embed_slice(token_id, out)
            .expect("lookup_embed out-of-bounds or hidden_size != 4096");
    }

    /// Generic-dimension zero-allocation single-row embedding lookup directly from mmap.
    pub fn lookup_embed_slice(&self, token_id: u32, out: &mut [f32]) -> Result<(), String> {
        let row = token_id as usize;
        if row >= self.vocab_size {
            return Err(format!(
                "token_id {token_id} out of vocab range {}",
                self.vocab_size
            ));
        }
        if out.len() != self.hidden_size {
            return Err(format!(
                "embed output len {} != hidden_size {}",
                out.len(),
                self.hidden_size
            ));
        }

        let cols = self.hidden_size;
        match self.embed_encoding {
            BbEncoding::Q4LloydGroup => {
                let (e, packed, scales) = self.embed_head_bb.raw_q4_slices("embed_tokens.weight")?;
                let g = e.group_size as usize;
                let groups_per_row = cols / g;
                let row_packed_bytes = cols / 2;
                let g_packed_bytes = g / 2;
                let p_off = row * row_packed_bytes;
                let s_off = row * groups_per_row;
                for gi in 0..groups_per_row {
                    decode_row_q4_ref(
                        &packed[p_off + gi * g_packed_bytes..p_off + (gi + 1) * g_packed_bytes],
                        scales[s_off + gi],
                        &mut out[gi * g..(gi + 1) * g],
                    );
                }
            }
            BbEncoding::Bf16 => {
                let (_, raw) = self.embed_head_bb.raw_bytes("embed_tokens.weight")?;
                let row_bytes = &raw[row * cols * 2..(row + 1) * cols * 2];
                for c in 0..cols {
                    let bits = u16::from_le_bytes([row_bytes[2 * c], row_bytes[2 * c + 1]]);
                    out[c] = bf16_to_f32(bits);
                }
            }
            BbEncoding::F32 => {
                let (_, raw) = self.embed_head_bb.raw_bytes("embed_tokens.weight")?;
                let row_bytes = &raw[row * cols * 4..(row + 1) * cols * 4];
                for c in 0..cols {
                    let o = 4 * c;
                    out[c] = f32::from_le_bytes([
                        row_bytes[o],
                        row_bytes[o + 1],
                        row_bytes[o + 2],
                        row_bytes[o + 3],
                    ]);
                }
            }
        }
        Ok(())
    }

    /// Apply global final RMSNorm (`final_norm.flact_bb`, `eps = 1e-5`).
    #[inline]
    pub fn apply_final_norm(&self, x: &[f32], out: &mut [f32]) {
        rms_norm(x, &self.final_norm_weight, GLM5_RMS_EPS, out);
    }

    /// Project a single normalized hidden vector `[hidden]` -> logits `[vocab]`.
    pub fn project_lm_head(&self, normed_hidden: &[f32], logits_out: &mut [f32]) -> Result<(), String> {
        self.project_lm_head_batch(normed_hidden, 1, logits_out)
    }

    /// Project a batch (`1..=4`) of normalized hidden vectors `[batch, hidden]` -> `[batch, vocab]`.
    /// Uses RTX 4060 `flact_gpu_q4_gemv_b` when available, otherwise zero-copy multi-threaded CPU
    /// `Q4LloydGroup` / `Bf16` / `F32` projection directly over the mmap'd `embed_head.flact_bb`.
    pub fn project_lm_head_batch(
        &self,
        normed_hidden_batch: &[f32],
        batch: usize,
        logits_out: &mut [f32],
    ) -> Result<(), String> {
        if batch == 0 {
            return Ok(());
        }
        if normed_hidden_batch.len() < batch * self.hidden_size {
            return Err("normed_hidden_batch too small for lm_head".into());
        }
        if logits_out.len() < batch * self.vocab_size {
            return Err("logits_out too small for lm_head".into());
        }

        #[cfg(flact_cuda)]
        if let Some(ref gpu_head) = self.gpu_lm_head {
            if batch <= MAX_BATCH {
                return gpu_head.project_batch(
                    &normed_hidden_batch[..batch * self.hidden_size],
                    batch,
                    &mut logits_out[..batch * self.vocab_size],
                );
            }
        }

        self.project_lm_head_cpu_batch(normed_hidden_batch, batch, logits_out)
    }

    /// Multi-threaded zero-copy CPU `lm_head` projection directly over mmap'd `embed_head.flact_bb`.
    pub fn project_lm_head_cpu_batch(
        &self,
        normed_hidden_batch: &[f32],
        batch: usize,
        logits_out: &mut [f32],
    ) -> Result<(), String> {
        let vocab = self.vocab_size;
        let cols = self.hidden_size;
        let n_threads = if vocab >= 1024 {
            self.cpu_threads.min(vocab / 256).max(1)
        } else {
            1
        };

        match self.lm_head_encoding {
            BbEncoding::Q4LloydGroup => {
                let (e, packed, scales) = self.embed_head_bb.raw_q4_slices("lm_head.weight")?;
                let g = e.group_size as usize;
                let groups_per_row = cols / g;
                let row_packed_bytes = cols / 2;
                let g_packed_bytes = g / 2;

                let run_chunk = |r0: usize, r1: usize, out_slice: &mut [f32]| {
                    for b in 0..batch {
                        let x = &normed_hidden_batch[b * cols..(b + 1) * cols];
                        let dst_base = b * vocab;
                        for r in r0..r1 {
                            let p_row = &packed[r * row_packed_bytes..(r + 1) * row_packed_bytes];
                            let s_row = &scales[r * groups_per_row..(r + 1) * groups_per_row];
                            let mut acc = 0.0f32;
                            for gi in 0..groups_per_row {
                                let gb = &p_row[gi * g_packed_bytes..(gi + 1) * g_packed_bytes];
                                let xg = &x[gi * g..(gi + 1) * g];
                                let mut gdot = 0.0f32;
                                for j in 0..g_packed_bytes {
                                    let byte = gb[j];
                                    let lo = LLOYD_Q4_F32[(byte & 0x0F) as usize];
                                    let hi = LLOYD_Q4_F32[((byte >> 4) & 0x0F) as usize];
                                    gdot += lo * xg[2 * j] + hi * xg[2 * j + 1];
                                }
                                acc += gdot * s_row[gi];
                            }
                            out_slice[dst_base + r] = acc;
                        }
                    }
                };

                if n_threads <= 1 {
                    run_chunk(0, vocab, logits_out);
                } else {
                    let rows_per_t = (vocab + n_threads - 1) / n_threads;
                    let out_ptr = logits_out.as_mut_ptr() as usize;
                    thread::scope(|scope| {
                        for t in 0..n_threads {
                            let r0 = t * rows_per_t;
                            let r1 = (r0 + rows_per_t).min(vocab);
                            if r0 >= r1 {
                                break;
                            }
                            scope.spawn(move || {
                                for b in 0..batch {
                                    let x = &normed_hidden_batch[b * cols..(b + 1) * cols];
                                    let dst = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (out_ptr as *mut f32).add(b * vocab + r0),
                                            r1 - r0,
                                        )
                                    };
                                    for (local_i, r) in (r0..r1).enumerate() {
                                        let p_row =
                                            &packed[r * row_packed_bytes..(r + 1) * row_packed_bytes];
                                        let s_row =
                                            &scales[r * groups_per_row..(r + 1) * groups_per_row];
                                        let mut acc = 0.0f32;
                                        for gi in 0..groups_per_row {
                                            let gb =
                                                &p_row[gi * g_packed_bytes..(gi + 1) * g_packed_bytes];
                                            let xg = &x[gi * g..(gi + 1) * g];
                                            let mut gdot = 0.0f32;
                                            for j in 0..g_packed_bytes {
                                                let byte = gb[j];
                                                let lo = LLOYD_Q4_F32[(byte & 0x0F) as usize];
                                                let hi = LLOYD_Q4_F32[((byte >> 4) & 0x0F) as usize];
                                                gdot += lo * xg[2 * j] + hi * xg[2 * j + 1];
                                            }
                                            acc += gdot * s_row[gi];
                                        }
                                        dst[local_i] = acc;
                                    }
                                }
                            });
                        }
                    });
                }
            }
            BbEncoding::Bf16 => {
                let (_, raw) = self.embed_head_bb.raw_bytes("lm_head.weight")?;
                let rows_per_t = (vocab + n_threads - 1) / n_threads;
                let out_ptr = logits_out.as_mut_ptr() as usize;
                thread::scope(|scope| {
                    for t in 0..n_threads {
                        let r0 = t * rows_per_t;
                        let r1 = (r0 + rows_per_t).min(vocab);
                        if r0 >= r1 {
                            break;
                        }
                        scope.spawn(move || {
                            for b in 0..batch {
                                let x = &normed_hidden_batch[b * cols..(b + 1) * cols];
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (out_ptr as *mut f32).add(b * vocab + r0),
                                        r1 - r0,
                                    )
                                };
                                for (local_i, r) in (r0..r1).enumerate() {
                                    let row_b = &raw[r * cols * 2..(r + 1) * cols * 2];
                                    let mut acc = 0.0f64;
                                    for c in 0..cols {
                                        let w = bf16_to_f32(u16::from_le_bytes([
                                            row_b[2 * c],
                                            row_b[2 * c + 1],
                                        ]));
                                        acc += (w as f64) * (x[c] as f64);
                                    }
                                    dst[local_i] = acc as f32;
                                }
                            }
                        });
                    }
                });
            }
            BbEncoding::F32 => {
                let (_, raw) = self.embed_head_bb.raw_bytes("lm_head.weight")?;
                for b in 0..batch {
                    let x = &normed_hidden_batch[b * cols..(b + 1) * cols];
                    for r in 0..vocab {
                        let row_b = &raw[r * cols * 4..(r + 1) * cols * 4];
                        let mut acc = 0.0f64;
                        for c in 0..cols {
                            let o = 4 * c;
                            let w = f32::from_le_bytes([
                                row_b[o],
                                row_b[o + 1],
                                row_b[o + 2],
                                row_b[o + 3],
                            ]);
                            acc += (w as f64) * (x[c] as f64);
                        }
                        logits_out[b * vocab + r] = acc as f32;
                    }
                }
            }
        }
        Ok(())
    }
}

impl MtpTokenHead for EmbedHeadStore {
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    fn embed_token(&self, token_id: u32, out: &mut [f32]) {
        self.lookup_embed_slice(token_id, out)
            .expect("EmbedHeadStore::embed_token failed");
    }

    fn project_lm_head(&self, normed_hidden: &[f32], logits_out: &mut [f32]) {
        EmbedHeadStore::project_lm_head(self, normed_hidden, logits_out)
            .expect("EmbedHeadStore::project_lm_head failed");
    }
}

// ============================================================================
// 3. Sampling Configuration & Exact Greedy / Top-K / Top-P / Repetition Penalty
// ============================================================================

/// Token sampling parameters supporting greedy (`temperature <= 0.0`), `top_k`, nucleus `top_p`,
/// and Keskar/HuggingFace `repetition_penalty`.
#[derive(Clone, Debug)]
pub struct SamplingConfig {
    /// Softmax temperature (`<= 0.0` enables exact deterministic greedy argmax).
    pub temperature: f32,
    /// Nucleus sampling cumulative probability threshold (`0.0 < top_p < 1.0`).
    pub top_p: f32,
    /// Keep at most `top_k` highest-logit tokens (`0` = disabled).
    pub top_k: usize,
    /// Repetition penalty (`1.0` = disabled; `> 1.0` penalizes previously seen tokens).
    pub repetition_penalty: f32,
    /// Deterministic PRNG seed for reproducible sampling.
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 0,
            repetition_penalty: 1.0,
            seed: 42,
        }
    }
}

impl SamplingConfig {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            seed: 0,
        }
    }

    /// Sliding window (`penalty_last_n = 64`) for repetition penalty so short-phrase loops are
    /// suppressed without penalizing syntax/keywords/EOS from earlier turns or long code blocks.
    pub const REP_PENALTY_WINDOW: usize = 64;

    /// Apply Keskar / HuggingFace `RepetitionPenaltyLogitsProcessor` in place over the trailing
    /// `REP_PENALTY_WINDOW` (64) seen tokens (each unique seen token is penalized once: positive
    /// logits divided by `penalty`, negative logits multiplied).
    pub fn apply_repetition_penalty(logits: &mut [f32], seen_tokens: &[u32], penalty: f32) {
        if (penalty - 1.0).abs() < 1e-6 || seen_tokens.is_empty() {
            return;
        }
        let n = logits.len().min(BASE_VOCAB_SIZE);
        let win = &seen_tokens[seen_tokens.len().saturating_sub(Self::REP_PENALTY_WINDOW)..];
        let mut uniq = HashSet::with_capacity(win.len());
        for &tok in win {
            let idx = tok as usize;
            if idx < n && uniq.insert(idx) {
                let v = logits[idx];
                logits[idx] = if v > 0.0 { v / penalty } else { v * penalty };
            }
        }
    }

    /// Convert raw logits into a normalized probability vector applying `repetition_penalty`,
    /// `temperature`, `top_k`, and nucleus `top_p`.
    pub fn logits_to_probs(&self, raw_logits: &[f32], seen_tokens: &[u32]) -> Vec<f32> {
        let n = raw_logits.len();
        if n == 0 {
            return Vec::new();
        }
        let mut logits = raw_logits.to_vec();
        Self::apply_repetition_penalty(&mut logits, seen_tokens, self.repetition_penalty);

        if self.temperature <= 0.0 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            let mut probs = vec![0.0f32; n];
            probs[best_i] = 1.0;
            return probs;
        }

        // Optional top_k truncation in logit space
        if self.top_k > 0 && self.top_k < n {
            let mut order: Vec<usize> = (0..n).collect();
            let k = self.top_k;
            order.select_nth_unstable_by(k, |&a, &b| {
                logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b))
            });
            let mut keep = vec![false; n];
            for &idx in &order[..k] {
                keep[idx] = true;
            }
            for i in 0..n {
                if !keep[i] {
                    logits[i] = f32::NEG_INFINITY;
                }
            }
        }

        let inv_t = 1.0 / (self.temperature as f64);
        let mut max_z = f64::NEG_INFINITY;
        for &z in &logits {
            if z.is_finite() {
                let s = (z as f64) * inv_t;
                if s > max_z {
                    max_z = s;
                }
            }
        }
        if !max_z.is_finite() {
            let mut probs = vec![0.0f32; n];
            probs[0] = 1.0;
            return probs;
        }

        let mut probs = vec![0.0f64; n];
        let mut sum = 0.0f64;
        for i in 0..n {
            if logits[i].is_finite() {
                let e = ((logits[i] as f64) * inv_t - max_z).exp();
                probs[i] = e;
                sum += e;
            }
        }
        let inv_sum = 1.0 / sum.max(1e-30);
        for p in &mut probs {
            *p *= inv_sum;
        }

        if self.top_p > 0.0 && self.top_p < 1.0 {
            // Only sort indices with non-negligible probability (huge win on 154,880 vocab!)
            let mut order: Vec<usize> = (0..n).filter(|&i| probs[i] > 0.0).collect();
            order.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
            let mut cum = 0.0f64;
            let mut keep = vec![false; n];
            for idx in order {
                keep[idx] = true;
                cum += probs[idx];
                if cum >= self.top_p as f64 {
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

    /// Sample one token from `raw_logits` and return `(token_id, normalized_probs)`.
    pub fn sample_from_logits(
        &self,
        raw_logits: &[f32],
        seen_tokens: &[u32],
        rng: &mut Rng,
    ) -> (u32, Vec<f32>) {
        let probs = self.logits_to_probs(raw_logits, seen_tokens);
        if self.temperature <= 0.0 {
            let best = probs
                .iter()
                .position(|&p| p > 0.5)
                .unwrap_or(0) as u32;
            return (best, probs);
        }
        let tok = sample_categorical(&probs, rng);
        (tok, probs)
    }

    /// Fast greedy-only argmax without allocating a vocab-sized probability vector (used for `B=1`
    /// greedy decode).
    pub fn sample_single_fast(
        &self,
        raw_logits: &[f32],
        seen_tokens: &[u32],
        rng: &mut Rng,
    ) -> u32 {
        if self.temperature <= 0.0 {
            if (self.repetition_penalty - 1.0).abs() < 1e-6 || seen_tokens.is_empty() {
                let mut best_i = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (i, &v) in raw_logits.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_i = i;
                    }
                }
                return best_i as u32;
            }
            let mut logits = raw_logits.to_vec();
            Self::apply_repetition_penalty(&mut logits, seen_tokens, self.repetition_penalty);
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return best_i as u32;
        }
        let (tok, _) = self.sample_from_logits(raw_logits, seen_tokens, rng);
        tok
    }
}

// ============================================================================
// 4. Portable CPU Execution Backend (All 4 Layer Types: DenseKda, MoeMla, MoeKda, MtpMla)
// ============================================================================

/// Compact linear projection matrix for CPU inference (keeps `Q4LloydGroup` at `0.5 B/param`!).
pub enum CpuLinear {
    Q4Group {
        packed: Vec<u8>,
        scales: Vec<f32>,
        rows: usize,
        cols: usize,
        group_size: usize,
    },
    F32 {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
}

impl CpuLinear {
    pub fn from_bb(bb: &FlactBackbone, name: &str) -> Result<Self, String> {
        let entry = bb
            .entry(name)
            .ok_or_else(|| format!("tensor '{name}' missing in FLCTBB01"))?;
        let shape = entry.shape_vec();
        if shape.len() != 2 {
            return Err(format!("expected 2D tensor for '{name}', got {shape:?}"));
        }
        let (rows, cols) = (shape[0], shape[1]);
        match entry.encoding {
            BbEncoding::Q4LloydGroup => {
                let (_, packed, scales) = bb.raw_q4_slices(name)?;
                Ok(Self::Q4Group {
                    packed: packed.to_vec(),
                    scales: scales.to_vec(),
                    rows,
                    cols,
                    group_size: entry.group_size as usize,
                })
            }
            BbEncoding::Bf16 | BbEncoding::F32 => {
                let (_, data) = bb.read_f32(name)?;
                Ok(Self::F32 { data, rows, cols })
            }
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Q4Group { rows, .. } | Self::F32 { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Q4Group { cols, .. } | Self::F32 { cols, .. } => *cols,
        }
    }

    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::Q4Group {
                packed,
                scales,
                rows,
                cols,
                group_size,
            } => {
                debug_assert_eq!(x.len(), *cols);
                debug_assert_eq!(out.len(), *rows);
                let g = *group_size;
                let gpr = *cols / g;
                let row_b = *cols / 2;
                let gb = g / 2;
                for r in 0..*rows {
                    let p_row = &packed[r * row_b..(r + 1) * row_b];
                    let s_row = &scales[r * gpr..(r + 1) * gpr];
                    let mut acc = 0.0f32;
                    for gi in 0..gpr {
                        let chunk = &p_row[gi * gb..(gi + 1) * gb];
                        let xg = &x[gi * g..(gi + 1) * g];
                        let mut gdot = 0.0f32;
                        for j in 0..gb {
                            let byte = chunk[j];
                            let lo = LLOYD_Q4_F32[(byte & 0x0F) as usize];
                            let hi = LLOYD_Q4_F32[((byte >> 4) & 0x0F) as usize];
                            gdot += lo * xg[2 * j] + hi * xg[2 * j + 1];
                        }
                        acc += gdot * s_row[gi];
                    }
                    out[r] = acc;
                }
            }
            Self::F32 { data, rows, cols } => {
                debug_assert_eq!(x.len(), *cols);
                debug_assert_eq!(out.len(), *rows);
                for r in 0..*rows {
                    let row = &data[r * *cols..(r + 1) * *cols];
                    let mut s = 0.0f64;
                    for c in 0..*cols {
                        s += (row[c] as f64) * (x[c] as f64);
                    }
                    out[r] = s as f32;
                }
            }
        }
    }
}

/// Dense or Shared SwiGLU MLP block (`hidden -> inter -> hidden`, clamped `+-10.0`).
pub struct CpuSwiGluMlp {
    pub gate_proj: CpuLinear,
    pub up_proj: CpuLinear,
    pub down_proj: CpuLinear,
    pub hidden: usize,
    pub inter: usize,
}

impl CpuSwiGluMlp {
    pub fn from_bb(bb: &FlactBackbone, prefix: &str) -> Result<Self, String> {
        let gate_proj = CpuLinear::from_bb(bb, &format!("{prefix}gate_proj.weight"))?;
        let up_proj = CpuLinear::from_bb(bb, &format!("{prefix}up_proj.weight"))?;
        let down_proj = CpuLinear::from_bb(bb, &format!("{prefix}down_proj.weight"))?;
        let inter = gate_proj.rows();
        let hidden = gate_proj.cols();
        if up_proj.rows() != inter
            || up_proj.cols() != hidden
            || down_proj.rows() != hidden
            || down_proj.cols() != inter
        {
            return Err(format!(
                "SwiGLU shape mismatch under '{prefix}': gate=({},{}), up=({},{}), down=({},{})",
                gate_proj.rows(),
                gate_proj.cols(),
                up_proj.rows(),
                up_proj.cols(),
                down_proj.rows(),
                down_proj.cols()
            ));
        }
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
            hidden,
            inter,
        })
    }

    pub fn eval(&self, x: &[f32], out: &mut [f32]) {
        let mut g_buf = vec![0.0f32; self.inter];
        let mut u_buf = vec![0.0f32; self.inter];
        self.gate_proj.matvec(x, &mut g_buf);
        self.up_proj.matvec(x, &mut u_buf);
        for j in 0..self.inter {
            g_buf[j] = silu_clamped(g_buf[j]) * u_buf[j].clamp(-GLM5_SWIGLU_LIMIT, GLM5_SWIGLU_LIMIT);
        }
        self.down_proj.matvec(&g_buf, out);
    }
}

/// CPU No-Aux-Loss Top-8 Sigmoid Router (`routed_scaling_factor = 2.5`).
struct CpuRouter {
    gate_w: Vec<f32>,
    bias: Vec<f32>,
    num_experts: usize,
    hidden: usize,
    top_k: usize,
    routed_scaling: f32,
}

impl CpuRouter {
    fn from_bb(bb: &FlactBackbone) -> Result<Self, String> {
        let (shape, gate_w) = bb.read_f32("mlp.gate.weight")?;
        let (_, bias) = bb.read_f32("mlp.gate.e_score_correction_bias")?;
        if shape.len() != 2 {
            return Err(format!("router weight expected 2D, got {shape:?}"));
        }
        Ok(Self {
            gate_w,
            bias,
            num_experts: shape[0],
            hidden: shape[1],
            top_k: GLM5_TOP_K,
            routed_scaling: GLM5_ROUTED_SCALING,
        })
    }

    fn route(&self, x: &[f32]) -> Vec<(usize, f32)> {
        self.route_topk(x, self.top_k)
    }

    fn route_topk(&self, x: &[f32], active_k: usize) -> Vec<(usize, f32)> {
        let mut scored: Vec<(f32, f32, usize)> = Vec::with_capacity(self.num_experts);
        for e in 0..self.num_experts {
            let row = &self.gate_w[e * self.hidden..(e + 1) * self.hidden];
            let mut dot = 0.0f64;
            for c in 0..self.hidden {
                dot += (row[c] as f64) * (x[c] as f64);
            }
            let prob = sigmoid_f32(dot as f32);
            scored.push((prob + self.bias[e], prob, e));
        }
        let k = active_k.clamp(1, self.top_k).min(self.num_experts);
        scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
        let sum_p: f32 = scored[..k].iter().map(|t| t.1).sum();
        let inv = self.routed_scaling / sum_p.max(1e-12);
        scored[..k]
            .iter()
            .map(|&(_, prob, e)| (e, prob * inv))
            .collect()
    }
}

fn load_cpu_mhc(bb: &FlactBackbone, kind: &str) -> Result<MhcWeights, String> {
    let (_, fn_w) = bb.read_f32(&format!("hc_{kind}_fn"))?;
    let (_, base_v) = bb.read_f32(&format!("hc_{kind}_base"))?;
    let (_, scale_v) = bb.read_f32(&format!("hc_{kind}_scale"))?;
    Ok(MhcWeights {
        fn_w,
        base: base_v
            .try_into()
            .map_err(|_| format!("hc_{kind}_base len != 24"))?,
        scale: scale_v
            .try_into()
            .map_err(|_| format!("hc_{kind}_scale len != 3"))?,
        eps: GLM5_HC_EPS,
        sinkhorn_iters: GLM5_SINKHORN_ITERS,
    })
}

/// Saved rank-B WY factors for deferred commit on a CPU KDA layer (`accept_count = -1` -> commit `0..=4`).
struct CpuKdaWyPending {
    batch: usize,
    raw_q: Vec<Vec<f32>>,
    raw_k: Vec<Vec<f32>>,
    raw_v: Vec<Vec<f32>>,
    wy_k: Vec<Vec<f32>>,
    wy_cum_g: Vec<Vec<f32>>,
    wy_deltas: Vec<Vec<f32>>,
}

struct CpuKdaBlock {
    q_proj: CpuLinear,
    k_proj: CpuLinear,
    v_proj: CpuLinear,
    o_proj: CpuLinear,
    f_a: CpuLinear,
    f_b: CpuLinear,
    g_a: CpuLinear,
    g_b: CpuLinear,
    b_proj: CpuLinear,
    q_conv1d: Vec<f32>,
    k_conv1d: Vec<f32>,
    v_conv1d: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    o_norm: Vec<f32>,
    state: KdaState,
    pending_wy: Option<CpuKdaWyPending>,
}

fn push_kda_hist(hist: &mut [[f32; KDA_PROJ]; KDA_CONV_K - 1], raw: &[f32]) {
    hist[0] = hist[1];
    hist[1] = hist[2];
    hist[2].copy_from_slice(raw);
}

fn l2_norm_kda_heads(v: &mut [f32]) {
    for h in 0..KDA_HEADS {
        let sl = &mut v[h * KDA_HEAD_DIM..(h + 1) * KDA_HEAD_DIM];
        let mut s2 = 0.0f64;
        for &val in sl.iter() {
            s2 += (val as f64) * (val as f64);
        }
        let inv = (1.0 / (s2.sqrt() + 1e-6)) as f32;
        for val in sl.iter_mut() {
            *val *= inv;
        }
    }
}

impl CpuKdaBlock {
    fn from_bb(bb: &FlactBackbone) -> Result<Self, String> {
        Ok(Self {
            q_proj: CpuLinear::from_bb(bb, "self_attn.q_proj.weight")?,
            k_proj: CpuLinear::from_bb(bb, "self_attn.k_proj.weight")?,
            v_proj: CpuLinear::from_bb(bb, "self_attn.v_proj.weight")?,
            o_proj: CpuLinear::from_bb(bb, "self_attn.o_proj.weight")?,
            f_a: CpuLinear::from_bb(bb, "self_attn.f_a_proj.weight")?,
            f_b: CpuLinear::from_bb(bb, "self_attn.f_b_proj.weight")?,
            g_a: CpuLinear::from_bb(bb, "self_attn.g_a_proj.weight")?,
            g_b: CpuLinear::from_bb(bb, "self_attn.g_b_proj.weight")?,
            b_proj: CpuLinear::from_bb(bb, "self_attn.b_proj.weight")?,
            q_conv1d: bb.read_f32("self_attn.q_conv1d.weight")?.1,
            k_conv1d: bb.read_f32("self_attn.k_conv1d.weight")?.1,
            v_conv1d: bb.read_f32("self_attn.v_conv1d.weight")?.1,
            a_log: bb.read_f32("self_attn.A_log")?.1,
            dt_bias: bb.read_f32("self_attn.dt_bias")?.1,
            o_norm: bb.read_f32("self_attn.o_norm.weight")?.1,
            state: KdaState::new(),
            pending_wy: None,
        })
    }

    fn reset_state(&mut self) {
        self.state = KdaState::new();
        self.pending_wy = None;
    }

    /// Execute `batch` (`1..=MAX_BATCH`) tokens through KDA.
    /// - `accept_count >= 0`: immediately commits `accept_count` steps (`0` = no mutation).
    /// - `accept_count < 0`: verify-only; leaves `self.state` immutable and caches WY factors for [`commit_deferred`].
    fn forward_batch(
        &mut self,
        h_norm_batch: &[f32],
        batch: usize,
        accept_count: i32,
        out_batch: &mut [f32],
    ) {
        assert!((1..=MAX_BATCH).contains(&batch));
        assert!(accept_count <= batch as i32);

        let mut qh_tmp = self.state.q_hist;
        let mut kh_tmp = self.state.k_hist;
        let mut vh_tmp = self.state.v_hist;

        let mut raw_qs = Vec::with_capacity(batch);
        let mut raw_ks = Vec::with_capacity(batch);
        let mut raw_vs = Vec::with_capacity(batch);
        let mut qs = Vec::with_capacity(batch);
        let mut ks = Vec::with_capacity(batch);
        let mut vs = Vec::with_capacity(batch);
        let mut alphas = Vec::with_capacity(batch);
        let mut betas = Vec::with_capacity(batch);
        let mut gs = Vec::with_capacity(batch);

        let mut f_mid = [0.0f32; KDA_HEAD_DIM];
        let mut g_mid = [0.0f32; KDA_HEAD_DIM];
        let mut f_full = vec![0.0f32; KDA_PROJ];

        for t in 0..batch {
            let x = &h_norm_batch[t * KDA_HIDDEN..(t + 1) * KDA_HIDDEN];
            let mut raw_q = vec![0.0f32; KDA_PROJ];
            let mut raw_k = vec![0.0f32; KDA_PROJ];
            let mut raw_v = vec![0.0f32; KDA_PROJ];
            self.q_proj.matvec(x, &mut raw_q);
            self.k_proj.matvec(x, &mut raw_k);
            self.v_proj.matvec(x, &mut raw_v);

            let mut q = vec![0.0f32; KDA_PROJ];
            let mut k = vec![0.0f32; KDA_PROJ];
            let mut v = vec![0.0f32; KDA_PROJ];
            for c in 0..KDA_PROJ {
                let wq = &self.q_conv1d[c * 4..c * 4 + 4];
                q[c] = silu_f32(
                    qh_tmp[0][c] * wq[0]
                        + qh_tmp[1][c] * wq[1]
                        + qh_tmp[2][c] * wq[2]
                        + raw_q[c] * wq[3],
                );
                let wk = &self.k_conv1d[c * 4..c * 4 + 4];
                k[c] = silu_f32(
                    kh_tmp[0][c] * wk[0]
                        + kh_tmp[1][c] * wk[1]
                        + kh_tmp[2][c] * wk[2]
                        + raw_k[c] * wk[3],
                );
                let wv = &self.v_conv1d[c * 4..c * 4 + 4];
                v[c] = silu_f32(
                    vh_tmp[0][c] * wv[0]
                        + vh_tmp[1][c] * wv[1]
                        + vh_tmp[2][c] * wv[2]
                        + raw_v[c] * wv[3],
                );
            }
            push_kda_hist(&mut qh_tmp, &raw_q);
            push_kda_hist(&mut kh_tmp, &raw_k);
            push_kda_hist(&mut vh_tmp, &raw_v);
            l2_norm_kda_heads(&mut q);
            l2_norm_kda_heads(&mut k);

            self.f_a.matvec(x, &mut f_mid);
            self.f_b.matvec(&f_mid, &mut f_full);
            let mut alpha = vec![0.0f32; KDA_PROJ];
            for h in 0..KDA_HEADS {
                let a_scale = self.a_log[h].exp();
                for d in 0..KDA_HEAD_DIM {
                    let idx = h * KDA_HEAD_DIM + d;
                    let log_a =
                        GATE_LOWER_BOUND * sigmoid_f32(a_scale * (f_full[idx] + self.dt_bias[idx]));
                    alpha[idx] = log_a.exp();
                }
            }

            let mut beta = vec![0.0f32; KDA_HEADS];
            self.b_proj.matvec(x, &mut beta);
            for bval in &mut beta {
                *bval = sigmoid_f32(*bval);
            }

            self.g_a.matvec(x, &mut g_mid);
            let mut g_full = vec![0.0f32; KDA_PROJ];
            self.g_b.matvec(&g_mid, &mut g_full);

            raw_qs.push(raw_q);
            raw_ks.push(raw_k);
            raw_vs.push(raw_v);
            qs.push(q);
            ks.push(k);
            vs.push(v);
            alphas.push(alpha);
            betas.push(beta);
            gs.push(g_full);
        }

        // Exact low-rank WY evaluation on top of IMMUTABLE `self.state.s`
        let scale = 1.0 / (KDA_HEAD_DIM as f32).sqrt();
        let mut cum_g = vec![vec![1.0f32; KDA_PROJ]; batch];
        let mut deltas = vec![vec![0.0f32; KDA_PROJ]; batch];
        let mut y_gated = vec![0.0f32; KDA_PROJ];

        for t in 0..batch {
            for idx in 0..KDA_PROJ {
                cum_g[t][idx] = if t == 0 {
                    alphas[0][idx]
                } else {
                    cum_g[t - 1][idx] * alphas[t][idx]
                };
            }
            let mut y_heads = vec![0.0f32; KDA_PROJ];
            for h in 0..KDA_HEADS {
                let s_base = &self.state.s
                    [h * KDA_HEAD_DIM * KDA_HEAD_DIM..(h + 1) * KDA_HEAD_DIM * KDA_HEAD_DIM];
                let base = h * KDA_HEAD_DIM;
                let kt = &ks[t][base..base + KDA_HEAD_DIM];
                let qt = &qs[t][base..base + KDA_HEAD_DIM];
                let vt = &vs[t][base..base + KDA_HEAD_DIM];
                let gt = &cum_g[t][base..base + KDA_HEAD_DIM];
                let beta = betas[t][h];

                let mut v_old = [0.0f32; KDA_HEAD_DIM];
                for r in 0..KDA_HEAD_DIM {
                    let wr = kt[r] * gt[r];
                    let row = &s_base[r * KDA_HEAD_DIM..(r + 1) * KDA_HEAD_DIM];
                    for c in 0..KDA_HEAD_DIM {
                        v_old[c] += wr * row[c];
                    }
                }
                for j in 0..t {
                    let kj = &ks[j][base..base + KDA_HEAD_DIM];
                    let gj = &cum_g[j][base..base + KDA_HEAD_DIM];
                    let dj = &deltas[j][base..base + KDA_HEAD_DIM];
                    let mut dot_k = 0.0f32;
                    for r in 0..KDA_HEAD_DIM {
                        dot_k += kt[r] * (gt[r] / gj[r].max(1e-30)) * kj[r];
                    }
                    for c in 0..KDA_HEAD_DIM {
                        v_old[c] += dot_k * dj[c];
                    }
                }
                for c in 0..KDA_HEAD_DIM {
                    deltas[t][base + c] = beta * (vt[c] - v_old[c]);
                }

                let yt = &mut y_heads[base..base + KDA_HEAD_DIM];
                for r in 0..KDA_HEAD_DIM {
                    let wr = qt[r] * scale * gt[r];
                    let row = &s_base[r * KDA_HEAD_DIM..(r + 1) * KDA_HEAD_DIM];
                    for c in 0..KDA_HEAD_DIM {
                        yt[c] += wr * row[c];
                    }
                }
                for j in 0..=t {
                    let kj = &ks[j][base..base + KDA_HEAD_DIM];
                    let gj = &cum_g[j][base..base + KDA_HEAD_DIM];
                    let dj = &deltas[j][base..base + KDA_HEAD_DIM];
                    let mut dot_q = 0.0f32;
                    for r in 0..KDA_HEAD_DIM {
                        dot_q += qt[r] * scale * (gt[r] / gj[r].max(1e-30)) * kj[r];
                    }
                    for c in 0..KDA_HEAD_DIM {
                        yt[c] += dot_q * dj[c];
                    }
                }
            }

            for h in 0..KDA_HEADS {
                let base = h * KDA_HEAD_DIM;
                let yh = &y_heads[base..base + KDA_HEAD_DIM];
                let mut ss = 0.0f64;
                for &val in yh {
                    ss += (val as f64) * (val as f64);
                }
                let inv = (1.0 / ((ss / KDA_HEAD_DIM as f64) + GLM5_RMS_EPS as f64).sqrt()) as f32;
                for d in 0..KDA_HEAD_DIM {
                    y_gated[base + d] = (yh[d] * inv * self.o_norm[d]) * sigmoid_f32(gs[t][base + d]);
                }
            }
            self.o_proj
                .matvec(&y_gated, &mut out_batch[t * KDA_HIDDEN..(t + 1) * KDA_HIDDEN]);
        }

        let pending = CpuKdaWyPending {
            batch,
            raw_q: raw_qs,
            raw_k: raw_ks,
            raw_v: raw_vs,
            wy_k: ks,
            wy_cum_g: cum_g,
            wy_deltas: deltas,
        };

        if accept_count < 0 {
            self.pending_wy = Some(pending);
        } else {
            self.pending_wy = Some(pending);
            self.commit_deferred(accept_count as usize);
        }
    }

    fn commit_deferred(&mut self, commit_n: usize) {
        let Some(p) = self.pending_wy.take() else {
            return;
        };
        let acc = commit_n.min(p.batch);
        if acc == 0 {
            return;
        }
        for t in 0..acc {
            push_kda_hist(&mut self.state.q_hist, &p.raw_q[t]);
            push_kda_hist(&mut self.state.k_hist, &p.raw_k[t]);
            push_kda_hist(&mut self.state.v_hist, &p.raw_v[t]);
        }
        let last = acc - 1;
        for h in 0..KDA_HEADS {
            let s_mat = &mut self.state.s
                [h * KDA_HEAD_DIM * KDA_HEAD_DIM..(h + 1) * KDA_HEAD_DIM * KDA_HEAD_DIM];
            let base = h * KDA_HEAD_DIM;
            let g_last = &p.wy_cum_g[last][base..base + KDA_HEAD_DIM];
            for r in 0..KDA_HEAD_DIM {
                let gl_r = g_last[r];
                let row = &mut s_mat[r * KDA_HEAD_DIM..(r + 1) * KDA_HEAD_DIM];
                for c in 0..KDA_HEAD_DIM {
                    row[c] *= gl_r;
                }
                for j in 0..acc {
                    let scale_j = (gl_r / p.wy_cum_g[j][base + r].max(1e-30)) * p.wy_k[j][base + r];
                    let dj = &p.wy_deltas[j][base..base + KDA_HEAD_DIM];
                    for c in 0..KDA_HEAD_DIM {
                        row[c] += scale_j * dj[c];
                    }
                }
            }
        }
    }
}

struct CpuMlaBlock {
    q_a: CpuLinear,
    q_a_norm: Vec<f32>,
    q_b: CpuLinear,
    kv_a: CpuLinear,
    kv_a_norm: Vec<f32>,
    kv_b_proj: Vec<f32>, // [32768, 512]
    o_proj: CpuLinear,
    idx_wq_b: CpuLinear,
    idx_wk: CpuLinear,
    idx_k_norm_w: Vec<f32>,
    idx_k_norm_b: Vec<f32>,
    idx_weights_proj: CpuLinear,
    cache: MlaKvCache,
    shared_anchor: Option<Vec<usize>>,
}

impl CpuMlaBlock {
    fn from_bb(bb: &FlactBackbone) -> Result<Self, String> {
        Ok(Self {
            q_a: CpuLinear::from_bb(bb, "self_attn.q_a_proj.weight")?,
            q_a_norm: bb.read_f32("self_attn.q_a_layernorm.weight")?.1,
            q_b: CpuLinear::from_bb(bb, "self_attn.q_b_proj.weight")?,
            kv_a: CpuLinear::from_bb(bb, "self_attn.kv_a_proj_with_mqa.weight")?,
            kv_a_norm: bb.read_f32("self_attn.kv_a_layernorm.weight")?.1,
            kv_b_proj: bb.read_f32("self_attn.kv_b_proj.weight")?.1,
            o_proj: CpuLinear::from_bb(bb, "self_attn.o_proj.weight")?,
            idx_wq_b: CpuLinear::from_bb(bb, "self_attn.indexer.wq_b.weight")?,
            idx_wk: CpuLinear::from_bb(bb, "self_attn.indexer.wk.weight")?,
            idx_k_norm_w: bb.read_f32("self_attn.indexer.k_norm.weight")?.1,
            idx_k_norm_b: bb.read_f32("self_attn.indexer.k_norm.bias")?.1,
            idx_weights_proj: CpuLinear::from_bb(bb, "self_attn.indexer.weights_proj.weight")?,
            cache: MlaKvCache::new(),
            shared_anchor: None,
        })
    }

    fn reset_state(&mut self) {
        self.cache.truncate(0);
        self.shared_anchor = None;
    }

    fn rollback_to(&mut self, new_len: usize) {
        self.cache.truncate(new_len);
        self.shared_anchor = None;
    }

    fn step_one(&mut self, x: &[f32], share_mtp_anchor: bool, is_first_mtp_iter: bool, out: &mut [f32]) {
        let mut qa = [0.0f32; MLA_Q_LORA];
        let mut c_q = [0.0f32; MLA_Q_LORA];
        self.q_a.matvec(x, &mut qa);
        rms_norm(&qa, &self.q_a_norm, GLM5_RMS_EPS, &mut c_q);

        let mut kva = [0.0f32; MLA_KV_LORA];
        let mut c_kv = [0.0f32; MLA_KV_LORA];
        self.kv_a.matvec(x, &mut kva);
        rms_norm(&kva, &self.kv_a_norm, GLM5_RMS_EPS, &mut c_kv);
        self.cache.c_kv.push(c_kv);

        let mut ik_raw = [0.0f32; MLA_IDX_DIM];
        let mut ik_norm = [0.0f32; MLA_IDX_DIM];
        self.idx_wk.matvec(x, &mut ik_raw);
        layer_norm_128(
            &ik_raw,
            &self.idx_k_norm_w,
            &self.idx_k_norm_b,
            GLM5_RMS_EPS,
            &mut ik_norm,
        );
        self.cache.idx_k.push(ik_norm);

        let seq_len = self.cache.len();
        let new_pos = seq_len - 1;
        let active_pos: Vec<usize> = if seq_len <= MLA_IDX_TOPK {
            if share_mtp_anchor && is_first_mtp_iter {
                self.shared_anchor = None;
            }
            (0..seq_len).collect()
        } else if share_mtp_anchor && !is_first_mtp_iter && self.shared_anchor.is_some() {
            let anchor = self.shared_anchor.as_mut().unwrap();
            if anchor.last().copied() != Some(new_pos) {
                anchor.push(new_pos);
            }
            anchor.clone()
        } else {
            let mut iq = vec![0.0f32; MLA_IDX_HEADS * MLA_IDX_DIM];
            let mut iw = [0.0f32; MLA_IDX_HEADS];
            self.idx_wq_b.matvec(&c_q, &mut iq);
            self.idx_weights_proj.matvec(x, &mut iw);

            let mut scored: Vec<(f32, usize)> = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let kt = &self.cache.idx_k[t];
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
            if share_mtp_anchor {
                self.shared_anchor = Some(idxs.clone());
            }
            idxs
        };

        let mut q_full = vec![0.0f32; MLA_HEADS * MLA_HEAD_DIM];
        self.q_b.matvec(&c_q, &mut q_full);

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
                let row = &self.kv_b_proj
                    [w_uk_base + d * MLA_KV_LORA..w_uk_base + (d + 1) * MLA_KV_LORA];
                for l in 0..MLA_KV_LORA {
                    q_lat[l] += qd * row[l];
                }
            }

            let mut max_s = f32::NEG_INFINITY;
            for (pi, &t) in active_pos.iter().enumerate() {
                let c_t = &self.cache.c_kv[t];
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
                let c_t = &self.cache.c_kv[t];
                for l in 0..MLA_KV_LORA {
                    o_lat[l] += p * c_t[l];
                }
            }

            let oh = &mut o_full[h * MLA_HEAD_DIM..(h + 1) * MLA_HEAD_DIM];
            for d in 0..MLA_HEAD_DIM {
                let row = &self.kv_b_proj
                    [w_uv_base + d * MLA_KV_LORA..w_uv_base + (d + 1) * MLA_KV_LORA];
                let mut dot = 0.0f32;
                for l in 0..MLA_KV_LORA {
                    dot += row[l] * o_lat[l];
                }
                oh[d] = dot;
            }
        }

        self.o_proj.matvec(&o_full, out);
    }

    fn forward_batch(&mut self, h_norm_batch: &[f32], batch: usize, out_batch: &mut [f32]) {
        for t in 0..batch {
            self.step_one(
                &h_norm_batch[t * MLA_HIDDEN..(t + 1) * MLA_HIDDEN],
                false,
                false,
                &mut out_batch[t * MLA_HIDDEN..(t + 1) * MLA_HIDDEN],
            );
        }
    }
}

enum CpuLayerKind {
    DenseKda {
        kda: CpuKdaBlock,
        dense_mlp: CpuSwiGluMlp,
    },
    MoeMla {
        moe_slot: usize,
        mla: CpuMlaBlock,
        shared: CpuSwiGluMlp,
        router: CpuRouter,
        signs_in: Vec<f32>,
        signs_out: Vec<f32>,
    },
    MoeKda {
        moe_slot: usize,
        kda: CpuKdaBlock,
        shared: CpuSwiGluMlp,
        router: CpuRouter,
        signs_in: Vec<f32>,
        signs_out: Vec<f32>,
    },
}

struct CpuCompiledLayer {
    #[allow(dead_code)]
    layer_idx: usize,
    hc_attn: MhcWeights,
    hc_ffn: MhcWeights,
    input_ln: Vec<f32>,
    post_ln: Vec<f32>,
    body: CpuLayerKind,
}

impl CpuCompiledLayer {
    fn load(
        compiled_dir: &Path,
        layer_idx: usize,
        moe_slot: Option<usize>,
    ) -> Result<Self, String> {
        let bb = FlactBackbone::open(&compiled_dir.join(format!("layer_{layer_idx}.flact_bb")))?;
        let hc_attn = load_cpu_mhc(&bb, "attn")?;
        let hc_ffn = load_cpu_mhc(&bb, "ffn")?;
        let input_ln = bb.read_f32("input_layernorm.weight")?.1;
        let post_ln = bb.read_f32("post_attention_layernorm.weight")?.1;

        let body = match bb.header.layer_kind {
            BbLayerKind::DenseKda => {
                let kda = CpuKdaBlock::from_bb(&bb)?;
                let dense_mlp = CpuSwiGluMlp::from_bb(&bb, "mlp.")?;
                CpuLayerKind::DenseKda { kda, dense_mlp }
            }
            BbLayerKind::MoeMla => {
                let slot = moe_slot.ok_or_else(|| format!("missing moe_slot for L{layer_idx}"))?;
                let mla = CpuMlaBlock::from_bb(&bb)?;
                let shared = CpuSwiGluMlp::from_bb(&bb, "mlp.shared_experts.")?;
                let router = CpuRouter::from_bb(&bb)?;
                let v2 = FlactLayerV2::open(&compiled_dir.join(format!("layer_{layer_idx}.flact2")))?;
                let signs_in = rademacher_signs(GLM5_HIDDEN, v2.header.wht_seed_in);
                let signs_out = rademacher_signs(GLM5_HIDDEN, v2.header.wht_seed_out);
                CpuLayerKind::MoeMla {
                    moe_slot: slot,
                    mla,
                    shared,
                    router,
                    signs_in,
                    signs_out,
                }
            }
            BbLayerKind::MoeKda => {
                let slot = moe_slot.ok_or_else(|| format!("missing moe_slot for L{layer_idx}"))?;
                let kda = CpuKdaBlock::from_bb(&bb)?;
                let shared = CpuSwiGluMlp::from_bb(&bb, "mlp.shared_experts.")?;
                let router = CpuRouter::from_bb(&bb)?;
                let v2 = FlactLayerV2::open(&compiled_dir.join(format!("layer_{layer_idx}.flact2")))?;
                let signs_in = rademacher_signs(GLM5_HIDDEN, v2.header.wht_seed_in);
                let signs_out = rademacher_signs(GLM5_HIDDEN, v2.header.wht_seed_out);
                CpuLayerKind::MoeKda {
                    moe_slot: slot,
                    kda,
                    shared,
                    router,
                    signs_in,
                    signs_out,
                }
            }
            other => {
                return Err(format!(
                    "unexpected layer_kind {other:?} in target layer_{layer_idx}.flact_bb"
                ));
            }
        };

        Ok(Self {
            layer_idx,
            hc_attn,
            hc_ffn,
            input_ln,
            post_ln,
            body,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_batch(
        &mut self,
        batch: usize,
        kda_accept_count: i32,
        active_top_k: usize,
        x4_in: &[f32],
        x4_out: &mut [f32],
        dispatcher: Option<&mut TierDispatcher>,
        prof: &mut RuntimeProfile,
    ) -> Result<LayerDispatchStats, String> {
        let mut attn_coeffs = Vec::with_capacity(batch);
        let mut h_norm = vec![0.0f32; batch * GLM5_HIDDEN];
        let mut h_in_tmp = vec![0.0f32; GLM5_HIDDEN];

        for t in 0..batch {
            let xt = &x4_in[t * HC_DIM..(t + 1) * HC_DIM];
            let c = self.hc_attn.compute_coeffs(xt);
            MhcWeights::pre_mix(&c, xt, &mut h_in_tmp);
            rms_norm(
                &h_in_tmp,
                &self.input_ln,
                GLM5_RMS_EPS,
                &mut h_norm[t * GLM5_HIDDEN..(t + 1) * GLM5_HIDDEN],
            );
            attn_coeffs.push(c);
        }

        let mut attn_out = vec![0.0f32; batch * GLM5_HIDDEN];
        match &mut self.body {
            CpuLayerKind::DenseKda { kda, .. } | CpuLayerKind::MoeKda { kda, .. } => {
                kda.forward_batch(&h_norm, batch, kda_accept_count, &mut attn_out);
            }
            CpuLayerKind::MoeMla { mla, .. } => {
                mla.forward_batch(&h_norm, batch, &mut attn_out);
            }
        }

        let mut x4_mid = vec![0.0f32; batch * HC_DIM];
        let mut ffn_coeffs = Vec::with_capacity(batch);
        for t in 0..batch {
            MhcWeights::post_mix(
                &attn_coeffs[t],
                &x4_in[t * HC_DIM..(t + 1) * HC_DIM],
                &attn_out[t * GLM5_HIDDEN..(t + 1) * GLM5_HIDDEN],
                &mut x4_mid[t * HC_DIM..(t + 1) * HC_DIM],
            );
            let xm = &x4_mid[t * HC_DIM..(t + 1) * HC_DIM];
            let cf = self.hc_ffn.compute_coeffs(xm);
            MhcWeights::pre_mix(&cf, xm, &mut h_in_tmp);
            rms_norm(
                &h_in_tmp,
                &self.post_ln,
                GLM5_RMS_EPS,
                &mut h_norm[t * GLM5_HIDDEN..(t + 1) * GLM5_HIDDEN],
            );
            ffn_coeffs.push(cf);
        }

        let mut ffn_out = vec![0.0f32; batch * GLM5_HIDDEN];
        let mut stats = LayerDispatchStats::default();

        match &self.body {
            CpuLayerKind::DenseKda { dense_mlp, .. } => {
                for t in 0..batch {
                    dense_mlp.eval(
                        &h_norm[t * GLM5_HIDDEN..(t + 1) * GLM5_HIDDEN],
                        &mut ffn_out[t * GLM5_HIDDEN..(t + 1) * GLM5_HIDDEN],
                    );
                }
            }
            CpuLayerKind::MoeMla {
                moe_slot,
                shared,
                router,
                signs_in,
                signs_out,
                ..
            }
            | CpuLayerKind::MoeKda {
                moe_slot,
                shared,
                router,
                signs_in,
                signs_out,
                ..
            } => {
                let mut routed: Vec<Vec<(usize, f32)>> = Vec::with_capacity(batch);
                let mut x_i8 = vec![[0i8; GLM5_HIDDEN]; batch];
                let mut x_inv_sc = vec![0.0f32; batch];
                let mut x_rot = vec![0.0f32; GLM5_HIDDEN];

                for t in 0..batch {
                    let hn = &h_norm[t * GLM5_HIDDEN..(t + 1) * GLM5_HIDDEN];
                    shared.eval(hn, &mut ffn_out[t * GLM5_HIDDEN..(t + 1) * GLM5_HIDDEN]);
                    let r = router.route_topk(hn, active_top_k);
                    prof.record_route(*moe_slot, &r);
                    routed.push(r);
                    rwht_vec(hn, signs_in, &mut x_rot);
                    let mx = x_rot
                        .iter()
                        .fold(0.0f32, |m, &v| m.max(v.abs()))
                        .max(1e-8);
                    x_inv_sc[t] = mx / 127.0;
                    let sc = 127.0 / mx;
                    for d in 0..GLM5_HIDDEN {
                        x_i8[t][d] = (x_rot[d] * sc).round().clamp(-127.0, 127.0) as i8;
                    }
                }

                if let Some(disp) = dispatcher {
                    let mut y_rot = vec![0.0f32; batch * GLM5_HIDDEN];
                    stats = disp.dispatch_layer(
                        *moe_slot,
                        &x_i8,
                        &x_inv_sc,
                        &routed,
                        |_vram: &[DispatchedExpert]| Vec::new(),
                        &mut y_rot,
                    )?;
                    let mut moe_t = vec![0.0f32; GLM5_HIDDEN];
                    for t in 0..batch {
                        inv_rwht_vec(
                            &y_rot[t * GLM5_HIDDEN..(t + 1) * GLM5_HIDDEN],
                            signs_out,
                            &mut moe_t,
                        );
                        for d in 0..GLM5_HIDDEN {
                            ffn_out[t * GLM5_HIDDEN + d] += moe_t[d];
                        }
                    }
                }
            }
        }

        for t in 0..batch {
            MhcWeights::post_mix(
                &ffn_coeffs[t],
                &x4_mid[t * HC_DIM..(t + 1) * HC_DIM],
                &ffn_out[t * GLM5_HIDDEN..(t + 1) * GLM5_HIDDEN],
                &mut x4_out[t * HC_DIM..(t + 1) * HC_DIM],
            );
        }
        Ok(stats)
    }

    fn commit_kda(&mut self, commit_n: usize) {
        match &mut self.body {
            CpuLayerKind::DenseKda { kda, .. } | CpuLayerKind::MoeKda { kda, .. } => {
                kda.commit_deferred(commit_n);
            }
            CpuLayerKind::MoeMla { .. } => {}
        }
    }

    fn rollback_mla(&mut self, new_len: usize) {
        if let CpuLayerKind::MoeMla { mla, .. } = &mut self.body {
            mla.rollback_to(new_len);
        }
    }

    fn reset_state(&mut self) {
        match &mut self.body {
            CpuLayerKind::DenseKda { kda, .. } | CpuLayerKind::MoeKda { kda, .. } => {
                kda.reset_state();
            }
            CpuLayerKind::MoeMla { mla, .. } => mla.reset_state(),
        }
    }
}

/// CPU Layer 45 Native MTP (`MtpMla`, single-stream, NO mHC!).
struct CpuMtpLayer {
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: CpuLinear, // [4096, 8192]
    input_ln: Vec<f32>,
    mla: CpuMlaBlock,
    post_ln: Vec<f32>,
    shared: CpuSwiGluMlp,
    router: CpuRouter,
    shared_head_norm: Vec<f32>,
    moe_slot: Option<usize>,
    signs_in: Vec<f32>,
    signs_out: Vec<f32>,
}

impl CpuMtpLayer {
    fn load(compiled_dir: &Path, moe_slot: Option<usize>) -> Result<Self, String> {
        let bb = FlactBackbone::open(
            &compiled_dir.join(format!("layer_{GLM5_MTP_LAYER}.flact_bb")),
        )?;
        if bb.header.layer_kind != BbLayerKind::MtpMla {
            return Err(format!(
                "layer_{GLM5_MTP_LAYER}.flact_bb expected MtpMla, got {:?}",
                bb.header.layer_kind
            ));
        }
        let v2_path = compiled_dir.join(format!("layer_{GLM5_MTP_LAYER}.flact2"));
        let (signs_in, signs_out) = if v2_path.exists() {
            let v2 = FlactLayerV2::open(&v2_path)?;
            (
                rademacher_signs(GLM5_HIDDEN, v2.header.wht_seed_in),
                rademacher_signs(GLM5_HIDDEN, v2.header.wht_seed_out),
            )
        } else {
            (vec![1.0; GLM5_HIDDEN], vec![1.0; GLM5_HIDDEN])
        };

        Ok(Self {
            enorm: bb.read_f32("enorm.weight")?.1,
            hnorm: bb.read_f32("hnorm.weight")?.1,
            eh_proj: CpuLinear::from_bb(&bb, "eh_proj.weight")?,
            input_ln: bb.read_f32("input_layernorm.weight")?.1,
            mla: CpuMlaBlock::from_bb(&bb)?,
            post_ln: bb.read_f32("post_attention_layernorm.weight")?.1,
            shared: CpuSwiGluMlp::from_bb(&bb, "mlp.shared_experts.")?,
            router: CpuRouter::from_bb(&bb)?,
            shared_head_norm: bb.read_f32("shared_head.norm.weight")?.1,
            moe_slot,
            signs_in,
            signs_out,
        })
    }

    fn step(
        &mut self,
        embed: &[f32],
        prev_hidden: &[f32],
        is_first_iter: bool,
        dispatcher: Option<&mut TierDispatcher>,
    ) -> Result<(Vec<f32>, Vec<f32>, LayerDispatchStats), String> {
        let h = GLM5_HIDDEN;
        let mut concat = vec![0.0f32; 2 * h];
        rms_norm(embed, &self.enorm, GLM5_RMS_EPS, &mut concat[..h]);
        rms_norm(prev_hidden, &self.hnorm, GLM5_RMS_EPS, &mut concat[h..]);
        let mut x0 = vec![0.0f32; h];
        self.eh_proj.matvec(&concat, &mut x0);

        let mut attn_in = vec![0.0f32; h];
        rms_norm(&x0, &self.input_ln, GLM5_RMS_EPS, &mut attn_in);
        let mut attn_out = vec![0.0f32; h];
        self.mla.step_one(&attn_in, true, is_first_iter, &mut attn_out);
        let mut x1 = vec![0.0f32; h];
        for i in 0..h {
            x1[i] = x0[i] + attn_out[i];
        }

        let mut ffn_in = vec![0.0f32; h];
        rms_norm(&x1, &self.post_ln, GLM5_RMS_EPS, &mut ffn_in);
        let mut ffn_out = vec![0.0f32; h];
        self.shared.eval(&ffn_in, &mut ffn_out);

        let mut stats = LayerDispatchStats::default();
        if let (Some(slot), Some(disp)) = (self.moe_slot, dispatcher) {
            let route = self.router.route(&ffn_in);
            let mut x_rot = vec![0.0f32; h];
            rwht_vec(&ffn_in, &self.signs_in, &mut x_rot);
            let mx = x_rot.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-8);
            let inv_sc = [mx / 127.0];
            let sc = 127.0 / mx;
            let mut x_i8 = [[0i8; GLM5_HIDDEN]; 1];
            for d in 0..h {
                x_i8[0][d] = (x_rot[d] * sc).round().clamp(-127.0, 127.0) as i8;
            }
            let mut y_rot = vec![0.0f32; h];
            stats = disp.dispatch_layer(
                slot,
                &x_i8,
                &inv_sc,
                &[route],
                |_vram: &[DispatchedExpert]| Vec::new(),
                &mut y_rot,
            )?;
            let mut moe_out = vec![0.0f32; h];
            inv_rwht_vec(&y_rot, &self.signs_out, &mut moe_out);
            for i in 0..h {
                ffn_out[i] += moe_out[i];
            }
        }

        let mut h_mtp = vec![0.0f32; h];
        for i in 0..h {
            h_mtp[i] = x1[i] + ffn_out[i];
        }
        let mut h_normed = vec![0.0f32; h];
        rms_norm(&h_mtp, &self.shared_head_norm, GLM5_RMS_EPS, &mut h_normed);
        // Official Glm5Next MTP contract: recycle post-shared_head.norm hidden state!
        Ok((h_normed.clone(), h_normed, stats))
    }

    fn kv_len(&self) -> usize {
        self.mla.cache.len()
    }

    fn rollback_kv(&mut self, new_len: usize) {
        self.mla.rollback_to(new_len);
    }

    fn reset_state(&mut self) {
        self.mla.reset_state();
    }
}

// ============================================================================
// 5. RTX 4060 CUDA Backend (`#[cfg(flact_cuda)]`) — All 4 Layer Types + GPU lm_head
// ============================================================================

#[cfg(flact_cuda)]
mod cuda_backend {
    use super::*;
    use crate::fast_overlap::{CudaStreamPair, PinnedHostBuf};
    use crate::gpu::ffi::*;
    use std::ffi::c_void;
    use std::ptr;

    const CUDA_H2D: i32 = 1;
    const CUDA_D2H: i32 = 2;
    const CUDA_D2D: i32 = 3;
    const CUDA_STREAM_NON_BLOCKING: u32 = 1;
    const CUDA_EVENT_DISABLE_TIMING: u32 = 2;
    const KDA_STATE_LEN: usize = KDA_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM;

    extern "C" {
        fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaFree(dev_ptr: *mut c_void) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaMemcpyAsync(
            dst: *mut c_void,
            src: *const c_void,
            count: usize,
            kind: i32,
            stream: *mut c_void,
        ) -> i32;
        fn cudaMemset(dev_ptr: *mut c_void, val: i32, count: usize) -> i32;
        fn cudaDeviceSynchronize() -> i32;
        fn cudaStreamCreateWithFlags(p_stream: *mut *mut c_void, flags: u32) -> i32;
        fn cudaStreamDestroy(stream: *mut c_void) -> i32;
        fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
        fn cudaStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: u32) -> i32;
        fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: u32) -> i32;
        fn cudaEventDestroy(event: *mut c_void) -> i32;
        fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> i32;
        fn cudaEventSynchronize(event: *mut c_void) -> i32;
        fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    }

    pub fn mem_get_info() -> Result<(usize, usize), String> {
        let mut free: usize = 0;
        let mut total: usize = 0;
        ck(unsafe { cudaMemGetInfo(&mut free, &mut total) }, "cudaMemGetInfo")?;
        Ok((free, total))
    }

    #[inline]
    fn ck(code: i32, ctx: &str) -> Result<(), String> {
        if code == 0 {
            Ok(())
        } else {
            Err(format!("CUDA error in {ctx}: code={code}"))
        }
    }

    pub struct DevBuf<T> {
        pub ptr: *mut T,
        pub len: usize,
    }

    impl<T> DevBuf<T> {
        pub fn alloc(len: usize) -> Result<Self, String> {
            let mut p = ptr::null_mut();
            let bytes = (len * std::mem::size_of::<T>()).max(4);
            ck(unsafe { cudaMalloc(&mut p, bytes) }, "cudaMalloc")?;
            ck(unsafe { cudaMemset(p, 0, bytes) }, "cudaMemset")?;
            Ok(Self {
                ptr: p as *mut T,
                len,
            })
        }

        pub fn upload(data: &[T]) -> Result<Self, String> {
            let b = Self::alloc(data.len())?;
            if !data.is_empty() {
                b.copy_from_host(data)?;
            }
            Ok(b)
        }

        pub fn copy_from_host(&self, data: &[T]) -> Result<(), String> {
            if data.is_empty() {
                return Ok(());
            }
            if data.len() > self.len {
                return Err(format!(
                    "DevBuf H2D overflow: len={} > cap={}",
                    data.len(),
                    self.len
                ));
            }
            ck(
                unsafe {
                    cudaMemcpy(
                        self.ptr as *mut c_void,
                        data.as_ptr() as *const c_void,
                        data.len() * std::mem::size_of::<T>(),
                        CUDA_H2D,
                    )
                },
                "cudaMemcpy H2D",
            )
        }

        pub fn copy_from_host_bytes(&self, bytes: &[u8]) -> Result<(), String> {
            if bytes.is_empty() {
                return Ok(());
            }
            let cap_bytes = self.len * std::mem::size_of::<T>();
            if bytes.len() > cap_bytes {
                return Err(format!(
                    "DevBuf raw H2D overflow: bytes={} > cap_bytes={cap_bytes}",
                    bytes.len()
                ));
            }
            ck(
                unsafe {
                    cudaMemcpy(
                        self.ptr as *mut c_void,
                        bytes.as_ptr() as *const c_void,
                        bytes.len(),
                        CUDA_H2D,
                    )
                },
                "cudaMemcpy H2D bytes",
            )
        }

        pub fn copy_from_host_bytes_at(
            &self,
            dst_byte_offset: usize,
            bytes: &[u8],
        ) -> Result<(), String> {
            if bytes.is_empty() {
                return Ok(());
            }
            let cap_bytes = self.len * std::mem::size_of::<T>();
            if dst_byte_offset.saturating_add(bytes.len()) > cap_bytes {
                return Err(format!(
                    "DevBuf raw H2D overflow at offset {dst_byte_offset}: bytes={} > cap_bytes={cap_bytes}",
                    bytes.len()
                ));
            }
            ck(
                unsafe {
                    cudaMemcpy(
                        (self.ptr as *mut u8).add(dst_byte_offset) as *mut c_void,
                        bytes.as_ptr() as *const c_void,
                        bytes.len(),
                        CUDA_H2D,
                    )
                },
                "cudaMemcpy H2D bytes at offset",
            )
        }

        pub fn copy_from_host_async(&self, data: &[T], stream: *mut c_void) -> Result<(), String> {
            if data.is_empty() {
                return Ok(());
            }
            if data.len() > self.len {
                return Err("DevBuf H2D async overflow".into());
            }
            ck(
                unsafe {
                    cudaMemcpyAsync(
                        self.ptr as *mut c_void,
                        data.as_ptr() as *const c_void,
                        data.len() * std::mem::size_of::<T>(),
                        CUDA_H2D,
                        stream,
                    )
                },
                "cudaMemcpyAsync H2D",
            )
        }

        pub fn copy_from_dev_at_async(
            &self,
            dst_offset: usize,
            src: &DevBuf<T>,
            src_offset: usize,
            count: usize,
            stream: *mut c_void,
        ) -> Result<(), String> {
            if count == 0 {
                return Ok(());
            }
            if dst_offset + count > self.len || src_offset + count > src.len {
                return Err("DevBuf D2D async overflow".into());
            }
            ck(
                unsafe {
                    cudaMemcpyAsync(
                        self.ptr.add(dst_offset) as *mut c_void,
                        src.ptr.add(src_offset) as *const c_void,
                        count * std::mem::size_of::<T>(),
                        CUDA_D2D,
                        stream,
                    )
                },
                "cudaMemcpyAsync D2D",
            )
        }

        pub fn zero(&self) -> Result<(), String> {
            let bytes = self.len * std::mem::size_of::<T>();
            if bytes == 0 {
                return Ok(());
            }
            ck(
                unsafe { cudaMemset(self.ptr as *mut c_void, 0, bytes) },
                "cudaMemset zero",
            )
        }

        pub fn download_into(&self, out: &mut [T]) -> Result<(), String> {
            if out.is_empty() {
                return Ok(());
            }
            if out.len() > self.len {
                return Err("DevBuf D2H overflow".into());
            }
            ck(
                unsafe {
                    cudaMemcpy(
                        out.as_mut_ptr() as *mut c_void,
                        self.ptr as *const c_void,
                        out.len() * std::mem::size_of::<T>(),
                        CUDA_D2H,
                    )
                },
                "cudaMemcpy D2H",
            )
        }

        pub fn download(&self, count: usize) -> Result<Vec<T>, String>
        where
            T: Default + Clone,
        {
            let mut out = vec![T::default(); count];
            self.download_into(&mut out)?;
            Ok(out)
        }
    }

    impl<T> Drop for DevBuf<T> {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    cudaFree(self.ptr as *mut c_void);
                }
                self.ptr = ptr::null_mut();
            }
        }
    }

    /// Upload a raw BF16 tensor directly from `.flact_bb` (zero F32 conversion if already BF16!).
    fn upload_bf16_from_bb(bb: &FlactBackbone, name: &str) -> Result<DevBuf<u16>, String> {
        let entry = bb
            .entry(name)
            .ok_or_else(|| format!("tensor '{name}' missing in FLCTBB01"))?;
        match entry.encoding {
            BbEncoding::Bf16 => {
                let (_, raw) = bb.raw_bytes(name)?;
                if raw.len() % 2 != 0 {
                    return Err(format!("odd BF16 byte length {} for '{name}'", raw.len()));
                }
                let buf = DevBuf::<u16>::alloc(raw.len() / 2)?;
                buf.copy_from_host_bytes(raw)?;
                Ok(buf)
            }
            BbEncoding::F32 | BbEncoding::Q4LloydGroup => {
                let (_, fdata) = bb.read_f32(name)?;
                let bf16: Vec<u16> = fdata.iter().map(|&v| f32_to_bf16_bits(v)).collect();
                DevBuf::upload(&bf16)
            }
        }
    }

    /// Native `Q4LloydGroup (g=256 or 128)` matrix on GPU matching `flact_gpu_q4g256_gemv_b`,
    /// `flact_gpu_shared_expert_q4g256`, and `flact_gpu_mla_absorbed_decode_q4g256`.
    ///
    /// - `BbEncoding::Q4LloydGroup`: direct H2D upload of packed Q4 nibbles (**zero CPU decode/re-encode!**)
    ///   + tiny `f32 -> f16` scale conversion (`< 1 ms` even for `lm_head`).
    /// - `BbEncoding::Bf16`: direct H2D of raw BF16 into reusable `d_bf16_scratch` + on-GPU exact
    ///   2-iteration Lloyd-Max quantization (`flact_gpu_quantize_bf16_to_q4g`).
    /// - `BbEncoding::F32`: CPU `f32 -> bf16` + on-GPU `flact_gpu_quantize_bf16_to_q4g`.
    pub struct GpuQ4GroupMat {
        pub data: DevBuf<u8>,
        pub scales_f16: DevBuf<u16>,
        pub rows: i32,
        pub cols: i32,
        pub group_size: i32,
    }

    impl GpuQ4GroupMat {
        pub fn from_bb_native(
            bb: &FlactBackbone,
            name: &str,
            d_bf16_scratch: &mut DevBuf<u16>,
        ) -> Result<Self, String> {
            let entry = bb
                .entry(name)
                .ok_or_else(|| format!("tensor '{name}' missing in FLCTBB01"))?;
            let shape = entry.shape_vec();
            if shape.len() != 2 {
                return Err(format!("expected 2D tensor for '{name}', got {shape:?}"));
            }
            let rows = shape[0];
            let cols = shape[1];

            match entry.encoding {
                BbEncoding::Q4LloydGroup => {
                    let (e, src_packed, src_scales) = bb.raw_q4_slices(name)?;
                    let g = e.group_size as usize;
                    if (g != 256 && g != 128) || cols % g != 0 {
                        return Err(format!(
                            "GpuQ4GroupMat unsupported group_size={g} for '{name}' (cols={cols})"
                        ));
                    }
                    let packed_bytes = rows * (cols / 2);
                    let n_scales = rows * (cols / g);
                    if src_packed.len() < packed_bytes || src_scales.len() < n_scales {
                        return Err(format!("truncated Q4LloydGroup tensor '{name}'"));
                    }
                    let data = DevBuf::upload(&src_packed[..packed_bytes])?;
                    let scales_u16: Vec<u16> = src_scales[..n_scales]
                        .iter()
                        .map(|&s| f32_to_f16_bits(s))
                        .collect();
                    let scales_f16 = DevBuf::upload(&scales_u16)?;
                    Ok(Self {
                        data,
                        scales_f16,
                        rows: rows as i32,
                        cols: cols as i32,
                        group_size: g as i32,
                    })
                }
                BbEncoding::Bf16 => {
                    let g = if cols % 256 == 0 {
                        256usize
                    } else if cols % 128 == 0 {
                        128usize
                    } else {
                        return Err(format!(
                            "GpuQ4GroupMat requires cols % 128 == 0 for '{name}', got {cols}"
                        ));
                    };
                    let (_, raw) = bb.raw_bytes(name)?;
                    let n_elem = rows * cols;
                    if raw.len() < n_elem * 2 {
                        return Err(format!("truncated BF16 tensor '{name}'"));
                    }
                    if d_bf16_scratch.len < n_elem {
                        *d_bf16_scratch = DevBuf::alloc(n_elem)?;
                    }
                    d_bf16_scratch.copy_from_host_bytes(&raw[..n_elem * 2])?;
                    let data = DevBuf::<u8>::alloc(rows * (cols / 2))?;
                    let scales_f16 = DevBuf::<u16>::alloc(rows * (cols / g))?;
                    ck(
                        unsafe {
                            flact_gpu_quantize_bf16_to_q4g(
                                d_bf16_scratch.ptr,
                                rows as i32,
                                cols as i32,
                                g as i32,
                                data.ptr,
                                scales_f16.ptr,
                                ptr::null_mut(),
                            )
                        },
                        "quantize_bf16_to_q4g",
                    )?;
                    Ok(Self {
                        data,
                        scales_f16,
                        rows: rows as i32,
                        cols: cols as i32,
                        group_size: g as i32,
                    })
                }
                BbEncoding::F32 => {
                    let g = if cols % 256 == 0 {
                        256usize
                    } else if cols % 128 == 0 {
                        128usize
                    } else {
                        return Err(format!(
                            "GpuQ4GroupMat requires cols % 128 == 0 for '{name}', got {cols}"
                        ));
                    };
                    let (_, fdata) = bb.read_f32(name)?;
                    let n_elem = rows * cols;
                    let bf16: Vec<u16> = fdata[..n_elem].iter().map(|&v| f32_to_bf16_bits(v)).collect();
                    if d_bf16_scratch.len < n_elem {
                        *d_bf16_scratch = DevBuf::alloc(n_elem)?;
                    }
                    d_bf16_scratch.copy_from_host(&bf16)?;
                    let data = DevBuf::<u8>::alloc(rows * (cols / 2))?;
                    let scales_f16 = DevBuf::<u16>::alloc(rows * (cols / g))?;
                    ck(
                        unsafe {
                            flact_gpu_quantize_bf16_to_q4g(
                                d_bf16_scratch.ptr,
                                rows as i32,
                                cols as i32,
                                g as i32,
                                data.ptr,
                                scales_f16.ptr,
                                ptr::null_mut(),
                            )
                        },
                        "quantize_f32_to_q4g",
                    )?;
                    Ok(Self {
                        data,
                        scales_f16,
                        rows: rows as i32,
                        cols: cols as i32,
                        group_size: g as i32,
                    })
                }
            }
        }
    }

    /// RTX 4060 GPU `lm_head` (`Q4LloydGroup g=256`, `MAX_BATCH = 8`, direct zero-re-encode load).
    pub struct GpuLmHead {
        w: GpuQ4GroupMat,
        d_x: DevBuf<f32>,
        d_x_i8: DevBuf<i32>,
        d_x_sc: DevBuf<f32>,
        d_logits: DevBuf<f32>,
    }

    impl GpuLmHead {
        pub fn from_bb_native(bb: &FlactBackbone, name: &str) -> Result<Self, String> {
            let mut d_bf16_scratch = DevBuf::<u16>::alloc(1)?;
            let w = GpuQ4GroupMat::from_bb_native(bb, name, &mut d_bf16_scratch)?;
            if d_bf16_scratch.len > 1 {
                ck(unsafe { cudaDeviceSynchronize() }, "lm_head_quant_sync")?;
            }
            drop(d_bf16_scratch);
            let cols = w.cols as usize;
            let rows = w.rows as usize;
            Ok(Self {
                w,
                d_x: DevBuf::alloc(MAX_BATCH * cols)?,
                d_x_i8: DevBuf::alloc(MAX_BATCH * (cols / 4))?,
                d_x_sc: DevBuf::alloc(MAX_BATCH)?,
                d_logits: DevBuf::alloc(MAX_BATCH * rows)?,
            })
        }

        #[inline]
        pub fn d_logits_mut_ptr(&self) -> *mut f32 {
            self.d_logits.ptr
        }

        #[inline]
        pub fn vocab_size(&self) -> usize {
            self.w.rows as usize
        }

        /// Enqueue `quant_x_i8 + q4g256_gemv_b` directly from a GPU-resident `[batch, hidden]` buffer on `stream`.
        pub fn project_from_dev_async(
            &self,
            d_normed_hidden: *const f32,
            batch: usize,
            stream: *mut c_void,
        ) -> Result<(), String> {
            let b = batch as i32;
            ck(
                unsafe {
                    flact_gpu_quant_x_i8(
                        d_normed_hidden,
                        self.w.cols,
                        b,
                        self.d_x_i8.ptr,
                        self.d_x_sc.ptr,
                        stream,
                    )
                },
                "lm_head_quant",
            )?;
            ck(
                unsafe {
                    flact_gpu_q4g256_gemv_b(
                        self.w.data.ptr,
                        self.w.scales_f16.ptr,
                        self.w.rows,
                        self.w.cols,
                        self.w.group_size,
                        b,
                        self.d_x_i8.ptr,
                        self.d_x_sc.ptr,
                        self.d_logits.ptr,
                        Q4_ACT_NONE,
                        stream,
                    )
                },
                "lm_head_q4g_gemv",
            )
        }

        pub fn project_batch(
            &self,
            normed_hidden: &[f32],
            batch: usize,
            logits_out: &mut [f32],
        ) -> Result<(), String> {
            let cols = self.w.cols as usize;
            let rows = self.w.rows as usize;
            self.d_x.copy_from_host(&normed_hidden[..batch * cols])?;
            self.project_from_dev_async(self.d_x.ptr, batch, ptr::null_mut())?;
            ck(unsafe { cudaDeviceSynchronize() }, "lm_head_sync")?;
            self.d_logits.download_into(&mut logits_out[..batch * rows])
        }

        pub fn download_logits(&self, batch: usize, logits_out: &mut [f32]) -> Result<(), String> {
            let rows = self.w.rows as usize;
            self.d_logits.download_into(&mut logits_out[..batch * rows])
        }
    }

    /// BF16-weight mHC hyper-connection block (saves ~71 MB VRAM + zero F32 load conversion!).
    struct GpuMhc {
        fn_w: DevBuf<u16>,
        base: DevBuf<f32>,
        scale: DevBuf<f32>,
    }

    impl GpuMhc {
        fn from_bb(bb: &FlactBackbone, kind: &str) -> Result<Self, String> {
            Ok(Self {
                fn_w: upload_bf16_from_bb(bb, &format!("hc_{kind}_fn"))?,
                base: DevBuf::upload(&bb.read_f32(&format!("hc_{kind}_base"))?.1)?,
                scale: DevBuf::upload(&bb.read_f32(&format!("hc_{kind}_scale"))?.1)?,
            })
        }
    }

    /// Tri-stream non-blocking CUDA architecture (`bb_stream` + `copy_stream` + `commit_stream`)
    /// reusing [`CudaStreamPair`] plus timing-disabled events:
    /// - `ev_cold_ready`: zero-sync GPU-CPU MoE overlap (`copy_stream -> bb_stream`).
    /// - `ev_target_done` / `ev_commit_ready`: overlaps the 34 deferred `flact_gpu_kda_wy_commit`
    ///   kernels on `commit_stream` with Layer 45 MTP on `bb_stream`, then orders Layer 0 on
    ///   `bb_stream` via a zero-host-sync GPU-side `cudaStreamWaitEvent(bb_stream, ev_commit_ready, 0)`.
    /// - `ev_mtp_sync_h2d[0..2]`: tracks the 2-slot ping-pong `pin_mtp_sync` H2D DMA copies so
    ///   `sync_mtp_kv_only` returns immediately without blocking `bb_stream`!
    pub struct GpuStreams {
        pair: CudaStreamPair,
        ev_cold_ready: *mut c_void,
        commit_stream: *mut c_void,
        ev_target_done: *mut c_void,
        ev_commit_ready: *mut c_void,
        commit_pending: bool,
        ev_mtp_sync_h2d: [*mut c_void; 2],
        mtp_sync_slot_busy: [bool; 2],
    }

    impl GpuStreams {
        pub fn new() -> Result<Self, String> {
            let pair = CudaStreamPair::new()?;
            let mut s = Self {
                pair,
                ev_cold_ready: ptr::null_mut(),
                commit_stream: ptr::null_mut(),
                ev_target_done: ptr::null_mut(),
                ev_commit_ready: ptr::null_mut(),
                commit_pending: false,
                ev_mtp_sync_h2d: [ptr::null_mut(); 2],
                mtp_sync_slot_busy: [false; 2],
            };
            // On any early `?` error, `s`'s `Drop` impl cleanly destroys all already-created handles.
            ck(
                unsafe {
                    cudaStreamCreateWithFlags(&mut s.commit_stream, CUDA_STREAM_NON_BLOCKING)
                },
                "cudaStreamCreateWithFlags(commit_stream)",
            )?;
            ck(
                unsafe { cudaEventCreateWithFlags(&mut s.ev_cold_ready, CUDA_EVENT_DISABLE_TIMING) },
                "cudaEventCreateWithFlags(ev_cold_ready)",
            )?;
            ck(
                unsafe {
                    cudaEventCreateWithFlags(&mut s.ev_target_done, CUDA_EVENT_DISABLE_TIMING)
                },
                "cudaEventCreateWithFlags(ev_target_done)",
            )?;
            ck(
                unsafe {
                    cudaEventCreateWithFlags(&mut s.ev_commit_ready, CUDA_EVENT_DISABLE_TIMING)
                },
                "cudaEventCreateWithFlags(ev_commit_ready)",
            )?;
            for i in 0..2 {
                ck(
                    unsafe {
                        cudaEventCreateWithFlags(
                            &mut s.ev_mtp_sync_h2d[i],
                            CUDA_EVENT_DISABLE_TIMING,
                        )
                    },
                    "cudaEventCreateWithFlags(ev_mtp_sync_h2d)",
                )?;
            }
            Ok(s)
        }

        #[inline(always)]
        pub fn bb_stream(&self) -> *mut c_void {
            self.pair.bb_stream()
        }

        #[inline(always)]
        pub fn copy_stream(&self) -> *mut c_void {
            self.pair.moe_stream()
        }

        #[inline(always)]
        pub fn commit_stream(&self) -> *mut c_void {
            self.commit_stream
        }

        #[inline]
        pub fn record_router_ready(&self) -> Result<(), String> {
            self.pair.record_router_ready()
        }

        #[inline]
        pub fn copy_wait_router_ready(&self) -> Result<(), String> {
            self.pair.moe_wait_router_ready()
        }

        #[inline]
        pub fn record_d2h_ready(&self) -> Result<(), String> {
            self.pair.record_d2h_ready()
        }

        #[inline]
        pub fn sync_d2h_ready(&self) -> Result<(), String> {
            self.pair.sync_d2h_ready()
        }

        #[inline]
        pub fn record_cold_ready(&self) -> Result<(), String> {
            ck(
                unsafe { cudaEventRecord(self.ev_cold_ready, self.copy_stream()) },
                "record(ev_cold_ready)",
            )
        }

        #[inline]
        pub fn bb_wait_cold_ready(&self) -> Result<(), String> {
            ck(
                unsafe { cudaStreamWaitEvent(self.bb_stream(), self.ev_cold_ready, 0) },
                "bb_stream wait ev_cold_ready",
            )
        }

        #[inline]
        pub fn record_target_done(&self) -> Result<(), String> {
            ck(
                unsafe { cudaEventRecord(self.ev_target_done, self.bb_stream()) },
                "record(ev_target_done)",
            )
        }

        #[inline]
        pub fn commit_wait_target_done(&self) -> Result<(), String> {
            ck(
                unsafe { cudaStreamWaitEvent(self.commit_stream, self.ev_target_done, 0) },
                "commit_stream wait ev_target_done",
            )
        }

        #[inline]
        pub fn record_commit_ready(&mut self) -> Result<(), String> {
            ck(
                unsafe { cudaEventRecord(self.ev_commit_ready, self.commit_stream) },
                "record(ev_commit_ready)",
            )?;
            self.commit_pending = true;
            Ok(())
        }

        #[inline]
        pub fn bb_wait_commit_if_pending(&mut self) -> Result<(), String> {
            if self.commit_pending {
                ck(
                    unsafe { cudaStreamWaitEvent(self.bb_stream(), self.ev_commit_ready, 0) },
                    "bb_stream wait ev_commit_ready",
                )?;
                self.commit_pending = false;
            }
            Ok(())
        }

        #[inline]
        pub fn sync_commit_stream(&mut self) -> Result<(), String> {
            if !self.commit_stream.is_null() {
                ck(
                    unsafe { cudaStreamSynchronize(self.commit_stream) },
                    "cudaStreamSynchronize(commit_stream)",
                )?;
            }
            self.commit_pending = false;
            Ok(())
        }

        #[inline]
        pub fn wait_mtp_sync_h2d_if_busy(&mut self, slot: usize) -> Result<(), String> {
            let s = slot & 1;
            if self.mtp_sync_slot_busy[s] {
                ck(
                    unsafe { cudaEventSynchronize(self.ev_mtp_sync_h2d[s]) },
                    "cudaEventSynchronize(ev_mtp_sync_h2d)",
                )?;
                self.mtp_sync_slot_busy[s] = false;
            }
            Ok(())
        }

        #[inline]
        pub fn record_mtp_sync_h2d(&mut self, slot: usize) -> Result<(), String> {
            let s = slot & 1;
            ck(
                unsafe { cudaEventRecord(self.ev_mtp_sync_h2d[s], self.bb_stream()) },
                "record(ev_mtp_sync_h2d)",
            )?;
            self.mtp_sync_slot_busy[s] = true;
            Ok(())
        }

        #[inline]
        pub fn clear_mtp_sync_busy(&mut self) {
            self.mtp_sync_slot_busy = [false; 2];
        }

        #[inline]
        pub fn sync_bb_stream(&self) -> Result<(), String> {
            self.pair.sync_bb_stream()
        }
    }

    impl Drop for GpuStreams {
        fn drop(&mut self) {
            unsafe {
                if !self.commit_stream.is_null() {
                    let _ = cudaStreamSynchronize(self.commit_stream);
                }
                if !self.ev_cold_ready.is_null() {
                    let _ = cudaEventDestroy(self.ev_cold_ready);
                    self.ev_cold_ready = ptr::null_mut();
                }
                if !self.ev_target_done.is_null() {
                    let _ = cudaEventDestroy(self.ev_target_done);
                    self.ev_target_done = ptr::null_mut();
                }
                if !self.ev_commit_ready.is_null() {
                    let _ = cudaEventDestroy(self.ev_commit_ready);
                    self.ev_commit_ready = ptr::null_mut();
                }
                for ev in &mut self.ev_mtp_sync_h2d {
                    if !ev.is_null() {
                        let _ = cudaEventDestroy(*ev);
                        *ev = ptr::null_mut();
                    }
                }
                if !self.commit_stream.is_null() {
                    let _ = cudaStreamDestroy(self.commit_stream);
                    self.commit_stream = ptr::null_mut();
                }
            }
        }
    }

    /// Native per-row symmetric Q8_0 router matrix (`[288, 4096]` = `1.125 MiB` vs `2.25 MiB` BF16),
    /// quantized on-GPU during load using `d_bf16_scratch` and executed with `__dp4a` on `scr.xi8_4k`.
    struct GpuRouterQ8 {
        q8: DevBuf<i8>,
        scales: DevBuf<f32>,
    }

    impl GpuRouterQ8 {
        fn from_bb(
            bb: &FlactBackbone,
            name: &str,
            d_bf16_scratch: &mut DevBuf<u16>,
        ) -> Result<Self, String> {
            let entry = bb
                .entry(name)
                .ok_or_else(|| format!("tensor '{name}' missing in FLCTBB01"))?;
            let shape = entry.shape_vec();
            if shape.len() != 2 {
                return Err(format!("expected 2D tensor for '{name}', got {shape:?}"));
            }
            let (rows, cols) = (shape[0], shape[1]);
            let n_elem = rows * cols;
            if d_bf16_scratch.len < n_elem {
                *d_bf16_scratch = DevBuf::alloc(n_elem)?;
            }
            match entry.encoding {
                BbEncoding::Bf16 => {
                    let (_, raw) = bb.raw_bytes(name)?;
                    if raw.len() < n_elem * 2 {
                        return Err(format!("truncated BF16 tensor '{name}'"));
                    }
                    d_bf16_scratch.copy_from_host_bytes(&raw[..n_elem * 2])?;
                }
                BbEncoding::F32 | BbEncoding::Q4LloydGroup => {
                    let (_, fdata) = bb.read_f32(name)?;
                    let bf16: Vec<u16> = fdata.iter().map(|&v| f32_to_bf16_bits(v)).collect();
                    d_bf16_scratch.copy_from_host(&bf16)?;
                }
            }
            let q8 = DevBuf::<i8>::alloc(n_elem)?;
            let scales = DevBuf::<f32>::alloc(rows)?;
            ck(
                unsafe {
                    flact_gpu_quantize_bf16_to_q8_rows(
                        d_bf16_scratch.ptr,
                        rows as i32,
                        cols as i32,
                        q8.ptr,
                        scales.ptr,
                        ptr::null_mut(),
                    )
                },
                "quantize_bf16_to_q8_rows",
            )?;
            Ok(Self { q8, scales })
        }
    }

    /// Persistent KDA block with FP32 `s_state` (exact long-horizon recurrent delta precision!) +
    /// fused FP32-in `f_b`/`g_b` GEMV + per-layer deferred WY scratch (`MAX_BATCH = 8`)!
    struct GpuKdaBlock {
        q_proj: GpuQ4GroupMat,
        k_proj: GpuQ4GroupMat,
        v_proj: GpuQ4GroupMat,
        o_proj: GpuQ4GroupMat,
        f_a: GpuQ4GroupMat,
        f_b: GpuQ4GroupMat,
        g_a: GpuQ4GroupMat,
        g_b: GpuQ4GroupMat,
        b_proj: GpuQ4GroupMat,
        q_conv1d: DevBuf<f32>,
        k_conv1d: DevBuf<f32>,
        v_conv1d: DevBuf<f32>,
        a_log: DevBuf<f32>,
        dt_bias: DevBuf<f32>,
        o_norm: DevBuf<f32>,
        s_state: DevBuf<f32>,
        q_hist: DevBuf<f32>,
        k_hist: DevBuf<f32>,
        v_hist: DevBuf<f32>,
        // Per-layer deferred WY scratch (`6 * MAX_BATCH * 8192 * 4B = 1.50 MiB`)
        wy_raw_q: DevBuf<f32>,
        wy_raw_k: DevBuf<f32>,
        wy_raw_v: DevBuf<f32>,
        wy_k: DevBuf<f32>,
        wy_cum_g: DevBuf<f32>,
        wy_deltas: DevBuf<f32>,
    }

    impl GpuKdaBlock {
        fn from_bb(bb: &FlactBackbone, d_bf16_scratch: &mut DevBuf<u16>) -> Result<Self, String> {
            Ok(Self {
                q_proj: GpuQ4GroupMat::from_bb_native(bb, "self_attn.q_proj.weight", d_bf16_scratch)?,
                k_proj: GpuQ4GroupMat::from_bb_native(bb, "self_attn.k_proj.weight", d_bf16_scratch)?,
                v_proj: GpuQ4GroupMat::from_bb_native(bb, "self_attn.v_proj.weight", d_bf16_scratch)?,
                o_proj: GpuQ4GroupMat::from_bb_native(bb, "self_attn.o_proj.weight", d_bf16_scratch)?,
                f_a: GpuQ4GroupMat::from_bb_native(bb, "self_attn.f_a_proj.weight", d_bf16_scratch)?,
                f_b: GpuQ4GroupMat::from_bb_native(bb, "self_attn.f_b_proj.weight", d_bf16_scratch)?,
                g_a: GpuQ4GroupMat::from_bb_native(bb, "self_attn.g_a_proj.weight", d_bf16_scratch)?,
                g_b: GpuQ4GroupMat::from_bb_native(bb, "self_attn.g_b_proj.weight", d_bf16_scratch)?,
                b_proj: GpuQ4GroupMat::from_bb_native(bb, "self_attn.b_proj.weight", d_bf16_scratch)?,
                q_conv1d: DevBuf::upload(&bb.read_f32("self_attn.q_conv1d.weight")?.1)?,
                k_conv1d: DevBuf::upload(&bb.read_f32("self_attn.k_conv1d.weight")?.1)?,
                v_conv1d: DevBuf::upload(&bb.read_f32("self_attn.v_conv1d.weight")?.1)?,
                a_log: DevBuf::upload(&bb.read_f32("self_attn.A_log")?.1)?,
                dt_bias: DevBuf::upload(&bb.read_f32("self_attn.dt_bias")?.1)?,
                o_norm: DevBuf::upload(&bb.read_f32("self_attn.o_norm.weight")?.1)?,
                s_state: DevBuf::alloc(KDA_STATE_LEN)?,
                q_hist: DevBuf::alloc(3 * KDA_PROJ)?,
                k_hist: DevBuf::alloc(3 * KDA_PROJ)?,
                v_hist: DevBuf::alloc(3 * KDA_PROJ)?,
                wy_raw_q: DevBuf::alloc(MAX_BATCH * KDA_PROJ)?,
                wy_raw_k: DevBuf::alloc(MAX_BATCH * KDA_PROJ)?,
                wy_raw_v: DevBuf::alloc(MAX_BATCH * KDA_PROJ)?,
                wy_k: DevBuf::alloc(MAX_BATCH * KDA_PROJ)?,
                wy_cum_g: DevBuf::alloc(MAX_BATCH * KDA_PROJ)?,
                wy_deltas: DevBuf::alloc(MAX_BATCH * KDA_PROJ)?,
            })
        }

        fn reset_state(&mut self) -> Result<(), String> {
            self.s_state.zero()?;
            self.q_hist.zero()?;
            self.k_hist.zero()?;
            self.v_hist.zero()
        }

        fn forward_on_gpu(
            &mut self,
            b: i32,
            accept_count: i32,
            scr: &GpuScratch,
        ) -> Result<(), String> {
            let st = scr.streams.bb_stream();
            let raw_q_ptr = self.wy_raw_q.ptr;
            let raw_k_ptr = self.wy_raw_k.ptr;
            let raw_v_ptr = self.wy_raw_v.ptr;

            // Fused 3-way Q/K/V projection (shares `s_x` in SMEM -> 1 launch instead of 3!)
            ck(
                unsafe {
                    flact_gpu_q4g256_gemv_multi3_b(
                        self.q_proj.data.ptr, self.q_proj.scales_f16.ptr, self.q_proj.rows, raw_q_ptr,
                        self.k_proj.data.ptr, self.k_proj.scales_f16.ptr, self.k_proj.rows, raw_k_ptr,
                        self.v_proj.data.ptr, self.v_proj.scales_f16.ptr, self.v_proj.rows, raw_v_ptr,
                        self.q_proj.cols, self.q_proj.group_size, b,
                        scr.xi8_4k.ptr, scr.xsc_4k.ptr, st,
                    )
                },
                "kda_qkv_multi3",
            )?;
            // Fused 3-way f_a / g_a / b_proj (320 rows -> 80 blocks filling all 24 SMs!)
            ck(
                unsafe {
                    flact_gpu_q4g256_gemv_multi3_b(
                        self.f_a.data.ptr, self.f_a.scales_f16.ptr, self.f_a.rows, scr.f_mid.ptr,
                        self.g_a.data.ptr, self.g_a.scales_f16.ptr, self.g_a.rows, scr.g_mid.ptr,
                        self.b_proj.data.ptr, self.b_proj.scales_f16.ptr, self.b_proj.rows, scr.beta_raw.ptr,
                        self.f_a.cols, self.f_a.group_size, b,
                        scr.xi8_4k.ptr, scr.xsc_4k.ptr, st,
                    )
                },
                "kda_fagab_multi3",
            )?;
            // Fused FP32-input Q4g128 GEMV for `f_b` and `g_b` (eliminates 68 tiny quant_x_i8 launches!)
            ck(
                unsafe {
                    flact_gpu_q4g128_gemv_f32in_b(
                        self.f_b.data.ptr, self.f_b.scales_f16.ptr, self.f_b.rows,
                        self.f_b.cols, b, scr.f_mid.ptr, scr.f_full.ptr, st,
                    )
                },
                "kda_fb_f32in",
            )?;
            ck(
                unsafe {
                    flact_gpu_q4g128_gemv_f32in_b(
                        self.g_b.data.ptr, self.g_b.scales_f16.ptr, self.g_b.rows,
                        self.g_b.cols, b, scr.g_mid.ptr, scr.g_full.ptr, st,
                    )
                },
                "kda_gb_f32in",
            )?;
            ck(
                unsafe {
                    flact_gpu_kda_step_and_wy_b4(
                        raw_q_ptr, raw_k_ptr, raw_v_ptr, scr.f_full.ptr, scr.beta_raw.ptr,
                        scr.g_full.ptr, self.q_conv1d.ptr, self.k_conv1d.ptr, self.v_conv1d.ptr,
                        self.a_log.ptr, self.dt_bias.ptr, self.o_norm.ptr,
                        GLM5_RMS_EPS, b, accept_count,
                        self.s_state.ptr, self.q_hist.ptr, self.k_hist.ptr, self.v_hist.ptr,
                        self.wy_k.ptr, self.wy_cum_g.ptr, self.wy_deltas.ptr,
                        scr.y_gated.ptr, st,
                    )
                },
                "kda_wy",
            )?;
            ck(
                unsafe {
                    flact_gpu_quant_x_i8(
                        scr.y_gated.ptr, KDA_PROJ as i32, b, scr.xi8_big.ptr, scr.xsc_big.ptr, st,
                    )
                },
                "kda_y_i8",
            )?;
            ck(
                unsafe {
                    flact_gpu_q4g256_gemv_b(
                        self.o_proj.data.ptr, self.o_proj.scales_f16.ptr, self.o_proj.rows,
                        self.o_proj.cols, self.o_proj.group_size, b, scr.xi8_big.ptr,
                        scr.xsc_big.ptr, scr.h_out.ptr, Q4_ACT_NONE, st,
                    )
                },
                "kda_o",
            )
        }

        fn commit_deferred(&mut self, commit_n: i32, stream: *mut c_void) -> Result<(), String> {
            ck(
                unsafe {
                    flact_gpu_kda_wy_commit(
                        self.wy_raw_q.ptr,
                        self.wy_raw_k.ptr,
                        self.wy_raw_v.ptr,
                        self.wy_k.ptr,
                        self.wy_cum_g.ptr,
                        self.wy_deltas.ptr,
                        commit_n,
                        self.s_state.ptr,
                        self.q_hist.ptr,
                        self.k_hist.ptr,
                        self.v_hist.ptr,
                        stream,
                    )
                },
                "kda_wy_commit",
            )
        }
    }

    /// Optional MLA Lightning Indexer state & weights, allocated ONLY when `max_ctx > MLA_IDX_TOPK` (`2048`).
    /// When `max_ctx <= 2048`, dense causal MLA attention is always exact, skipping 40.4 MiB of dead
    /// indexer weights + 12 MiB `idx_k_cache` across 12 MLA layers (`-52.4 MiB` VRAM, 100% bit-exact!).
    struct GpuMlaIndexer {
        wq_b: GpuQ4GroupMat,
        wk: GpuQ4GroupMat,
        k_norm_w: DevBuf<f32>,
        k_norm_b: DevBuf<f32>,
        weights_proj: GpuQ4GroupMat,
        k_cache: DevBuf<f32>, // [max_ctx * 128]
    }

    /// Persistent NoPE Sparse MLA block on RTX 4060 with `Q4LloydGroup (g=256)` + real latent KV cache + optional Lightning Indexer.
    struct GpuMlaBlock {
        q_a: GpuQ4GroupMat,
        q_a_norm: DevBuf<f32>,
        q_b: GpuQ4GroupMat,
        kv_a: GpuQ4GroupMat,
        kv_a_norm: DevBuf<f32>,
        kv_b_q4: GpuQ4GroupMat,
        o_proj: GpuQ4GroupMat,
        indexer: Option<GpuMlaIndexer>,
        c_kv_cache: DevBuf<f32>, // [max_ctx * 512]
        seq_len: usize,
        max_ctx: usize,
        shared_anchor: Option<Vec<i32>>,
    }

    impl GpuMlaBlock {
        fn from_bb(
            bb: &FlactBackbone,
            max_ctx: usize,
            d_bf16_scratch: &mut DevBuf<u16>,
        ) -> Result<Self, String> {
            let cap = max_ctx.max(16);
            let indexer = if cap > MLA_IDX_TOPK {
                Some(GpuMlaIndexer {
                    wq_b: GpuQ4GroupMat::from_bb_native(
                        bb,
                        "self_attn.indexer.wq_b.weight",
                        d_bf16_scratch,
                    )?,
                    wk: GpuQ4GroupMat::from_bb_native(
                        bb,
                        "self_attn.indexer.wk.weight",
                        d_bf16_scratch,
                    )?,
                    k_norm_w: DevBuf::upload(&bb.read_f32("self_attn.indexer.k_norm.weight")?.1)?,
                    k_norm_b: DevBuf::upload(&bb.read_f32("self_attn.indexer.k_norm.bias")?.1)?,
                    weights_proj: GpuQ4GroupMat::from_bb_native(
                        bb,
                        "self_attn.indexer.weights_proj.weight",
                        d_bf16_scratch,
                    )?,
                    k_cache: DevBuf::alloc(cap * MLA_IDX_DIM)?,
                })
            } else {
                None
            };
            Ok(Self {
                q_a: GpuQ4GroupMat::from_bb_native(bb, "self_attn.q_a_proj.weight", d_bf16_scratch)?,
                q_a_norm: DevBuf::upload(&bb.read_f32("self_attn.q_a_layernorm.weight")?.1)?,
                q_b: GpuQ4GroupMat::from_bb_native(bb, "self_attn.q_b_proj.weight", d_bf16_scratch)?,
                kv_a: GpuQ4GroupMat::from_bb_native(
                    bb,
                    "self_attn.kv_a_proj_with_mqa.weight",
                    d_bf16_scratch,
                )?,
                kv_a_norm: DevBuf::upload(&bb.read_f32("self_attn.kv_a_layernorm.weight")?.1)?,
                kv_b_q4: GpuQ4GroupMat::from_bb_native(
                    bb,
                    "self_attn.kv_b_proj.weight",
                    d_bf16_scratch,
                )?,
                o_proj: GpuQ4GroupMat::from_bb_native(bb, "self_attn.o_proj.weight", d_bf16_scratch)?,
                indexer,
                c_kv_cache: DevBuf::alloc(cap * MLA_KV_LORA)?,
                seq_len: 0,
                max_ctx: cap,
                shared_anchor: None,
            })
        }

        fn reset_state(&mut self) {
            self.seq_len = 0;
            self.shared_anchor = None;
        }

        fn rollback_to(&mut self, new_len: usize) {
            self.seq_len = new_len.min(self.seq_len);
            self.shared_anchor = None;
        }

        /// Fast KV-cache-only append for Layer 45 MTP sync (`pending_mtp_sync` and prefill MTP):
        /// computes ONLY `kv_a_proj -> kv_a_norm -> c_kv_cache` (and `idx_wk -> idx_k_norm -> idx_k_cache`
        /// when `indexer` is active for `max_ctx > 2048`), skipping `q_a`, `q_b`, attention, `o_proj`,
        /// and the entire MoE FFN — 100% bit-exact!
        fn append_kv_only(&mut self, batch: usize, scr: &GpuScratch) -> Result<(), String> {
            let old_len = self.seq_len;
            let new_len = old_len + batch;
            if new_len > self.max_ctx {
                return Err(format!(
                    "MLA KV cache capacity exceeded: {} > max_ctx {}",
                    new_len, self.max_ctx
                ));
            }
            let b = batch as i32;
            let st = scr.streams.bb_stream();

            ck(
                unsafe {
                    flact_gpu_q4g256_gemv_b(
                        self.kv_a.data.ptr,
                        self.kv_a.scales_f16.ptr,
                        self.kv_a.rows,
                        self.kv_a.cols,
                        self.kv_a.group_size,
                        b,
                        scr.xi8_4k.ptr,
                        scr.xsc_4k.ptr,
                        scr.c_kv_cur.ptr,
                        Q4_ACT_NONE,
                        st,
                    )
                },
                "mla_kva_only",
            )?;
            if let Some(ref idx) = self.indexer {
                ck(
                    unsafe {
                        flact_gpu_q4g256_gemv_b(
                            idx.wk.data.ptr,
                            idx.wk.scales_f16.ptr,
                            idx.wk.rows,
                            idx.wk.cols,
                            idx.wk.group_size,
                            b,
                            scr.xi8_4k.ptr,
                            scr.xsc_4k.ptr,
                            scr.idx_k_cur.ptr,
                            Q4_ACT_NONE,
                            st,
                        )
                    },
                    "mla_idx_wk_only",
                )?;
            }
            ck(
                unsafe {
                    flact_gpu_rmsnorm(
                        scr.c_kv_cur.ptr,
                        self.kv_a_norm.ptr,
                        MLA_KV_LORA as i32,
                        b,
                        GLM5_RMS_EPS,
                        scr.c_kv_cur.ptr,
                        st,
                    )
                },
                "mla_kva_norm_only",
            )?;
            self.c_kv_cache.copy_from_dev_at_async(
                old_len * MLA_KV_LORA,
                &scr.c_kv_cur,
                0,
                batch * MLA_KV_LORA,
                st,
            )?;
            if let Some(ref idx) = self.indexer {
                ck(
                    unsafe {
                        flact_gpu_layernorm_128(
                            scr.idx_k_cur.ptr,
                            idx.k_norm_w.ptr,
                            idx.k_norm_b.ptr,
                            b,
                            GLM5_RMS_EPS,
                            scr.idx_k_cur.ptr,
                            st,
                        )
                    },
                    "mla_idx_ln_only",
                )?;
                idx.k_cache.copy_from_dev_at_async(
                    old_len * MLA_IDX_DIM,
                    &scr.idx_k_cur,
                    0,
                    batch * MLA_IDX_DIM,
                    st,
                )?;
            }
            self.seq_len = new_len;
            self.shared_anchor = None;
            Ok(())
        }

        fn forward_on_gpu(
            &mut self,
            batch: usize,
            share_mtp_anchor: bool,
            is_first_mtp_iter: bool,
            scr: &GpuScratch,
        ) -> Result<(), String> {
            let old_len = self.seq_len;
            let new_len = old_len + batch;
            if new_len > self.max_ctx {
                return Err(format!(
                    "MLA KV cache capacity exceeded: {} > max_ctx {}",
                    new_len, self.max_ctx
                ));
            }
            let b = batch as i32;
            let st = scr.streams.bb_stream();

            // 1. Fused multi-output `[q_a, kv_a, idx_wk]` (or 2-way `[q_a, kv_a]` when indexer is absent)
            //    sharing `scr.xi8_4k` in a single SMEM-shared launch!
            if let Some(ref idx) = self.indexer {
                ck(
                    unsafe {
                        flact_gpu_q4g256_gemv_multi3_b(
                            self.q_a.data.ptr, self.q_a.scales_f16.ptr, self.q_a.rows, scr.q_lat.ptr,
                            self.kv_a.data.ptr, self.kv_a.scales_f16.ptr, self.kv_a.rows, scr.c_kv_cur.ptr,
                            idx.wk.data.ptr, idx.wk.scales_f16.ptr, idx.wk.rows, scr.idx_k_cur.ptr,
                            self.q_a.cols, self.q_a.group_size, b,
                            scr.xi8_4k.ptr, scr.xsc_4k.ptr, st,
                        )
                    },
                    "mla_qkvidx_multi3",
                )?;
            } else {
                ck(
                    unsafe {
                        flact_gpu_q4g256_gemv_multi3_b(
                            self.q_a.data.ptr, self.q_a.scales_f16.ptr, self.q_a.rows, scr.q_lat.ptr,
                            self.kv_a.data.ptr, self.kv_a.scales_f16.ptr, self.kv_a.rows, scr.c_kv_cur.ptr,
                            ptr::null(), ptr::null(), 0, ptr::null_mut(),
                            self.q_a.cols, self.q_a.group_size, b,
                            scr.xi8_4k.ptr, scr.xsc_4k.ptr, st,
                        )
                    },
                    "mla_qkv_multi2",
                )?;
            }
            // Fused q_a RMSNorm + int8 quant -> scr.xi8_big (reused by q_b and idx_wq_b)
            ck(
                unsafe {
                    flact_gpu_rmsnorm_quant_i8(
                        scr.q_lat.ptr, self.q_a_norm.ptr, MLA_Q_LORA as i32, b,
                        GLM5_RMS_EPS, ptr::null_mut(), scr.xi8_big.ptr, scr.xsc_big.ptr, st,
                    )
                },
                "mla_qa_norm_quant",
            )?;
            ck(
                unsafe {
                    flact_gpu_q4g256_gemv_b(
                        self.q_b.data.ptr, self.q_b.scales_f16.ptr, self.q_b.rows,
                        self.q_b.cols, self.q_b.group_size, b, scr.xi8_big.ptr,
                        scr.xsc_big.ptr, scr.q_full.ptr, Q4_ACT_NONE, st,
                    )
                },
                "mla_qb",
            )?;

            // 2. KV RMSNorm -> async D2D append to c_kv_cache[old_len..new_len] on bb_stream
            ck(
                unsafe {
                    flact_gpu_rmsnorm(
                        scr.c_kv_cur.ptr, self.kv_a_norm.ptr, MLA_KV_LORA as i32, b,
                        GLM5_RMS_EPS, scr.c_kv_cur.ptr, st,
                    )
                },
                "mla_kva_norm",
            )?;
            self.c_kv_cache.copy_from_dev_at_async(
                old_len * MLA_KV_LORA,
                &scr.c_kv_cur,
                0,
                batch * MLA_KV_LORA,
                st,
            )?;

            // 3. Indexer K LayerNorm(128) -> async D2D append to idx.k_cache[old_len..new_len] (only when max_ctx > 2048)
            if let Some(ref idx) = self.indexer {
                ck(
                    unsafe {
                        flact_gpu_layernorm_128(
                            scr.idx_k_cur.ptr, idx.k_norm_w.ptr, idx.k_norm_b.ptr,
                            b, GLM5_RMS_EPS, scr.idx_k_cur.ptr, st,
                        )
                    },
                    "mla_idx_ln",
                )?;
                idx.k_cache.copy_from_dev_at_async(
                    old_len * MLA_IDX_DIM,
                    &scr.idx_k_cur,
                    0,
                    batch * MLA_IDX_DIM,
                    st,
                )?;
            }
            self.seq_len = new_len;

            // 4. Matrix-Absorbed Q4g256 Decode: Dense causal when new_len <= 2048, Lightning Indexer Top-2048 when > 2048
            if new_len <= MLA_IDX_TOPK {
                if share_mtp_anchor && is_first_mtp_iter {
                    self.shared_anchor = None;
                }
                ck(
                    unsafe {
                        flact_gpu_mla_absorbed_decode_q4g256(
                            scr.q_full.ptr,
                            self.kv_b_q4.data.ptr,
                            self.kv_b_q4.scales_f16.ptr,
                            self.c_kv_cache.ptr,
                            ptr::null(),
                            new_len as i32,
                            0,
                            b,
                            scr.o_full.ptr,
                            st,
                        )
                    },
                    "mla_decode_dense_q4g",
                )?;
            } else {
                let idx = self.indexer.as_ref().ok_or_else(|| {
                    "MLA Lightning Indexer unavailable for seq_len > MLA_IDX_TOPK".to_string()
                })?;
                let n_active: usize;
                if share_mtp_anchor && batch == 1 && !is_first_mtp_iter && self.shared_anchor.is_some() {
                    let anchor = self.shared_anchor.as_mut().unwrap();
                    let new_pos = (new_len - 1) as i32;
                    if anchor.last().copied() != Some(new_pos) {
                        anchor.push(new_pos);
                    }
                    n_active = anchor.len();
                    scr.active_pos.copy_from_host_async(anchor, st)?;
                } else {
                    // Compute indexer iq & iw (scr.xi8_big still holds quantized c_q!)
                    ck(
                        unsafe {
                            flact_gpu_q4g256_gemv_b(
                                idx.wq_b.data.ptr, idx.wq_b.scales_f16.ptr,
                                idx.wq_b.rows, idx.wq_b.cols, idx.wq_b.group_size,
                                b, scr.xi8_big.ptr, scr.xsc_big.ptr, scr.idx_iq.ptr,
                                Q4_ACT_NONE, st,
                            )
                        },
                        "mla_idx_wqb",
                    )?;
                    ck(
                        unsafe {
                            flact_gpu_q4g256_gemv_b(
                                idx.weights_proj.data.ptr, idx.weights_proj.scales_f16.ptr,
                                idx.weights_proj.rows, idx.weights_proj.cols,
                                idx.weights_proj.group_size, b, scr.xi8_4k.ptr,
                                scr.xsc_4k.ptr, scr.idx_iw.ptr, Q4_ACT_NONE, st,
                            )
                        },
                        "mla_idx_iw",
                    )?;
                    ck(
                        unsafe {
                            flact_gpu_mla_indexer_scores(
                                scr.idx_iq.ptr,
                                scr.idx_iw.ptr,
                                idx.k_cache.ptr,
                                new_len as i32,
                                b,
                                scr.idx_scores.ptr,
                                st,
                            )
                        },
                        "mla_idx_scores",
                    )?;
                    scr.streams.sync_bb_stream()?;
                    let scores_host = scr.idx_scores.download(batch * new_len)?;

                    n_active = MLA_IDX_TOPK + 1;
                    let mut pos_host = vec![-1i32; batch * n_active];
                    for t in 0..batch {
                        let causal_end = old_len + t + 1;
                        let self_pos = causal_end - 1;
                        let row = &scores_host[t * new_len..t * new_len + causal_end];
                        let mut scored: Vec<(f32, usize)> =
                            row.iter().enumerate().map(|(pos, &sc)| (sc, pos)).collect();
                        let take = MLA_IDX_TOPK.min(causal_end);
                        if take < causal_end {
                            scored.select_nth_unstable_by(take, |a, b| b.0.total_cmp(&a.0));
                        }
                        let mut idxs: Vec<i32> =
                            scored[..take].iter().map(|&(_, pos)| pos as i32).collect();
                        if !idxs.contains(&(self_pos as i32)) {
                            idxs.push(self_pos as i32);
                        }
                        idxs.sort_unstable();
                        if share_mtp_anchor && batch == 1 {
                            self.shared_anchor = Some(idxs.clone());
                        }
                        for (k, &p) in idxs.iter().take(n_active).enumerate() {
                            pos_host[t * n_active + k] = p;
                        }
                    }
                    scr.active_pos.copy_from_host_async(&pos_host, st)?;
                }

                ck(
                    unsafe {
                        flact_gpu_mla_absorbed_decode_q4g256(
                            scr.q_full.ptr,
                            self.kv_b_q4.data.ptr,
                            self.kv_b_q4.scales_f16.ptr,
                            self.c_kv_cache.ptr,
                            scr.active_pos.ptr,
                            new_len as i32,
                            n_active as i32,
                            b,
                            scr.o_full.ptr,
                            st,
                        )
                    },
                    "mla_decode_sparse_q4g",
                )?;
            }

            // 5. Output projection -> scr.h_out
            ck(
                unsafe {
                    flact_gpu_quant_x_i8(
                        scr.o_full.ptr,
                        (MLA_HEADS * MLA_HEAD_DIM) as i32,
                        b,
                        scr.xi8_big.ptr,
                        scr.xsc_big.ptr,
                        st,
                    )
                },
                "mla_o_i8",
            )?;
            ck(
                unsafe {
                    flact_gpu_q4g256_gemv_b(
                        self.o_proj.data.ptr, self.o_proj.scales_f16.ptr, self.o_proj.rows,
                        self.o_proj.cols, self.o_proj.group_size, b, scr.xi8_big.ptr,
                        scr.xsc_big.ptr, scr.h_out.ptr, Q4_ACT_NONE, st,
                    )
                },
                "mla_o",
            )
        }
    }

    pub struct GpuScratch {
        pub streams: GpuStreams,
        pub x4: DevBuf<f32>,
        pub x4_mid: DevBuf<f32>,
        pub h_in: DevBuf<f32>,
        pub h_norm: DevBuf<f32>,
        pub h_out: DevBuf<f32>,
        pub coeffs: DevBuf<GpuMhcCoeffs>,
        pub xi8_4k: DevBuf<i32>,
        pub xsc_4k: DevBuf<f32>,
        pub xi8_big: DevBuf<i32>,
        pub xsc_big: DevBuf<f32>,
        // MLA + Lightning Indexer scratch
        pub q_lat: DevBuf<f32>,
        pub q_full: DevBuf<f32>,
        pub c_kv_cur: DevBuf<f32>,
        pub idx_k_cur: DevBuf<f32>,
        pub idx_iq: DevBuf<f32>,
        pub idx_iw: DevBuf<f32>,
        pub idx_scores: DevBuf<f32>,
        pub active_pos: DevBuf<i32>,
        pub o_full: DevBuf<f32>,
        // KDA scratch
        pub f_mid: DevBuf<f32>,
        pub f_full: DevBuf<f32>,
        pub g_mid: DevBuf<f32>,
        pub g_full: DevBuf<f32>,
        pub beta_raw: DevBuf<f32>,
        pub y_gated: DevBuf<f32>,
        // Dense (12288) & Shared (2048) SwiGLU + Router + Unified VRAM Q4/Q2 Indirect MoE scratch
        pub sh_hid_f: DevBuf<f32>,
        pub sh_hid_i: DevBuf<i32>,
        pub sh_hid_sc: DevBuf<f32>,
        pub sh_out: DevBuf<f32>,
        pub r_scr: DevBuf<f32>,
        pub top8_ids: DevBuf<i32>,
        pub top8_wts: DevBuf<f32>,
        pub next_top8_ids: DevBuf<i32>,
        pub next_top8_wts: DevBuf<f32>,
        pub next2_top8_ids: DevBuf<i32>,
        pub next2_top8_wts: DevBuf<f32>,
        pub moe_xi8: DevBuf<i32>,
        pub moe_xsc: DevBuf<f32>,
        pub moe_workspace: DevBuf<u8>,
        pub moe_y_rot: DevBuf<f32>,
        pub d_cpu_y_rot: DevBuf<f32>,
        // Final norm + GPU fast sampling scratch
        pub d_normed_hidden: DevBuf<f32>,
        pub d_argmax_id: DevBuf<i32>,
        pub d_argmax_prob: DevBuf<f32>,
        pub d_topk_ids: DevBuf<i32>,
        pub d_topk_vals: DevBuf<f32>,
        pub d_seen_ids: DevBuf<i32>,
        // Layer 45 MTP fusion scratch (sized for B<=MAX_BATCH batched `eh_proj` sync + draft!)
        pub mtp_e: DevBuf<f32>,
        pub mtp_h: DevBuf<f32>,
        pub mtp_concat: DevBuf<f32>,
        pub mtp_x0: DevBuf<f32>,
        // Pre-allocated Pinned Host DMA buffers (ZERO per-layer heap allocations!)
        pub pin_x4: PinnedHostBuf<f32>,
        pub pin_top8_ids: PinnedHostBuf<i32>,
        pub pin_top8_wts: PinnedHostBuf<f32>,
        pub pin_next_top8_ids: PinnedHostBuf<i32>,
        pub pin_next_top8_wts: PinnedHostBuf<f32>,
        pub pin_next2_top8_ids: PinnedHostBuf<i32>,
        pub pin_next2_top8_wts: PinnedHostBuf<f32>,
        pub pin_moe_xi8: PinnedHostBuf<i32>,
        pub pin_moe_xsc: PinnedHostBuf<f32>,
        pub pin_cpu_y_rot: PinnedHostBuf<f32>,
        pub pin_h_normed: PinnedHostBuf<f32>,
        /// 2-slot ping-pong pinned host buffers (`[2, MAX_BATCH * 2 * GLM5_HIDDEN]`) for async
        /// batched `sync_kv_batch` / `step_to_dev_with_kv_sync_batch` H2D so `sync_kv` never
        /// blocks `bb_stream` or races with `step_mtp_sampled`!
        pub pin_mtp_sync: [PinnedHostBuf<f32>; 2],
        pub mtp_sync_cursor: usize,
        pub pin_argmax_id: PinnedHostBuf<i32>,
        pub pin_argmax_prob: PinnedHostBuf<f32>,
        pub pin_topk_ids: PinnedHostBuf<i32>,
        pub pin_topk_vals: PinnedHostBuf<f32>,
        pub pin_seen_ids: PinnedHostBuf<i32>,
    }

    impl GpuScratch {
        pub fn new(max_ctx: usize) -> Result<Self, String> {
            let cap = max_ctx.max(16);
            let seen_cap = cap.max(512);
            let ws_bytes = unsafe { flact_gpu_moe_indirect_workspace_bytes() }.max(4096);
            Ok(Self {
                streams: GpuStreams::new()?,
                x4: DevBuf::alloc(MAX_BATCH * HC_DIM)?,
                x4_mid: DevBuf::alloc(MAX_BATCH * HC_DIM)?,
                h_in: DevBuf::alloc(MAX_BATCH * GLM5_HIDDEN)?,
                h_norm: DevBuf::alloc(MAX_BATCH * GLM5_HIDDEN)?,
                h_out: DevBuf::alloc(MAX_BATCH * GLM5_HIDDEN)?,
                coeffs: DevBuf::alloc(MAX_BATCH)?,
                xi8_4k: DevBuf::alloc(MAX_BATCH * (GLM5_HIDDEN / 4))?,
                xsc_4k: DevBuf::alloc(MAX_BATCH)?,
                xi8_big: DevBuf::alloc(MAX_BATCH * (16384 / 4))?,
                xsc_big: DevBuf::alloc(MAX_BATCH)?,
                q_lat: DevBuf::alloc(MAX_BATCH * MLA_Q_LORA)?,
                q_full: DevBuf::alloc(MAX_BATCH * MLA_HEADS * MLA_HEAD_DIM)?,
                c_kv_cur: DevBuf::alloc(MAX_BATCH * MLA_KV_LORA)?,
                idx_k_cur: DevBuf::alloc(MAX_BATCH * MLA_IDX_DIM)?,
                idx_iq: DevBuf::alloc(MAX_BATCH * MLA_IDX_HEADS * MLA_IDX_DIM)?,
                idx_iw: DevBuf::alloc(MAX_BATCH * MLA_IDX_HEADS)?,
                idx_scores: DevBuf::alloc(MAX_BATCH * cap)?,
                active_pos: DevBuf::alloc(MAX_BATCH * (MLA_IDX_TOPK + 8))?,
                o_full: DevBuf::alloc(MAX_BATCH * MLA_HEADS * MLA_HEAD_DIM)?,
                f_mid: DevBuf::alloc(MAX_BATCH * KDA_HEAD_DIM)?,
                f_full: DevBuf::alloc(MAX_BATCH * KDA_PROJ)?,
                g_mid: DevBuf::alloc(MAX_BATCH * KDA_HEAD_DIM)?,
                g_full: DevBuf::alloc(MAX_BATCH * KDA_PROJ)?,
                beta_raw: DevBuf::alloc(MAX_BATCH * KDA_HEADS)?,
                y_gated: DevBuf::alloc(MAX_BATCH * KDA_PROJ)?,
                // Sized for DenseKda inter_dim = 12288!
                sh_hid_f: DevBuf::alloc(MAX_BATCH * GLM5_DENSE_INTER)?,
                sh_hid_i: DevBuf::alloc(MAX_BATCH * (GLM5_DENSE_INTER / 4))?,
                sh_hid_sc: DevBuf::alloc(MAX_BATCH)?,
                sh_out: DevBuf::alloc(MAX_BATCH * GLM5_HIDDEN)?,
                r_scr: DevBuf::alloc(2 * MAX_BATCH * GLM5_NUM_EXPERTS)?,
                top8_ids: DevBuf::alloc(MAX_BATCH * GLM5_TOP_K)?,
                top8_wts: DevBuf::alloc(MAX_BATCH * GLM5_TOP_K)?,
                next_top8_ids: DevBuf::alloc(MAX_BATCH * GLM5_TOP_K)?,
                next_top8_wts: DevBuf::alloc(MAX_BATCH * GLM5_TOP_K)?,
                next2_top8_ids: DevBuf::alloc(MAX_BATCH * GLM5_TOP_K)?,
                next2_top8_wts: DevBuf::alloc(MAX_BATCH * GLM5_TOP_K)?,
                moe_xi8: DevBuf::alloc(MAX_BATCH * (GLM5_HIDDEN / 4))?,
                moe_xsc: DevBuf::alloc(MAX_BATCH)?,
                moe_workspace: DevBuf::alloc(ws_bytes)?,
                moe_y_rot: DevBuf::alloc(MAX_BATCH * GLM5_HIDDEN)?,
                d_cpu_y_rot: DevBuf::alloc(MAX_BATCH * GLM5_HIDDEN)?,
                d_normed_hidden: DevBuf::alloc(MAX_BATCH * GLM5_HIDDEN)?,
                d_argmax_id: DevBuf::alloc(MAX_BATCH)?,
                d_argmax_prob: DevBuf::alloc(MAX_BATCH)?,
                d_topk_ids: DevBuf::alloc(MAX_BATCH * 64)?,
                d_topk_vals: DevBuf::alloc(MAX_BATCH * 64)?,
                d_seen_ids: DevBuf::alloc(seen_cap)?,
                mtp_e: DevBuf::alloc(MAX_BATCH * GLM5_HIDDEN)?,
                mtp_h: DevBuf::alloc(MAX_BATCH * GLM5_HIDDEN)?,
                mtp_concat: DevBuf::alloc(MAX_BATCH * 2 * GLM5_HIDDEN)?,
                mtp_x0: DevBuf::alloc(MAX_BATCH * GLM5_HIDDEN)?,
                pin_x4: PinnedHostBuf::new(MAX_BATCH * HC_DIM)?,
                pin_top8_ids: PinnedHostBuf::new(MAX_BATCH * GLM5_TOP_K)?,
                pin_top8_wts: PinnedHostBuf::new(MAX_BATCH * GLM5_TOP_K)?,
                pin_next_top8_ids: PinnedHostBuf::new(MAX_BATCH * GLM5_TOP_K)?,
                pin_next_top8_wts: PinnedHostBuf::new(MAX_BATCH * GLM5_TOP_K)?,
                pin_next2_top8_ids: PinnedHostBuf::new(MAX_BATCH * GLM5_TOP_K)?,
                pin_next2_top8_wts: PinnedHostBuf::new(MAX_BATCH * GLM5_TOP_K)?,
                pin_moe_xi8: PinnedHostBuf::new(MAX_BATCH * (GLM5_HIDDEN / 4))?,
                pin_moe_xsc: PinnedHostBuf::new(MAX_BATCH)?,
                pin_cpu_y_rot: PinnedHostBuf::new(MAX_BATCH * GLM5_HIDDEN)?,
                pin_h_normed: PinnedHostBuf::new(MAX_BATCH * GLM5_HIDDEN)?,
                pin_mtp_sync: [
                    PinnedHostBuf::new(MAX_BATCH * 2 * GLM5_HIDDEN)?,
                    PinnedHostBuf::new(MAX_BATCH * 2 * GLM5_HIDDEN)?,
                ],
                mtp_sync_cursor: 0,
                pin_argmax_id: PinnedHostBuf::new(MAX_BATCH)?,
                pin_argmax_prob: PinnedHostBuf::new(MAX_BATCH)?,
                pin_topk_ids: PinnedHostBuf::new(MAX_BATCH * 64)?,
                pin_topk_vals: PinnedHostBuf::new(MAX_BATCH * 64)?,
                pin_seen_ids: PinnedHostBuf::new(seen_cap)?,
            })
        }

        fn ensure_seen_cap(&mut self, needed: usize) -> Result<(), String> {
            if needed <= self.d_seen_ids.len && needed <= self.pin_seen_ids.len() {
                return Ok(());
            }
            let new_cap = needed.next_power_of_two().max(512);
            self.streams.sync_bb_stream()?;
            self.d_seen_ids = DevBuf::alloc(new_cap)?;
            self.pin_seen_ids = PinnedHostBuf::new(new_cap)?;
            Ok(())
        }

        /// Apply exact per-row repetition penalty + greedy argmax (+ optional Pass-2 softmax
        /// confidence when `need_conf == true`) OR top-64 directly on GPU (`bb_stream`),
        /// optionally piggybacking `d_normed_hidden` D2H (`d2h_normed_floats`), and sync `bb_stream` ONCE!
        #[allow(clippy::too_many_arguments)]
        pub fn sample_gpu_logits_and_sync(
            &mut self,
            d_logits: *mut f32,
            vocab_size: usize,
            batch: usize,
            sampling: &SamplingConfig,
            prefix_seen: &[u32],
            extra_draft_tokens: &[u32],
            d2h_normed_floats: usize,
            need_conf: bool,
        ) -> Result<Vec<SampledLogits>, String> {
            let st = self.streams.bb_stream();
            let vocab_i32 = vocab_size as i32;

            // 1. Exact per-row Keskar/HF 64-token sliding-window repetition penalty directly in VRAM
            //    (never penalize special/control/EOS tokens `>= BASE_VOCAB_SIZE = 154_820`!).
            if (sampling.repetition_penalty - 1.0).abs() >= 1e-6
                && (!prefix_seen.is_empty() || !extra_draft_tokens.is_empty())
            {
                let (common, row_extras) =
                    build_sliding_rep_penalty_plan(prefix_seen, extra_draft_tokens, batch);
                let n_common = common.len();
                let total_extra: usize = row_extras.iter().map(Vec::len).sum();
                let total_ints = n_common + total_extra;
                if total_ints > 0 {
                    self.ensure_seen_cap(total_ints)?;
                    {
                        let dst = self.pin_seen_ids.as_mut_slice();
                        for (i, &tok) in common.iter().enumerate() {
                            dst[i] = tok as i32;
                        }
                        let mut off = n_common;
                        for extras in &row_extras {
                            for &tok in extras {
                                dst[off] = tok as i32;
                                off += 1;
                            }
                        }
                    }
                    unsafe {
                        self.pin_seen_ids.copy_to_device_async(
                            self.d_seen_ids.ptr,
                            total_ints,
                            st,
                        )?;
                    }
                    if n_common > 0 {
                        ck(
                            unsafe {
                                flact_gpu_apply_rep_penalty(
                                    d_logits,
                                    vocab_i32,
                                    batch as i32,
                                    self.d_seen_ids.ptr,
                                    n_common as i32,
                                    sampling.repetition_penalty,
                                    st,
                                )
                            },
                            "gpu_rep_pen_common",
                        )?;
                    }
                    let mut off = n_common;
                    for (row, extras) in row_extras.iter().enumerate() {
                        if !extras.is_empty() {
                            ck(
                                unsafe {
                                    flact_gpu_apply_rep_penalty(
                                        d_logits.add(row * vocab_size),
                                        vocab_i32,
                                        1,
                                        self.d_seen_ids.ptr.add(off),
                                        extras.len() as i32,
                                        sampling.repetition_penalty,
                                        st,
                                    )
                                },
                                "gpu_rep_pen_row",
                            )?;
                            off += extras.len();
                        }
                    }
                }
            }

            // Optional piggyback D2H of `d_normed_hidden` on `bb_stream`
            if d2h_normed_floats > 0 {
                unsafe {
                    self.pin_h_normed.copy_from_device_async(
                        self.d_normed_hidden.ptr,
                        d2h_normed_floats,
                        st,
                    )?;
                }
            }

            // 2. Greedy Argmax (+ optional Pass-2 softmax confidence) OR Top-64 on GPU -> tiny pinned D2H -> single sync!
            if sampling.temperature <= 0.0 {
                let d_prob_ptr = if need_conf {
                    self.d_argmax_prob.ptr
                } else {
                    ptr::null_mut()
                };
                ck(
                    unsafe {
                        flact_gpu_argmax_conf_f32(
                            d_logits,
                            vocab_i32,
                            batch as i32,
                            self.d_argmax_id.ptr,
                            d_prob_ptr,
                            st,
                        )
                    },
                    "gpu_argmax_conf",
                )?;
                unsafe {
                    self.pin_argmax_id
                        .copy_from_device_async(self.d_argmax_id.ptr, batch, st)?;
                    if need_conf {
                        self.pin_argmax_prob.copy_from_device_async(
                            self.d_argmax_prob.ptr,
                            batch,
                            st,
                        )?;
                    }
                }
                self.streams.sync_bb_stream()?;
                self.streams.clear_mtp_sync_busy();
                let mut out = Vec::with_capacity(batch);
                for i in 0..batch {
                    out.push(SampledLogits::Greedy {
                        token_id: self.pin_argmax_id[i] as u32,
                        confidence: if need_conf {
                            self.pin_argmax_prob[i]
                        } else {
                            1.0
                        },
                    });
                }
                Ok(out)
            } else {
                let k = if sampling.top_k > 0 {
                    sampling.top_k.min(64)
                } else {
                    64
                }
                .min(vocab_size)
                .max(1);
                ck(
                    unsafe {
                        flact_gpu_topk_f32(
                            d_logits,
                            vocab_i32,
                            batch as i32,
                            k as i32,
                            self.d_topk_ids.ptr,
                            self.d_topk_vals.ptr,
                            st,
                        )
                    },
                    "gpu_topk_64",
                )?;
                unsafe {
                    self.pin_topk_ids
                        .copy_from_device_async(self.d_topk_ids.ptr, batch * k, st)?;
                    self.pin_topk_vals
                        .copy_from_device_async(self.d_topk_vals.ptr, batch * k, st)?;
                }
                self.streams.sync_bb_stream()?;
                self.streams.clear_mtp_sync_busy();
                let mut out = Vec::with_capacity(batch);
                for i in 0..batch {
                    let mut pairs = Vec::with_capacity(k);
                    for j in 0..k {
                        pairs.push((
                            self.pin_topk_ids[i * k + j] as u32,
                            self.pin_topk_vals[i * k + j],
                        ));
                    }
                    out.push(SampledLogits::TopK(pairs));
                }
                Ok(out)
            }
        }
    }

    struct VramExpertTables {
        vram_q4_experts: Vec<DevBuf<u8>>,
        /// Number of `VramQ2` experts for this layer currently backed by `CudaModelState::vram_q2_slab`.
        vram_q2_count: usize,
        d_vram_q4_ptrs: DevBuf<*const u8>,
        d_vram_q2_ptrs: DevBuf<*const u8>,
        d_signs_in: DevBuf<f32>,
        d_signs_out: DevBuf<f32>,
    }

    impl VramExpertTables {
        /// Pass 1 (backbone load): loads `d_signs_in`/`d_signs_out` from `.flact2` 64-byte header
        /// + optional `VramQ4` experts, leaving `d_vram_q2_ptrs` zeroed until Pass 2 (`vram_q2_slab`).
        fn load_pass1(
            compiled_dir: &Path,
            layer_idx: usize,
            vram_q4_ids: &[usize],
        ) -> Result<Self, String> {
            if !vram_q4_ids.is_empty() {
                cool_nvme_if_hot();
            }
            let v2_path = compiled_dir.join(format!("layer_{layer_idx}.flact2"));
            let (signs_in, signs_out) = if v2_path.exists() {
                let mut f = fs::File::open(&v2_path)
                    .map_err(|e| format!("open {:?}: {e}", v2_path))?;
                let mut hb = [0u8; HEADER_V2_SIZE];
                f.read_exact(&mut hb)
                    .map_err(|e| format!("read header {:?}: {e}", v2_path))?;
                let hdr = LayerHeaderV2::from_bytes(&hb)?;
                (
                    rademacher_signs(GLM5_HIDDEN, hdr.wht_seed_in),
                    rademacher_signs(GLM5_HIDDEN, hdr.wht_seed_out),
                )
            } else {
                (vec![1.0; GLM5_HIDDEN], vec![1.0; GLM5_HIDDEN])
            };

            let mut h_q4_ptrs = [ptr::null::<u8>(); GLM5_NUM_EXPERTS];
            let mut vram_q4_experts = Vec::with_capacity(vram_q4_ids.len());
            if !vram_q4_ids.is_empty() {
                let q4_path = compiled_dir.join(format!("layer_{layer_idx}_coding_q4.flact4"));
                {
                    let q4 = FlactLayerQ4::open(&q4_path)?;
                    for &eid in vram_q4_ids {
                        if let Some(view) = q4.expert_q4(eid) {
                            let buf = DevBuf::upload(view.base)?;
                            if eid < GLM5_NUM_EXPERTS {
                                h_q4_ptrs[eid] = buf.ptr as *const u8;
                            }
                            vram_q4_experts.push(buf);
                        }
                    }
                }
                fadvise_dontneed_path(&q4_path);
            }

            let h_q2_ptrs = [ptr::null::<u8>(); GLM5_NUM_EXPERTS];
            Ok(Self {
                vram_q4_experts,
                vram_q2_count: 0,
                d_vram_q4_ptrs: DevBuf::upload(&h_q4_ptrs)?,
                d_vram_q2_ptrs: DevBuf::upload(&h_q2_ptrs)?,
                d_signs_in: DevBuf::upload(&signs_in)?,
                d_signs_out: DevBuf::upload(&signs_out)?,
            })
        }

        /// Pass 2: upload `vram_q2_ids` sequentially into the single contiguous `vram_q2_slab`
        /// at exact byte offsets `(*global_slot) * BASE2_EXPERT_BYTES`, populate `d_vram_q2_ptrs`,
        /// and drop `.flact2` Linux page cache immediately via `fadvise_dontneed_file`.
        fn upload_q2_into_slab(
            &mut self,
            compiled_dir: &Path,
            layer_idx: usize,
            vram_q2_ids: &[usize],
            slab: &DevBuf<u8>,
            global_slot: &mut usize,
            tmp_b2: &mut Vec<u8>,
        ) -> Result<(), String> {
            if vram_q2_ids.is_empty() {
                return Ok(());
            }
            cool_nvme_if_hot();
            let v2_path = compiled_dir.join(format!("layer_{layer_idx}.flact2"));
            let f = fs::File::open(&v2_path)
                .map_err(|e| format!("open {:?} for VramQ2 loading: {e}", v2_path))?;
            let mut hb = [0u8; HEADER_V2_SIZE];
            read_exact_at_file(&f, &mut hb, 0)?;
            let hdr = LayerHeaderV2::from_bytes(&hb)?;
            let stride = hdr.base2_stride as usize;
            if stride > BASE2_EXPERT_BYTES {
                return Err(format!(
                    "layer_{layer_idx}.flact2 base2_stride {stride} > BASE2_EXPERT_BYTES ({BASE2_EXPERT_BYTES})"
                ));
            }
            if tmp_b2.len() < stride {
                tmp_b2.resize(stride, 0u8);
            }
            let mut sorted_ids: Vec<usize> = vram_q2_ids.to_vec();
            sorted_ids.sort_unstable();
            let mut h_q2_ptrs = [ptr::null::<u8>(); GLM5_NUM_EXPERTS];
            let mut loaded = 0usize;
            for eid in sorted_ids {
                let file_off = hdr.base2_off + (eid as u64) * (stride as u64);
                read_exact_at_file(&f, &mut tmp_b2[..stride], file_off)?;
                let byte_off = (*global_slot) * BASE2_EXPERT_BYTES;
                slab.copy_from_host_bytes_at(byte_off, &tmp_b2[..stride])?;
                if eid < GLM5_NUM_EXPERTS {
                    h_q2_ptrs[eid] = unsafe { slab.ptr.add(byte_off) as *const u8 };
                }
                *global_slot += 1;
                loaded += 1;
            }
            fadvise_dontneed_file(&f);
            self.d_vram_q2_ptrs.copy_from_host(&h_q2_ptrs)?;
            self.vram_q2_count = loaded;
            Ok(())
        }

        #[inline]
        fn has_vram_experts(&self) -> bool {
            !self.vram_q4_experts.is_empty() || self.vram_q2_count > 0
        }

        #[inline]
        fn q4_ptrs_or_null(&self) -> *const *const u8 {
            if self.vram_q4_experts.is_empty() {
                ptr::null()
            } else {
                self.d_vram_q4_ptrs.ptr
            }
        }

        #[inline]
        fn q2_ptrs_or_null(&self) -> *const *const u8 {
            if self.vram_q2_count == 0 {
                ptr::null()
            } else {
                self.d_vram_q2_ptrs.ptr
            }
        }
    }

    enum GpuLayerBody {
        DenseKda {
            kda: GpuKdaBlock,
            dense_gate: GpuQ4GroupMat,
            dense_up: GpuQ4GroupMat,
            dense_down: GpuQ4GroupMat,
            inter_dim: i32,
        },
        MoeMla {
            moe_slot: usize,
            mla: GpuMlaBlock,
            sh_gate: GpuQ4GroupMat,
            sh_up: GpuQ4GroupMat,
            sh_down: GpuQ4GroupMat,
            router: GpuRouterQ8,
            router_bias: DevBuf<f32>,
            vram: VramExpertTables,
        },
        MoeKda {
            moe_slot: usize,
            kda: GpuKdaBlock,
            sh_gate: GpuQ4GroupMat,
            sh_up: GpuQ4GroupMat,
            sh_down: GpuQ4GroupMat,
            router: GpuRouterQ8,
            router_bias: DevBuf<f32>,
            vram: VramExpertTables,
        },
    }

    pub struct GpuCompiledLayer {
        #[allow(dead_code)]
        pub layer_idx: usize,
        hc_attn: GpuMhc,
        hc_ffn: GpuMhc,
        input_ln: DevBuf<f32>,
        post_ln: DevBuf<f32>,
        body: GpuLayerBody,
    }

    impl GpuCompiledLayer {
        #[allow(clippy::too_many_arguments)]
        pub fn load(
            compiled_dir: &Path,
            layer_idx: usize,
            moe_slot: Option<usize>,
            max_ctx: usize,
            vram_q4_ids: &[usize],
            d_bf16_scratch: &mut DevBuf<u16>,
        ) -> Result<Self, String> {
            let bb_path = compiled_dir.join(format!("layer_{layer_idx}.flact_bb"));
            let bb = FlactBackbone::open(&bb_path)?;
            let hc_attn = GpuMhc::from_bb(&bb, "attn")?;
            let hc_ffn = GpuMhc::from_bb(&bb, "ffn")?;
            let input_ln = DevBuf::upload(&bb.read_f32("input_layernorm.weight")?.1)?;
            let post_ln = DevBuf::upload(&bb.read_f32("post_attention_layernorm.weight")?.1)?;

            let body = match bb.header.layer_kind {
                BbLayerKind::DenseKda => {
                    let kda = GpuKdaBlock::from_bb(&bb, d_bf16_scratch)?;
                    let dense_gate =
                        GpuQ4GroupMat::from_bb_native(&bb, "mlp.gate_proj.weight", d_bf16_scratch)?;
                    let dense_up =
                        GpuQ4GroupMat::from_bb_native(&bb, "mlp.up_proj.weight", d_bf16_scratch)?;
                    let dense_down =
                        GpuQ4GroupMat::from_bb_native(&bb, "mlp.down_proj.weight", d_bf16_scratch)?;
                    let inter_dim = dense_gate.rows;
                    GpuLayerBody::DenseKda {
                        kda,
                        dense_gate,
                        dense_up,
                        dense_down,
                        inter_dim,
                    }
                }
                BbLayerKind::MoeMla => {
                    let slot =
                        moe_slot.ok_or_else(|| format!("missing moe_slot for L{layer_idx}"))?;
                    let mla = GpuMlaBlock::from_bb(&bb, max_ctx, d_bf16_scratch)?;
                    let sh_gate = GpuQ4GroupMat::from_bb_native(
                        &bb,
                        "mlp.shared_experts.gate_proj.weight",
                        d_bf16_scratch,
                    )?;
                    let sh_up = GpuQ4GroupMat::from_bb_native(
                        &bb,
                        "mlp.shared_experts.up_proj.weight",
                        d_bf16_scratch,
                    )?;
                    let sh_down = GpuQ4GroupMat::from_bb_native(
                        &bb,
                        "mlp.shared_experts.down_proj.weight",
                        d_bf16_scratch,
                    )?;
                    let router = GpuRouterQ8::from_bb(&bb, "mlp.gate.weight", d_bf16_scratch)?;
                    let router_bias =
                        DevBuf::upload(&bb.read_f32("mlp.gate.e_score_correction_bias")?.1)?;
                    let vram = VramExpertTables::load_pass1(compiled_dir, layer_idx, vram_q4_ids)?;
                    GpuLayerBody::MoeMla {
                        moe_slot: slot,
                        mla,
                        sh_gate,
                        sh_up,
                        sh_down,
                        router,
                        router_bias,
                        vram,
                    }
                }
                BbLayerKind::MoeKda => {
                    let slot =
                        moe_slot.ok_or_else(|| format!("missing moe_slot for L{layer_idx}"))?;
                    let kda = GpuKdaBlock::from_bb(&bb, d_bf16_scratch)?;
                    let sh_gate = GpuQ4GroupMat::from_bb_native(
                        &bb,
                        "mlp.shared_experts.gate_proj.weight",
                        d_bf16_scratch,
                    )?;
                    let sh_up = GpuQ4GroupMat::from_bb_native(
                        &bb,
                        "mlp.shared_experts.up_proj.weight",
                        d_bf16_scratch,
                    )?;
                    let sh_down = GpuQ4GroupMat::from_bb_native(
                        &bb,
                        "mlp.shared_experts.down_proj.weight",
                        d_bf16_scratch,
                    )?;
                    let router = GpuRouterQ8::from_bb(&bb, "mlp.gate.weight", d_bf16_scratch)?;
                    let router_bias =
                        DevBuf::upload(&bb.read_f32("mlp.gate.e_score_correction_bias")?.1)?;
                    let vram = VramExpertTables::load_pass1(compiled_dir, layer_idx, vram_q4_ids)?;
                    GpuLayerBody::MoeKda {
                        moe_slot: slot,
                        kda,
                        sh_gate,
                        sh_up,
                        sh_down,
                        router,
                        router_bias,
                        vram,
                    }
                }
                other => {
                    return Err(format!(
                        "unexpected layer_kind {other:?} in layer_{layer_idx}.flact_bb"
                    ));
                }
            };
            drop(bb);
            fadvise_dontneed_path(&bb_path);

            Ok(Self {
                layer_idx,
                hc_attn,
                hc_ffn,
                input_ln,
                post_ln,
                body,
            })
        }

        pub fn upload_vram_q2_into_slab(
            &mut self,
            compiled_dir: &Path,
            vram_q2_ids: &[usize],
            slab: &DevBuf<u8>,
            global_slot: &mut usize,
            tmp_b2: &mut Vec<u8>,
        ) -> Result<(), String> {
            match &mut self.body {
                GpuLayerBody::MoeMla { vram, .. } | GpuLayerBody::MoeKda { vram, .. } => {
                    vram.upload_q2_into_slab(
                        compiled_dir,
                        self.layer_idx,
                        vram_q2_ids,
                        slab,
                        global_slot,
                        tmp_b2,
                    )
                }
                GpuLayerBody::DenseKda { .. } => Ok(()),
            }
        }

        /// Return `(moe_slot, router_q8_ptr, router_scales_ptr, router_bias_ptr)` for cross-layer
        /// P2 `L -> L+1` lookahead prefetch (only `Some` for MoE layers).
        #[inline]
        pub fn router_q8_info(&self) -> Option<(usize, *const i8, *const f32, *const f32)> {
            match &self.body {
                GpuLayerBody::MoeMla {
                    moe_slot,
                    router,
                    router_bias,
                    ..
                }
                | GpuLayerBody::MoeKda {
                    moe_slot,
                    router,
                    router_bias,
                    ..
                } => Some((
                    *moe_slot,
                    router.q8.ptr as *const i8,
                    router.scales.ptr as *const f32,
                    router_bias.ptr as *const f32,
                )),
                GpuLayerBody::DenseKda { .. } => None,
            }
        }

        /// Dual-stream zero-sync overlapped execution of one complete target layer on RTX 4060
        /// (`scr.x4` -> `scr.x4` in place on `bb_stream`!).
        /// - `DenseKda` (`L0..L2`): ZERO host syncs (100% async on `bb_stream`).
        /// - `MoeMla` / `MoeKda` (`L3..L44`): ONLY 1 host sync (`ev_d2h_ready`), overlapping
        ///   `Shared Q4g256 + VRAM Q4/Q2 Indirect MoE (bb_stream)` || `CPU RAM/Sign1 + NVMe O_DIRECT`
        ///   plus optional P2 cross-layer `L -> L+1` Q8_0 router lookahead NVMe prefetch!
        #[allow(clippy::too_many_arguments)]
        pub fn run_on_gpu(
            &mut self,
            batch: usize,
            kda_accept_count: i32,
            active_top_k: usize,
            next_router: Option<(usize, *const i8, *const f32, *const f32)>,
            next2_router: Option<(usize, *const i8, *const f32, *const f32)>,
            prefetch_k: usize,
            scr: &mut GpuScratch,
            dispatcher: Option<&mut TierDispatcher>,
            prof: &mut RuntimeProfile,
        ) -> Result<LayerDispatchStats, String> {
            let t_bb0 = Instant::now();
            let b = batch as i32;
            let bb_st = scr.streams.bb_stream();
            let cp_st = scr.streams.copy_stream();

            // 1. bb_stream: Fused mHC Attn Pre-Mix (BF16) + Input RMSNorm + int8 quant (ZERO h_in round-trip!)
            ck(
                unsafe {
                    flact_gpu_mhc_premix_rmsnorm_quant_i8_bf16(
                        scr.x4.ptr,
                        self.hc_attn.fn_w.ptr,
                        self.hc_attn.base.ptr,
                        self.hc_attn.scale.ptr,
                        b,
                        GLM5_HC_EPS,
                        GLM5_SINKHORN_ITERS as i32,
                        scr.h_in.ptr,
                        scr.coeffs.ptr,
                        self.input_ln.ptr,
                        GLM5_RMS_EPS,
                        ptr::null_mut(),
                        scr.xi8_4k.ptr,
                        scr.xsc_4k.ptr,
                        bb_st,
                    )
                },
                "mhc_attn_pre_norm_quant_bf16",
            )?;

            // 2. Attention (KDA or NoPE Sparse MLA) on bb_stream
            match &mut self.body {
                GpuLayerBody::DenseKda { kda, .. } | GpuLayerBody::MoeKda { kda, .. } => {
                    kda.forward_on_gpu(b, kda_accept_count, scr)?;
                }
                GpuLayerBody::MoeMla { mla, .. } => {
                    mla.forward_on_gpu(batch, false, false, scr)?;
                }
            }

            // 3. mHC Attn Post-Mix -> Fused mHC FFN Pre-Mix (BF16) + Post-Attn RMSNorm + int8 quant
            ck(
                unsafe {
                    flact_gpu_mhc_postmix(
                        scr.coeffs.ptr,
                        scr.x4.ptr,
                        scr.h_out.ptr,
                        b,
                        scr.x4_mid.ptr,
                        bb_st,
                    )
                },
                "mhc_attn_post",
            )?;
            ck(
                unsafe {
                    flact_gpu_mhc_premix_rmsnorm_quant_i8_bf16(
                        scr.x4_mid.ptr,
                        self.hc_ffn.fn_w.ptr,
                        self.hc_ffn.base.ptr,
                        self.hc_ffn.scale.ptr,
                        b,
                        GLM5_HC_EPS,
                        GLM5_SINKHORN_ITERS as i32,
                        scr.h_in.ptr,
                        scr.coeffs.ptr,
                        self.post_ln.ptr,
                        GLM5_RMS_EPS,
                        if matches!(self.body, GpuLayerBody::DenseKda { .. }) {
                            ptr::null_mut()
                        } else {
                            scr.h_norm.ptr
                        },
                        scr.xi8_4k.ptr,
                        scr.xsc_4k.ptr,
                        bb_st,
                    )
                },
                "mhc_ffn_pre_norm_quant_bf16",
            )?;

            // 4. Dense SwiGLU (L0..L2, ZERO host sync!) OR Overlapped Dual-Stream MoE (L3..L44)
            let stats = match &self.body {
                GpuLayerBody::DenseKda {
                    dense_gate,
                    dense_up,
                    dense_down,
                    inter_dim,
                    ..
                } => {
                    ck(
                        unsafe {
                            flact_gpu_shared_expert_q4g256(
                                dense_gate.data.ptr,
                                dense_gate.scales_f16.ptr,
                                dense_up.data.ptr,
                                dense_up.scales_f16.ptr,
                                dense_down.data.ptr,
                                dense_down.scales_f16.ptr,
                                GLM5_HIDDEN as i32,
                                *inter_dim,
                                b,
                                scr.xi8_4k.ptr,
                                scr.xsc_4k.ptr,
                                scr.sh_hid_f.ptr,
                                scr.sh_hid_i.ptr,
                                scr.sh_hid_sc.ptr,
                                scr.h_out.ptr,
                                0,
                                bb_st,
                            )
                        },
                        "dense_swiglu_q4g256",
                    )?;
                    LayerDispatchStats::default()
                }
                GpuLayerBody::MoeMla {
                    moe_slot,
                    sh_gate,
                    sh_up,
                    sh_down,
                    router,
                    router_bias,
                    vram,
                    ..
                }
                | GpuLayerBody::MoeKda {
                    moe_slot,
                    sh_gate,
                    sh_up,
                    sh_down,
                    router,
                    router_bias,
                    vram,
                    ..
                } => {
                    if let Some(disp) = dispatcher {
                        let eff_top_k = active_top_k.clamp(1, GLM5_TOP_K);
                        // Step 4.1 (bb_stream): Fast Q8_0 `__dp4a` Router Top-K (reusing `scr.xi8_4k`)
                        // + optional P2 `L -> L+1` Token-0 anchor lookahead (~1.5 µs) + GPU FWHT!
                        ck(
                            unsafe {
                                flact_gpu_router_topk_q8(
                                    router.q8.ptr,
                                    router.scales.ptr,
                                    router_bias.ptr,
                                    scr.xi8_4k.ptr,
                                    scr.xsc_4k.ptr,
                                    GLM5_NUM_EXPERTS as i32,
                                    GLM5_HIDDEN as i32,
                                    b,
                                    eff_top_k as i32,
                                    GLM5_ROUTED_SCALING,
                                    scr.r_scr.ptr,
                                    scr.top8_ids.ptr,
                                    scr.top8_wts.ptr,
                                    bb_st,
                                )
                            },
                            "router_topk_q8",
                        )?;
                        let do_next_pf = prefetch_k > 0 && next_router.is_some();
                        let do_next2_pf = prefetch_k > 0 && next2_router.is_some();
                        let (sacred_rank_all, sacred_rank_anchor, anchor_tokens) = disp
                            .hybrid_rank_policy()
                            .map(|p| {
                                (
                                    p.sacred_q2_rank_all,
                                    p.sacred_q2_rank_anchor,
                                    p.anchor_tokens,
                                )
                            })
                            .unwrap_or((u8::MAX, u8::MAX, 1));
                        // Prefetch Rank #1 for up to 2 tokens (`t=0` and `t=1`) whenever `t=1` is
                        // protected (`sacred_rank_all != u8::MAX` or `anchor_tokens >= 2`); never
                        // prefetch `t >= 2` (high rejection rate floods DRAM-less NVMe queue!).
                        let pf_batch = if (sacred_rank_anchor != u8::MAX && anchor_tokens >= 2)
                            || (sacred_rank_all != u8::MAX && prefetch_k >= 1)
                        {
                            batch.min(2)
                        } else {
                            1
                        };
                        if let (true, Some((_, nr_q8, nr_sc, nr_bias))) = (do_next_pf, next_router)
                        {
                            ck(
                                unsafe {
                                    flact_gpu_router_top8_q8(
                                        nr_q8,
                                        nr_sc,
                                        nr_bias,
                                        scr.xi8_4k.ptr,
                                        scr.xsc_4k.ptr,
                                        GLM5_NUM_EXPERTS as i32,
                                        GLM5_HIDDEN as i32,
                                        pf_batch as i32,
                                        GLM5_ROUTED_SCALING,
                                        scr.r_scr.ptr,
                                        scr.next_top8_ids.ptr,
                                        scr.next_top8_wts.ptr,
                                        bb_st,
                                    )
                                },
                                "router_next_lookahead_q8",
                            )?;
                        }
                        if let (true, Some((_, n2_q8, n2_sc, n2_bias))) =
                            (do_next2_pf, next2_router)
                        {
                            ck(
                                unsafe {
                                    flact_gpu_router_top8_q8(
                                        n2_q8,
                                        n2_sc,
                                        n2_bias,
                                        scr.xi8_4k.ptr,
                                        scr.xsc_4k.ptr,
                                        GLM5_NUM_EXPERTS as i32,
                                        GLM5_HIDDEN as i32,
                                        1,
                                        GLM5_ROUTED_SCALING,
                                        scr.r_scr.ptr,
                                        scr.next2_top8_ids.ptr,
                                        scr.next2_top8_wts.ptr,
                                        bb_st,
                                    )
                                },
                                "router_next2_lookahead_q8",
                            )?;
                        }
                        ck(
                            unsafe {
                                flact_gpu_wht_quant_4096(
                                    scr.h_norm.ptr,
                                    vram.d_signs_in.ptr,
                                    b,
                                    scr.moe_xi8.ptr,
                                    scr.moe_xsc.ptr,
                                    bb_st,
                                )
                            },
                            "wht_quant_4096",
                        )?;
                        scr.streams.record_router_ready()?;

                        // Step 4.2 (copy_stream): wait ev_router_ready -> async pinned D2H -> record ev_d2h_ready
                        scr.streams.copy_wait_router_ready()?;
                        unsafe {
                            scr.pin_top8_ids.copy_from_device_async(
                                scr.top8_ids.ptr,
                                batch * GLM5_TOP_K,
                                cp_st,
                            )?;
                            scr.pin_top8_wts.copy_from_device_async(
                                scr.top8_wts.ptr,
                                batch * GLM5_TOP_K,
                                cp_st,
                            )?;
                            if do_next_pf {
                                scr.pin_next_top8_ids.copy_from_device_async(
                                    scr.next_top8_ids.ptr,
                                    pf_batch * GLM5_TOP_K,
                                    cp_st,
                                )?;
                                scr.pin_next_top8_wts.copy_from_device_async(
                                    scr.next_top8_wts.ptr,
                                    pf_batch * GLM5_TOP_K,
                                    cp_st,
                                )?;
                            }
                            if do_next2_pf {
                                scr.pin_next2_top8_ids.copy_from_device_async(
                                    scr.next2_top8_ids.ptr,
                                    GLM5_TOP_K,
                                    cp_st,
                                )?;
                                scr.pin_next2_top8_wts.copy_from_device_async(
                                    scr.next2_top8_wts.ptr,
                                    GLM5_TOP_K,
                                    cp_st,
                                )?;
                            }
                            scr.pin_moe_xi8.copy_from_device_async(
                                scr.moe_xi8.ptr,
                                batch * (GLM5_HIDDEN / 4),
                                cp_st,
                            )?;
                            scr.pin_moe_xsc.copy_from_device_async(
                                scr.moe_xsc.ptr,
                                batch,
                                cp_st,
                            )?;
                        }
                        scr.streams.record_d2h_ready()?;

                        // Step 4.3 (bb_stream, IMMEDIATELY, NO IDLE!): Shared Q4g256 (scr.xi8_4k already quantized by post_ln_quant!) + Unified VRAM Q4/Q2 Indirect MoE!
                        ck(
                            unsafe {
                                flact_gpu_shared_expert_q4g256(
                                    sh_gate.data.ptr,
                                    sh_gate.scales_f16.ptr,
                                    sh_up.data.ptr,
                                    sh_up.scales_f16.ptr,
                                    sh_down.data.ptr,
                                    sh_down.scales_f16.ptr,
                                    GLM5_HIDDEN as i32,
                                    GLM5_MOE_INTER as i32,
                                    b,
                                    scr.xi8_4k.ptr,
                                    scr.xsc_4k.ptr,
                                    scr.sh_hid_f.ptr,
                                    scr.sh_hid_i.ptr,
                                    scr.sh_hid_sc.ptr,
                                    scr.sh_out.ptr,
                                    0,
                                    bb_st,
                                )
                            },
                            "shared_q4g256",
                        )?;

                        let has_vram = vram.has_vram_experts();
                        let keep_k = disp.config().keep_k_for_batch(batch) as i32;
                        if has_vram {
                            ck(
                                unsafe {
                                    flact_gpu_moe_indirect_b(
                                        vram.q4_ptrs_or_null(),
                                        vram.q2_ptrs_or_null(),
                                        scr.top8_ids.ptr,
                                        scr.top8_wts.ptr,
                                        scr.moe_xi8.ptr,
                                        scr.moe_xsc.ptr,
                                        b,
                                        keep_k,
                                        scr.moe_workspace.ptr as *mut c_void,
                                        scr.moe_workspace.len,
                                        scr.moe_y_rot.ptr,
                                        bb_st,
                                    )
                                },
                                "moe_indirect_b",
                            )?;
                        }

                        // Step 4.4 (CPU): Flush prior layer's deferred dynamic-cache promotions
                        // while Layer i's GPU backbone/attention/router/D2H streams on
                        // `bb_stream`/`copy_stream` (~0.55 ms window), freeing 100% of prior-layer
                        // bounce slots BEFORE Layer i's MoE dispatch!
                        disp.flush_deferred_promotions()?;
                        // ONLY host sync per MoE layer -> execute Ram* + Ssd* experts on CPU!
                        scr.streams.sync_d2h_ready()?;
                        prof.gpu_bb_us += t_bb0.elapsed().as_micros() as u64;
                        let t_moe0 = Instant::now();

                        let mut routed = [[(0usize, 0.0f32); GLM5_TOP_K]; MAX_BATCH];
                        {
                            let tids = scr.pin_top8_ids.as_slice();
                            let twts = scr.pin_top8_wts.as_slice();
                            for t in 0..batch {
                                for k in 0..eff_top_k {
                                    routed[t][k] = (
                                        tids[t * GLM5_TOP_K + k] as usize,
                                        twts[t * GLM5_TOP_K + k],
                                    );
                                }
                                prof.record_route(*moe_slot, &routed[t][..eff_top_k]);
                            }
                        }
                        let routed_slices: [&[(usize, f32)]; MAX_BATCH] =
                            std::array::from_fn(|t| &routed[t][..eff_top_k]);

                        let mut next_pred_cands = [(0usize, false, false); MAX_BATCH * GLM5_TOP_K];
                        let mut next_t0_top_k = [(0usize, 0.0f32); GLM5_TOP_K];
                        let next_pf_arg = if let (true, Some((next_slot, _, _, _))) =
                            (do_next_pf, next_router)
                        {
                            let nids = scr.pin_next_top8_ids.as_slice();
                            let nwts = scr.pin_next_top8_wts.as_slice();
                            let tau_min = disp.adaptive_k().map_or(0.0f32, |ak| ak.tau_min);
                            build_lookahead_smart_prefetch_request(
                                next_slot,
                                nids,
                                nwts,
                                pf_batch,
                                prefetch_k,
                                disp.hybrid_rank_policy(),
                                tau_min,
                                &mut next_pred_cands,
                                &mut next_t0_top_k,
                            )
                        } else {
                            None
                        };

                        let mut next2_pred_cands = [(0usize, false, false); MAX_BATCH * GLM5_TOP_K];
                        let mut next2_t0_top_k = [(0usize, 0.0f32); GLM5_TOP_K];
                        let next2_pf_arg = if let (true, Some((next2_slot, _, _, _))) =
                            (do_next2_pf, next2_router)
                        {
                            let n2ids = scr.pin_next2_top8_ids.as_slice();
                            let n2wts = scr.pin_next2_top8_wts.as_slice();
                            let tau_min = disp.adaptive_k().map_or(0.0f32, |ak| ak.tau_min);
                            build_lookahead_smart_prefetch_request_next2(
                                next2_slot,
                                n2ids,
                                n2wts,
                                prefetch_k,
                                disp.hybrid_rank_policy(),
                                tau_min,
                                &mut next2_pred_cands,
                                &mut next2_t0_top_k,
                            )
                        } else {
                            None
                        };

                        // Zero-copy reinterpret of little-endian `[batch, 1024] i32` as `&[[i8; 4096]]`
                        let x_i8_slice: &[[i8; GLM5_HIDDEN]] = unsafe {
                            std::slice::from_raw_parts(
                                scr.pin_moe_xi8.as_ptr() as *const [i8; GLM5_HIDDEN],
                                batch,
                            )
                        };
                        let x_inv_sc = &scr.pin_moe_xsc.as_slice()[..batch];
                        let st = disp.dispatch_layer_split_gpu_with_smart_prefetch2(
                            *moe_slot,
                            x_i8_slice,
                            x_inv_sc,
                            &routed_slices[..batch],
                            |_| false,
                            |_| Vec::new(),
                            next_pf_arg,
                            next2_pf_arg,
                            &mut scr.pin_cpu_y_rot.as_mut_slice()[..batch * GLM5_HIDDEN],
                        )?;

                        prof.moe_wall_us += t_moe0.elapsed().as_micros() as u64;
                        prof.moe_nvme_us += st.nvme_us;
                        prof.moe_cpu_us += st.cpu_us;

                        let t_post0 = Instant::now();
                        let cpu_has_out = st.ram_hits + st.ssd_misses > 0;
                        if cpu_has_out {
                            unsafe {
                                scr.pin_cpu_y_rot.copy_to_device_async(
                                    scr.d_cpu_y_rot.ptr,
                                    batch * GLM5_HIDDEN,
                                    cp_st,
                                )?;
                            }
                            scr.streams.record_cold_ready()?;
                            scr.streams.bb_wait_cold_ready()?;
                        }

                        // Step 4.5 (bb_stream): Fused sum(vram_renorm * vram + cpu) -> inv FWHT * signs_out + sh_out -> h_out!
                        ck(
                            unsafe {
                                flact_gpu_inv_wht_add_4096_scaled(
                                    if has_vram { scr.moe_y_rot.ptr } else { ptr::null() },
                                    if cpu_has_out { scr.d_cpu_y_rot.ptr } else { ptr::null() },
                                    vram.d_signs_out.ptr,
                                    scr.sh_out.ptr,
                                    b,
                                    st.vram_renorm.as_ptr(),
                                    scr.h_out.ptr,
                                    bb_st,
                                )
                            },
                            "inv_wht_add_4096_scaled",
                        )?;
                        prof.wht_dma_us += t_post0.elapsed().as_micros() as u64;
                        st
                    } else {
                        // No MoE dispatcher: run Shared Expert directly into scr.h_out on bb_stream (scr.xi8_4k already ready!)
                        ck(
                            unsafe {
                                flact_gpu_shared_expert_q4g256(
                                    sh_gate.data.ptr,
                                    sh_gate.scales_f16.ptr,
                                    sh_up.data.ptr,
                                    sh_up.scales_f16.ptr,
                                    sh_down.data.ptr,
                                    sh_down.scales_f16.ptr,
                                    GLM5_HIDDEN as i32,
                                    GLM5_MOE_INTER as i32,
                                    b,
                                    scr.xi8_4k.ptr,
                                    scr.xsc_4k.ptr,
                                    scr.sh_hid_f.ptr,
                                    scr.sh_hid_i.ptr,
                                    scr.sh_hid_sc.ptr,
                                    scr.h_out.ptr,
                                    0,
                                    bb_st,
                                )
                            },
                            "shared_only_q4g256",
                        )?;
                        LayerDispatchStats::default()
                    }
                }
            };

            let t_pm0 = Instant::now();
            // 5. mHC FFN Post-Mix -> scr.x4 on bb_stream
            ck(
                unsafe {
                    flact_gpu_mhc_postmix(
                        scr.coeffs.ptr,
                        scr.x4_mid.ptr,
                        scr.h_out.ptr,
                        b,
                        scr.x4.ptr,
                        bb_st,
                    )
                },
                "mhc_ffn_post",
            )?;
            if matches!(self.body, GpuLayerBody::DenseKda { .. }) {
                prof.gpu_bb_us += t_bb0.elapsed().as_micros() as u64;
            } else {
                prof.gpu_bb_us += t_pm0.elapsed().as_micros() as u64;
            }
            Ok(stats)
        }

        pub fn commit_kda(&mut self, commit_n: i32, stream: *mut c_void) -> Result<(), String> {
            match &mut self.body {
                GpuLayerBody::DenseKda { kda, .. } | GpuLayerBody::MoeKda { kda, .. } => {
                    kda.commit_deferred(commit_n, stream)
                }
                GpuLayerBody::MoeMla { .. } => Ok(()),
            }
        }

        pub fn rollback_mla(&mut self, new_len: usize) {
            if let GpuLayerBody::MoeMla { mla, .. } = &mut self.body {
                mla.rollback_to(new_len);
            }
        }

        pub fn reset_state(&mut self) -> Result<(), String> {
            match &mut self.body {
                GpuLayerBody::DenseKda { kda, .. } | GpuLayerBody::MoeKda { kda, .. } => {
                    kda.reset_state()
                }
                GpuLayerBody::MoeMla { mla, .. } => {
                    mla.reset_state();
                    Ok(())
                }
            }
        }
    }

    /// Layer 45 `eh_proj.weight` (`[4096, 8192]`): kept in native lossless `BF16` whenever compiled
    /// as `BbEncoding::Bf16` (preserving the 4,096/4,096 identity skip-connection diagonal `~1.8`
    /// that `Q4LloydGroup` destroys!), with automatic legacy `Q4g256` fallback for older `.flact_bb`.
    enum GpuEhProj {
        Bf16 {
            data: DevBuf<u16>,
            rows: i32,
            cols: i32,
        },
        Q4(GpuQ4GroupMat),
    }

    impl GpuEhProj {
        fn from_bb(
            bb: &FlactBackbone,
            name: &str,
            d_bf16_scratch: &mut DevBuf<u16>,
        ) -> Result<Self, String> {
            let entry = bb
                .entry(name)
                .ok_or_else(|| format!("tensor '{name}' missing in FLCTBB01"))?;
            let shape = entry.shape_vec();
            if shape.len() != 2 {
                return Err(format!("expected 2D tensor for '{name}', got {shape:?}"));
            }
            if entry.encoding == BbEncoding::Bf16 {
                let data = upload_bf16_from_bb(bb, name)?;
                Ok(Self::Bf16 {
                    data,
                    rows: shape[0] as i32,
                    cols: shape[1] as i32,
                })
            } else {
                Ok(Self::Q4(GpuQ4GroupMat::from_bb_native(
                    bb,
                    name,
                    d_bf16_scratch,
                )?))
            }
        }

        #[inline]
        fn is_bf16(&self) -> bool {
            matches!(self, Self::Bf16 { .. })
        }
    }

    /// RTX 4060 GPU Layer 45 Native MTP (`MtpMla`, single-stream, NO mHC!, 100% on `bb_stream` + `copy_stream`).
    pub struct GpuMtpLayer {
        enorm: DevBuf<f32>,
        hnorm: DevBuf<f32>,
        eh_proj: GpuEhProj,
        input_ln: DevBuf<f32>,
        mla: GpuMlaBlock,
        post_ln: DevBuf<f32>,
        sh_gate: GpuQ4GroupMat,
        sh_up: GpuQ4GroupMat,
        sh_down: GpuQ4GroupMat,
        router: GpuRouterQ8,
        router_bias: DevBuf<f32>,
        shared_head_norm: DevBuf<f32>,
        moe_slot: Option<usize>,
        vram: VramExpertTables,
    }

    impl GpuMtpLayer {
        pub fn load(
            compiled_dir: &Path,
            moe_slot: Option<usize>,
            max_ctx: usize,
            vram_q4_ids: &[usize],
            d_bf16_scratch: &mut DevBuf<u16>,
        ) -> Result<Self, String> {
            let bb_path = compiled_dir.join(format!("layer_{GLM5_MTP_LAYER}.flact_bb"));
            let bb = FlactBackbone::open(&bb_path)?;
            let vram = VramExpertTables::load_pass1(compiled_dir, GLM5_MTP_LAYER, vram_q4_ids)?;
            let layer = Self {
                enorm: DevBuf::upload(&bb.read_f32("enorm.weight")?.1)?,
                hnorm: DevBuf::upload(&bb.read_f32("hnorm.weight")?.1)?,
                eh_proj: GpuEhProj::from_bb(&bb, "eh_proj.weight", d_bf16_scratch)?,
                input_ln: DevBuf::upload(&bb.read_f32("input_layernorm.weight")?.1)?,
                mla: GpuMlaBlock::from_bb(&bb, max_ctx, d_bf16_scratch)?,
                post_ln: DevBuf::upload(&bb.read_f32("post_attention_layernorm.weight")?.1)?,
                sh_gate: GpuQ4GroupMat::from_bb_native(
                    &bb,
                    "mlp.shared_experts.gate_proj.weight",
                    d_bf16_scratch,
                )?,
                sh_up: GpuQ4GroupMat::from_bb_native(
                    &bb,
                    "mlp.shared_experts.up_proj.weight",
                    d_bf16_scratch,
                )?,
                sh_down: GpuQ4GroupMat::from_bb_native(
                    &bb,
                    "mlp.shared_experts.down_proj.weight",
                    d_bf16_scratch,
                )?,
                router: GpuRouterQ8::from_bb(&bb, "mlp.gate.weight", d_bf16_scratch)?,
                router_bias: DevBuf::upload(&bb.read_f32("mlp.gate.e_score_correction_bias")?.1)?,
                shared_head_norm: DevBuf::upload(&bb.read_f32("shared_head.norm.weight")?.1)?,
                moe_slot,
                vram,
            };
            drop(bb);
            fadvise_dontneed_path(&bb_path);
            Ok(layer)
        }

        pub fn upload_vram_q2_into_slab(
            &mut self,
            compiled_dir: &Path,
            vram_q2_ids: &[usize],
            slab: &DevBuf<u8>,
            global_slot: &mut usize,
            tmp_b2: &mut Vec<u8>,
        ) -> Result<(), String> {
            self.vram.upload_q2_into_slab(
                compiled_dir,
                GLM5_MTP_LAYER,
                vram_q2_ids,
                slab,
                global_slot,
                tmp_b2,
            )
        }

        #[inline]
        pub fn eh_proj_is_bf16(&self) -> bool {
            self.eh_proj.is_bf16()
        }

        /// Shared Layer 45 MTP tail starting from an already-projected `x0_ptr` (`[4096]` on `bb_stream`):
        /// `input_ln -> NoPE Sparse MLA -> residual add -> post_ln -> Overlapped Shared+MoE -> residual add -> shared_head.norm`.
        fn finish_step_from_x0(
            &mut self,
            x0_ptr: *const f32,
            is_first_iter: bool,
            scr: &mut GpuScratch,
            dispatcher: Option<&mut TierDispatcher>,
        ) -> Result<LayerDispatchStats, String> {
            let bb_st = scr.streams.bb_stream();
            let cp_st = scr.streams.copy_stream();

            // 2. Fused RMSNorm+int8 -> NoPE Sparse MLA -> GPU residual add x1 = x0 + attn_out (NO CPU round-trip!)
            ck(
                unsafe {
                    flact_gpu_rmsnorm_quant_i8(
                        x0_ptr, self.input_ln.ptr, GLM5_HIDDEN as i32, 1,
                        GLM5_RMS_EPS, ptr::null_mut(), scr.xi8_4k.ptr, scr.xsc_4k.ptr, bb_st,
                    )
                },
                "mtp_in_ln_quant",
            )?;
            self.mla.forward_on_gpu(1, true, is_first_iter, scr)?;
            ck(
                unsafe {
                    flact_gpu_vec_add_f32(
                        x0_ptr,
                        scr.h_out.ptr,
                        GLM5_HIDDEN as i32,
                        scr.h_in.ptr,
                        bb_st,
                    )
                },
                "mtp_attn_res_add",
            )?;

            // 3. Fused RMSNorm+int8 -> Overlapped Shared Q4g256 + Unified VRAM Q4/Q2 + CPU RAM/Sign1 MoE
            ck(
                unsafe {
                    flact_gpu_rmsnorm_quant_i8(
                        scr.h_in.ptr, self.post_ln.ptr, GLM5_HIDDEN as i32, 1,
                        GLM5_RMS_EPS, scr.h_norm.ptr, scr.xi8_4k.ptr, scr.xsc_4k.ptr, bb_st,
                    )
                },
                "mtp_post_ln_quant",
            )?;

            let stats = if let (Some(slot), Some(disp)) = (self.moe_slot, dispatcher) {
                ck(
                    unsafe {
                        flact_gpu_router_top8_q8(
                            self.router.q8.ptr,
                            self.router.scales.ptr,
                            self.router_bias.ptr,
                            scr.xi8_4k.ptr,
                            scr.xsc_4k.ptr,
                            GLM5_NUM_EXPERTS as i32,
                            GLM5_HIDDEN as i32,
                            1,
                            GLM5_ROUTED_SCALING,
                            scr.r_scr.ptr,
                            scr.top8_ids.ptr,
                            scr.top8_wts.ptr,
                            bb_st,
                        )
                    },
                    "mtp_router_q8",
                )?;
                ck(
                    unsafe {
                        flact_gpu_wht_quant_4096(
                            scr.h_norm.ptr,
                            self.vram.d_signs_in.ptr,
                            1,
                            scr.moe_xi8.ptr,
                            scr.moe_xsc.ptr,
                            bb_st,
                        )
                    },
                    "mtp_wht_quant",
                )?;
                scr.streams.record_router_ready()?;

                scr.streams.copy_wait_router_ready()?;
                unsafe {
                    scr.pin_top8_ids
                        .copy_from_device_async(scr.top8_ids.ptr, GLM5_TOP_K, cp_st)?;
                    scr.pin_top8_wts
                        .copy_from_device_async(scr.top8_wts.ptr, GLM5_TOP_K, cp_st)?;
                    scr.pin_moe_xi8.copy_from_device_async(
                        scr.moe_xi8.ptr,
                        GLM5_HIDDEN / 4,
                        cp_st,
                    )?;
                    scr.pin_moe_xsc
                        .copy_from_device_async(scr.moe_xsc.ptr, 1, cp_st)?;
                }
                scr.streams.record_d2h_ready()?;

                ck(
                    unsafe {
                        flact_gpu_shared_expert_q4g256(
                            self.sh_gate.data.ptr, self.sh_gate.scales_f16.ptr,
                            self.sh_up.data.ptr, self.sh_up.scales_f16.ptr,
                            self.sh_down.data.ptr, self.sh_down.scales_f16.ptr,
                            GLM5_HIDDEN as i32, GLM5_MOE_INTER as i32, 1,
                            scr.xi8_4k.ptr, scr.xsc_4k.ptr,
                            scr.sh_hid_f.ptr, scr.sh_hid_i.ptr, scr.sh_hid_sc.ptr,
                            scr.sh_out.ptr, 0, bb_st,
                        )
                    },
                    "mtp_shared_q4g256",
                )?;

                // Layer 45 MTP runs only 1 layer at B=1 — full 2048 neurons triggers the 1-barrier
                // Single-Pass Fused CPU Q2 kernel (faster than 3-barrier 1536!) AND matches Target
                // `keep_k = 2048` logits 100% for maximum speculative acceptance!
                let saved_disp_cfg = disp.config();
                let mut mtp_disp_cfg = saved_disp_cfg.with_tail_keep_k(0);
                mtp_disp_cfg.keep_k_b1 = GLM5_MOE_INTER;
                mtp_disp_cfg.gate_skip_eps = 0.0;
                mtp_disp_cfg.tail_gate_skip_eps = 0.0;
                disp.set_config(mtp_disp_cfg);
                let has_vram = self.vram.has_vram_experts();
                let keep_k = GLM5_MOE_INTER as i32;
                if has_vram {
                    let vram_res = ck(
                        unsafe {
                            flact_gpu_moe_indirect_b(
                                self.vram.q4_ptrs_or_null(),
                                self.vram.q2_ptrs_or_null(),
                                scr.top8_ids.ptr,
                                scr.top8_wts.ptr,
                                scr.moe_xi8.ptr,
                                scr.moe_xsc.ptr,
                                1,
                                keep_k,
                                scr.moe_workspace.ptr as *mut c_void,
                                scr.moe_workspace.len,
                                scr.moe_y_rot.ptr,
                                bb_st,
                            )
                        },
                        "mtp_moe_indirect",
                    );
                    if let Err(e) = vram_res {
                        disp.set_config(saved_disp_cfg);
                        return Err(e);
                    }
                }

                if let Err(e) = disp.flush_deferred_promotions() {
                    disp.set_config(saved_disp_cfg);
                    return Err(e);
                }
                if let Err(e) = scr.streams.sync_d2h_ready() {
                    disp.set_config(saved_disp_cfg);
                    return Err(e);
                }
                let mut route = [(0usize, 0.0f32); GLM5_TOP_K];
                {
                    let tids = scr.pin_top8_ids.as_slice();
                    let twts = scr.pin_top8_wts.as_slice();
                    for k in 0..GLM5_TOP_K {
                        route[k] = (tids[k] as usize, twts[k]);
                    }
                }
                let x_i8_slice: &[[i8; GLM5_HIDDEN]] = unsafe {
                    std::slice::from_raw_parts(
                        scr.pin_moe_xi8.as_ptr() as *const [i8; GLM5_HIDDEN],
                        1,
                    )
                };
                let x_inv_sc = &scr.pin_moe_xsc.as_slice()[..1];
                let st_res = disp.dispatch_layer_split_gpu(
                    slot,
                    x_i8_slice,
                    x_inv_sc,
                    &[route],
                    |_| false,
                    |_| Vec::new(),
                    &mut scr.pin_cpu_y_rot.as_mut_slice()[..GLM5_HIDDEN],
                );
                disp.set_config(saved_disp_cfg);
                let st = st_res?;

                let cpu_has_out = st.ram_hits + st.ssd_misses > 0;
                if cpu_has_out {
                    unsafe {
                        scr.pin_cpu_y_rot.copy_to_device_async(
                            scr.d_cpu_y_rot.ptr,
                            GLM5_HIDDEN,
                            cp_st,
                        )?;
                    }
                    scr.streams.record_cold_ready()?;
                    scr.streams.bb_wait_cold_ready()?;
                }
                ck(
                    unsafe {
                        flact_gpu_inv_wht_add_4096_scaled(
                            if has_vram { scr.moe_y_rot.ptr } else { ptr::null() },
                            if cpu_has_out { scr.d_cpu_y_rot.ptr } else { ptr::null() },
                            self.vram.d_signs_out.ptr,
                            scr.sh_out.ptr,
                            1,
                            st.vram_renorm.as_ptr(),
                            scr.h_out.ptr,
                            bb_st,
                        )
                    },
                    "mtp_inv_wht_add_scaled",
                )?;
                st
            } else {
                ck(
                    unsafe {
                        flact_gpu_shared_expert_q4g256(
                            self.sh_gate.data.ptr, self.sh_gate.scales_f16.ptr,
                            self.sh_up.data.ptr, self.sh_up.scales_f16.ptr,
                            self.sh_down.data.ptr, self.sh_down.scales_f16.ptr,
                            GLM5_HIDDEN as i32, GLM5_MOE_INTER as i32, 1,
                            scr.xi8_4k.ptr, scr.xsc_4k.ptr,
                            scr.sh_hid_f.ptr, scr.sh_hid_i.ptr, scr.sh_hid_sc.ptr,
                            scr.h_out.ptr, 0, bb_st,
                        )
                    },
                    "mtp_shared_only",
                )?;
                LayerDispatchStats::default()
            };

            // 4. Residual add h_mtp = x1 + ffn_out -> shared_head.norm -> scr.d_normed_hidden (all on bb_stream!)
            ck(
                unsafe {
                    flact_gpu_vec_add_f32(
                        scr.h_in.ptr,
                        scr.h_out.ptr,
                        GLM5_HIDDEN as i32,
                        scr.h_in.ptr,
                        bb_st,
                    )
                },
                "mtp_ffn_res_add",
            )?;
            ck(
                unsafe {
                    flact_gpu_rmsnorm(
                        scr.h_in.ptr,
                        self.shared_head_norm.ptr,
                        GLM5_HIDDEN as i32,
                        1,
                        GLM5_RMS_EPS,
                        scr.d_normed_hidden.ptr,
                        bb_st,
                    )
                },
                "mtp_head_norm",
            )?;
            Ok(stats)
        }

        /// Execute Layer 45 MTP completely on `bb_stream` + `copy_stream` (no CPU residual round-trip!),
        /// leaving the final `shared_head.norm` output in `scr.d_normed_hidden[0..4096]` on `bb_stream`!
        pub fn step_to_dev(
            &mut self,
            embed: &[f32],
            prev_hidden: &[f32],
            is_first_iter: bool,
            scr: &mut GpuScratch,
            dispatcher: Option<&mut TierDispatcher>,
        ) -> Result<LayerDispatchStats, String> {
            let bb_st = scr.streams.bb_stream();

            // 1. Pinned async H2D of embed + prev_hidden on bb_stream -> enorm/hnorm -> eh_proj -> x0
            {
                let pin = scr.pin_h_normed.as_mut_slice();
                pin[0..GLM5_HIDDEN].copy_from_slice(&embed[..GLM5_HIDDEN]);
                pin[GLM5_HIDDEN..2 * GLM5_HIDDEN].copy_from_slice(&prev_hidden[..GLM5_HIDDEN]);
            }
            ck(
                unsafe {
                    cudaMemcpyAsync(
                        scr.mtp_e.ptr as *mut c_void,
                        scr.pin_h_normed.as_ptr() as *const c_void,
                        GLM5_HIDDEN * std::mem::size_of::<f32>(),
                        CUDA_H2D,
                        bb_st,
                    )
                },
                "mtp_h2d_e",
            )?;
            ck(
                unsafe {
                    cudaMemcpyAsync(
                        scr.mtp_h.ptr as *mut c_void,
                        scr.pin_h_normed.as_ptr().add(GLM5_HIDDEN) as *const c_void,
                        GLM5_HIDDEN * std::mem::size_of::<f32>(),
                        CUDA_H2D,
                        bb_st,
                    )
                },
                "mtp_h2d_h",
            )?;
            ck(
                unsafe {
                    flact_gpu_rmsnorm(
                        scr.mtp_e.ptr, self.enorm.ptr, GLM5_HIDDEN as i32, 1,
                        GLM5_RMS_EPS, scr.mtp_concat.ptr, bb_st,
                    )
                },
                "mtp_enorm",
            )?;
            ck(
                unsafe {
                    flact_gpu_rmsnorm(
                        scr.mtp_h.ptr, self.hnorm.ptr, GLM5_HIDDEN as i32, 1,
                        GLM5_RMS_EPS, scr.mtp_concat.ptr.add(GLM5_HIDDEN), bb_st,
                    )
                },
                "mtp_hnorm",
            )?;
            match &self.eh_proj {
                GpuEhProj::Bf16 { data, rows, cols } => {
                    // Exact FP32 x BF16 GEMV directly on `[enorm(e), hnorm(h)]` (preserves 4096/4096
                    // identity skip diagonal and avoids cross-half shared int8 quantization!).
                    ck(
                        unsafe {
                            flact_gpu_bf16_gemv_b(
                                data.ptr,
                                *rows,
                                *cols,
                                1,
                                scr.mtp_concat.ptr,
                                scr.mtp_x0.ptr,
                                bb_st,
                            )
                        },
                        "mtp_eh_proj_bf16",
                    )?;
                }
                GpuEhProj::Q4(q) => {
                    ck(
                        unsafe {
                            flact_gpu_quant_x_i8(
                                scr.mtp_concat.ptr,
                                (2 * GLM5_HIDDEN) as i32,
                                1,
                                scr.xi8_big.ptr,
                                scr.xsc_big.ptr,
                                bb_st,
                            )
                        },
                        "mtp_concat_i8",
                    )?;
                    ck(
                        unsafe {
                            flact_gpu_q4g256_gemv_b(
                                q.data.ptr,
                                q.scales_f16.ptr,
                                q.rows,
                                q.cols,
                                q.group_size,
                                1,
                                scr.xi8_big.ptr,
                                scr.xsc_big.ptr,
                                scr.mtp_x0.ptr,
                                Q4_ACT_NONE,
                                bb_st,
                            )
                        },
                        "mtp_eh_proj_q4",
                    )?;
                }
            }

            let x0_ptr = scr.mtp_x0.ptr as *const f32;
            self.finish_step_from_x0(x0_ptr, is_first_iter, scr, dispatcher)
        }

        /// Project `batch` (`1..=MAX_BATCH`) `(embed, prev_hidden)` pairs through `enorm/hnorm -> eh_proj`
        /// into `scr.mtp_x0[0..batch * GLM5_HIDDEN]` on `bb_stream` in ONE batched `eh_proj` read!
        fn project_eh_batch(
            &self,
            embeds: &[f32],
            prev_hiddens: &[f32],
            batch: usize,
            scr: &mut GpuScratch,
        ) -> Result<(), String> {
            debug_assert!((1..=MAX_BATCH).contains(&batch));
            let bb_st = scr.streams.bb_stream();
            let slot = scr.mtp_sync_cursor & 1;
            scr.mtp_sync_cursor ^= 1;
            scr.streams.wait_mtp_sync_h2d_if_busy(slot)?;
            let chunk_floats = batch * GLM5_HIDDEN;
            {
                let pin = scr.pin_mtp_sync[slot].as_mut_slice();
                pin[0..chunk_floats].copy_from_slice(&embeds[..chunk_floats]);
                pin[chunk_floats..2 * chunk_floats].copy_from_slice(&prev_hiddens[..chunk_floats]);
            }
            let pin_ptr = scr.pin_mtp_sync[slot].as_ptr();
            let bytes = chunk_floats * std::mem::size_of::<f32>();
            ck(
                unsafe {
                    cudaMemcpyAsync(
                        scr.mtp_e.ptr as *mut c_void,
                        pin_ptr as *const c_void,
                        bytes,
                        CUDA_H2D,
                        bb_st,
                    )
                },
                "mtp_batch_h2d_e",
            )?;
            ck(
                unsafe {
                    cudaMemcpyAsync(
                        scr.mtp_h.ptr as *mut c_void,
                        pin_ptr.add(chunk_floats) as *const c_void,
                        bytes,
                        CUDA_H2D,
                        bb_st,
                    )
                },
                "mtp_batch_h2d_h",
            )?;
            scr.streams.record_mtp_sync_h2d(slot)?;

            // Build row-major `mtp_concat[batch, 8192]`:
            //   row t = [enorm(e_t), hnorm(h_t)]
            for t in 0..batch {
                ck(
                    unsafe {
                        flact_gpu_rmsnorm(
                            scr.mtp_e.ptr.add(t * GLM5_HIDDEN),
                            self.enorm.ptr,
                            GLM5_HIDDEN as i32,
                            1,
                            GLM5_RMS_EPS,
                            scr.mtp_concat.ptr.add(t * 2 * GLM5_HIDDEN),
                            bb_st,
                        )
                    },
                    "mtp_batch_enorm",
                )?;
                ck(
                    unsafe {
                        flact_gpu_rmsnorm(
                            scr.mtp_h.ptr.add(t * GLM5_HIDDEN),
                            self.hnorm.ptr,
                            GLM5_HIDDEN as i32,
                            1,
                            GLM5_RMS_EPS,
                            scr.mtp_concat.ptr.add((t * 2 + 1) * GLM5_HIDDEN),
                            bb_st,
                        )
                    },
                    "mtp_batch_hnorm",
                )?;
            }

            let b = batch as i32;
            match &self.eh_proj {
                GpuEhProj::Bf16 { data, rows, cols } => {
                    ck(
                        unsafe {
                            flact_gpu_bf16_gemv_b(
                                data.ptr,
                                *rows,
                                *cols,
                                b,
                                scr.mtp_concat.ptr,
                                scr.mtp_x0.ptr,
                                bb_st,
                            )
                        },
                        "mtp_batch_eh_bf16",
                    )?;
                }
                GpuEhProj::Q4(q) => {
                    ck(
                        unsafe {
                            flact_gpu_quant_x_i8(
                                scr.mtp_concat.ptr,
                                (2 * GLM5_HIDDEN) as i32,
                                b,
                                scr.xi8_big.ptr,
                                scr.xsc_big.ptr,
                                bb_st,
                            )
                        },
                        "mtp_batch_concat_i8",
                    )?;
                    ck(
                        unsafe {
                            flact_gpu_q4g256_gemv_b(
                                q.data.ptr,
                                q.scales_f16.ptr,
                                q.rows,
                                q.cols,
                                q.group_size,
                                b,
                                scr.xi8_big.ptr,
                                scr.xsc_big.ptr,
                                scr.mtp_x0.ptr,
                                Q4_ACT_NONE,
                                bb_st,
                            )
                        },
                        "mtp_batch_eh_q4",
                    )?;
                }
            }
            Ok(())
        }

        /// Batched `B = n_sync + 1` (`1 <= n_sync <= MAX_BATCH - 1`) Layer 45 MTP sync + draft step:
        /// evaluates `eh_proj` ONCE for `[sync_0..sync_{n_sync-1}, cur]` (reading the 64 MiB BF16
        /// `eh_proj` weight matrix ONCE instead of `n_sync + 1` times!), appends KV for slots
        /// `0..n_sync` in ONE batched `mla.append_kv_only(n_sync)`, and executes full
        /// `MLA + MoE + shared_head.norm` for slot `n_sync` (100% bit-exact!).
        #[allow(clippy::too_many_arguments)]
        pub fn step_to_dev_with_kv_sync_batch(
            &mut self,
            embeds: &[f32],
            prev_hiddens: &[f32],
            n_sync: usize,
            is_first_iter: bool,
            scr: &mut GpuScratch,
            dispatcher: Option<&mut TierDispatcher>,
        ) -> Result<LayerDispatchStats, String> {
            let total_b = n_sync + 1;
            if n_sync == 0 || total_b > MAX_BATCH {
                return Err(format!(
                    "step_to_dev_with_kv_sync_batch requires 1 <= n_sync < {MAX_BATCH}, got {n_sync}"
                ));
            }
            let bb_st = scr.streams.bb_stream();
            self.project_eh_batch(embeds, prev_hiddens, total_b, scr)?;

            // Slots 0..n_sync: batched KV-only append into Layer 45 MLA cache
            ck(
                unsafe {
                    flact_gpu_rmsnorm_quant_i8(
                        scr.mtp_x0.ptr,
                        self.input_ln.ptr,
                        GLM5_HIDDEN as i32,
                        n_sync as i32,
                        GLM5_RMS_EPS,
                        ptr::null_mut(),
                        scr.xi8_4k.ptr,
                        scr.xsc_4k.ptr,
                        bb_st,
                    )
                },
                "mtp_sync_batch_in_ln_quant",
            )?;
            self.mla.append_kv_only(n_sync, scr)?;

            // Slot n_sync: Full Layer 45 MLA + MoE + shared_head.norm
            let x0_cur = unsafe { scr.mtp_x0.ptr.add(n_sync * GLM5_HIDDEN) as *const f32 };
            self.finish_step_from_x0(x0_cur, is_first_iter, scr, dispatcher)
        }

        pub fn step(
            &mut self,
            embed: &[f32],
            prev_hidden: &[f32],
            is_first_iter: bool,
            scr: &mut GpuScratch,
            dispatcher: Option<&mut TierDispatcher>,
        ) -> Result<(Vec<f32>, Vec<f32>, LayerDispatchStats), String> {
            let stats = self.step_to_dev(embed, prev_hidden, is_first_iter, scr, dispatcher)?;
            let bb_st = scr.streams.bb_stream();
            unsafe {
                scr.pin_h_normed.copy_from_device_async(
                    scr.d_normed_hidden.ptr,
                    GLM5_HIDDEN,
                    bb_st,
                )?;
            }
            scr.streams.sync_bb_stream()?;
            scr.streams.clear_mtp_sync_busy();
            let h_normed = scr.pin_h_normed.as_slice()[..GLM5_HIDDEN].to_vec();
            Ok((h_normed.clone(), h_normed, stats))
        }

        /// Fully-async batched KV-only Layer 45 MTP sync (`1 <= batch <= MAX_BATCH`):
        /// evaluates `eh_proj`, `input_ln`, and `mla.append_kv_only(batch)` ONCE per chunk of up to
        /// 8 tokens using 2-slot ping-pong pinned H2D buffers (ZERO host sync, up to 8x fewer
        /// 64 MiB BF16 `eh_proj` reads during `prefill_mtp` and `pending_mtp_sync` drains!).
        pub fn sync_kv_batch(
            &mut self,
            embeds: &[f32],
            prev_hiddens: &[f32],
            batch: usize,
            scr: &mut GpuScratch,
        ) -> Result<(), String> {
            if batch == 0 || batch > MAX_BATCH {
                return Err(format!(
                    "sync_kv_batch requires 1 <= batch <= {MAX_BATCH}, got {batch}"
                ));
            }
            let bb_st = scr.streams.bb_stream();
            self.project_eh_batch(embeds, prev_hiddens, batch, scr)?;
            ck(
                unsafe {
                    flact_gpu_rmsnorm_quant_i8(
                        scr.mtp_x0.ptr,
                        self.input_ln.ptr,
                        GLM5_HIDDEN as i32,
                        batch as i32,
                        GLM5_RMS_EPS,
                        ptr::null_mut(),
                        scr.xi8_4k.ptr,
                        scr.xsc_4k.ptr,
                        bb_st,
                    )
                },
                "mtp_kv_batch_in_ln_quant",
            )?;
            self.mla.append_kv_only(batch, scr)
        }

        /// Fully-async single-token KV-only Layer 45 MTP sync (`enorm/hnorm -> eh_proj -> input_ln -> MLA KV append`).
        pub fn sync_kv_only(
            &mut self,
            embed: &[f32],
            prev_hidden: &[f32],
            scr: &mut GpuScratch,
        ) -> Result<(), String> {
            self.sync_kv_batch(&embed[..GLM5_HIDDEN], &prev_hidden[..GLM5_HIDDEN], 1, scr)
        }

        pub fn kv_len(&self) -> usize {
            self.mla.seq_len
        }

        pub fn rollback_kv(&mut self, new_len: usize) {
            self.mla.rollback_to(new_len);
        }

        pub fn reset_state(&mut self) {
            self.mla.reset_state();
        }
    }

    pub struct CudaModelState {
        /// Declared BEFORE `layers` and `vram_q2_slab` so `GpuStreams::drop` syncs
        /// `bb_stream`/`copy_stream`/`commit_stream` before any GPU KDA / MLA / VRAM buffers are freed.
        pub scratch: GpuScratch,
        pub layers: Vec<GpuCompiledLayer>,
        pub mtp: Option<GpuMtpLayer>,
        pub d_final_norm_w: DevBuf<f32>,
        /// Single contiguous device slab backing all `VramQ2` experts across layers (eliminates
        /// 2 MiB CUDA allocator rounding waste per expert!). Declared AFTER `scratch` & `layers`.
        #[allow(dead_code)]
        pub vram_q2_slab: Option<DevBuf<u8>>,
    }

    impl CudaModelState {
        pub fn sync() -> Result<(), String> {
            ck(unsafe { cudaDeviceSynchronize() }, "cuda_sync")
        }

        pub fn reduce_4stream_rmsnorm(&self, batch: usize) -> Result<(), String> {
            ck(
                unsafe {
                    flact_gpu_reduce_4stream_rmsnorm(
                        self.scratch.x4.ptr,
                        self.d_final_norm_w.ptr,
                        batch as i32,
                        GLM5_RMS_EPS,
                        self.scratch.d_normed_hidden.ptr,
                        self.scratch.streams.bb_stream(),
                    )
                },
                "reduce_4stream_rmsnorm",
            )
        }
    }
}

// ============================================================================
// 6. Unified Full 45-Layer + Layer 45 MTP Model (`Glm5FullModel`)
// ============================================================================

#[inline]
const fn align4096_usize(x: usize) -> usize {
    (x + 4095) & !4095
}

#[cfg(unix)]
fn read_exact_at_file(file: &fs::File, buf: &mut [u8], offset: u64) -> Result<(), String> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
        .map_err(|e| format!("read_exact_at(off={offset}, len={}) failed: {e}", buf.len()))
}

#[cfg(not(unix))]
fn read_exact_at_file(file: &fs::File, buf: &mut [u8], offset: u64) -> Result<(), String> {
    use std::io::{Seek, SeekFrom};
    let mut f = file.try_clone().map_err(|e| e.to_string())?;
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("seek(off={offset}) failed: {e}"))?;
    f.read_exact(buf)
        .map_err(|e| format!("read_exact(off={offset}, len={}) failed: {e}", buf.len()))
}

/// Advise the Linux kernel to drop clean page-cache pages for `file` (`POSIX_FADV_DONTNEED`),
/// preventing 23+ GiB startup expert reads from polluting page cache / triggering `kswapd` on 32 GiB RAM.
#[cfg(target_os = "linux")]
fn fadvise_dontneed_file(file: &fs::File) {
    use std::os::unix::io::AsRawFd;
    const POSIX_FADV_DONTNEED: i32 = 4;
    extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
    }
}

#[cfg(not(target_os = "linux"))]
fn fadvise_dontneed_file(_file: &fs::File) {}

#[cfg(target_os = "linux")]
fn fadvise_dontneed_path(path: &Path) {
    if let Ok(f) = fs::File::open(path) {
        fadvise_dontneed_file(&f);
    }
}

#[cfg(not(target_os = "linux"))]
fn fadvise_dontneed_path(_path: &Path) {}

/// Read NVMe controller die temperature (`Sensor 1`, `/sys/class/nvme/nvme0/hwmon*/temp2_input`)
/// in millidegrees Celsius (`86_000` = 86.0°C) on Linux; returns `None` if absent or non-Linux.
#[cfg(target_os = "linux")]
pub(crate) fn read_nvme_controller_temp_mc() -> Option<i32> {
    use std::sync::OnceLock;
    static SENSOR_PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    let path = SENSOR_PATH
        .get_or_init(|| {
            for base in ["/sys/class/nvme/nvme0", "/sys/class/nvme/nvme0/device/hwmon"] {
                if let Ok(entries) = fs::read_dir(base) {
                    for entry in entries.flatten() {
                        if entry.file_name().to_string_lossy().starts_with("hwmon") {
                            let candidate = entry.path().join("temp2_input");
                            if candidate.is_file() {
                                return Some(candidate);
                            }
                        }
                    }
                }
            }
            None
        })
        .as_ref()?;
    fs::read_to_string(path).ok()?.trim().parse::<i32>().ok()
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn read_nvme_controller_temp_mc() -> Option<i32> {
    None
}

/// Thermal-safe startup pacing for DRAM-less NVMe drives (Samsung PM9C1a):
/// if controller die `Sensor 1 >= 86°C` (`86_000` mC), pause in `150 ms` increments
/// (capped at `2.5 s` per layer) until `< 84°C` (`84_000` mC) so bulk startup reads
/// never hit the `100°C` 2.5x thermal-throttle cliff before token #1.
fn cool_nvme_if_hot() {
    const HOT_THRESHOLD_MC: i32 = 86_000;
    const COOL_TARGET_MC: i32 = 84_000;
    const STEP_MS: u64 = 150;
    const MAX_WAIT_MS: u64 = 2_500;

    if let Some(temp) = read_nvme_controller_temp_mc() {
        if temp >= HOT_THRESHOLD_MC {
            let mut waited_ms = 0u64;
            while waited_ms < MAX_WAIT_MS {
                thread::sleep(std::time::Duration::from_millis(STEP_MS));
                waited_ms += STEP_MS;
                match read_nvme_controller_temp_mc() {
                    Some(t) if t < COOL_TARGET_MC => break,
                    None => break,
                    _ => {}
                }
            }
        }
    }
}

/// Tier initial LFU `seed_hits` across dynamic `RamQ2` slots by hotmap rank:
/// top third -> `3`, mid third -> `2`, bottom third -> `1`, so newly hot topic experts
/// promote after 1–2 misses instead of 4.
#[inline]
fn tiered_dynamic_q2_seed_hits(dyn_rank: usize, n_dyn: usize) -> u8 {
    if n_dyn == 0 {
        return 1;
    }
    if dyn_rank * 3 < n_dyn {
        3
    } else if dyn_rank * 3 < 2 * n_dyn {
        2
    } else {
        1
    }
}

/// Tier initial LFU `seed_hits` across dynamic `RamQ2Half` slots by hotmap rank:
/// upper half -> `2`, lower half -> `1`, matching dynamic `RamQ2` warmup.
#[inline]
fn tiered_dynamic_q2_half_seed_hits(rank: usize, n: usize) -> u8 {
    if n == 0 {
        return 1;
    }
    if rank * 2 < n {
        2
    } else {
        1
    }
}

/// Adjust [`HybridRankPolicy`] for prompt prefill (`is_prefill_chunk == true`: 100% Pure-Q2
/// Top-8 Exact across all 8 ranks, full-2048 Q2 on all `RamQ2Half` hits) vs low-confidence
/// `B=1` CAP decision tokens (`is_prefill_chunk == false`: Pure-Q2 protecting Ranks #1..#2 in
/// exact full-2048 Q2 + `max_renorm <= 1.25` so `>= 80%` exact Q2 mass is guaranteed without
/// forcing cold Rank #3..#8 tails to NVMe).
#[inline]
fn adjust_hybrid_policy_for_exact_or_cap(
    mut pol: HybridRankPolicy,
    is_prefill_chunk: bool,
) -> HybridRankPolicy {
    let top_rank = (GLM5_TOP_K - 1) as u8;
    if is_prefill_chunk {
        pol.sacred_q2_rank_all = top_rank;
        pol.sacred_q2_rank_anchor = top_rank;
        pol.use_sign1_for_non_sacred_ssd = false;
        pol.upgrade_q2_half_tokens = MAX_BATCH;
    } else {
        pol.sacred_q2_rank_all = if pol.sacred_q2_rank_all == u8::MAX {
            1
        } else {
            pol.sacred_q2_rank_all.max(1).min(top_rank)
        };
        pol.sacred_q2_rank_anchor = 1;
        pol.anchor_tokens = pol.anchor_tokens.max(1);
        pol.max_renorm = if pol.max_renorm.is_finite() && pol.max_renorm >= 1.0 {
            pol.max_renorm.min(1.25)
        } else {
            1.25
        };
        pol.use_sign1_for_non_sacred_ssd = false;
        pol.upgrade_q2_half_tokens = pol.upgrade_q2_half_tokens.max(1);
    }
    pol
}

#[derive(Default)]
struct SavedExactStepState {
    adaptive_k: Option<AdaptiveKConfig>,
    hybrid_rank_policy: Option<HybridRankPolicy>,
    disp_cfg: Option<DispatcherConfig>,
    dyn_q2: Option<bool>,
    dyn_q2h: Option<bool>,
    dyn_s1: Option<bool>,
    record_telemetry: Option<bool>,
}

fn enter_exact_or_cap_step(
    dispatcher: Option<&mut TierDispatcher>,
    is_prefill_chunk: bool,
    is_exact_b1_cap: bool,
) -> SavedExactStepState {
    if !(is_prefill_chunk || is_exact_b1_cap) {
        return SavedExactStepState::default();
    }
    let Some(d) = dispatcher else {
        return SavedExactStepState::default();
    };
    let prev_ak = d.adaptive_k();
    let prev_hrp = d.hybrid_rank_policy();
    // Only prompt prefill clears `adaptive_k` (100% Pure-Q2 Top-8 Exact). On CAP `B=1`,
    // fast mode (`prev_hrp.is_some()`) preserves `adaptive_k` while protecting Ranks #1..#2
    // + `max_renorm <= 1.25` in Pure-Q2; `--exact` mode already has `adaptive_k == None`.
    let adaptive_k = if is_prefill_chunk && prev_ak.is_some() {
        d.set_adaptive_k(None);
        prev_ak
    } else {
        None
    };
    // Prevent 1-shot prompt prefill tokens from flushing the calibrated dynamic
    // `RamQ2`/`RamQ2Half`/`RamSign1` pools!
    let dyn_q2 = if is_prefill_chunk && d.dynamic_q2_cache_enabled() {
        d.set_dynamic_q2_cache(false);
        Some(true)
    } else {
        None
    };
    let dyn_q2h = if is_prefill_chunk && d.dynamic_q2_half_cache_enabled() {
        d.set_dynamic_q2_half_cache(false);
        Some(true)
    } else {
        None
    };
    let dyn_s1 = if is_prefill_chunk && d.dynamic_sign1_cache_enabled() {
        d.set_dynamic_sign1_cache(false);
        Some(true)
    } else {
        None
    };
    if let Some(pol) = prev_hrp {
        d.set_hybrid_rank_policy(Some(adjust_hybrid_policy_for_exact_or_cap(
            pol,
            is_prefill_chunk,
        )));
    }
    let prev_cfg = d.config();
    let mut pf_cfg = prev_cfg;
    pf_cfg.keep_k_b1 = GLM5_MOE_INTER;
    pf_cfg.keep_k_b4 = GLM5_MOE_INTER;
    pf_cfg.tail_keep_k = 0;
    pf_cfg.gate_skip_eps = 0.0;
    pf_cfg.tail_gate_skip_eps = 0.0;
    d.set_config(pf_cfg);
    // Pause telemetry during prompt prefill AFTER `set_config` so prefill chunks never advance
    // `step_counter` or distort LFU hit counts before Token #1!
    let record_telemetry = if is_prefill_chunk {
        Some(d.set_record_telemetry(false))
    } else {
        None
    };
    SavedExactStepState {
        adaptive_k,
        hybrid_rank_policy: prev_hrp,
        disp_cfg: Some(prev_cfg),
        dyn_q2,
        dyn_q2h,
        dyn_s1,
        record_telemetry,
    }
}

fn restore_exact_or_cap_step(
    dispatcher: Option<&mut TierDispatcher>,
    saved: SavedExactStepState,
) {
    let Some(d) = dispatcher else {
        return;
    };
    if let Some(ak) = saved.adaptive_k {
        d.set_adaptive_k(Some(ak));
    }
    if let Some(dyn_q2) = saved.dyn_q2 {
        d.set_dynamic_q2_cache(dyn_q2);
    }
    if let Some(dyn_q2h) = saved.dyn_q2h {
        d.set_dynamic_q2_half_cache(dyn_q2h);
    }
    if let Some(dyn_s1) = saved.dyn_s1 {
        d.set_dynamic_sign1_cache(dyn_s1);
    }
    if let Some(hrp) = saved.hybrid_rank_policy {
        d.set_hybrid_rank_policy(Some(hrp));
    }
    if let Some(cfg) = saved.disp_cfg {
        d.set_config(cfg);
    }
    if let Some(rt) = saved.record_telemetry {
        d.set_record_telemetry(rt);
    }
}

/// Sort token `t`'s Top-8 lookahead `(expert_id, weight)` pairs descending by router weight
/// (tie-breaking by original index), matching `TierDispatcher::partition_batch_with_scratch`
/// instead of `router_select_top8_kernel`'s `sigmoid(dot) + bias` ordering.
#[cfg_attr(not(flact_cuda), allow(dead_code))]
#[inline]
fn sort_token_top8_by_weight(
    nids: &[i32],
    nwts: &[f32],
    t: usize,
) -> [(usize, f32); GLM5_TOP_K] {
    let base = t * GLM5_TOP_K;
    let mut indexed = [(0usize, 0.0f32, 0usize); GLM5_TOP_K];
    for i in 0..GLM5_TOP_K {
        indexed[i] = (nids[base + i].max(0) as usize, nwts[base + i], i);
    }
    indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
    std::array::from_fn(|i| (indexed[i].0, indexed[i].1))
}

/// Prioritize & filter cross-layer (`L -> L+1`) lookahead router predictions into deduplicated
/// expert IDs + sacred tags (`out_is_sacred`):
/// - Sorts each token's 8 `(eid, wt)` pairs descending by `wt` (tie-break by original index) to
///   match `TierDispatcher::partition_batch_with_scratch`'s weight-ordered Rank #1 assignment.
/// - Applies a confidence/margin gate on Rank #1 when `tau_min > 0.0` (bypassed in exact mode
///   `tau_min <= 0.0` so `--exact` keeps full lookahead coverage).
/// - Scans all 8 weight-sorted ranks for `t = 0` so cold Rank #2/#3+ experts can be prefetched
///   whenever `tau_min <= 0.0` OR Rank #1 is already resident in VRAM/RAM (byte-capped in
///   `TierDispatcher::prefetch_layer_smart`).
#[cfg_attr(not(flact_cuda), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn select_lookahead_prefetch_candidates(
    nids: &[i32],
    nwts: &[f32],
    pf_batch: usize,
    prefetch_k: usize,
    sacred_rank_all: u8,
    tau_min: f32,
    out_ids: &mut [usize; MAX_BATCH * GLM5_TOP_K],
    out_is_sacred: &mut [bool; MAX_BATCH * GLM5_TOP_K],
) -> usize {
    if pf_batch == 0 || prefetch_k == 0 {
        return 0;
    }
    let mut n_pred = 0usize;
    let exact_mode = tau_min <= 0.0;

    // 1) Token-0 anchor: sort all 8 `(eid, wt)` pairs descending by `wt`.
    let t0 = sort_token_top8_by_weight(nids, nwts, 0);
    let t0_sum: f32 = t0.iter().map(|&(_, w)| w).sum();
    let t0_inv = if t0_sum > 1e-12 { 1.0 / t0_sum } else { 0.0 };
    let t0_frac0 = t0[0].1 * t0_inv;
    let t0_frac1 = t0[1].1 * t0_inv;

    // Confidence/margin gate on `t = 0` Rank #1 (always emit in exact mode `tau_min <= 0.0`).
    let emit_t0_r0 = exact_mode || t0_frac0 >= 0.17 || (t0_frac0 - t0_frac1) >= 0.025;
    if emit_t0_r0 {
        out_ids[n_pred] = t0[0].0;
        out_is_sacred[n_pred] = true;
        n_pred += 1;
    }

    // Scan all remaining weight-sorted ranks `1..8` for `t = 0` so cold Rank #2/#3+ experts can
    // still be prefetched in Exact Pure-Q2 mode (`tau_min <= 0.0`) or when Rank #1 is resident.
    for k in 1..GLM5_TOP_K {
        let frac = t0[k].1 * t0_inv;
        if !exact_mode && frac < tau_min {
            continue;
        }
        let eid = t0[k].0;
        let is_sacred = sacred_rank_all != u8::MAX && (k as u8) <= sacred_rank_all;
        if let Some(pos) = out_ids[..n_pred].iter().position(|&id| id == eid) {
            if is_sacred {
                out_is_sacred[pos] = true;
            }
        } else {
            out_ids[n_pred] = eid;
            out_is_sacred[n_pred] = is_sacred;
            n_pred += 1;
        }
    }

    // 2) Speculative tokens `t = 1..pf_batch`: stricter Rank #1 margin gate + optional Rank #2.
    if pf_batch > 1 {
        let push_rank2 =
            sacred_rank_all != u8::MAX && sacred_rank_all >= 1 && (prefetch_k >= 2 || exact_mode);
        for t in 1..pf_batch {
            let tk = sort_token_top8_by_weight(nids, nwts, t);
            let t_sum: f32 = tk.iter().map(|&(_, w)| w).sum();
            let t_inv = if t_sum > 1e-12 { 1.0 / t_sum } else { 0.0 };
            let frac0 = tk[0].1 * t_inv;
            let frac1 = tk[1].1 * t_inv;

            let emit_r0 = exact_mode || frac0 >= 0.20 || (frac0 - frac1) >= 0.045;
            if emit_r0 {
                let e0 = tk[0].0;
                if let Some(pos) = out_ids[..n_pred].iter().position(|&id| id == e0) {
                    out_is_sacred[pos] = true;
                } else {
                    out_ids[n_pred] = e0;
                    out_is_sacred[n_pred] = true;
                    n_pred += 1;
                }
            }
            if push_rank2 && (exact_mode || frac1 >= tau_min) {
                let e1 = tk[1].0;
                let e1_sacred = sacred_rank_all != u8::MAX && 1 <= sacred_rank_all;
                if let Some(pos) = out_ids[..n_pred].iter().position(|&id| id == e1) {
                    if e1_sacred {
                        out_is_sacred[pos] = true;
                    }
                } else {
                    out_ids[n_pred] = e1;
                    out_is_sacred[n_pred] = e1_sacred;
                    n_pred += 1;
                }
            }
        }
    }
    n_pred
}

/// Build a byte-budgeted (`<= 6.5 MiB` at `prefetch_k == 1`, `<= 13.0 MiB` at `prefetch_k >= 2`),
/// dual-format `SmartPrefetchRequest` from lookahead router outputs: passes weight-sorted
/// `(eid, is_sacred, prefer_sign1)` candidates plus token-0's full weight-sorted Top-8 `(eid, wt)`
/// for predicted `max_renorm` `.flact1` tail rescues.
#[cfg_attr(not(flact_cuda), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn build_lookahead_smart_prefetch_request<'a>(
    next_layer: usize,
    nids: &[i32],
    nwts: &[f32],
    pf_batch: usize,
    prefetch_k: usize,
    hybrid_policy: Option<HybridRankPolicy>,
    tau_min: f32,
    out_candidates: &'a mut [(usize, bool, bool); MAX_BATCH * GLM5_TOP_K],
    out_t0_top_k: &'a mut [(usize, f32); GLM5_TOP_K],
) -> Option<SmartPrefetchRequest<'a>> {
    if pf_batch == 0 || prefetch_k == 0 {
        return None;
    }
    *out_t0_top_k = sort_token_top8_by_weight(nids, nwts, 0);
    let sacred_rank_all = hybrid_policy.map_or(u8::MAX, |p| p.sacred_q2_rank_all);
    let mut pred_ids = [0usize; MAX_BATCH * GLM5_TOP_K];
    let mut pred_sacred = [false; MAX_BATCH * GLM5_TOP_K];
    let n_pred = select_lookahead_prefetch_candidates(
        nids,
        nwts,
        pf_batch,
        prefetch_k,
        sacred_rank_all,
        tau_min,
        &mut pred_ids,
        &mut pred_sacred,
    );
    let t0_sum: f32 = out_t0_top_k.iter().map(|&(_, w)| w).sum();
    let t0_inv = if t0_sum > 1e-12 { 1.0 / t0_sum } else { 0.0 };
    for idx in 0..n_pred {
        let eid = pred_ids[idx];
        let mut is_sacred = pred_sacred[idx];
        if !is_sacred {
            if let Some(pol) = hybrid_policy {
                if let Some((r, &(_, w))) = out_t0_top_k
                    .iter()
                    .enumerate()
                    .find(|(_, &(id, _))| id == eid)
                {
                    let frac = w * t0_inv;
                    if (pol.sacred_q2_rank_all != u8::MAX && (r as u8) <= pol.sacred_q2_rank_all)
                        || frac >= pol.sacred_q2_frac_all
                        || (pol.anchor_tokens > 0
                            && ((pol.sacred_q2_rank_anchor != u8::MAX
                                && (r as u8) <= pol.sacred_q2_rank_anchor)
                                || frac >= pol.sacred_q2_frac_anchor))
                    {
                        is_sacred = true;
                    }
                }
            }
        }
        out_candidates[idx] = (eid, is_sacred, !is_sacred);
    }
    let dual_tail_enabled = hybrid_policy.is_some_and(|p| p.use_sign1_for_non_sacred_ssd);
    if n_pred == 0 && !dual_tail_enabled {
        return None;
    }
    let max_experts = if dual_tail_enabled {
        prefetch_k.max(2)
    } else {
        prefetch_k
    };
    let max_bytes = if prefetch_k >= 2 {
        DEFAULT_PREFETCH_BYTE_BUDGET * 2
    } else {
        DEFAULT_PREFETCH_BYTE_BUDGET
    };
    Some(SmartPrefetchRequest {
        next_layer,
        candidates: &out_candidates[..n_pred],
        t0_top_k: &out_t0_top_k[..],
        max_experts,
        max_bytes,
    })
}

/// Build an `L -> L+2` lookahead [`SmartPrefetchRequest`] using a stricter Token-0 margin gate
/// (`frac0 >= 0.20 || (frac0 - frac1) >= 0.04`, bypassed in exact mode `tau_min <= 0.0`) and a
/// single-expert byte budget cap (`DEFAULT_PREFETCH_BYTE_BUDGET` = 6.5 MiB) so 2-layer lookahead
/// hides cold NVMe stalls across KDA/MLA boundaries without flooding DRAM-less NVMe queues.
#[cfg_attr(not(flact_cuda), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn build_lookahead_smart_prefetch_request_next2<'a>(
    next2_layer: usize,
    nids: &[i32],
    nwts: &[f32],
    prefetch_k: usize,
    hybrid_policy: Option<HybridRankPolicy>,
    tau_min: f32,
    out_candidates: &'a mut [(usize, bool, bool); MAX_BATCH * GLM5_TOP_K],
    out_t0_top_k: &'a mut [(usize, f32); GLM5_TOP_K],
) -> Option<SmartPrefetchRequest<'a>> {
    if prefetch_k == 0 {
        return None;
    }
    *out_t0_top_k = sort_token_top8_by_weight(nids, nwts, 0);
    let t0_sum: f32 = out_t0_top_k.iter().map(|&(_, w)| w).sum();
    let t0_inv = if t0_sum > 1e-12 { 1.0 / t0_sum } else { 0.0 };
    let t0_frac0 = out_t0_top_k[0].1 * t0_inv;
    let t0_frac1 = out_t0_top_k[1].1 * t0_inv;
    let exact_mode = tau_min <= 0.0;
    if !exact_mode && t0_frac0 < 0.20 && (t0_frac0 - t0_frac1) < 0.04 {
        return None;
    }

    let sacred_rank_all = hybrid_policy.map_or(u8::MAX, |p| p.sacred_q2_rank_all);
    let mut n_pred = 0usize;
    out_candidates[n_pred] = (out_t0_top_k[0].0, true, false);
    n_pred += 1;
    for k in 1..GLM5_TOP_K {
        let frac = out_t0_top_k[k].1 * t0_inv;
        if !exact_mode && frac < tau_min {
            continue;
        }
        let eid = out_t0_top_k[k].0;
        if out_candidates[..n_pred].iter().any(|&(id, _, _)| id == eid) {
            continue;
        }
        let mut is_sacred = sacred_rank_all != u8::MAX && (k as u8) <= sacred_rank_all;
        if !is_sacred {
            if let Some(pol) = hybrid_policy {
                if frac >= pol.sacred_q2_frac_all
                    || (pol.anchor_tokens > 0
                        && ((pol.sacred_q2_rank_anchor != u8::MAX
                            && (k as u8) <= pol.sacred_q2_rank_anchor)
                            || frac >= pol.sacred_q2_frac_anchor))
                {
                    is_sacred = true;
                }
            }
        }
        out_candidates[n_pred] = (eid, is_sacred, !is_sacred);
        n_pred += 1;
    }

    let dual_tail_enabled = hybrid_policy.is_some_and(|p| p.use_sign1_for_non_sacred_ssd);
    let max_experts = if dual_tail_enabled {
        prefetch_k.max(2)
    } else {
        prefetch_k
    };
    Some(SmartPrefetchRequest {
        next_layer: next2_layer,
        candidates: &out_candidates[..n_pred],
        t0_top_k: &out_t0_top_k[..],
        max_experts,
        max_bytes: DEFAULT_PREFETCH_BYTE_BUDGET,
    })
}

/// Parsed hotmap rankings (`layers`) plus optional per-layer observed activation counts (`counts`,
/// aligned 1-to-1 with `layers[L]`) for skew-proportional RAM water-filling.
#[derive(Clone, Debug, Default)]
pub struct HotmapData {
    pub layers: BTreeMap<usize, Vec<usize>>,
    pub counts: BTreeMap<usize, Vec<u32>>,
}

/// Minimal dependency-free hotmap JSON loader supporting BOTH:
/// - Ranked per-layer arrays: `{ "layers": { "3": [eid0, eid1, ...], ... }, "counts": { "3": [c0, ...], ... } }`
/// - Legacy `CodingHotmap` objects: `{ "layers": { "3": { "q4": [...], "q3": [...] }, ... } }`
pub fn load_hotmap_json(path: &Path) -> Result<BTreeMap<usize, Vec<usize>>, String> {
    Ok(load_hotmap_data(path)?.layers)
}

/// Load full [`HotmapData`] (both ranked expert IDs and optional per-expert hit counts).
pub fn load_hotmap_data(path: &Path) -> Result<HotmapData, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read hotmap {:?}: {e}", path))?;
    parse_hotmap_data(&text)
}

#[allow(dead_code)]
fn parse_hotmap_json(text: &str) -> Result<BTreeMap<usize, Vec<usize>>, String> {
    Ok(parse_hotmap_data(text)?.layers)
}

fn parse_hotmap_data(text: &str) -> Result<HotmapData, String> {
    struct Scanner<'a> {
        b: &'a [u8],
        pos: usize,
    }
    impl<'a> Scanner<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.b.len()
                && matches!(self.b[self.pos], b' ' | b'\t' | b'\r' | b'\n')
            {
                self.pos += 1;
            }
        }
        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.b.get(self.pos).copied()
        }
        fn expect(&mut self, ch: u8) -> Result<(), String> {
            self.skip_ws();
            if self.b.get(self.pos) == Some(&ch) {
                self.pos += 1;
                Ok(())
            } else {
                Err(format!(
                    "hotmap JSON expected '{}' at byte {}",
                    ch as char, self.pos
                ))
            }
        }
        fn parse_str(&mut self) -> Result<String, String> {
            self.expect(b'"')?;
            let mut s = String::new();
            while self.pos < self.b.len() {
                let c = self.b[self.pos];
                self.pos += 1;
                if c == b'"' {
                    return Ok(s);
                }
                if c == b'\\' && self.pos < self.b.len() {
                    let esc = self.b[self.pos];
                    self.pos += 1;
                    s.push(esc as char);
                } else {
                    s.push(c as char);
                }
            }
            Err("unterminated string in hotmap JSON".into())
        }
        fn parse_usize(&mut self) -> Result<usize, String> {
            self.skip_ws();
            let start = self.pos;
            while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == start {
                return Err(format!("expected integer at byte {}", self.pos));
            }
            let s = std::str::from_utf8(&self.b[start..self.pos])
                .map_err(|e| format!("utf8 int error: {e}"))?;
            s.parse::<usize>()
                .map_err(|e| format!("parse usize '{s}': {e}"))
        }
        fn parse_usize_array(&mut self) -> Result<Vec<usize>, String> {
            self.expect(b'[')?;
            let mut out = Vec::new();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(out);
            }
            loop {
                out.push(self.parse_usize()?);
                match self.peek() {
                    Some(b',') => {
                        self.pos += 1;
                    }
                    Some(b']') => {
                        self.pos += 1;
                        break;
                    }
                    _ => return Err(format!("expected ',' or ']' at byte {}", self.pos)),
                }
            }
            Ok(out)
        }
        fn skip_value(&mut self) -> Result<(), String> {
            match self.peek() {
                Some(b'"') => {
                    let _ = self.parse_str()?;
                    Ok(())
                }
                Some(b'{') => {
                    self.pos += 1;
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                        return Ok(());
                    }
                    loop {
                        let _ = self.parse_str()?;
                        self.expect(b':')?;
                        self.skip_value()?;
                        match self.peek() {
                            Some(b',') => self.pos += 1,
                            Some(b'}') => {
                                self.pos += 1;
                                break;
                            }
                            _ => return Err(format!("bad object at byte {}", self.pos)),
                        }
                    }
                    Ok(())
                }
                Some(b'[') => {
                    self.pos += 1;
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        return Ok(());
                    }
                    loop {
                        self.skip_value()?;
                        match self.peek() {
                            Some(b',') => self.pos += 1,
                            Some(b']') => {
                                self.pos += 1;
                                break;
                            }
                            _ => return Err(format!("bad array at byte {}", self.pos)),
                        }
                    }
                    Ok(())
                }
                Some(_) => {
                    while self.pos < self.b.len()
                        && !matches!(
                            self.b[self.pos],
                            b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n'
                        )
                    {
                        self.pos += 1;
                    }
                    Ok(())
                }
                None => Err("unexpected EOF in hotmap JSON".into()),
            }
        }
    }

    let mut sc = Scanner {
        b: text.as_bytes(),
        pos: 0,
    };
    let mut layers = BTreeMap::new();
    let mut counts = BTreeMap::new();
    sc.expect(b'{')?;
    if sc.peek() == Some(b'}') {
        return Ok(HotmapData { layers, counts });
    }
    loop {
        let key = sc.parse_str()?;
        sc.expect(b':')?;
        if key == "layers" {
            sc.expect(b'{')?;
            if sc.peek() == Some(b'}') {
                sc.pos += 1;
            } else {
                loop {
                    let lkey = sc.parse_str()?;
                    let layer_idx = lkey
                        .parse::<usize>()
                        .map_err(|_| format!("bad layer key '{lkey}' in hotmap JSON"))?;
                    sc.expect(b':')?;
                    let ranked = match sc.peek() {
                        Some(b'[') => sc.parse_usize_array()?,
                        Some(b'{') => {
                            sc.pos += 1;
                            let mut q4 = Vec::new();
                            let mut q3 = Vec::new();
                            let mut extra = Vec::new();
                            if sc.peek() == Some(b'}') {
                                sc.pos += 1;
                            } else {
                                loop {
                                    let subk = sc.parse_str()?;
                                    sc.expect(b':')?;
                                    match subk.as_str() {
                                        "q4" => q4 = sc.parse_usize_array()?,
                                        "q3" => q3 = sc.parse_usize_array()?,
                                        "ranked" | "experts" => extra = sc.parse_usize_array()?,
                                        _ => sc.skip_value()?,
                                    }
                                    match sc.peek() {
                                        Some(b',') => sc.pos += 1,
                                        Some(b'}') => {
                                            sc.pos += 1;
                                            break;
                                        }
                                        _ => {
                                            return Err(format!(
                                                "bad layer entry at byte {}",
                                                sc.pos
                                            ))
                                        }
                                    }
                                }
                            }
                            let mut combined = q4;
                            combined.extend(q3);
                            combined.extend(extra);
                            combined
                        }
                        _ => {
                            return Err(format!(
                                "expected array or object for layer {layer_idx} in hotmap JSON"
                            ))
                        }
                    };
                    layers.insert(layer_idx, ranked);
                    match sc.peek() {
                        Some(b',') => sc.pos += 1,
                        Some(b'}') => {
                            sc.pos += 1;
                            break;
                        }
                        _ => return Err(format!("bad layers map at byte {}", sc.pos)),
                    }
                }
            }
        } else if key == "counts" {
            sc.expect(b'{')?;
            if sc.peek() == Some(b'}') {
                sc.pos += 1;
            } else {
                loop {
                    let lkey = sc.parse_str()?;
                    let layer_idx = lkey
                        .parse::<usize>()
                        .map_err(|_| format!("bad counts key '{lkey}' in hotmap JSON"))?;
                    sc.expect(b':')?;
                    let arr = sc.parse_usize_array()?;
                    counts.insert(layer_idx, arr.into_iter().map(|v| v as u32).collect());
                    match sc.peek() {
                        Some(b',') => sc.pos += 1,
                        Some(b'}') => {
                            sc.pos += 1;
                            break;
                        }
                        _ => return Err(format!("bad counts map at byte {}", sc.pos)),
                    }
                }
            }
        } else {
            sc.skip_value()?;
        }
        match sc.peek() {
            Some(b',') => sc.pos += 1,
            Some(b'}') => break,
            _ => return Err(format!("bad root object at byte {}", sc.pos)),
        }
    }
    Ok(HotmapData { layers, counts })
}

/// Safe desktop + CUDA runtime/driver VRAM headroom (`280 MiB`) preserved when auto-packing or
/// clamping the single contiguous `vram_q2_slab` on 8 GB GPUs (RTX 4060).
#[cfg_attr(not(flact_cuda), allow(dead_code))]
const VRAM_HEADROOM_BYTES: usize = 280 * 1024 * 1024;

/// Maximum number of `VramQ2` (`BASE2_EXPERT_BYTES`) slots that fit safely inside `free_bytes`
/// while preserving `headroom_bytes` of free VRAM.
#[inline]
#[cfg_attr(not(flact_cuda), allow(dead_code))]
fn compute_max_fit_vram_q2(free_bytes: usize, headroom_bytes: usize) -> usize {
    free_bytes.saturating_sub(headroom_bytes) / BASE2_EXPERT_BYTES
}

/// Plan exact per-slot `VramQ2` expert counts across `moe_layer_indices` given real free VRAM
/// budget `max_fit_q2`:
/// - `vram_q2_extra_slots == usize::MAX`: auto-pack all safe free VRAM (`cap_all` slots) across
///   target MoE layers using marginal hit-rate water-filling.
/// - Explicit `vram_q2_extra_slots`: add up to `vram_q2_extra_slots` extra slots, clamping total
///   slots gracefully to `<= max_fit_q2` (and `<= GLM5_NUM_EXPERTS - vram_q4[s]` per slot) so it
///   NEVER OOMs!
#[cfg_attr(not(flact_cuda), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn plan_vram_q2_per_slot(
    moe_layer_indices: &[usize],
    vram_q4_counts: &[usize],
    max_vram_q2_per_layer: usize,
    vram_q2_extra_slots: usize,
    mtp_all_ram: bool,
    max_fit_q2: usize,
    hotmap_data: Option<&HotmapData>,
) -> Vec<usize> {
    let n_moe = moe_layer_indices.len();
    if n_moe == 0 || max_fit_q2 == 0 {
        return vec![0; n_moe];
    }

    let mut max_cap = vec![0usize; n_moe];
    let mut req_base = vec![0usize; n_moe];
    let mut target_slots: Vec<usize> = Vec::with_capacity(n_moe);
    for (s, &l) in moe_layer_indices.iter().enumerate() {
        let is_mtp = l == GLM5_MTP_LAYER;
        let q4 = vram_q4_counts.get(s).copied().unwrap_or(0);
        let eligible = !(is_mtp && mtp_all_ram);
        if eligible {
            max_cap[s] = GLM5_NUM_EXPERTS.saturating_sub(q4);
            req_base[s] = max_vram_q2_per_layer.min(max_cap[s]);
            if !is_mtp {
                target_slots.push(s);
            }
        }
    }

    let max_all_slots: usize = max_cap.iter().sum();
    let cap_all = max_fit_q2.min(max_all_slots);
    let base_slots: usize = req_base.iter().sum();

    let (mut slot_caps, mut rem_extra) = if cap_all >= base_slots {
        let extra_budget = cap_all.saturating_sub(base_slots);
        let eff_extra = if vram_q2_extra_slots == usize::MAX {
            extra_budget
        } else {
            vram_q2_extra_slots.min(extra_budget)
        };
        (req_base, eff_extra)
    } else {
        // Requested base slots alone exceed safe free VRAM: scale down uniformly to `cap_all`.
        let eligible_base: Vec<usize> = (0..n_moe).filter(|&s| req_base[s] > 0).collect();
        let mut caps = vec![0usize; n_moe];
        if !eligible_base.is_empty() {
            let per = cap_all / eligible_base.len();
            for &s in &eligible_base {
                caps[s] = per.min(req_base[s]);
            }
        }
        let used: usize = caps.iter().sum();
        (caps, cap_all.saturating_sub(used))
    };

    // Distribute remaining slots across target MoE layers by highest marginal hit rate at
    // rank `vram_q4[s] + slot_caps[s]`!
    while rem_extra > 0 && !target_slots.is_empty() {
        let mut best_s = None;
        let mut best_score = -1.0f64;
        for &s in &target_slots {
            if slot_caps[s] >= max_cap[s] {
                continue;
            }
            let l = moe_layer_indices[s];
            let rank = vram_q4_counts.get(s).copied().unwrap_or(0) + slot_caps[s];
            let sc = if let Some(hd) = hotmap_data {
                if let Some(cnts) = hd.counts.get(&l) {
                    let tot: f64 = cnts.iter().map(|&c| c as f64).sum::<f64>().max(1.0);
                    cnts.get(rank).copied().unwrap_or(0) as f64 / tot
                } else {
                    hd.layers.get(&l).map_or(180, Vec::len) as f64 / (rank as f64 + 1.0)
                }
            } else {
                1.0 / (rank as f64 + 1.0)
            };
            if sc > best_score {
                best_score = sc;
                best_s = Some(s);
            }
        }
        if let Some(s) = best_s {
            slot_caps[s] += 1;
            rem_extra -= 1;
        } else {
            break;
        }
    }

    slot_caps
}

/// Allocate per-layer `(ram_q2[i], ram_q2_half[i], ram_sign1[i])` budgets across target MoE layers
/// (keeping total Q2, Q2Half, and Sign1 RAM footprints byte-for-byte equal to `n * avg_q2`,
/// `n * avg_q2_half`, and `n * avg_s1`) using joint `VRAM -> RAM` greedy marginal-miss-rate
/// water-filling starting from each layer's true `vram_counts[i]` boundary!
fn allocate_proportional_ram_caps(
    target_layer_indices: &[usize],
    vram_counts: &[usize],
    avg_q2: usize,
    avg_q2_half: usize,
    avg_s1: usize,
    hotmap: &HotmapData,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let n = target_layer_indices.len();
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let vram_per_l: Vec<usize> = (0..n)
        .map(|i| vram_counts.get(i).copied().unwrap_or(0).min(GLM5_NUM_EXPERTS))
        .collect();
    let avail_after_vram: Vec<usize> = vram_per_l
        .iter()
        .map(|&v| GLM5_NUM_EXPERTS.saturating_sub(v))
        .collect();
    let total_q2 = n * avg_q2;
    let total_q2h = n * avg_q2_half;
    let total_s1 = n * avg_s1;

    // Build smoothed sorted probability vector `probs[i][r]` (r = 0..288) for each target MoE layer.
    let mut probs: Vec<[f64; GLM5_NUM_EXPERTS]> = Vec::with_capacity(n);
    for &l in target_layer_indices {
        let mut p = [0.0f64; GLM5_NUM_EXPERTS];
        if let Some(cnts) = hotmap.counts.get(&l) {
            let mut sum = 0.0f64;
            let eps = 0.25f64; // Laplace smoothing prevents zero-mass overfitting
            for r in 0..GLM5_NUM_EXPERTS {
                let c = cnts.get(r).copied().unwrap_or(0) as f64 + eps;
                p[r] = c;
                sum += c;
            }
            let inv = 1.0 / sum.max(1e-12);
            for v in &mut p {
                *v *= inv;
            }
        } else {
            // Fallback when hotmap lacks "counts": infer layer entropy from observed unique expert count!
            let uniq = hotmap
                .layers
                .get(&l)
                .map(|v| v.len().clamp(64, GLM5_NUM_EXPERTS))
                .unwrap_or(180);
            // Smooth Zipf/power tail scaled by observed `uniq`: flatter layers (`uniq=260`) keep higher
            // marginal mass at ranks 60..140 than concentrated layers (`uniq=125`).
            let alpha = 0.45 + 1.10 * (1.0 - (uniq as f64 - 64.0) / (GLM5_NUM_EXPERTS as f64 - 64.0));
            let mut sum = 0.0f64;
            for r in 0..GLM5_NUM_EXPERTS {
                let w = 1.0 / ((r as f64) + 6.0).powf(alpha);
                p[r] = w;
                sum += w;
            }
            let inv = 1.0 / sum.max(1e-12);
            for v in &mut p {
                *v *= inv;
            }
        }
        probs.push(p);
    }

    // Phase 1: Water-fill `RamQ2` slots with safe floor (retaining dynamic LFU headroom per layer).
    let base_min_q2 = if avg_q2 == 0 {
        0
    } else {
        (avg_q2 / 2).max(16).min(avg_q2)
    };
    let mut q2_caps: Vec<usize> = (0..n)
        .map(|i| base_min_q2.min(avail_after_vram[i]))
        .collect();
    let max_q2_cap = (avg_q2.saturating_mul(2)).max(avg_q2 + 48);
    let used_q2: usize = q2_caps.iter().sum();
    let mut rem_q2 = total_q2.saturating_sub(used_q2);
    while rem_q2 > 0 {
        let mut best_i = None;
        let mut best_gain = -1.0f64;
        for i in 0..n {
            let max_q2_i = avail_after_vram[i].min(max_q2_cap);
            if q2_caps[i] >= max_q2_i {
                continue;
            }
            let rank = vram_per_l[i] + q2_caps[i];
            let gain = if rank < GLM5_NUM_EXPERTS {
                probs[i][rank]
            } else {
                0.0
            };
            if gain > best_gain {
                best_gain = gain;
                best_i = Some(i);
            }
        }
        if let Some(i) = best_i {
            q2_caps[i] += 1;
            rem_q2 -= 1;
        } else {
            break;
        }
    }

    // Phase 2: Water-fill `RamQ2Half` slots on the remaining ranks after `VRAM[i] + RamQ2[i]`.
    let min_q2h = if avg_q2_half == 0 {
        0
    } else {
        (avg_q2_half / 2).max(8).min(avg_q2_half)
    };
    let mut q2h_caps: Vec<usize> = (0..n)
        .map(|i| min_q2h.min(avail_after_vram[i].saturating_sub(q2_caps[i])))
        .collect();
    let used_q2h: usize = q2h_caps.iter().sum();
    let mut rem_q2h = total_q2h.saturating_sub(used_q2h);
    while rem_q2h > 0 {
        let mut best_i = None;
        let mut best_gain = -1.0f64;
        for i in 0..n {
            let cap_left = avail_after_vram[i].saturating_sub(q2_caps[i] + q2h_caps[i]);
            if cap_left == 0 {
                continue;
            }
            let rank = vram_per_l[i] + q2_caps[i] + q2h_caps[i];
            let gain = if rank < GLM5_NUM_EXPERTS {
                probs[i][rank]
            } else {
                0.0
            };
            if gain > best_gain {
                best_gain = gain;
                best_i = Some(i);
            }
        }
        if let Some(i) = best_i {
            q2h_caps[i] += 1;
            rem_q2h -= 1;
        } else {
            break;
        }
    }

    // Phase 3: Water-fill `RamSign1` slots on the remaining ranks after `VRAM[i] + RamQ2[i] + RamQ2Half[i]`.
    let min_s1 = if avg_s1 == 0 {
        0
    } else {
        (avg_s1 / 2).max(8).min(avg_s1)
    };
    let mut s1_caps: Vec<usize> = (0..n)
        .map(|i| min_s1.min(avail_after_vram[i].saturating_sub(q2_caps[i] + q2h_caps[i])))
        .collect();
    let used_s1: usize = s1_caps.iter().sum();
    let mut rem_s1 = total_s1.saturating_sub(used_s1);
    while rem_s1 > 0 {
        let mut best_i = None;
        let mut best_gain = -1.0f64;
        for i in 0..n {
            let cap_left = avail_after_vram[i].saturating_sub(q2_caps[i] + q2h_caps[i] + s1_caps[i]);
            if cap_left == 0 {
                continue;
            }
            let rank = vram_per_l[i] + q2_caps[i] + q2h_caps[i] + s1_caps[i];
            let gain = if rank < GLM5_NUM_EXPERTS {
                probs[i][rank]
            } else {
                0.0
            };
            if gain > best_gain {
                best_gain = gain;
                best_i = Some(i);
            }
        }
        if let Some(i) = best_i {
            s1_caps[i] += 1;
            rem_s1 -= 1;
        } else {
            break;
        }
    }

    (q2_caps, q2h_caps, s1_caps)
}

/// Configuration for loading a compiled `GLM-5.3-Flash` directory into [`Glm5FullModel`].
#[derive(Clone, Debug)]
pub struct ModelLoadConfig {
    /// Maximum sequence length for NoPE Sparse MLA KV caches (default `4096`).
    pub max_ctx: usize,
    /// CPU threads for `CpuSpinPool` and CPU `lm_head` fallback.
    pub cpu_threads: usize,
    /// Concurrent `O_DIRECT` NVMe worker threads.
    pub nvme_workers: usize,
    /// 4096B-aligned DMA bounce buffer count for NVMe cold reads.
    pub nvme_bounce_slots: usize,
    /// Maximum Tier-1 `Q4` coding experts pinned in RTX 4060 VRAM per MoE layer (default `0`).
    pub max_vram_q4_per_layer: usize,
    /// Maximum Tier-1 `Q2` (Base-2b) experts pinned in RTX 4060 VRAM per MoE layer (default `8`).
    pub max_vram_q2_per_layer: usize,
    /// Optional extra VRAM Q2 slots freed by FP16 KDA `s_state` + Q8_0 router (`+115 MiB` -> up to `16–18`
    /// extra slots), distributed across the hottest/widest target MoE layers (default `0`).
    pub vram_q2_extra_slots: usize,
    /// Cross-layer `L -> L+1` Q8_0 router lookahead async NVMe prefetch count (`0` = off, `1` = 84.5% cold
    /// Rank #1 recall, `2` = 95.2% recall; default `0`).
    pub prefetch_k: usize,
    /// Maximum Tier-2 `RamQ2` experts resident in host DDR5 RAM per MoE layer (default `74`).
    pub max_ram_q2_per_layer: usize,
    /// Number of hottest `RamQ2` experts pinned statically (non-evictable) per MoE layer when
    /// `dynamic_q2_cache` is enabled; the remaining `ram_q2 - pinned` slots participate in O(1)
    /// zero-copy LFU/LRU dynamic promotion from `.flact2` (default `24`).
    pub pinned_ram_q2_per_layer: usize,
    /// Maximum Tier-2 `RamQ2Half` (Top-K neuron-pruned 2-bit Q2, default `K = 1024`, 3.015 MiB/exp)
    /// pool slots per MoE layer (default `0`).
    pub max_ram_q2_half_per_layer: usize,
    /// Retained intermediate neuron count `K` (`256..=2048`, rounded down to a multiple of 8)
    /// for `RamQ2Half` experts (default `1024`).
    pub q2_half_inter: usize,
    /// Maximum Tier-2 `RamSign1` (1-bit RWHT, 3.03 MiB/exp) pool slots per MoE layer (default `0`).
    pub max_ram_sign1_per_layer: usize,
    /// Legacy combined RAM expert cap (`max_ram_q2_per_layer + max_ram_q2_half_per_layer + max_ram_sign1_per_layer`, default `74`).
    pub max_ram_experts_per_layer: usize,
    /// Pin ALL 288 Layer 45 MTP experts in VRAM + RAM using FULL `Q2` (`~1.65 GiB`, 0% SSD, 0% 1-bit degradation!).
    pub mtp_all_ram: bool,
    /// Enable dynamic LFU/LRU `RamQ2` cache promotion & eviction with O(1) zero-copy swaps on `.flact2` (default `true`).
    pub dynamic_q2_cache: bool,
    /// Enable dynamic LFU/LRU `RamQ2Half` cache promotion & victim demotion during inference (default `true`).
    pub dynamic_q2_half_cache: bool,
    /// Enable dynamic LFU/LRU `RamSign1` cache promotion & eviction during inference (default `true`).
    pub dynamic_sign1_cache: bool,
    /// Explicitly allow `.flact1`-only primary cold NVMe reads (default `false`).
    /// Note: setting `max_ram_sign1_per_layer > 0` keeps primary cold NVMe on lossless `.flact2` (Q2)
    /// and registers `.flact1` as a secondary handle so sacred Rank #1/#2 upgrades stay exact Q2!
    pub use_flact1: bool,
    /// Optional Weight-Aware Adaptive-K cold-miss admission policy (`None` = disabled; always suspended on prefill chunks).
    pub adaptive_k: Option<AdaptiveKConfig>,
    /// Optional Rank-Aware & Token-Position-Aware Hybrid MoE policy protecting sacred Rank #1/#2 experts in Q2
    /// while serving warm tail ranks #3..#8 from `RamSign1` (`None` = legacy uniform policy).
    pub hybrid_rank_policy: Option<HybridRankPolicy>,
    /// Distribute total `RamQ2` and `RamSign1` slots across target MoE layers proportionally to per-layer
    /// routing entropy/counts when a hotmap is loaded (default `false`).
    pub proportional_ram: bool,
    /// Optional calibrated routing hotmap JSON (`{ "layers": { "3": [eid0, ...], ... }, "counts": ... }`).
    pub hotmap_path: Option<PathBuf>,
    /// Optional `--fast` NVMe cold-miss cap per MoE layer (`None` = strict 100% Top-8).
    pub max_ssd_misses_per_layer: Option<usize>,
    /// 2D-sparse active neuron count `keep_k` for `B=1` (`717` = 35% of 2048).
    pub keep_k_b1: usize,
    /// 2D-sparse active neuron count `keep_k` for `B>1`.
    pub keep_k_b4: usize,
    /// Optional reduced 2D-sparse active neuron count `keep_k` for non-sacred tail experts (`0` = same as `keep_k`).
    pub tail_keep_k: usize,
    /// Dynamic `|silu(gate)|` zero-skipping threshold for full-width (`keep_k >= 2048`) primary
    /// `Q2` experts (`0.0` = disabled, exact full width). Suspended during prompt prefill, MTP, and CAP B=1.
    pub gate_skip_eps: f32,
    /// Optional separate `|silu(gate)|` zero-skipping threshold for non-primary tail `Q2` experts
    /// (`0.0` = inherit `gate_skip_eps`).
    pub tail_gate_skip_eps: f32,
    /// Active routed experts per MoE layer during decode (`1..=8`, default `8` = `GLM5_TOP_K`).
    /// Prompt prefill chunks and Layer 45 MTP always run full Top-8.
    pub active_top_k: usize,
    /// Enable RTX 4060 CUDA execution when built with `flact_cuda`.
    pub use_cuda: bool,
    /// Upload `lm_head.weight` (`~322 MB` VRAM) onto RTX 4060 when `use_cuda` is enabled.
    pub use_gpu_lm_head: bool,
    /// Load Layer 45 Native MTP (`layer_45.flact_bb` + optional `layer_45.flact2`) when present.
    pub load_mtp: bool,
    /// Rank experts by trained router `e_score_correction_bias` when assigning RAM/VRAM tiers.
    pub rank_by_router_bias: bool,
    /// Final 4-stream `mHC` reduction after Layer 44 (`Mean` default).
    pub stream_reduce: MhcStreamReduce,
}

impl Default for ModelLoadConfig {
    fn default() -> Self {
        let cpu_threads = thread::available_parallelism()
            .map(|n| n.get().min(12))
            .unwrap_or(8);
        Self {
            max_ctx: 4096,
            cpu_threads,
            nvme_workers: 4,
            nvme_bounce_slots: 16,
            max_vram_q4_per_layer: 0,
            max_vram_q2_per_layer: 8,
            vram_q2_extra_slots: 0,
            prefetch_k: 0,
            max_ram_q2_per_layer: 74,
            pinned_ram_q2_per_layer: 24,
            max_ram_q2_half_per_layer: 0,
            q2_half_inter: 1024,
            max_ram_sign1_per_layer: 0,
            max_ram_experts_per_layer: 74,
            mtp_all_ram: true,
            dynamic_q2_cache: true,
            dynamic_q2_half_cache: true,
            dynamic_sign1_cache: true,
            use_flact1: false,
            adaptive_k: None,
            hybrid_rank_policy: None,
            proportional_ram: false,
            hotmap_path: None,
            max_ssd_misses_per_layer: None,
            keep_k_b1: DEFAULT_KEEP_K,
            keep_k_b4: DEFAULT_KEEP_K,
            tail_keep_k: 0,
            gate_skip_eps: 0.0,
            tail_gate_skip_eps: 0.0,
            active_top_k: GLM5_TOP_K,
            use_cuda: cfg!(flact_cuda),
            use_gpu_lm_head: cfg!(flact_cuda),
            load_mtp: true,
            rank_by_router_bias: true,
            stream_reduce: MhcStreamReduce::Mean,
        }
    }
}

impl ModelLoadConfig {
    /// Resolve effective `(ram_q2, ram_q2_half, ram_sign1)` per-layer caps while preserving
    /// backwards compatibility if a caller only mutated legacy `max_ram_experts_per_layer`.
    fn effective_ram_tier_caps(&self) -> (usize, usize, usize) {
        if self.max_ram_experts_per_layer != 74
            && self.max_ram_q2_per_layer == 74
            && self.max_ram_q2_half_per_layer == 0
            && self.max_ram_sign1_per_layer == 0
        {
            (self.max_ram_experts_per_layer, 0, 0)
        } else {
            (
                self.max_ram_q2_per_layer,
                self.max_ram_q2_half_per_layer,
                self.max_ram_sign1_per_layer,
            )
        }
    }
}

/// Compact GPU-friendly sampled logits (avoids downloading `2.5–5 MB` full vocab logits over PCIe!).
#[derive(Clone, Debug)]
pub enum SampledLogits {
    /// Deterministic greedy argmax + exact softmax confidence (`temperature <= 0.0`).
    Greedy { token_id: u32, confidence: f32 },
    /// Sparse Top-K (`<= 64`) `(token_id, logit)` pairs already adjusted for repetition penalty,
    /// sorted descending by logit.
    TopK(Vec<(u32, f32)>),
}

/// Output of one fast target forward pass (`B = 1..=8`) with on-GPU argmax/top-64 sampling.
#[derive(Clone, Debug)]
pub struct FastTargetOutput {
    pub hidden_states: Vec<Vec<f32>>,
    pub sampled: Vec<SampledLogits>,
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub ssd_misses: u64,
    pub ssd_dropped: u64,
    /// Bitmask of batch tokens `t in 0..batch` whose Rank #1 expert was dropped (or `renorm > 1.55`) on ANY layer.
    pub dropped_rank0_mask: u8,
}

/// Output of one fast Layer 45 MTP step with on-GPU argmax/top-64 sampling.
#[derive(Clone, Debug)]
pub struct FastMtpOutput {
    pub next_hidden: Vec<f32>,
    pub sampled: Option<SampledLogits>,
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub ssd_misses: u64,
}

/// Output of one target forward pass (`B = 1..=8`).
#[derive(Clone, Debug)]
pub struct TargetBatchOutput {
    /// Post-Layer-44 collapsed & final-normed hidden states `[batch][hidden]`.
    pub hidden_states: Vec<Vec<f32>>,
    /// Language-model logits `[batch][vocab]` (populated when `compute_logits` is true, or for the
    /// final token when `logits_last_only` is true).
    pub logits: Vec<Vec<f32>>,
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub ssd_misses: u64,
    pub ssd_dropped: u64,
    /// Bitmask of batch tokens `t in 0..batch` whose Rank #1 expert was dropped (or `renorm > 1.55`) on ANY layer.
    pub dropped_rank0_mask: u8,
}

/// Output of one Layer 45 Native MTP draft step.
#[derive(Clone, Debug)]
pub struct MtpStepOutput {
    /// Post-`shared_head.norm` Layer 45 hidden state `[hidden]` feeding the next iterative MTP step.
    pub next_hidden: Vec<f32>,
    /// Draft logits `[vocab]` (`None` when `compute_logits == false`, e.g. KV-only prefill).
    pub logits: Option<Vec<f32>>,
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub ssd_misses: u64,
}

impl SamplingConfig {
    /// Convert top-K (`<= 64`) `(token_id, logit)` pairs (already adjusted for repetition penalty,
    /// sorted descending by logit) into a normalized sparse probability distribution applying
    /// `temperature`, `top_k`, and nucleus `top_p`.
    pub fn topk_to_sparse_probs(&self, topk: &[(u32, f32)]) -> Vec<(u32, f32)> {
        if topk.is_empty() {
            return Vec::new();
        }
        if self.temperature <= 0.0 {
            return vec![(topk[0].0, 1.0)];
        }
        let k_lim = if self.top_k > 0 {
            self.top_k.min(topk.len())
        } else {
            topk.len()
        };
        let slice = &topk[..k_lim];
        let inv_t = 1.0 / (self.temperature as f64);
        let mut max_z = f64::NEG_INFINITY;
        for &(_, z) in slice {
            if z.is_finite() {
                let s = (z as f64) * inv_t;
                if s > max_z {
                    max_z = s;
                }
            }
        }
        if !max_z.is_finite() {
            return vec![(slice[0].0, 1.0)];
        }
        let mut probs: Vec<(u32, f64)> = Vec::with_capacity(k_lim);
        let mut sum = 0.0f64;
        for &(id, z) in slice {
            let e = if z.is_finite() {
                ((z as f64) * inv_t - max_z).exp()
            } else {
                0.0
            };
            probs.push((id, e));
            sum += e;
        }
        let inv_sum = 1.0 / sum.max(1e-30);
        for (_, p) in &mut probs {
            *p *= inv_sum;
        }
        if self.top_p > 0.0 && self.top_p < 1.0 {
            let mut cum = 0.0f64;
            let mut keep_n = 0usize;
            for &(_, p) in &probs {
                keep_n += 1;
                cum += p;
                if cum >= self.top_p as f64 {
                    break;
                }
            }
            probs.truncate(keep_n.max(1));
            let kept_sum: f64 = probs.iter().map(|&(_, p)| p).sum();
            let inv_k = 1.0 / kept_sum.max(1e-30);
            for (_, p) in &mut probs {
                *p *= inv_k;
            }
        }
        probs.into_iter().map(|(id, p)| (id, p as f32)).collect()
    }
}

/// Compute temperature-invariant (`T = 1.0`, no `top_p` truncation) `(top1_p, tok_p)` over
/// raw (post-repetition-penalty) top-K `(token_id, logit)` pairs for CAP `B=1` and
/// `mtp_chain_conf` gating.
fn raw_topk_conf_and_prob(pairs: &[(u32, f32)], tok: u32) -> (f32, f32) {
    if pairs.is_empty() {
        return (0.0, 0.0);
    }
    let mut max_z = f64::NEG_INFINITY;
    for &(_, z) in pairs {
        if z.is_finite() {
            let z64 = z as f64;
            if z64 > max_z {
                max_z = z64;
            }
        }
    }
    if !max_z.is_finite() {
        let tok_p = if pairs.first().map(|&(id, _)| id) == Some(tok) {
            1.0
        } else {
            0.0
        };
        return (1.0, tok_p);
    }
    let mut sum = 0.0f64;
    let mut tok_e = 0.0f64;
    for &(id, z) in pairs {
        if z.is_finite() {
            let e = ((z as f64) - max_z).exp();
            sum += e;
            if id == tok {
                tok_e = e;
            }
        }
    }
    let inv_sum = 1.0 / sum.max(1.0);
    let top1_p = inv_sum as f32;
    let tok_p = (tok_e * inv_sum) as f32;
    (top1_p, tok_p)
}

/// Compute temperature-invariant (`T = 1.0`, no `top_p` truncation) `(top1_p, tok_p)` over a
/// dense logit vector after applying `repetition_penalty` (matching GPU `flact_gpu_apply_rep_penalty`
/// + `flact_gpu_topk_f32` / `flact_gpu_argmax_conf_f32`).
fn raw_dense_conf_and_prob(
    raw_logits: &[f32],
    seen_tokens: &[u32],
    rep_penalty: f32,
    tok: u32,
) -> (f32, f32) {
    if raw_logits.is_empty() {
        return (0.0, 0.0);
    }
    let logits_cow: std::borrow::Cow<'_, [f32]> =
        if (rep_penalty - 1.0).abs() < 1e-6 || seen_tokens.is_empty() {
            std::borrow::Cow::Borrowed(raw_logits)
        } else {
            let mut v = raw_logits.to_vec();
            SamplingConfig::apply_repetition_penalty(&mut v, seen_tokens, rep_penalty);
            std::borrow::Cow::Owned(v)
        };
    let logits = logits_cow.as_ref();
    let mut max_z = f64::NEG_INFINITY;
    for &z in logits {
        if z.is_finite() {
            let z64 = z as f64;
            if z64 > max_z {
                max_z = z64;
            }
        }
    }
    if !max_z.is_finite() {
        let tok_p = if tok == 0 { 1.0 } else { 0.0 };
        return (1.0, tok_p);
    }
    let mut sum = 0.0f64;
    for &z in logits {
        if z.is_finite() {
            sum += ((z as f64) - max_z).exp();
        }
    }
    let inv_sum = 1.0 / sum.max(1.0);
    let top1_p = inv_sum as f32;
    let tok_p = logits
        .get(tok as usize)
        .filter(|v| v.is_finite())
        .map_or(0.0, |&v| (((v as f64) - max_z).exp() * inv_sum) as f32);
    (top1_p, tok_p)
}

/// Build a deduplicated, disjoint repetition-penalty plan `(common, row_extras)` for a
/// speculative verification batch of `batch` rows so every row `r in 0..batch` sees the exact
/// `SamplingConfig::REP_PENALTY_WINDOW` (64)-token sliding window of ordinary tokens
/// (`< BASE_VOCAB_SIZE`): `prefix_seen` followed by ordinary tokens in `extra_draft_tokens[..r]`.
#[cfg_attr(not(flact_cuda), allow(dead_code))]
fn build_sliding_rep_penalty_plan(
    prefix_seen: &[u32],
    extra_draft_tokens: &[u32],
    batch: usize,
) -> (Vec<u32>, Vec<Vec<u32>>) {
    if batch == 0 {
        return (Vec::new(), Vec::new());
    }
    let win = SamplingConfig::REP_PENALTY_WINDOW;
    let max_pen_id = BASE_VOCAB_SIZE as u32;

    let mut row_extra_toks: Vec<Vec<u32>> = Vec::with_capacity(batch);
    let mut acc_extra: Vec<u32> = Vec::new();
    for row in 0..batch {
        if row > 0 {
            if let Some(&dt) = extra_draft_tokens.get(row - 1) {
                if dt < max_pen_id {
                    acc_extra.push(dt);
                }
            }
        }
        row_extra_toks.push(acc_extra.clone());
    }
    let max_extra = row_extra_toks.last().map_or(0, Vec::len);

    let common_start = if batch <= 1 || max_extra == 0 {
        prefix_seen.len().saturating_sub(win)
    } else if prefix_seen.len() + max_extra <= win {
        0
    } else {
        prefix_seen.len().saturating_sub(win.saturating_sub(max_extra))
    };

    let mut common_set: HashSet<u32> = HashSet::with_capacity(win);
    let mut common: Vec<u32> = Vec::with_capacity(win);
    for &tok in &prefix_seen[common_start..] {
        if tok < max_pen_id && common_set.insert(tok) {
            common.push(tok);
        }
    }

    let mut row_extras: Vec<Vec<u32>> = Vec::with_capacity(batch);
    for extra_for_row in &row_extra_toks {
        let k_row = extra_for_row.len();
        let row_prefix_start = prefix_seen.len().saturating_sub(win.saturating_sub(k_row));
        let mut extras: Vec<u32> = Vec::new();
        let mut extra_set: HashSet<u32> = HashSet::new();

        if row_prefix_start < common_start {
            for &tok in &prefix_seen[row_prefix_start..common_start] {
                if tok < max_pen_id && !common_set.contains(&tok) && extra_set.insert(tok) {
                    extras.push(tok);
                }
            }
        }
        let extra_tail_start = k_row.saturating_sub(win);
        for &tok in &extra_for_row[extra_tail_start..] {
            if tok < max_pen_id && !common_set.contains(&tok) && extra_set.insert(tok) {
                extras.push(tok);
            }
        }
        row_extras.push(extras);
    }

    (common, row_extras)
}

fn sample_sparse_categorical(dist: &[(u32, f32)], rng: &mut Rng) -> u32 {
    if dist.is_empty() {
        return 0;
    }
    let u = next_uniform_f64(rng);
    let mut cum = 0.0f64;
    for &(id, p) in dist {
        cum += p as f64;
        if u < cum {
            return id;
        }
    }
    dist.last().map_or(0, |&(id, _)| id)
}

fn lossless_rejection_sample_sparse(
    draft_tokens: &[u32],
    draft_dists: &[Vec<(u32, f32)>],
    target_dists: &[Vec<(u32, f32)>],
    rng: &mut Rng,
) -> (usize, Vec<u32>, u32) {
    let k = draft_tokens.len();
    let lookup = |dist: &[(u32, f32)], tok: u32| -> f32 {
        dist.iter()
            .find(|&&(id, _)| id == tok)
            .map_or(0.0, |&(_, p)| p)
    };
    let mut emitted = Vec::with_capacity(k + 1);
    for i in 0..k {
        let d = draft_tokens[i];
        let p_d = lookup(&target_dists[i], d);
        let q_d = lookup(&draft_dists[i], d);
        let accept = if q_d <= 0.0 {
            false
        } else if p_d >= q_d {
            true
        } else {
            next_uniform_f64(rng) < (p_d / q_d) as f64
        };
        if accept {
            emitted.push(d);
        } else {
            let mut resid: Vec<(u32, f32)> = Vec::with_capacity(target_dists[i].len());
            let mut rsum = 0.0f64;
            for &(id, p) in &target_dists[i] {
                let r = (p - lookup(&draft_dists[i], id)).max(0.0);
                if r > 0.0 {
                    resid.push((id, r));
                    rsum += r as f64;
                }
            }
            let final_tok = if rsum > 1e-12 {
                let inv = (1.0 / rsum) as f32;
                for (_, r) in &mut resid {
                    *r *= inv;
                }
                sample_sparse_categorical(&resid, rng)
            } else {
                sample_sparse_categorical(&target_dists[i], rng)
            };
            emitted.push(final_tok);
            return (i, emitted, final_tok);
        }
    }
    let bonus = sample_sparse_categorical(&target_dists[k], rng);
    emitted.push(bonus);
    (k, emitted, bonus)
}

fn sample_single_logits_cpu(
    raw_logits: &[f32],
    sampling: &SamplingConfig,
    seen_tokens: &[u32],
) -> SampledLogits {
    let mut logits = raw_logits.to_vec();
    SamplingConfig::apply_repetition_penalty(&mut logits, seen_tokens, sampling.repetition_penalty);
    if sampling.temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        let confidence = if best_v.is_finite() {
            let mut sum_exp = 0.0f64;
            for &v in &logits {
                if v.is_finite() {
                    sum_exp += ((v - best_v) as f64).exp();
                }
            }
            (1.0 / sum_exp.max(1.0)) as f32
        } else {
            1.0
        };
        SampledLogits::Greedy {
            token_id: best_i as u32,
            confidence,
        }
    } else {
        let n = logits.len();
        let k = if sampling.top_k > 0 {
            sampling.top_k.min(64)
        } else {
            64
        }
        .min(n);
        let mut order: Vec<usize> = (0..n).collect();
        if k < n {
            order.select_nth_unstable_by(k, |&a, &b| {
                logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b))
            });
            order.truncate(k);
        }
        order.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
        SampledLogits::TopK(order.into_iter().map(|i| (i as u32, logits[i])).collect())
    }
}

fn sample_logits_vec_cpu(
    logits_vec: &[Vec<f32>],
    logits_mode: LogitsMode,
    token_ids: &[u32],
    sampling: &SamplingConfig,
    prefix_seen: &[u32],
) -> Vec<SampledLogits> {
    match logits_mode {
        LogitsMode::None => Vec::new(),
        LogitsMode::LastOnly => logits_vec
            .iter()
            .map(|l| sample_single_logits_cpu(l, sampling, prefix_seen))
            .collect(),
        LogitsMode::All => {
            let mut seen = prefix_seen.to_vec();
            let mut out = Vec::with_capacity(logits_vec.len());
            for (i, l) in logits_vec.iter().enumerate() {
                out.push(sample_single_logits_cpu(l, sampling, &seen));
                if i + 1 < token_ids.len() && (token_ids[i + 1] as usize) < BASE_VOCAB_SIZE {
                    seen.push(token_ids[i + 1]);
                }
            }
            out
        }
    }
}

struct CpuModelState {
    layers: Vec<CpuCompiledLayer>,
    mtp: Option<CpuMtpLayer>,
}

enum ModelBackend {
    Cpu(CpuModelState),
    #[cfg(flact_cuda)]
    Cuda(cuda_backend::CudaModelState),
}

/// Per-stage timing and MoE routing telemetry accumulated across a generation session.
#[derive(Clone, Debug, Default)]
pub struct RuntimeProfile {
    pub target_calls: u64,
    pub target_tokens: u64,
    pub gpu_bb_us: u64,
    pub wht_dma_us: u64,
    pub moe_wall_us: u64,
    pub moe_nvme_us: u64,
    pub moe_cpu_us: u64,
    pub lm_head_us: u64,
    pub commit_us: u64,
    pub mtp_calls: u64,
    pub mtp_us: u64,
    pub rank_weight_sum: [f64; GLM5_TOP_K],
    pub route_events: u64,
    pub expert_hits: Vec<[u32; GLM5_NUM_EXPERTS]>,
}

impl RuntimeProfile {
    /// Reset per-call timing counters (e.g. right after prefill finishes) while preserving
    /// accumulated routing hotmap & rank-weight statistics across the full session.
    pub fn reset_timing_only(&mut self) {
        self.target_calls = 0;
        self.target_tokens = 0;
        self.gpu_bb_us = 0;
        self.wht_dma_us = 0;
        self.moe_wall_us = 0;
        self.moe_nvme_us = 0;
        self.moe_cpu_us = 0;
        self.lm_head_us = 0;
        self.commit_us = 0;
        self.mtp_calls = 0;
        self.mtp_us = 0;
    }

    pub fn record_route(&mut self, slot: usize, route: &[(usize, f32)]) {
        if slot >= self.expert_hits.len() {
            self.expert_hits.resize(slot + 1, [0u32; GLM5_NUM_EXPERTS]);
        }
        let mut wts = [0.0f32; GLM5_TOP_K];
        for (i, &(eid, w)) in route.iter().take(GLM5_TOP_K).enumerate() {
            if eid < GLM5_NUM_EXPERTS {
                self.expert_hits[slot][eid] = self.expert_hits[slot][eid].saturating_add(1);
            }
            wts[i] = w;
        }
        wts.sort_by(|a, b| b.total_cmp(a));
        let sum: f32 = wts.iter().sum();
        if sum > 1e-12 {
            for k in 0..GLM5_TOP_K {
                self.rank_weight_sum[k] += (wts[k] / sum) as f64;
            }
            self.route_events += 1;
        }
    }

    /// Save observed per-layer routing rankings AND hit counts to calibrated hotmap JSON:
    /// `{ "layers": { "3": [eid0, eid1, ...], ... }, "counts": { "3": [c0, c1, ...], ... } }`.
    pub fn save_hotmap_json(
        &self,
        path: &Path,
        moe_layer_indices: &[usize],
    ) -> Result<(), String> {
        let mut entries: Vec<(usize, Vec<usize>, Vec<u32>)> = Vec::new();
        for (slot, &layer_idx) in moe_layer_indices.iter().enumerate() {
            if let Some(counts) = self.expert_hits.get(slot) {
                let mut ids: Vec<(u32, usize)> = counts
                    .iter()
                    .enumerate()
                    .filter(|&(_, &c)| c > 0)
                    .map(|(eid, &c)| (c, eid))
                    .collect();
                if ids.is_empty() {
                    continue;
                }
                ids.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let ranked: Vec<usize> = ids.iter().map(|&(_, eid)| eid).collect();
                let cnts: Vec<u32> = ids.iter().map(|&(c, _)| c).collect();
                entries.push((layer_idx, ranked, cnts));
            }
        }
        let mut out = String::from("{\n  \"layers\": {\n");
        for (idx, (layer_idx, ranked, _)) in entries.iter().enumerate() {
            let comma = if idx + 1 < entries.len() { "," } else { "" };
            let nums: Vec<String> = ranked.iter().map(usize::to_string).collect();
            out.push_str(&format!(
                "    \"{layer_idx}\": [{}]{comma}\n",
                nums.join(", ")
            ));
        }
        out.push_str("  },\n  \"counts\": {\n");
        for (idx, (layer_idx, _, cnts)) in entries.iter().enumerate() {
            let comma = if idx + 1 < entries.len() { "," } else { "" };
            let nums: Vec<String> = cnts.iter().map(u32::to_string).collect();
            out.push_str(&format!(
                "    \"{layer_idx}\": [{}]{comma}\n",
                nums.join(", ")
            ));
        }
        out.push_str("  }\n}\n");
        fs::write(path, out).map_err(|e| format!("write hotmap {:?}: {e}", path))
    }

    pub fn summary_lines(&self) -> String {
        let tc = self.target_calls.max(1) as f64;
        let mc = self.mtp_calls.max(1) as f64;
        let mut out = format!(
            "  [Profile] target_calls={} (tot_tok={}) | avg/call: gpu_bb={:.1}ms wht_dma={:.1}ms moe={:.1}ms (nvme={:.1}ms cpu={:.1}ms) lm_head={:.1}ms commit={:.1}ms | mtp={} ({:.1}ms/call)",
            self.target_calls,
            self.target_tokens,
            self.gpu_bb_us as f64 / tc / 1000.0,
            self.wht_dma_us as f64 / tc / 1000.0,
            self.moe_wall_us as f64 / tc / 1000.0,
            self.moe_nvme_us as f64 / tc / 1000.0,
            self.moe_cpu_us as f64 / tc / 1000.0,
            self.lm_head_us as f64 / tc / 1000.0,
            self.commit_us as f64 / tc / 1000.0,
            self.mtp_calls,
            self.mtp_us as f64 / mc / 1000.0,
        );
        if self.route_events > 0 {
            let re = self.route_events as f64;
            let ranks: Vec<String> = (0..GLM5_TOP_K)
                .map(|k| format!("{:.1}%", self.rank_weight_sum[k] / re * 100.0))
                .collect();
            let mut avg_uniq = 0.0f64;
            let mut cov64 = 0.0f64;
            let mut cov128 = 0.0f64;
            let mut cov192 = 0.0f64;
            let mut n_slots = 0usize;
            for counts in &self.expert_hits {
                let tot: u64 = counts.iter().map(|&c| c as u64).sum();
                if tot == 0 {
                    continue;
                }
                n_slots += 1;
                avg_uniq += counts.iter().filter(|&&c| c > 0).count() as f64;
                let mut sorted = *counts;
                sorted.sort_unstable_by(|a, b| b.cmp(a));
                let s64: u64 = sorted[..64].iter().map(|&c| c as u64).sum();
                let s128: u64 = sorted[..128].iter().map(|&c| c as u64).sum();
                let s192: u64 = sorted[..192].iter().map(|&c| c as u64).sum();
                cov64 += s64 as f64 / tot as f64;
                cov128 += s128 as f64 / tot as f64;
                cov192 += s192 as f64 / tot as f64;
            }
            if n_slots > 0 {
                let ns = n_slots as f64;
                out.push_str(&format!(
                    "\n  [Routing] rank_wts=[{}] | avg_unique={:.1}/288 | top64={:.1}% top128={:.1}% top192={:.1}%",
                    ranks.join(", "),
                    avg_uniq / ns,
                    cov64 / ns * 100.0,
                    cov128 / ns * 100.0,
                    cov192 / ns * 100.0,
                ));
            }
        }
        out
    }
}

/// Complete 45-Layer + Layer 45 MTP `GLM-5.3-Flash` runtime model.
pub struct Glm5FullModel {
    embed_head: EmbedHeadStore,
    inventory: CompiledModelInventory,
    config: ModelLoadConfig,
    backend: ModelBackend,
    dispatcher: Option<TierDispatcher>,
    moe_layer_indices: Vec<usize>,
    expert_cache_map: ExpertCacheMap,
    committed_len: usize,
    pending_verify_base: Option<usize>,
    in_prefill: bool,
    profile: RuntimeProfile,
}

impl Glm5FullModel {
    /// Load the complete 45-layer (`L0..L44`) + optional Layer 45 MTP compiled model from `compiled_dir`.
    pub fn load(compiled_dir: &Path, config: ModelLoadConfig) -> Result<Self, String> {
        let inv = CompiledModelInventory::scan(compiled_dir);
        if !inv.full_45l_ready {
            return Err(format!(
                "compiled directory {:?} is not ready for full 45L generation ({}); missing: {:?}",
                compiled_dir,
                inv.summary_line(),
                inv.missing_units()
            ));
        }
        let target_layers: Vec<usize> = (0..GLM5_NUM_LAYERS).collect();
        let load_mtp = config.load_mtp && inv.mtp_layer.bb_present;
        Self::load_subset(compiled_dir, &target_layers, load_mtp, config)
    }

    /// Load an arbitrary subset of compiled target layers (plus optional Layer 45 MTP) from `compiled_dir`.
    pub fn load_subset(
        compiled_dir: &Path,
        target_layers: &[usize],
        load_mtp: bool,
        config: ModelLoadConfig,
    ) -> Result<Self, String> {
        let inventory = CompiledModelInventory::scan(compiled_dir);
        let use_gpu = cfg!(flact_cuda) && config.use_cuda;
        let embed_head = EmbedHeadStore::load_with_options(
            compiled_dir,
            use_gpu && config.use_gpu_lm_head,
            config.cpu_threads,
        )?;

        let hotmap_data = match config.hotmap_path {
            Some(ref p) => Some(load_hotmap_data(p)?),
            None => None,
        };
        let hotmap = hotmap_data.as_ref().map(|d| &d.layers);

        // Determine which loaded layers are MoE and assign contiguous TierDispatcher slot IDs.
        let mut moe_layer_indices: Vec<usize> = Vec::new();
        let mut target_moe_slots: Vec<Option<usize>> = Vec::with_capacity(target_layers.len());
        for &l in target_layers {
            let bb = FlactBackbone::open(&compiled_dir.join(format!("layer_{l}.flact_bb")))?;
            if matches!(bb.header.layer_kind, BbLayerKind::MoeMla | BbLayerKind::MoeKda) {
                let slot = moe_layer_indices.len();
                moe_layer_indices.push(l);
                target_moe_slots.push(Some(slot));
            } else {
                target_moe_slots.push(None);
            }
        }
        let mtp_has_v2 = load_mtp
            && compiled_dir
                .join(format!("layer_{GLM5_MTP_LAYER}.flact2"))
                .exists();
        let mtp_moe_slot = if mtp_has_v2 {
            let slot = moe_layer_indices.len();
            moe_layer_indices.push(GLM5_MTP_LAYER);
            Some(slot)
        } else {
            None
        };

        // Mount Hybrid VRAM (Q4+Q2) + RAM (Q2+Q2Half+Sign1) + NVMe O_DIRECT (.flact1/.flact2) across all MoE slots!
        let n_moe = moe_layer_indices.len();
        let mut vram_q4_ids_per_slot: Vec<Vec<usize>> = vec![Vec::new(); n_moe];
        let mut order_per_slot: Vec<Vec<usize>> = Vec::with_capacity(n_moe);
        let mut expert_cache_map = ExpertCacheMap::new(GLM5_NUM_LAYERS);

        // Pass 0 (Metadata): Build expert priority order per MoE slot (hotmap -> router bias -> ascending)
        // and select optional Tier-1a `VramQ4` IDs BEFORE GPU Pass 1 loads & drops `.flact_bb` page cache!
        for (slot, &l) in moe_layer_indices.iter().enumerate() {
            let mut bias_order: Vec<usize> = (0..GLM5_NUM_EXPERTS).collect();
            if config.rank_by_router_bias {
                let bb = FlactBackbone::open(&compiled_dir.join(format!("layer_{l}.flact_bb")))?;
                if let Ok((_, rb)) = bb.read_f32("mlp.gate.e_score_correction_bias") {
                    bias_order
                        .sort_by(|&a, &b| rb[b].total_cmp(&rb[a]).then_with(|| a.cmp(&b)));
                }
            }
            let order: Vec<usize> = if let Some(hm_list) = hotmap.as_ref().and_then(|m| m.get(&l)) {
                let mut seen = [false; GLM5_NUM_EXPERTS];
                let mut merged = Vec::with_capacity(GLM5_NUM_EXPERTS);
                for &eid in hm_list {
                    if eid < GLM5_NUM_EXPERTS && !seen[eid] {
                        seen[eid] = true;
                        merged.push(eid);
                    }
                }
                for &eid in &bias_order {
                    if !seen[eid] {
                        seen[eid] = true;
                        merged.push(eid);
                    }
                }
                merged
            } else {
                bias_order
            };

            let is_mtp_slot = l == GLM5_MTP_LAYER;
            // When Layer 45 MTP has all 288 experts in RAM (`mtp_all_ram == true`), keep its VRAM
            // expert budget at 0 (~48 MiB freed VRAM), paying for native BF16 `eh_proj.weight`
            // (`+49.8 MiB`) with ~0 net VRAM delta on 8 GB RTX 4060!
            let layer_vram_q4_cap = if is_mtp_slot && config.mtp_all_ram {
                0
            } else {
                config.max_vram_q4_per_layer
            };
            if use_gpu && layer_vram_q4_cap > 0 {
                let q4_path = compiled_dir.join(format!("layer_{l}_coding_q4.flact4"));
                if q4_path.exists() {
                    let q4 = FlactLayerQ4::open(&q4_path)?;
                    for &eid in &order {
                        if vram_q4_ids_per_slot[slot].len() >= layer_vram_q4_cap {
                            break;
                        }
                        if q4.expert_q4(eid).is_some() {
                            vram_q4_ids_per_slot[slot].push(eid);
                        }
                    }
                }
            }
            order_per_slot.push(order);
        }

        // Load GPU/CPU backend FIRST (2-pass CUDA load: Pass 1 backbones + scratch -> drop(d_bf16_scratch)
        // -> cudaMemGetInfo auto-pack -> Pass 2 single contiguous `vram_q2_slab`) so joint `VRAM -> RAM`
        // water-filling sees the exact per-layer `VramQ4 + VramQ2` boundaries!
        let (backend, vram_q2_ids_per_slot) = if use_gpu {
            #[cfg(flact_cuda)]
            {
                // Pass 1: Load all backbones + optional MTP WITHOUT allocating `VramQ2` yet.
                let mut d_bf16_scratch = cuda_backend::DevBuf::<u16>::alloc(1)?;
                let mut layers = Vec::with_capacity(target_layers.len());
                for (&l, &mslot) in target_layers.iter().zip(target_moe_slots.iter()) {
                    cool_nvme_if_hot();
                    let vq4: &[usize] = mslot
                        .map(|s| vram_q4_ids_per_slot[s].as_slice())
                        .unwrap_or(&[]);
                    layers.push(cuda_backend::GpuCompiledLayer::load(
                        compiled_dir,
                        l,
                        mslot,
                        config.max_ctx,
                        vq4,
                        &mut d_bf16_scratch,
                    )?);
                }
                let mut mtp = if load_mtp {
                    let vq4: &[usize] = mtp_moe_slot
                        .map(|s| vram_q4_ids_per_slot[s].as_slice())
                        .unwrap_or(&[]);
                    Some(cuda_backend::GpuMtpLayer::load(
                        compiled_dir,
                        mtp_moe_slot,
                        config.max_ctx,
                        vq4,
                        &mut d_bf16_scratch,
                    )?)
                } else {
                    None
                };
                // Sync stream 0 and DROP temporary BF16 quantization scratch (`-32 MiB`) BEFORE
                // querying real free VRAM and allocating `vram_q2_slab`!
                cuda_backend::CudaModelState::sync()?;
                drop(d_bf16_scratch);
                let d_final_norm_w =
                    cuda_backend::DevBuf::upload(embed_head.final_norm_weight())?;
                let scratch = cuda_backend::GpuScratch::new(config.max_ctx)?;

                let (free_bytes, total_bytes) = cuda_backend::mem_get_info()?;
                println!(
                    "  [VRAM] After backbone+scratch: free={:.1} MiB / total={:.1} MiB",
                    free_bytes as f64 / (1024.0 * 1024.0),
                    total_bytes as f64 / (1024.0 * 1024.0),
                );

                // Plan per-slot `VramQ2` counts from real free VRAM (`280 MiB` headroom safety margin!)
                let max_fit_q2 = compute_max_fit_vram_q2(free_bytes, VRAM_HEADROOM_BYTES);
                let vram_q4_counts: Vec<usize> =
                    vram_q4_ids_per_slot.iter().map(Vec::len).collect();
                let slot_q2_caps = plan_vram_q2_per_slot(
                    &moe_layer_indices,
                    &vram_q4_counts,
                    config.max_vram_q2_per_layer,
                    config.vram_q2_extra_slots,
                    config.mtp_all_ram,
                    max_fit_q2,
                    hotmap_data.as_ref(),
                );
                let mut vq2_per_slot: Vec<Vec<usize>> = vec![Vec::new(); n_moe];
                for slot in 0..n_moe {
                    let cap = slot_q2_caps[slot];
                    if cap == 0 {
                        continue;
                    }
                    vq2_per_slot[slot].reserve(cap);
                    for &eid in &order_per_slot[slot] {
                        if vq2_per_slot[slot].len() >= cap {
                            break;
                        }
                        if vram_q4_ids_per_slot[slot].contains(&eid) {
                            continue;
                        }
                        vq2_per_slot[slot].push(eid);
                    }
                }

                // Pass 2: Allocate ONE single contiguous `vram_q2_slab` and upload all selected
                // `VramQ2` experts at exact `global_slot * BASE2_EXPERT_BYTES` offsets!
                let total_q2_slots: usize = vq2_per_slot.iter().map(Vec::len).sum();
                let vram_q2_slab = if total_q2_slots > 0 {
                    let slab =
                        cuda_backend::DevBuf::<u8>::alloc(total_q2_slots * BASE2_EXPERT_BYTES)?;
                    let mut global_slot = 0usize;
                    let mut tmp_b2: Vec<u8> = Vec::new();
                    for (gl, &mslot) in layers.iter_mut().zip(target_moe_slots.iter()) {
                        if let Some(s) = mslot {
                            if !vq2_per_slot[s].is_empty() {
                                gl.upload_vram_q2_into_slab(
                                    compiled_dir,
                                    &vq2_per_slot[s],
                                    &slab,
                                    &mut global_slot,
                                    &mut tmp_b2,
                                )?;
                            }
                        }
                    }
                    if let (Some(ref mut mtp_layer), Some(s)) = (&mut mtp, mtp_moe_slot) {
                        if !vq2_per_slot[s].is_empty() {
                            mtp_layer.upload_vram_q2_into_slab(
                                compiled_dir,
                                &vq2_per_slot[s],
                                &slab,
                                &mut global_slot,
                                &mut tmp_b2,
                            )?;
                        }
                    }
                    Some(slab)
                } else {
                    None
                };
                cuda_backend::CudaModelState::sync()?;
                let (free_after, _) = cuda_backend::mem_get_info()?;
                println!(
                    "  [VRAM] Loaded {} VramQ2 experts in 1 contiguous slab ({:.1} MiB) | free={:.1} MiB",
                    total_q2_slots,
                    (total_q2_slots * BASE2_EXPERT_BYTES) as f64 / (1024.0 * 1024.0),
                    free_after as f64 / (1024.0 * 1024.0),
                );

                (
                    ModelBackend::Cuda(cuda_backend::CudaModelState {
                        scratch,
                        layers,
                        mtp,
                        d_final_norm_w,
                        vram_q2_slab,
                    }),
                    vq2_per_slot,
                )
            }
            #[cfg(not(flact_cuda))]
            {
                unreachable!()
            }
        } else {
            let mut layers = Vec::with_capacity(target_layers.len());
            for (&l, &mslot) in target_layers.iter().zip(target_moe_slots.iter()) {
                layers.push(CpuCompiledLayer::load(compiled_dir, l, mslot)?);
            }
            let mtp = if load_mtp {
                Some(CpuMtpLayer::load(compiled_dir, mtp_moe_slot)?)
            } else {
                None
            };
            (
                ModelBackend::Cpu(CpuModelState { layers, mtp }),
                vec![Vec::new(); n_moe],
            )
        };

        struct SlotLoadPlan {
            layer_idx: usize,
            is_mtp_slot: bool,
            v2_path: PathBuf,
            v1_path: Option<PathBuf>,
            q4_path: Option<PathBuf>,
            v2_hdr: LayerHeaderV2,
            v1_hdr: Option<LayerHeaderV1>,
            ram_q4_ids: Vec<usize>,
            ram_q2_ids: Vec<usize>,
            pinned_q2_mask: [bool; GLM5_NUM_EXPERTS],
            q2_seed_hits: [u8; GLM5_NUM_EXPERTS],
            ram_q2_half_ids: Vec<usize>,
            q2_half_pool_cap: usize,
            q2_half_seed_hits: [u8; GLM5_NUM_EXPERTS],
            ram_sign1_ids: Vec<usize>,
            sign1_pool_cap: usize,
        }

        struct SlotLoadedData {
            ram_q4: Vec<(usize, Arc<CpuQ4Expert>)>,
            ram_q2: Vec<(usize, OwnedBase2Expert)>,
            ram_q2_half_slots: Vec<(usize, u32)>,
            ram_sign1: Vec<(usize, OwnedSign1Expert)>,
        }

        let (eff_ram_q2, eff_ram_q2_half, eff_ram_sign1) = config.effective_ram_tier_caps();
        // CRITICAL: Only force `.flact1`-only primary NVMe when `config.use_flact1` is explicitly set!
        // When `eff_ram_sign1 > 0` or `eff_ram_q2_half > 0`, primary NVMe MUST stay on lossless `.flact2`
        // so sacred Rank #1/#2 upgrades and dynamic Q2/Q2Half promotions stay full 2-bit Q2, while
        // `.flact1` is registered as a secondary handle for optional fast tail reads!
        let want_flact1_cold = config.use_flact1;

        // Joint `VRAM -> RAM` skew-proportional water-filling across target MoE layers (`L3..L44`)
        // using each layer's true finalized `VramQ4 + VramQ2` counts!
        let mut target_moe_layers: Vec<usize> = Vec::with_capacity(n_moe);
        let mut target_vram_counts: Vec<usize> = Vec::with_capacity(n_moe);
        for (slot, &l) in moe_layer_indices.iter().enumerate() {
            if l != GLM5_MTP_LAYER {
                target_moe_layers.push(l);
                target_vram_counts
                    .push(vram_q4_ids_per_slot[slot].len() + vram_q2_ids_per_slot[slot].len());
            }
        }
        let prop_ram_caps: Option<BTreeMap<usize, (usize, usize, usize)>> =
            if config.proportional_ram {
                hotmap_data.as_ref().map(|hd| {
                    let (q2_vec, q2h_vec, s1_vec) = allocate_proportional_ram_caps(
                        &target_moe_layers,
                        &target_vram_counts,
                        eff_ram_q2,
                        eff_ram_q2_half,
                        eff_ram_sign1,
                        hd,
                    );
                    let mut map = BTreeMap::new();
                    for (i, &l) in target_moe_layers.iter().enumerate() {
                        map.insert(l, (q2_vec[i], q2h_vec[i], s1_vec[i]));
                    }
                    map
                })
            } else {
                None
            };

        let dispatcher = if n_moe > 0 {
            let mut residency =
                ModelResidency::new_uniform(n_moe, GLM5_NUM_EXPERTS, ExpertTier::SsdQ2);
            let mut ram_store = CpuRamExpertStore::new(n_moe, GLM5_NUM_EXPERTS);

            let all_have_flact1 = want_flact1_cold
                && moe_layer_indices
                    .iter()
                    .all(|&l| compiled_dir.join(format!("layer_{l}.flact1")).exists());
            let mut nvme_reader = if all_have_flact1 {
                NvmeColdReader::new_sign1(
                    config.nvme_workers.max(1),
                    config.nvme_bounce_slots.max(4),
                )?
            } else {
                NvmeColdReader::new(
                    config.nvme_workers.max(1),
                    config.nvme_bounce_slots.max(4),
                )?
            };

            let mut plans: Vec<SlotLoadPlan> = Vec::with_capacity(n_moe);

            for (slot, &l) in moe_layer_indices.iter().enumerate() {
                let v2_path = compiled_dir.join(format!("layer_{l}.flact2"));
                let v1_path = compiled_dir.join(format!("layer_{l}.flact1"));
                let q4_path = compiled_dir.join(format!("layer_{l}_coding_q4.flact4"));

                let v2_hdr = {
                    let mut f = fs::File::open(&v2_path)
                        .map_err(|e| format!("open {:?}: {e}", v2_path))?;
                    let mut hb = [0u8; HEADER_V2_SIZE];
                    f.read_exact(&mut hb)
                        .map_err(|e| format!("read header {:?}: {e}", v2_path))?;
                    LayerHeaderV2::from_bytes(&hb)?
                };

                let (v1_path_opt, v1_hdr_opt) = if all_have_flact1 && v1_path.exists() {
                    let v1_hdr = nvme_reader.register_layer_sign1_file(slot, &v1_path)?;
                    (Some(v1_path), Some(v1_hdr))
                } else {
                    let _ = nvme_reader.register_layer_file(slot, &v2_path)?;
                    // Register optional secondary `.flact1` handle (for fast non-sacred tail NVMe reads)
                    // AND allow zero-extraction static `RamSign1` loading when `.flact1` is present!
                    if v1_path.exists() {
                        let v1_hdr = nvme_reader.register_secondary_sign1_file(slot, &v1_path)?;
                        (Some(v1_path), Some(v1_hdr))
                    } else {
                        (None, None)
                    }
                };

                let order = &order_per_slot[slot];
                let is_mtp_slot = l == GLM5_MTP_LAYER;
                let mut assigned = [false; GLM5_NUM_EXPERTS];

                // Record already-loaded Tier-1a VRAM Q4 & Tier-1b VRAM Q2 in `residency` + `expert_cache_map`
                for (vslot, &eid) in vram_q4_ids_per_slot[slot].iter().enumerate() {
                    assigned[eid] = true;
                    residency.set_tier(slot, eid, ExpertTier::VramQ4, vslot as u32);
                    if l < GLM5_NUM_LAYERS {
                        expert_cache_map.mark_cached(l, eid);
                    }
                }
                for (vslot, &eid) in vram_q2_ids_per_slot[slot].iter().enumerate() {
                    assigned[eid] = true;
                    residency.set_tier(slot, eid, ExpertTier::VramQ2, vslot as u32);
                    if l < GLM5_NUM_LAYERS {
                        expert_cache_map.mark_cached(l, eid);
                    }
                }

                // Tier 2a: RAM Q4 (CPU-only mode if .flact4 exists) + RAM Q2
                // CRITICAL (Bug #4 fix): Always keep Layer 45 MTP in FULL `Q2` RAM when `mtp_all_ram`
                // is enabled (never silently downgrade Layer 45 MTP to Q2Half or 1-bit Sign1!).
                let (layer_ram_q2, layer_ram_q2_half, layer_ram_s1) = prop_ram_caps
                    .as_ref()
                    .and_then(|m| m.get(&l).copied())
                    .unwrap_or((eff_ram_q2, eff_ram_q2_half, eff_ram_sign1));
                let mtp_full_q2 = is_mtp_slot && config.mtp_all_ram;
                let target_ram_q2 = if mtp_full_q2 {
                    GLM5_NUM_EXPERTS
                } else {
                    layer_ram_q2
                };
                let mut ram_q4_ids = Vec::new();
                let mut ram_q2_ids = Vec::with_capacity(target_ram_q2.min(GLM5_NUM_EXPERTS));
                let mut pinned_q2_mask = [false; GLM5_NUM_EXPERTS];
                let mut q2_seed_hits = [1u8; GLM5_NUM_EXPERTS];
                if !use_gpu && q4_path.exists() {
                    let q4 = FlactLayerQ4::open(&q4_path)?;
                    for &eid in order {
                        if ram_q4_ids.len() >= target_ram_q2 {
                            break;
                        }
                        if !assigned[eid] && q4.expert_q4(eid).is_some() {
                            ram_q4_ids.push(eid);
                            assigned[eid] = true;
                        }
                    }
                }
                // Smooth proportional pinning (eliminates discontinuous cliff at `target_ram_q2 == pinned`!):
                // always reserves at least `max(25%, 16)` dynamic LFU headroom per layer.
                let pin_limit = if is_mtp_slot || !config.dynamic_q2_cache || all_have_flact1 {
                    GLM5_NUM_EXPERTS
                } else {
                    let min_dyn = (target_ram_q2 / 4).max(16).min(target_ram_q2);
                    config
                        .pinned_ram_q2_per_layer
                        .min(target_ram_q2.saturating_sub(min_dyn))
                };
                for &eid in order {
                    if ram_q4_ids.len() + ram_q2_ids.len() >= target_ram_q2 {
                        break;
                    }
                    if assigned[eid] {
                        continue;
                    }
                    if ram_q2_ids.len() < pin_limit {
                        pinned_q2_mask[eid] = true;
                    }
                    ram_q2_ids.push(eid);
                    assigned[eid] = true;
                }
                // Compute tiered dynamic RamQ2 `seed_hits` in hotmap priority order BEFORE sorting
                // `ram_q2_ids` by expert ID for sequential NVMe pread locality:
                // top third -> 3, mid third -> 2, bottom third -> 1.
                let n_pinned_q2 = pin_limit.min(ram_q2_ids.len());
                let dyn_q2_slice = &ram_q2_ids[n_pinned_q2..];
                let n_dyn_q2 = dyn_q2_slice.len();
                for (dyn_rank, &eid) in dyn_q2_slice.iter().enumerate() {
                    q2_seed_hits[eid] = tiered_dynamic_q2_seed_hits(dyn_rank, n_dyn_q2);
                }

                // Tier 2b: RAM Q2Half (`layer_ram_q2_half` per layer; 0 for full-Q2 MTP)
                let target_q2_half = if is_mtp_slot && mtp_full_q2 {
                    0
                } else {
                    layer_ram_q2_half
                };
                let mut ram_q2_half_ids =
                    Vec::with_capacity(target_q2_half.min(GLM5_NUM_EXPERTS));
                let mut q2_half_seed_hits = [1u8; GLM5_NUM_EXPERTS];
                for &eid in order {
                    if ram_q2_half_ids.len() >= target_q2_half {
                        break;
                    }
                    if assigned[eid] {
                        continue;
                    }
                    ram_q2_half_ids.push(eid);
                    assigned[eid] = true;
                }
                let q2_half_pool_cap = ram_q2_half_ids.len();
                // Compute tiered dynamic RamQ2Half `seed_hits` in hotmap priority order BEFORE sorting
                // `ram_q2_half_ids` by expert ID for sequential NVMe pread locality:
                // upper half -> 2, lower half -> 1.
                for (rank, &eid) in ram_q2_half_ids.iter().enumerate() {
                    q2_half_seed_hits[eid] =
                        tiered_dynamic_q2_half_seed_hits(rank, q2_half_pool_cap);
                }

                // Tier 2c: RAM Sign1 (`layer_ram_s1` per layer; 0 for full-Q2 MTP)
                let target_sign1 = if is_mtp_slot && mtp_full_q2 {
                    0
                } else {
                    layer_ram_s1
                };
                let mut ram_sign1_ids = Vec::with_capacity(target_sign1.min(GLM5_NUM_EXPERTS));
                for &eid in order {
                    if ram_sign1_ids.len() >= target_sign1 {
                        break;
                    }
                    if assigned[eid] {
                        continue;
                    }
                    ram_sign1_ids.push(eid);
                    assigned[eid] = true;
                }

                let sign1_pool_cap = ram_sign1_ids.len();

                // Sort I/O lists ascending by expert ID for sequential NVMe pread locality!
                ram_q2_ids.sort_unstable();
                ram_q2_half_ids.sort_unstable();
                ram_sign1_ids.sort_unstable();

                plans.push(SlotLoadPlan {
                    layer_idx: l,
                    is_mtp_slot,
                    v2_path,
                    v1_path: v1_path_opt,
                    q4_path: if ram_q4_ids.is_empty() {
                        None
                    } else {
                        Some(q4_path)
                    },
                    v2_hdr,
                    v1_hdr: v1_hdr_opt,
                    ram_q4_ids,
                    ram_q2_ids,
                    pinned_q2_mask,
                    q2_seed_hits,
                    ram_q2_half_ids,
                    q2_half_pool_cap,
                    q2_half_seed_hits,
                    ram_sign1_ids,
                    sign1_pool_cap,
                });
            }

            // Pre-initialize per-layer `RamQ2Half` pools (`pinned = 0` so all slots participate in
            // dynamic LFU + victim demotion) before parallel I/O workers seed them directly from `.flact2`.
            let half_inter = config.q2_half_inter.clamp(256, GLM5_MOE_INTER) & !7;
            for (slot, plan) in plans.iter().enumerate() {
                if plan.q2_half_pool_cap > 0 {
                    ram_store.init_q2_half_pool(
                        slot,
                        plan.q2_half_pool_cap,
                        0,
                        half_inter,
                        GLM5_NUM_EXPERTS,
                    );
                }
            }

            // Thermal-safe startup I/O: cap to 2 threads (instead of 4–6 blasting 23 GiB at 4.5 GB/s
            // into the 100°C PM9C1a thermal-throttle cliff!), drop page cache per layer via
            // `POSIX_FADV_DONTNEED`, and pause briefly between layers if NVMe Sensor 1 >= 86°C.
            let n_io_threads = config.cpu_threads.clamp(1, 2).min(n_moe.max(1));
            let next_slot = AtomicUsize::new(0);
            let loaded_slots: Vec<Mutex<Option<SlotLoadedData>>> =
                (0..n_moe).map(|_| Mutex::new(None)).collect();
            let first_err: Mutex<Option<String>> = Mutex::new(None);
            let ram_store_ref = &ram_store;

            thread::scope(|scope| {
                for _ in 0..n_io_threads {
                    scope.spawn(|| {
                        let mut tmp_b2: Vec<u8> = Vec::new();
                        loop {
                            if first_err.lock().unwrap().is_some() {
                                return;
                            }
                            let slot = next_slot.fetch_add(1, Ordering::Relaxed);
                            if slot >= n_moe {
                                return;
                            }
                            if slot > 0 {
                                cool_nvme_if_hot();
                            }
                            let plan = &plans[slot];
                            let res: Result<SlotLoadedData, String> = (|| {
                                let mut ram_q4 = Vec::with_capacity(plan.ram_q4_ids.len());
                                if let Some(ref q4p) = plan.q4_path {
                                    {
                                        let q4 = FlactLayerQ4::open(q4p)?;
                                        for &eid in &plan.ram_q4_ids {
                                            if let Some(view) = q4.expert_q4(eid) {
                                                ram_q4.push((
                                                    eid,
                                                    Arc::new(CpuQ4Expert::from_blob(view.base)?),
                                                ));
                                            }
                                        }
                                    }
                                    fadvise_dontneed_path(q4p);
                                }

                                let hidden = plan.v2_hdr.hidden_size as usize;
                                let inter = plan.v2_hdr.moe_inter as usize;
                                let hdr_bytes = align4096_usize(inter * 16);
                                let b2_off = plan.v2_hdr.base2_off;
                                let b2_stride = plan.v2_hdr.base2_stride as usize;

                                let need_v2_file = !plan.ram_q2_ids.is_empty()
                                    || !plan.ram_q2_half_ids.is_empty()
                                    || (plan.v1_path.is_none() && !plan.ram_sign1_ids.is_empty());
                                let v2_file = if need_v2_file {
                                    if tmp_b2.len() < b2_stride {
                                        tmp_b2.resize(b2_stride, 0u8);
                                    }
                                    Some(
                                        fs::File::open(&plan.v2_path)
                                            .map_err(|e| format!("open {:?}: {e}", plan.v2_path))?,
                                    )
                                } else {
                                    None
                                };

                                // Read RamQ2 directly into 4096B-aligned MADV_HUGEPAGE AlignedBounceBuf (ZERO memcpy!)
                                let mut ram_q2 = Vec::with_capacity(plan.ram_q2_ids.len());
                                if let Some(ref f2) = v2_file {
                                    for &eid in &plan.ram_q2_ids {
                                        let mut abuf = AlignedBounceBuf::alloc(b2_stride)?;
                                        let off = b2_off + (eid as u64) * (b2_stride as u64);
                                        read_exact_at_file(f2, abuf.as_mut_slice(), off)?;
                                        let exp = OwnedBase2Expert::from_buf(abuf, hidden, inter)?;
                                        ram_q2.push((eid, exp));
                                    }
                                }

                                // Seed RamQ2Half directly from `.flact2` in parallel (ZERO `.flact1` sidecars needed!)
                                let mut ram_q2_half_slots =
                                    Vec::with_capacity(plan.ram_q2_half_ids.len());
                                if !plan.ram_q2_half_ids.is_empty() {
                                    if let Some(ref f2) = v2_file {
                                        for &eid in &plan.ram_q2_half_ids {
                                            let off = b2_off + (eid as u64) * (b2_stride as u64);
                                            read_exact_at_file(f2, &mut tmp_b2[..b2_stride], off)?;
                                            let view = ExpertBase2View {
                                                base: &tmp_b2[..b2_stride],
                                                hidden,
                                                inter,
                                                hdr_bytes,
                                            };
                                            let q2h_slot = ram_store_ref
                                                .insert_q2_half_initial_from_view(
                                                    slot, eid, &view,
                                                )?;
                                            ram_q2_half_slots.push((eid, q2h_slot));
                                        }
                                    }
                                }

                                // Read RamSign1 directly from `.flact1` (ZERO extraction CPU cost!)
                                // or fallback to `.flact2` + parallel `extract_sign1_from_base2`!
                                let mut ram_sign1 = Vec::with_capacity(plan.ram_sign1_ids.len());
                                if !plan.ram_sign1_ids.is_empty() {
                                    if let (Some(ref v1p), Some(v1_hdr)) =
                                        (&plan.v1_path, plan.v1_hdr)
                                    {
                                        let f1 = fs::File::open(v1p)
                                            .map_err(|e| format!("open {:?}: {e}", v1p))?;
                                        let s1_off = v1_hdr.sign1_off;
                                        let s1_stride = v1_hdr.sign1_stride as usize;
                                        let s1_h = v1_hdr.hidden_size as usize;
                                        let s1_i = v1_hdr.moe_inter as usize;
                                        if s1_h == GLM5_HIDDEN
                                            && s1_i == GLM5_MOE_INTER
                                            && s1_stride != SIGN1_EXPERT_BYTES
                                        {
                                            return Err(format!(
                                                "unexpected .flact1 stride {s1_stride} != {SIGN1_EXPERT_BYTES}"
                                            ));
                                        }
                                        for &eid in &plan.ram_sign1_ids {
                                            let mut abuf = AlignedBounceBuf::alloc(s1_stride)?;
                                            let off = s1_off + (eid as u64) * (s1_stride as u64);
                                            read_exact_at_file(&f1, abuf.as_mut_slice(), off)?;
                                            let exp = OwnedSign1Expert::from_buf(abuf, s1_h, s1_i)?;
                                            ram_sign1.push((eid, exp));
                                        }
                                        fadvise_dontneed_file(&f1);
                                    } else if let Some(ref f2) = v2_file {
                                        for &eid in &plan.ram_sign1_ids {
                                            let off = b2_off + (eid as u64) * (b2_stride as u64);
                                            read_exact_at_file(f2, &mut tmp_b2[..b2_stride], off)?;
                                            let view = ExpertBase2View {
                                                base: &tmp_b2[..b2_stride],
                                                hidden,
                                                inter,
                                                hdr_bytes,
                                            };
                                            ram_sign1.push((eid, extract_sign1_from_base2(&view)?));
                                        }
                                    }
                                }

                                // Drop Linux page cache for `.flact2` after reading this layer's experts!
                                if let Some(ref f2) = v2_file {
                                    fadvise_dontneed_file(f2);
                                }

                                Ok(SlotLoadedData {
                                    ram_q4,
                                    ram_q2,
                                    ram_q2_half_slots,
                                    ram_sign1,
                                })
                            })();

                            match res {
                                Ok(data) => {
                                    *loaded_slots[slot].lock().unwrap() = Some(data);
                                }
                                Err(e) => {
                                    let mut g = first_err.lock().unwrap();
                                    if g.is_none() {
                                        *g = Some(format!(
                                            "parallel load layer_{}: {e}",
                                            plan.layer_idx
                                        ));
                                    }
                                    return;
                                }
                            }
                        }
                    });
                }
            });

            if let Some(err) = first_err.into_inner().unwrap() {
                return Err(err);
            }

            // Populate CpuRamExpertStore + ModelResidency + ExpertCacheMap from parallel results.
            for (slot, (plan, cell)) in plans.iter().zip(loaded_slots.into_iter()).enumerate() {
                let data = cell
                    .into_inner()
                    .unwrap()
                    .ok_or_else(|| format!("missing loaded RAM data for slot {slot}"))?;
                let l = plan.layer_idx;

                for (eid, exp_q4) in data.ram_q4 {
                    ram_store.insert_q4(slot, eid, exp_q4);
                    residency.set_tier(slot, eid, ExpertTier::RamQ4, eid as u32);
                    if l < GLM5_NUM_LAYERS {
                        expert_cache_map.mark_cached(l, eid);
                    }
                }
                for (eid, b2) in data.ram_q2 {
                    if plan.pinned_q2_mask[eid] || plan.is_mtp_slot {
                        ram_store.insert_q2(slot, eid, Arc::new(b2));
                        residency.set_tier(slot, eid, ExpertTier::RamQ2, eid as u32);
                    } else {
                        let q2_slot = ram_store.insert_q2_pooled(slot, eid, b2)?;
                        residency.set_tier(slot, eid, ExpertTier::RamQ2, q2_slot);
                        residency.seed_hits(slot, eid, (plan.q2_seed_hits[eid] as u64).max(1));
                    }
                    if l < GLM5_NUM_LAYERS {
                        expert_cache_map.mark_cached(l, eid);
                    }
                }
                for (eid, q2h_slot) in data.ram_q2_half_slots {
                    residency.set_tier(slot, eid, ExpertTier::RamQ2Half, q2h_slot);
                    residency.seed_hits(slot, eid, (plan.q2_half_seed_hits[eid] as u64).max(1));
                    if l < GLM5_NUM_LAYERS {
                        expert_cache_map.mark_cached(l, eid);
                    }
                }
                if plan.sign1_pool_cap > 0 {
                    ram_store.allocate_sign1_pool(slot, plan.sign1_pool_cap)?;
                    for (eid, exp_s1) in data.ram_sign1 {
                        let s1_slot = ram_store.insert_sign1(slot, eid, exp_s1)?;
                        residency.set_tier(slot, eid, ExpertTier::RamSign1, s1_slot);
                        residency.seed_hits(slot, eid, 2);
                        if l < GLM5_NUM_LAYERS {
                            expert_cache_map.mark_cached(l, eid);
                        }
                    }
                }
            }

            let pool = Arc::new(CpuSpinPool::new(config.cpu_threads.max(1)));
            let mut disp_cfg = DispatcherConfig::default()
                .with_cpu_threads(config.cpu_threads.max(1))
                .with_max_ssd_misses(config.max_ssd_misses_per_layer)
                .with_tail_keep_k(config.tail_keep_k);
            disp_cfg.keep_k_b1 = config.keep_k_b1;
            disp_cfg.keep_k_b4 = config.keep_k_b4;
            disp_cfg.gate_skip_eps = config.gate_skip_eps.max(0.0);
            disp_cfg.tail_gate_skip_eps = config.tail_gate_skip_eps.max(0.0);
            disp_cfg.record_telemetry = true;
            let enable_q2_dyn = config.dynamic_q2_cache && !all_have_flact1;
            let enable_q2_half_dyn =
                config.dynamic_q2_half_cache && eff_ram_q2_half > 0 && !all_have_flact1;
            let enable_s1_dyn = config.dynamic_sign1_cache && eff_ram_sign1 > 0;
            let mut disp = TierDispatcher::new_mutable(
                residency,
                ram_store,
                Some(Arc::new(nvme_reader)),
                pool,
                disp_cfg,
            )
            .with_dynamic_q2_cache(enable_q2_dyn)
            .with_dynamic_sign1_cache(enable_s1_dyn)
            .with_adaptive_k(config.adaptive_k)
            .with_hybrid_rank_policy(config.hybrid_rank_policy);
            disp.set_dynamic_q2_half_cache(enable_q2_half_dyn);
            Some(disp)
        } else {
            None
        };

        Ok(Self {
            embed_head,
            inventory,
            config,
            backend,
            dispatcher,
            moe_layer_indices,
            expert_cache_map,
            committed_len: 0,
            pending_verify_base: None,
            in_prefill: false,
            profile: RuntimeProfile::default(),
        })
    }

    #[inline]
    pub fn embed_head(&self) -> &EmbedHeadStore {
        &self.embed_head
    }

    #[inline]
    pub fn inventory(&self) -> &CompiledModelInventory {
        &self.inventory
    }

    #[inline]
    pub fn config(&self) -> &ModelLoadConfig {
        &self.config
    }

    #[inline]
    pub fn moe_layer_indices(&self) -> &[usize] {
        &self.moe_layer_indices
    }

    #[inline]
    pub fn expert_cache_map(&self) -> &ExpertCacheMap {
        &self.expert_cache_map
    }

    #[inline]
    pub fn committed_len(&self) -> usize {
        self.committed_len
    }

    #[inline]
    pub fn ram_resident_bytes(&self) -> usize {
        self.dispatcher
            .as_ref()
            .map_or(0, |d| d.ram_store().resident_bytes())
    }

    #[inline]
    pub fn dispatcher(&self) -> Option<&TierDispatcher> {
        self.dispatcher.as_ref()
    }

    #[inline]
    pub fn profile(&self) -> &RuntimeProfile {
        &self.profile
    }

    pub fn reset_profile(&mut self) {
        self.profile = RuntimeProfile::default();
    }

    #[inline]
    pub fn has_mtp(&self) -> bool {
        match &self.backend {
            ModelBackend::Cpu(st) => st.mtp.is_some(),
            #[cfg(flact_cuda)]
            ModelBackend::Cuda(st) => st.mtp.is_some(),
        }
    }

    #[inline]
    pub fn mtp_eh_proj_is_bf16(&self) -> bool {
        match &self.backend {
            ModelBackend::Cpu(st) => st.mtp.is_some(),
            #[cfg(flact_cuda)]
            ModelBackend::Cuda(st) => st.mtp.as_ref().is_some_and(|m| m.eh_proj_is_bf16()),
        }
    }

    #[inline]
    pub fn is_fast_gpu_sampling_available(&self) -> bool {
        #[cfg(flact_cuda)]
        {
            matches!(self.backend, ModelBackend::Cuda(_))
                && self.embed_head.is_lm_head_on_gpu()
                && self.config.stream_reduce == MhcStreamReduce::Mean
        }
        #[cfg(not(flact_cuda))]
        {
            false
        }
    }

    /// Reset all 34 KDA recurrent states, all 11 MLA KV caches, and Layer 45 MTP KV cache.
    pub fn reset_kv_cache(&mut self) -> Result<(), String> {
        match &mut self.backend {
            ModelBackend::Cpu(st) => {
                for l in &mut st.layers {
                    l.reset_state();
                }
                if let Some(ref mut mtp) = st.mtp {
                    mtp.reset_state();
                }
            }
            #[cfg(flact_cuda)]
            ModelBackend::Cuda(st) => {
                // Drain async `bb_stream` (e.g. `sync_mtp_kv_only`) and `commit_stream` (deferred KDA commits)
                // BEFORE `cudaMemset` in `reset_state()` on default stream 0!
                st.scratch.streams.sync_bb_stream()?;
                st.scratch.streams.clear_mtp_sync_busy();
                st.scratch.streams.sync_commit_stream()?;
                for l in &mut st.layers {
                    l.reset_state()?;
                }
                if let Some(ref mut mtp) = st.mtp {
                    mtp.reset_state();
                }
                cuda_backend::CudaModelState::sync()?;
            }
        }
        let had_prior_turn = self.committed_len > 0;
        self.committed_len = 0;
        self.pending_verify_base = None;
        self.in_prefill = false;
        if let Some(ref mut d) = self.dispatcher {
            // Synchronously drain any deferred promotions and pending/retired prefetch batches on KV reset.
            let _ = d.flush_deferred_promotions();
            d.clear_pending_prefetch();
            // Smoothly age dynamic RAM cache hit counters between independent chat turns (skipping
            // the initial reset before Turn 1 so calibrated hotmap `seed_hits` stay intact!).
            if had_prior_turn {
                d.residency().age_hits_gentle();
            }
        }
        Ok(())
    }

    /// Forward `token_ids` (`batch = 1..=MAX_BATCH`) through all loaded target layers (`L0..L44`).
    ///
    /// - `commit_immediately == true`: commits KDA & MLA states directly (used for prefill and `B=1` decode).
    /// - `commit_immediately == false`: runs zero-clone WY deferred-verify mode (`accept_count = -1` on KDA;
    ///   MLA appends `batch` entries); caller MUST follow with [`commit_or_rollback_target`].
    /// - `logits_mode`: compute `lm_head` for all `batch` tokens, only the last token, or skip (prefill chunks).
    pub fn forward_target_batch(
        &mut self,
        token_ids: &[u32],
        commit_immediately: bool,
        logits_mode: LogitsMode,
    ) -> Result<TargetBatchOutput, String> {
        let batch = token_ids.len();
        if batch == 0 || batch > MAX_BATCH {
            return Err(format!("target batch must be in 1..={MAX_BATCH}, got {batch}"));
        }
        if self.pending_verify_base.is_some() {
            return Err("uncommitted speculative verify transaction still pending".into());
        }

        let h = self.embed_head.hidden_size();
        let kda_acc = if commit_immediately {
            batch as i32
        } else {
            -1
        };

        let mut vram_hits = 0u64;
        let mut ram_hits = 0u64;
        let mut ssd_misses = 0u64;
        let mut ssd_dropped = 0u64;
        let mut dropped_rank0_mask = 0u8;

        // Prompt prefill (`batch > 1` or `LogitsMode::None`): 100% Pure-Q2 Top-8 Exact
        // (`adaptive_k = None`, all 8 ranks sacred `.flact2`, full-width `keep_k = 2048`, dynamic
        // cache writes paused) so prompt KDA/MLA states are completely clean and calibrated caches
        // aren't flushed.
        // Low-confidence `B=1` CAP decision tokens (`commit_immediately && batch == 1 && LastOnly`):
        // full-width `keep_k = 2048, top_k = 8`, Pure-Q2 (`use_sign1_for_non_sacred_ssd = false`),
        // protecting Ranks #1..#2 in exact Q2 with `max_renorm <= 1.25` while preserving
        // `adaptive_k` in fast mode (or 100% exact Top-8 in `--exact` mode).
        let is_prefill_chunk = commit_immediately
            && (self.in_prefill || batch > 1 || matches!(logits_mode, LogitsMode::None));
        let is_exact_b1_cap = !is_prefill_chunk
            && commit_immediately
            && batch == 1
            && matches!(logits_mode, LogitsMode::LastOnly);
        let is_exact_step = is_prefill_chunk || is_exact_b1_cap;
        let saved_exact =
            enter_exact_or_cap_step(self.dispatcher.as_mut(), is_prefill_chunk, is_exact_b1_cap);

        let run_res: Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), String> = (|| {
        let hidden_states: Vec<Vec<f32>>;
        let logits: Vec<Vec<f32>>;

        match &mut self.backend {
            ModelBackend::Cpu(st) => {
                let mut x4_host = vec![0.0f32; batch * HC_MULT * h];
                let mut emb_buf = vec![0.0f32; h];
                for (t, &tok) in token_ids.iter().enumerate() {
                    self.embed_head.lookup_embed_slice(tok, &mut emb_buf)?;
                    init_4stream_slice(
                        &emb_buf,
                        &mut x4_host[t * HC_MULT * h..(t + 1) * HC_MULT * h],
                    );
                }
                let eff_top_k = if is_exact_step {
                    GLM5_TOP_K
                } else {
                    self.config.active_top_k.clamp(1, GLM5_TOP_K)
                };
                let mut x4_b = vec![0.0f32; batch * HC_MULT * h];
                for layer in &mut st.layers {
                    let ls = layer.forward_batch(
                        batch,
                        kda_acc,
                        eff_top_k,
                        &x4_host,
                        &mut x4_b,
                        self.dispatcher.as_mut(),
                        &mut self.profile,
                    )?;
                    vram_hits += ls.vram_hits as u64;
                    ram_hits += ls.ram_hits as u64;
                    ssd_misses += ls.ssd_misses as u64;
                    ssd_dropped += ls.ssd_dropped as u64;
                    dropped_rank0_mask |= ls.dropped_rank0_mask;
                    std::mem::swap(&mut x4_host, &mut x4_b);
                }

                let mut hs = Vec::with_capacity(batch);
                let mut raw_ht = vec![0.0f32; h];
                for t in 0..batch {
                    reduce_4stream_slice(
                        &x4_host[t * HC_MULT * h..(t + 1) * HC_MULT * h],
                        h,
                        self.config.stream_reduce,
                        &mut raw_ht,
                    );
                    let mut normed = vec![0.0f32; h];
                    self.embed_head.apply_final_norm(&raw_ht, &mut normed);
                    hs.push(normed);
                }
                hidden_states = hs;

                let t_lm0 = Instant::now();
                let vocab = self.embed_head.vocab_size();
                logits = match logits_mode {
                    LogitsMode::None => Vec::new(),
                    LogitsMode::LastOnly => {
                        let mut out = vec![0.0f32; vocab];
                        self.embed_head
                            .project_lm_head(&hidden_states[batch - 1], &mut out)?;
                        vec![out]
                    }
                    LogitsMode::All => {
                        let mut normed_batch = vec![0.0f32; batch * h];
                        for t in 0..batch {
                            normed_batch[t * h..(t + 1) * h].copy_from_slice(&hidden_states[t]);
                        }
                        let mut flat_logits = vec![0.0f32; batch * vocab];
                        self.embed_head
                            .project_lm_head_batch(&normed_batch, batch, &mut flat_logits)?;
                        (0..batch)
                            .map(|t| flat_logits[t * vocab..(t + 1) * vocab].to_vec())
                            .collect()
                    }
                };
                self.profile.lm_head_us += t_lm0.elapsed().as_micros() as u64;
            }
            #[cfg(flact_cuda)]
            ModelBackend::Cuda(st) => {
                // Embed -> pinned x4 -> async H2D on bb_stream
                {
                    let mut emb_buf = [0.0f32; GLM5_HIDDEN];
                    let pin_x4 = st.scratch.pin_x4.as_mut_slice();
                    for (t, &tok) in token_ids.iter().enumerate() {
                        self.embed_head.lookup_embed_slice(tok, &mut emb_buf)?;
                        init_4stream_slice(
                            &emb_buf,
                            &mut pin_x4[t * HC_DIM..(t + 1) * HC_DIM],
                        );
                    }
                }
                let bb_st = st.scratch.streams.bb_stream();
                unsafe {
                    st.scratch.pin_x4.copy_to_device_async(
                        st.scratch.x4.ptr,
                        batch * HC_DIM,
                        bb_st,
                    )?;
                }
                // Zero-host-sync GPU-side ordering: ensure prior round's overlapped `commit_stream`
                // KDA WY commits finish before Layer 0 KDA executes on `bb_stream`!
                st.scratch.streams.bb_wait_commit_if_pending()?;

                let eff_pf_k = if is_prefill_chunk { 0 } else { self.config.prefetch_k };
                let eff_top_k = if is_exact_step {
                    GLM5_TOP_K
                } else {
                    self.config.active_top_k.clamp(1, GLM5_TOP_K)
                };
                let prev_defer = self.dispatcher.as_mut().map(|d| {
                    let prev = d.defer_promotions_enabled();
                    d.set_defer_promotions(true);
                    prev
                });
                let mut layer_err: Option<String> = None;
                let n_layers = st.layers.len();
                for i in 0..n_layers {
                    let next_router = if eff_pf_k > 0 {
                        st.layers.get(i + 1).and_then(cuda_backend::GpuCompiledLayer::router_q8_info)
                    } else {
                        None
                    };
                    let next2_router = if eff_pf_k >= 2 {
                        st.layers.get(i + 2).and_then(cuda_backend::GpuCompiledLayer::router_q8_info)
                    } else {
                        None
                    };
                    match st.layers[i].run_on_gpu(
                        batch,
                        kda_acc,
                        eff_top_k,
                        next_router,
                        next2_router,
                        eff_pf_k,
                        &mut st.scratch,
                        self.dispatcher.as_mut(),
                        &mut self.profile,
                    ) {
                        Ok(ls) => {
                            vram_hits += ls.vram_hits as u64;
                            ram_hits += ls.ram_hits as u64;
                            ssd_misses += ls.ssd_misses as u64;
                            ssd_dropped += ls.ssd_dropped as u64;
                            dropped_rank0_mask |= ls.dropped_rank0_mask;
                        }
                        Err(e) => {
                            layer_err = Some(e);
                            break;
                        }
                    }
                }
                if let Some(d) = self.dispatcher.as_mut() {
                    let flush_res = d.flush_deferred_promotions();
                    if let Some(prev) = prev_defer {
                        d.set_defer_promotions(prev);
                    }
                    d.retire_pending_prefetch_nonblocking();
                    if layer_err.is_none() {
                        if let Err(e) = flush_res {
                            layer_err = Some(e);
                        }
                    }
                }
                if let Some(e) = layer_err {
                    return Err(e);
                }
                if !commit_immediately {
                    st.scratch.streams.record_target_done()?;
                }

                let t_lm0 = Instant::now();
                let vocab = self.embed_head.vocab_size();
                if self.config.stream_reduce == MhcStreamReduce::Mean {
                    st.reduce_4stream_rmsnorm(batch)?;
                    if let Some(gpu_head) = self.embed_head.gpu_lm_head() {
                        match logits_mode {
                            LogitsMode::None => {}
                            LogitsMode::LastOnly => {
                                gpu_head.project_from_dev_async(
                                    unsafe { st.scratch.d_normed_hidden.ptr.add((batch - 1) * h) },
                                    1,
                                    bb_st,
                                )?;
                            }
                            LogitsMode::All => {
                                gpu_head.project_from_dev_async(
                                    st.scratch.d_normed_hidden.ptr,
                                    batch,
                                    bb_st,
                                )?;
                            }
                        }
                    }
                    unsafe {
                        st.scratch.pin_h_normed.copy_from_device_async(
                            st.scratch.d_normed_hidden.ptr,
                            batch * h,
                            bb_st,
                        )?;
                    }
                    st.scratch.streams.sync_bb_stream()?;
                    st.scratch.streams.clear_mtp_sync_busy();
                    let pin_hn = st.scratch.pin_h_normed.as_slice();
                    hidden_states = (0..batch)
                        .map(|t| pin_hn[t * h..(t + 1) * h].to_vec())
                        .collect();

                    if let Some(gpu_head) = self.embed_head.gpu_lm_head() {
                        logits = match logits_mode {
                            LogitsMode::None => Vec::new(),
                            LogitsMode::LastOnly => {
                                let mut out = vec![0.0f32; vocab];
                                gpu_head.download_logits(1, &mut out)?;
                                vec![out]
                            }
                            LogitsMode::All => {
                                let mut flat = vec![0.0f32; batch * vocab];
                                gpu_head.download_logits(batch, &mut flat)?;
                                (0..batch)
                                    .map(|t| flat[t * vocab..(t + 1) * vocab].to_vec())
                                    .collect()
                            }
                        };
                    } else {
                        logits = match logits_mode {
                            LogitsMode::None => Vec::new(),
                            LogitsMode::LastOnly => {
                                let mut out = vec![0.0f32; vocab];
                                self.embed_head
                                    .project_lm_head(&hidden_states[batch - 1], &mut out)?;
                                vec![out]
                            }
                            LogitsMode::All => {
                                let mut flat = vec![0.0f32; batch * vocab];
                                self.embed_head.project_lm_head_batch(
                                    &pin_hn[..batch * h],
                                    batch,
                                    &mut flat,
                                )?;
                                (0..batch)
                                    .map(|t| flat[t * vocab..(t + 1) * vocab].to_vec())
                                    .collect()
                            }
                        };
                    }
                } else {
                    st.scratch.streams.sync_bb_stream()?;
                    st.scratch.streams.clear_mtp_sync_busy();
                    let x4_host = st.scratch.x4.download(batch * HC_DIM)?;
                    let mut hs = Vec::with_capacity(batch);
                    let mut raw_ht = vec![0.0f32; h];
                    for t in 0..batch {
                        reduce_4stream_slice(
                            &x4_host[t * HC_DIM..(t + 1) * HC_DIM],
                            h,
                            self.config.stream_reduce,
                            &mut raw_ht,
                        );
                        let mut normed = vec![0.0f32; h];
                        self.embed_head.apply_final_norm(&raw_ht, &mut normed);
                        hs.push(normed);
                    }
                    hidden_states = hs;
                    logits = match logits_mode {
                        LogitsMode::None => Vec::new(),
                        LogitsMode::LastOnly => {
                            let mut out = vec![0.0f32; vocab];
                            self.embed_head
                                .project_lm_head(&hidden_states[batch - 1], &mut out)?;
                            vec![out]
                        }
                        LogitsMode::All => {
                            let mut normed_batch = vec![0.0f32; batch * h];
                            for t in 0..batch {
                                normed_batch[t * h..(t + 1) * h].copy_from_slice(&hidden_states[t]);
                            }
                            let mut flat = vec![0.0f32; batch * vocab];
                            self.embed_head
                                .project_lm_head_batch(&normed_batch, batch, &mut flat)?;
                            (0..batch)
                                .map(|t| flat[t * vocab..(t + 1) * vocab].to_vec())
                                .collect()
                        }
                    };
                }
                self.profile.lm_head_us += t_lm0.elapsed().as_micros() as u64;
            }
        }
        Ok((hidden_states, logits))
        })();

        restore_exact_or_cap_step(self.dispatcher.as_mut(), saved_exact);
        let (hidden_states, logits) = run_res?;

        self.profile.target_calls += 1;
        self.profile.target_tokens += batch as u64;

        if commit_immediately {
            self.committed_len += batch;
        } else {
            self.pending_verify_base = Some(self.committed_len);
        }

        Ok(TargetBatchOutput {
            hidden_states,
            logits,
            vram_hits,
            ram_hits,
            ssd_misses,
            ssd_dropped,
            dropped_rank0_mask,
        })
    }

    /// Fast target forward pass (`B = 1..=8`) with on-GPU `lm_head` + repetition penalty +
    /// greedy argmax OR top-64 sampling (NEVER downloads `2.5–5 MB` full vocab logits over PCIe!).
    pub fn forward_target_batch_sampled(
        &mut self,
        token_ids: &[u32],
        commit_immediately: bool,
        logits_mode: LogitsMode,
        sampling: &SamplingConfig,
        prefix_seen: &[u32],
    ) -> Result<FastTargetOutput, String> {
        #[cfg(flact_cuda)]
        if self.is_fast_gpu_sampling_available() {
            let batch = token_ids.len();
            if batch == 0 || batch > MAX_BATCH {
                return Err(format!(
                    "target batch must be in 1..={MAX_BATCH}, got {batch}"
                ));
            }
            if self.pending_verify_base.is_some() {
                return Err("uncommitted speculative verify transaction still pending".into());
            }
            let h = self.embed_head.hidden_size();
            let kda_acc = if commit_immediately {
                batch as i32
            } else {
                -1
            };
            let mut vram_hits = 0u64;
            let mut ram_hits = 0u64;
            let mut ssd_misses = 0u64;
            let mut ssd_dropped = 0u64;
            let mut dropped_rank0_mask = 0u8;

            let ModelBackend::Cuda(ref mut st) = self.backend else {
                unreachable!()
            };
            let gpu_head = self.embed_head.gpu_lm_head().unwrap();
            let vocab = gpu_head.vocab_size();

            {
                let mut emb_buf = [0.0f32; GLM5_HIDDEN];
                let pin_x4 = st.scratch.pin_x4.as_mut_slice();
                for (t, &tok) in token_ids.iter().enumerate() {
                    self.embed_head.lookup_embed_slice(tok, &mut emb_buf)?;
                    init_4stream_slice(&emb_buf, &mut pin_x4[t * HC_DIM..(t + 1) * HC_DIM]);
                }
            }
            let bb_st = st.scratch.streams.bb_stream();
            unsafe {
                st.scratch.pin_x4.copy_to_device_async(
                    st.scratch.x4.ptr,
                    batch * HC_DIM,
                    bb_st,
                )?;
            }
            // Zero-host-sync GPU-side ordering: ensure prior round's overlapped `commit_stream`
            // KDA WY commits finish before Layer 0 KDA executes on `bb_stream`!
            st.scratch.streams.bb_wait_commit_if_pending()?;

            // Prompt prefill (`batch > 1` or `LogitsMode::None`, including `prompt_len % 8 == 1`
            // non-final chunks): 100% Pure-Q2 Top-8 Exact (`adaptive_k = None`, all 8 ranks
            // sacred `.flact2`, full-width `keep_k = 2048`, dynamic caches paused) so prompt
            // KDA/MLA states are completely clean and calibrated caches aren't flushed.
            // Low-confidence `B=1` CAP decision tokens (`commit_immediately && batch == 1 && LastOnly`):
            // full-width `keep_k = 2048, top_k = 8`, Pure-Q2 (`use_sign1_for_non_sacred_ssd = false`),
            // protecting Ranks #1..#2 in exact Q2 with `max_renorm <= 1.25` while preserving
            // `adaptive_k` in fast mode (cutting CAP NVMe from ~175 ms -> ~35 ms; `--exact` mode
            // already has `adaptive_k == None` and stays 100% exact Top-8).
            let is_prefill_chunk = commit_immediately
                && (self.in_prefill || batch > 1 || matches!(logits_mode, LogitsMode::None));
            let is_exact_b1_cap = !is_prefill_chunk
                && commit_immediately
                && batch == 1
                && matches!(logits_mode, LogitsMode::LastOnly);
            let is_exact_step = is_prefill_chunk || is_exact_b1_cap;
            let saved_exact = enter_exact_or_cap_step(
                self.dispatcher.as_mut(),
                is_prefill_chunk,
                is_exact_b1_cap,
            );

            let eff_pf_k = if is_prefill_chunk {
                0
            } else {
                self.config.prefetch_k
            };
            let eff_top_k = if is_exact_step {
                GLM5_TOP_K
            } else {
                self.config.active_top_k.clamp(1, GLM5_TOP_K)
            };
            let prev_defer = self.dispatcher.as_mut().map(|d| {
                let prev = d.defer_promotions_enabled();
                d.set_defer_promotions(true);
                prev
            });
            let mut layer_err: Option<String> = None;
            let n_layers = st.layers.len();
            for i in 0..n_layers {
                let next_router = if eff_pf_k > 0 {
                    st.layers.get(i + 1).and_then(cuda_backend::GpuCompiledLayer::router_q8_info)
                } else {
                    None
                };
                let next2_router = if eff_pf_k >= 2 {
                    st.layers.get(i + 2).and_then(cuda_backend::GpuCompiledLayer::router_q8_info)
                } else {
                    None
                };
                match st.layers[i].run_on_gpu(
                    batch,
                    kda_acc,
                    eff_top_k,
                    next_router,
                    next2_router,
                    eff_pf_k,
                    &mut st.scratch,
                    self.dispatcher.as_mut(),
                    &mut self.profile,
                ) {
                    Ok(ls) => {
                        vram_hits += ls.vram_hits as u64;
                        ram_hits += ls.ram_hits as u64;
                        ssd_misses += ls.ssd_misses as u64;
                        ssd_dropped += ls.ssd_dropped as u64;
                        dropped_rank0_mask |= ls.dropped_rank0_mask;
                    }
                    Err(e) => {
                        layer_err = Some(e);
                        break;
                    }
                }
            }
            if let Some(d) = self.dispatcher.as_mut() {
                let flush_res = d.flush_deferred_promotions();
                if let Some(prev) = prev_defer {
                    d.set_defer_promotions(prev);
                }
                d.retire_pending_prefetch_nonblocking();
                if layer_err.is_none() {
                    if let Err(e) = flush_res {
                        layer_err = Some(e);
                    }
                }
            }
            restore_exact_or_cap_step(self.dispatcher.as_mut(), saved_exact);
            if let Some(e) = layer_err {
                return Err(e);
            }
            if !commit_immediately {
                st.scratch.streams.record_target_done()?;
            }

            let t_lm0 = Instant::now();
            st.reduce_4stream_rmsnorm(batch)?;

            let sampled = match logits_mode {
                LogitsMode::None => {
                    unsafe {
                        st.scratch.pin_h_normed.copy_from_device_async(
                            st.scratch.d_normed_hidden.ptr,
                            batch * h,
                            bb_st,
                        )?;
                    }
                    st.scratch.streams.sync_bb_stream()?;
                    st.scratch.streams.clear_mtp_sync_busy();
                    Vec::new()
                }
                LogitsMode::LastOnly => {
                    gpu_head.project_from_dev_async(
                        unsafe { st.scratch.d_normed_hidden.ptr.add((batch - 1) * h) },
                        1,
                        bb_st,
                    )?;
                    st.scratch.sample_gpu_logits_and_sync(
                        gpu_head.d_logits_mut_ptr(),
                        vocab,
                        1,
                        sampling,
                        prefix_seen,
                        &[],
                        batch * h,
                        false,
                    )?
                }
                LogitsMode::All => {
                    gpu_head.project_from_dev_async(
                        st.scratch.d_normed_hidden.ptr,
                        batch,
                        bb_st,
                    )?;
                    let extra_drafts = if batch > 1 { &token_ids[1..] } else { &[] };
                    st.scratch.sample_gpu_logits_and_sync(
                        gpu_head.d_logits_mut_ptr(),
                        vocab,
                        batch,
                        sampling,
                        prefix_seen,
                        extra_drafts,
                        batch * h,
                        false,
                    )?
                }
            };
            self.profile.lm_head_us += t_lm0.elapsed().as_micros() as u64;

            let pin_hn = st.scratch.pin_h_normed.as_slice();
            let hidden_states: Vec<Vec<f32>> = (0..batch)
                .map(|t| pin_hn[t * h..(t + 1) * h].to_vec())
                .collect();

            self.profile.target_calls += 1;
            self.profile.target_tokens += batch as u64;
            if commit_immediately {
                self.committed_len += batch;
            } else {
                self.pending_verify_base = Some(self.committed_len);
            }

            return Ok(FastTargetOutput {
                hidden_states,
                sampled,
                vram_hits,
                ram_hits,
                ssd_misses,
                ssd_dropped,
                dropped_rank0_mask,
            });
        }

        // Portable CPU fallback
        let out = self.forward_target_batch(token_ids, commit_immediately, logits_mode)?;
        let sampled = sample_logits_vec_cpu(&out.logits, logits_mode, token_ids, sampling, prefix_seen);
        Ok(FastTargetOutput {
            hidden_states: out.hidden_states,
            sampled,
            vram_hits: out.vram_hits,
            ram_hits: out.ram_hits,
            ssd_misses: out.ssd_misses,
            ssd_dropped: out.ssd_dropped,
            dropped_rank0_mask: out.dropped_rank0_mask,
        })
    }

    /// Atomically commit `commit_count` (`0..=MAX_BATCH`) steps across ALL 34 KDA layers and
    /// ALL 11 MLA caches following a deferred-verify [`forward_target_batch`] call.
    pub fn commit_or_rollback_target(&mut self, commit_count: usize) -> Result<(), String> {
        let base_len = self
            .pending_verify_base
            .take()
            .ok_or_else(|| "commit_or_rollback_target called with no pending verify".to_string())?;
        let target_len = base_len + commit_count;

        let t_cm0 = Instant::now();
        match &mut self.backend {
            ModelBackend::Cpu(st) => {
                for l in &mut st.layers {
                    l.commit_kda(commit_count);
                    l.rollback_mla(target_len);
                }
            }
            #[cfg(flact_cuda)]
            ModelBackend::Cuda(st) => {
                // Launch all 34 KDA WY commits on dedicated non-blocking `commit_stream` (waiting
                // on `ev_target_done` from `bb_stream`) so they OVERLAP COMPLETELY with Layer 45 MTP
                // on `bb_stream` (~1.35 ms hidden!). Next round's Layer 0 orders via GPU-side
                // `cudaStreamWaitEvent(bb_stream, ev_commit_ready, 0)` with zero host sync!
                if commit_count > 0 {
                    st.scratch.streams.commit_wait_target_done()?;
                    let cm_st = st.scratch.streams.commit_stream();
                    for l in &mut st.layers {
                        l.commit_kda(commit_count as i32, cm_st)?;
                    }
                    st.scratch.streams.record_commit_ready()?;
                }
                for l in &mut st.layers {
                    l.rollback_mla(target_len);
                }
            }
        }
        self.profile.commit_us += t_cm0.elapsed().as_micros() as u64;
        self.committed_len = target_len;
        Ok(())
    }

    /// Execute one Layer 45 Native MTP step (`enorm/hnorm/eh_proj -> MLA -> MoE -> shared_head.norm -> lm_head`).
    pub fn step_mtp(
        &mut self,
        token_id: u32,
        prev_hidden: &[f32],
        is_first_iter: bool,
        compute_logits: bool,
    ) -> Result<MtpStepOutput, String> {
        let t_mtp0 = Instant::now();
        let h = self.embed_head.hidden_size();
        let mut embed = vec![0.0f32; h];
        // Bug #2 fix: always look up `token_id` embedding unconditionally (official TensorRT-LLM
        // `modeling_glm5_next.py:315`; prefill slot 0 passes `prompt[1]`, and unprefilled round 0 passes `first_tok`).
        self.embed_head.lookup_embed_slice(token_id, &mut embed)?;

        let (next_hidden, h_normed, ls) = match &mut self.backend {
            ModelBackend::Cpu(st) => {
                let mtp = st
                    .mtp
                    .as_mut()
                    .ok_or_else(|| "Layer 45 MTP is not loaded".to_string())?;
                mtp.step(&embed, prev_hidden, is_first_iter, self.dispatcher.as_mut())?
            }
            #[cfg(flact_cuda)]
            ModelBackend::Cuda(st) => {
                let mtp = st
                    .mtp
                    .as_mut()
                    .ok_or_else(|| "Layer 45 MTP is not loaded".to_string())?;
                mtp.step(
                    &embed,
                    prev_hidden,
                    is_first_iter,
                    &mut st.scratch,
                    self.dispatcher.as_mut(),
                )?
            }
        };

        let logits = if compute_logits {
            let mut out = vec![0.0f32; self.embed_head.vocab_size()];
            self.embed_head.project_lm_head(&h_normed, &mut out)?;
            Some(out)
        } else {
            None
        };

        self.profile.mtp_calls += 1;
        self.profile.mtp_us += t_mtp0.elapsed().as_micros() as u64;

        Ok(MtpStepOutput {
            next_hidden,
            logits,
            vram_hits: ls.vram_hits as u64,
            ram_hits: ls.ram_hits as u64,
            ssd_misses: ls.ssd_misses as u64,
        })
    }

    /// Fast Layer 45 MTP step with direct GPU `lm_head` + repetition penalty + argmax/top-64 sampling!
    pub fn step_mtp_sampled(
        &mut self,
        token_id: u32,
        prev_hidden: &[f32],
        is_first_iter: bool,
        compute_logits: bool,
        sampling: &SamplingConfig,
        seen_tokens: &[u32],
    ) -> Result<FastMtpOutput, String> {
        #[cfg(flact_cuda)]
        if self.is_fast_gpu_sampling_available() {
            let t_mtp0 = Instant::now();
            let h = self.embed_head.hidden_size();
            let mut embed = [0.0f32; GLM5_HIDDEN];
            // Bug #2 fix: always look up `token_id` embedding unconditionally.
            self.embed_head.lookup_embed_slice(token_id, &mut embed)?;

            let ModelBackend::Cuda(ref mut st) = self.backend else {
                unreachable!()
            };
            let mtp = st
                .mtp
                .as_mut()
                .ok_or_else(|| "Layer 45 MTP is not loaded".to_string())?;
            let ls = mtp.step_to_dev(
                &embed,
                prev_hidden,
                is_first_iter,
                &mut st.scratch,
                self.dispatcher.as_mut(),
            )?;

            let bb_st = st.scratch.streams.bb_stream();
            let sampled = if compute_logits {
                let gpu_head = self.embed_head.gpu_lm_head().unwrap();
                let vocab = gpu_head.vocab_size();
                gpu_head.project_from_dev_async(st.scratch.d_normed_hidden.ptr, 1, bb_st)?;
                let mut res = st.scratch.sample_gpu_logits_and_sync(
                    gpu_head.d_logits_mut_ptr(),
                    vocab,
                    1,
                    sampling,
                    seen_tokens,
                    &[],
                    h,
                    true,
                )?;
                res.pop()
            } else {
                unsafe {
                    st.scratch.pin_h_normed.copy_from_device_async(
                        st.scratch.d_normed_hidden.ptr,
                        h,
                        bb_st,
                    )?;
                }
                st.scratch.streams.sync_bb_stream()?;
                st.scratch.streams.clear_mtp_sync_busy();
                None
            };

            let next_hidden = st.scratch.pin_h_normed.as_slice()[..h].to_vec();
            self.profile.mtp_calls += 1;
            self.profile.mtp_us += t_mtp0.elapsed().as_micros() as u64;

            return Ok(FastMtpOutput {
                next_hidden,
                sampled,
                vram_hits: ls.vram_hits as u64,
                ram_hits: ls.ram_hits as u64,
                ssd_misses: ls.ssd_misses as u64,
            });
        }

        let mo = self.step_mtp(token_id, prev_hidden, is_first_iter, compute_logits)?;
        let sampled = mo
            .logits
            .as_ref()
            .map(|l| sample_single_logits_cpu(l, sampling, seen_tokens));
        Ok(FastMtpOutput {
            next_hidden: mo.next_hidden,
            sampled,
            vram_hits: mo.vram_hits,
            ram_hits: mo.ram_hits,
            ssd_misses: mo.ssd_misses,
        })
    }

    /// Batched `B <= MAX_BATCH` Layer 45 MTP KV sync + draft step: evaluates `eh_proj` ONCE for
    /// up to `MAX_BATCH - 1 = 7` pending sync entries plus `(token_id, prev_hidden)` (reading the
    /// 64 MiB BF16 `eh_proj` matrix ONCE instead of `n_sync + 1` times!), appends KV for the sync
    /// entries in ONE batched `mla.append_kv_only`, and executes full `MLA + MoE + lm_head` for
    /// the draft slot (100% bit-exact!).
    #[allow(clippy::too_many_arguments)]
    pub fn step_mtp_with_kv_sync_batch(
        &mut self,
        sync_items: &[(u32, &[f32])],
        token_id: u32,
        prev_hidden: &[f32],
        is_first_iter: bool,
        compute_logits: bool,
        sampling: &SamplingConfig,
        seen_tokens: &[u32],
    ) -> Result<FastMtpOutput, String> {
        if sync_items.is_empty() {
            return self.step_mtp_sampled(
                token_id,
                prev_hidden,
                is_first_iter,
                compute_logits,
                sampling,
                seen_tokens,
            );
        }

        #[cfg(flact_cuda)]
        if self.is_fast_gpu_sampling_available() {
            let max_fuse = MAX_BATCH - 1;
            let fuse_slice = if sync_items.len() > max_fuse {
                let split = sync_items.len() - max_fuse;
                self.sync_mtp_kv_batch(&sync_items[..split])?;
                &sync_items[split..]
            } else {
                sync_items
            };
            let n_sync = fuse_slice.len();
            let total_b = n_sync + 1;
            let t_mtp0 = Instant::now();
            let h = self.embed_head.hidden_size();
            let mut embeds = vec![0.0f32; total_b * GLM5_HIDDEN];
            let mut prev_hiddens = vec![0.0f32; total_b * GLM5_HIDDEN];
            for (t, &(st_id, sh)) in fuse_slice.iter().enumerate() {
                self.embed_head
                    .lookup_embed_slice(st_id, &mut embeds[t * GLM5_HIDDEN..(t + 1) * GLM5_HIDDEN])?;
                prev_hiddens[t * GLM5_HIDDEN..(t + 1) * GLM5_HIDDEN]
                    .copy_from_slice(&sh[..GLM5_HIDDEN]);
            }
            self.embed_head.lookup_embed_slice(
                token_id,
                &mut embeds[n_sync * GLM5_HIDDEN..(n_sync + 1) * GLM5_HIDDEN],
            )?;
            prev_hiddens[n_sync * GLM5_HIDDEN..(n_sync + 1) * GLM5_HIDDEN]
                .copy_from_slice(&prev_hidden[..GLM5_HIDDEN]);

            let ModelBackend::Cuda(ref mut st) = self.backend else {
                unreachable!()
            };
            let mtp = st
                .mtp
                .as_mut()
                .ok_or_else(|| "Layer 45 MTP is not loaded".to_string())?;
            let ls = mtp.step_to_dev_with_kv_sync_batch(
                &embeds,
                &prev_hiddens,
                n_sync,
                is_first_iter,
                &mut st.scratch,
                self.dispatcher.as_mut(),
            )?;

            let bb_st = st.scratch.streams.bb_stream();
            let sampled = if compute_logits {
                let gpu_head = self.embed_head.gpu_lm_head().unwrap();
                let vocab = gpu_head.vocab_size();
                gpu_head.project_from_dev_async(st.scratch.d_normed_hidden.ptr, 1, bb_st)?;
                let mut res = st.scratch.sample_gpu_logits_and_sync(
                    gpu_head.d_logits_mut_ptr(),
                    vocab,
                    1,
                    sampling,
                    seen_tokens,
                    &[],
                    h,
                    true,
                )?;
                res.pop()
            } else {
                unsafe {
                    st.scratch.pin_h_normed.copy_from_device_async(
                        st.scratch.d_normed_hidden.ptr,
                        h,
                        bb_st,
                    )?;
                }
                st.scratch.streams.sync_bb_stream()?;
                st.scratch.streams.clear_mtp_sync_busy();
                None
            };

            let next_hidden = st.scratch.pin_h_normed.as_slice()[..h].to_vec();
            self.profile.mtp_calls += total_b as u64;
            self.profile.mtp_us += t_mtp0.elapsed().as_micros() as u64;

            return Ok(FastMtpOutput {
                next_hidden,
                sampled,
                vram_hits: ls.vram_hits as u64,
                ram_hits: ls.ram_hits as u64,
                ssd_misses: ls.ssd_misses as u64,
            });
        }

        self.sync_mtp_kv_batch(sync_items)?;
        self.step_mtp_sampled(
            token_id,
            prev_hidden,
            is_first_iter,
            compute_logits,
            sampling,
            seen_tokens,
        )
    }

    /// Batched `B=2` Layer 45 MTP KV sync + draft step: evaluates `eh_proj` ONCE for
    /// `[sync_token_id, token_id]` (saving the 64 MiB BF16 `eh_proj` read on RTX 4060!),
    /// appends KV for slot 0, and executes full `MLA + MoE + lm_head` for slot 1!
    /// 100% bit-exact with calling [`sync_mtp_kv_only`] followed by [`step_mtp_sampled`].
    #[allow(clippy::too_many_arguments)]
    pub fn step_mtp_with_kv_sync(
        &mut self,
        sync_token_id: u32,
        sync_prev_hidden: &[f32],
        token_id: u32,
        prev_hidden: &[f32],
        is_first_iter: bool,
        compute_logits: bool,
        sampling: &SamplingConfig,
        seen_tokens: &[u32],
    ) -> Result<FastMtpOutput, String> {
        self.step_mtp_with_kv_sync_batch(
            &[(sync_token_id, sync_prev_hidden)],
            token_id,
            prev_hidden,
            is_first_iter,
            compute_logits,
            sampling,
            seen_tokens,
        )
    }

    /// Fast batched (`B <= MAX_BATCH = 8`) KV-only Layer 45 MTP sync: chunks `items` up to 8 tokens
    /// per `flact_gpu_bf16_gemv_b` + `mla.append_kv_only(b)` launch on CUDA (up to 8x faster
    /// `prefill_mtp` and `pending_mtp_sync` drains, 100% bit-exact!).
    pub fn sync_mtp_kv_batch(&mut self, items: &[(u32, &[f32])]) -> Result<(), String> {
        if items.is_empty() {
            return Ok(());
        }
        #[cfg(flact_cuda)]
        if let ModelBackend::Cuda(ref mut st) = self.backend {
            let t_mtp0 = Instant::now();
            let mut embeds = vec![0.0f32; MAX_BATCH * GLM5_HIDDEN];
            let mut prev_hiddens = vec![0.0f32; MAX_BATCH * GLM5_HIDDEN];
            for chunk in items.chunks(MAX_BATCH) {
                let b = chunk.len();
                for (t, &(tok_id, ph)) in chunk.iter().enumerate() {
                    self.embed_head.lookup_embed_slice(
                        tok_id,
                        &mut embeds[t * GLM5_HIDDEN..(t + 1) * GLM5_HIDDEN],
                    )?;
                    prev_hiddens[t * GLM5_HIDDEN..(t + 1) * GLM5_HIDDEN]
                        .copy_from_slice(&ph[..GLM5_HIDDEN]);
                }
                let mtp = st
                    .mtp
                    .as_mut()
                    .ok_or_else(|| "Layer 45 MTP is not loaded".to_string())?;
                mtp.sync_kv_batch(
                    &embeds[..b * GLM5_HIDDEN],
                    &prev_hiddens[..b * GLM5_HIDDEN],
                    b,
                    &mut st.scratch,
                )?;
            }
            self.profile.mtp_calls += items.len() as u64;
            self.profile.mtp_us += t_mtp0.elapsed().as_micros() as u64;
            return Ok(());
        }
        for &(tok_id, ph) in items {
            self.sync_mtp_kv_only(tok_id, ph)?;
        }
        Ok(())
    }

    /// Fast KV-only Layer 45 MTP sync (`enorm/hnorm -> eh_proj -> input_ln -> MLA KV append`):
    /// skips Layer 45 attention decode, MoE FFN, and `lm_head` completely (~10x faster, 100% bit-exact!).
    pub fn sync_mtp_kv_only(
        &mut self,
        token_id: u32,
        prev_hidden: &[f32],
    ) -> Result<(), String> {
        #[cfg(flact_cuda)]
        if let ModelBackend::Cuda(ref mut st) = self.backend {
            let t_mtp0 = Instant::now();
            let mut embed = [0.0f32; GLM5_HIDDEN];
            self.embed_head.lookup_embed_slice(token_id, &mut embed)?;
            let mtp = st
                .mtp
                .as_mut()
                .ok_or_else(|| "Layer 45 MTP is not loaded".to_string())?;
            mtp.sync_kv_only(&embed, prev_hidden, &mut st.scratch)?;
            self.profile.mtp_calls += 1;
            self.profile.mtp_us += t_mtp0.elapsed().as_micros() as u64;
            return Ok(());
        }
        let _ = self.step_mtp(token_id, prev_hidden, true, false)?;
        Ok(())
    }

    pub fn mtp_kv_len(&self) -> usize {
        match &self.backend {
            ModelBackend::Cpu(st) => st.mtp.as_ref().map_or(0, CpuMtpLayer::kv_len),
            #[cfg(flact_cuda)]
            ModelBackend::Cuda(st) => st.mtp.as_ref().map_or(0, cuda_backend::GpuMtpLayer::kv_len),
        }
    }

    pub fn rollback_mtp_kv(&mut self, new_len: usize) {
        match &mut self.backend {
            ModelBackend::Cpu(st) => {
                if let Some(ref mut mtp) = st.mtp {
                    mtp.rollback_kv(new_len);
                }
            }
            #[cfg(flact_cuda)]
            ModelBackend::Cuda(st) => {
                if let Some(ref mut mtp) = st.mtp {
                    mtp.rollback_kv(new_len);
                }
            }
        }
    }
}

/// Controls which batch positions project through `lm_head` during [`Glm5FullModel::forward_target_batch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogitsMode {
    None,
    LastOnly,
    All,
}

// ============================================================================
// 7. NgramSuffixDrafter & Generation Loop (`GenerateConfig`, `GenerateStats`, `Glm5GenerationRunner`)
// ============================================================================

/// Zero-overhead rolling hash N-gram (4/3-gram) suffix drafter over previously seen tokens.
/// Proposes up to `spec_batch - 1` draft tokens in `< 5 µs` with ZERO neural network calls!
/// Drops noisy 2-grams to prevent false `0/3` drafts on short prompts, and never emits
/// non-EOS special/control tokens (`>= BASE_VOCAB_SIZE`).
#[derive(Clone, Debug, Default)]
pub struct NgramSuffixDrafter {
    map4: HashMap<[u32; 4], usize>,
    map3: HashMap<[u32; 3], usize>,
    indexed_len: usize,
}

impl NgramSuffixDrafter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Incrementally index newly appended tokens so every indexed n-gram has at least one
    /// known continuation token `tokens[pos]`.
    pub fn ingest(&mut self, tokens: &[u32]) {
        if tokens.len() < self.indexed_len {
            self.map4.clear();
            self.map3.clear();
            self.indexed_len = 0;
        }
        let start = self.indexed_len.max(3);
        for i in start..tokens.len() {
            self.map3
                .insert([tokens[i - 3], tokens[i - 2], tokens[i - 1]], i);
            if i >= 4 {
                self.map4.insert(
                    [tokens[i - 4], tokens[i - 3], tokens[i - 2], tokens[i - 1]],
                    i,
                );
            }
        }
        self.indexed_len = tokens.len();
    }

    fn lookup_tail_min(&self, tail4: [u32; 4], avail: usize, min_order: usize) -> Option<usize> {
        if avail >= 4 {
            if let Some(&pos) = self.map4.get(&tail4) {
                return Some(pos);
            }
        }
        if min_order <= 3 && avail >= 3 {
            if let Some(&pos) = self.map3.get(&[tail4[1], tail4[2], tail4[3]]) {
                return Some(pos);
            }
        }
        None
    }

    /// Propose up to `max_draft` continuation tokens matching an exact trailing 4-gram of `tokens`
    /// (requires 4-gram before bypassing Layer 45 MTP & CAP `B=1`).
    pub fn propose(&self, tokens: &[u32], max_draft: usize, eos_ids: &[u32]) -> Vec<u32> {
        self.propose_with_min_order(tokens, &[], max_draft, eos_ids, 4)
    }

    /// Propose up to `max_draft` continuation tokens matching the trailing 4/3-gram of
    /// `tokens ++ extra` (used to extend MTP's already-validated `d_0` into `d_1..` for free!).
    pub fn propose_after_extra(
        &self,
        tokens: &[u32],
        extra: &[u32],
        max_draft: usize,
        eos_ids: &[u32],
    ) -> Vec<u32> {
        self.propose_with_min_order(tokens, extra, max_draft, eos_ids, 3)
    }

    fn propose_with_min_order(
        &self,
        tokens: &[u32],
        extra: &[u32],
        max_draft: usize,
        eos_ids: &[u32],
        min_order: usize,
    ) -> Vec<u32> {
        if max_draft == 0 {
            return Vec::new();
        }
        let total = tokens.len() + extra.len();
        if total < min_order {
            return Vec::new();
        }
        let get = |idx: usize| -> u32 {
            if idx < tokens.len() {
                tokens[idx]
            } else {
                extra[idx - tokens.len()]
            }
        };
        let avail = total.min(4);
        let mut tail4 = [0u32; 4];
        for j in 0..avail {
            tail4[4 - avail + j] = get(total - avail + j);
        }
        let Some(pos) = self.lookup_tail_min(tail4, avail, min_order) else {
            return Vec::new();
        };
        if pos >= tokens.len() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(max_draft);
        let end = (pos + max_draft).min(tokens.len());
        for &tok in &tokens[pos..end] {
            let is_eos_tok = eos_ids.contains(&tok);
            if tok as usize >= BASE_VOCAB_SIZE && !is_eos_tok {
                break;
            }
            out.push(tok);
            if is_eos_tok {
                break;
            }
        }
        out
    }
}

/// Backend abstraction implemented by [`Glm5FullModel`] (and lightweight synthetic models in tests)
/// so the exact production autoregressive + `B=1..=8` MTP/N-gram speculative loop is tested end-to-end.
pub trait GenerationBackend {
    fn vocab_size(&self) -> usize;
    fn has_mtp(&self) -> bool;
    fn reset_state(&mut self) -> Result<(), String>;
    fn forward_target_batch(
        &mut self,
        token_ids: &[u32],
        commit_immediately: bool,
        logits_mode: LogitsMode,
    ) -> Result<TargetBatchOutput, String>;
    fn commit_or_rollback_target(&mut self, commit_count: usize) -> Result<(), String>;
    fn step_mtp(
        &mut self,
        token_id: u32,
        prev_hidden: &[f32],
        is_first_iter: bool,
        compute_logits: bool,
    ) -> Result<MtpStepOutput, String>;
    fn sync_mtp_kv_only(&mut self, token_id: u32, prev_hidden: &[f32]) -> Result<(), String> {
        let _ = self.step_mtp(token_id, prev_hidden, true, false)?;
        Ok(())
    }
    /// Batched (`B <= MAX_BATCH`) KV-only Layer 45 MTP sync; default falls back to looping
    /// [`sync_mtp_kv_only`] so portable/synthetic backends stay 100% compatible.
    fn sync_mtp_kv_batch(&mut self, items: &[(u32, &[f32])]) -> Result<(), String> {
        for &(tok_id, ph) in items {
            self.sync_mtp_kv_only(tok_id, ph)?;
        }
        Ok(())
    }
    fn mtp_kv_len(&self) -> usize;
    fn rollback_mtp_kv(&mut self, new_len: usize);

    /// Hook called right before prompt prefill begins (so `n_prompt % 8 == 1` final chunks stay exact).
    fn set_prefill_mode(&mut self, _in_prefill: bool) {}

    /// Hook called right after prompt prefill completes so timing profilers report decode-only stats.
    fn on_prefill_complete(&mut self) {}

    /// Optional per-token cache-hit scores `[vocab]` in `[0, 1]` for cache-aware MTP steering.
    fn draft_cache_hit_scores(&self, _step: usize) -> Option<Vec<f32>> {
        None
    }

    /// Returns `true` when this backend runs `lm_head` + argmax/top-64 directly on GPU.
    fn supports_fast_gpu_sampling(&self) -> bool {
        false
    }

    fn forward_target_batch_sampled(
        &mut self,
        token_ids: &[u32],
        commit_immediately: bool,
        logits_mode: LogitsMode,
        sampling: &SamplingConfig,
        prefix_seen: &[u32],
    ) -> Result<FastTargetOutput, String> {
        let out = self.forward_target_batch(token_ids, commit_immediately, logits_mode)?;
        let sampled = sample_logits_vec_cpu(&out.logits, logits_mode, token_ids, sampling, prefix_seen);
        Ok(FastTargetOutput {
            hidden_states: out.hidden_states,
            sampled,
            vram_hits: out.vram_hits,
            ram_hits: out.ram_hits,
            ssd_misses: out.ssd_misses,
            ssd_dropped: out.ssd_dropped,
            dropped_rank0_mask: out.dropped_rank0_mask,
        })
    }

    fn step_mtp_sampled(
        &mut self,
        token_id: u32,
        prev_hidden: &[f32],
        is_first_iter: bool,
        compute_logits: bool,
        sampling: &SamplingConfig,
        seen_tokens: &[u32],
    ) -> Result<FastMtpOutput, String> {
        let mo = self.step_mtp(token_id, prev_hidden, is_first_iter, compute_logits)?;
        let sampled = mo
            .logits
            .as_ref()
            .map(|l| sample_single_logits_cpu(l, sampling, seen_tokens));
        Ok(FastMtpOutput {
            next_hidden: mo.next_hidden,
            sampled,
            vram_hits: mo.vram_hits,
            ram_hits: mo.ram_hits,
            ssd_misses: mo.ssd_misses,
        })
    }

    /// Fused `B=2` KV-sync + Layer 45 MTP step: syncs `(sync_token_id, sync_prev_hidden)` into
    /// MTP's KV cache and evaluates `(token_id, prev_hidden)` in a single batched `eh_proj` pass.
    /// Default implementation falls back to `sync_mtp_kv_only` + `step_mtp_sampled` so all
    /// portable/synthetic backends remain 100% compatible.
    #[allow(clippy::too_many_arguments)]
    fn step_mtp_with_kv_sync(
        &mut self,
        sync_token_id: u32,
        sync_prev_hidden: &[f32],
        token_id: u32,
        prev_hidden: &[f32],
        is_first_iter: bool,
        compute_logits: bool,
        sampling: &SamplingConfig,
        seen_tokens: &[u32],
    ) -> Result<FastMtpOutput, String> {
        self.sync_mtp_kv_only(sync_token_id, sync_prev_hidden)?;
        self.step_mtp_sampled(
            token_id,
            prev_hidden,
            is_first_iter,
            compute_logits,
            sampling,
            seen_tokens,
        )
    }

    /// Fused `B <= MAX_BATCH` KV-sync + Layer 45 MTP step: syncs `sync_items` into MTP's KV cache
    /// and evaluates `(token_id, prev_hidden)` in a single batched `eh_proj` pass when supported.
    /// Default implementation falls back to `sync_mtp_kv_batch` + `step_mtp_with_kv_sync`!
    #[allow(clippy::too_many_arguments)]
    fn step_mtp_with_kv_sync_batch(
        &mut self,
        sync_items: &[(u32, &[f32])],
        token_id: u32,
        prev_hidden: &[f32],
        is_first_iter: bool,
        compute_logits: bool,
        sampling: &SamplingConfig,
        seen_tokens: &[u32],
    ) -> Result<FastMtpOutput, String> {
        if let Some((&(last_tok, last_h), rest)) = sync_items.split_last() {
            if !rest.is_empty() {
                self.sync_mtp_kv_batch(rest)?;
            }
            self.step_mtp_with_kv_sync(
                last_tok,
                last_h,
                token_id,
                prev_hidden,
                is_first_iter,
                compute_logits,
                sampling,
                seen_tokens,
            )
        } else {
            self.step_mtp_sampled(
                token_id,
                prev_hidden,
                is_first_iter,
                compute_logits,
                sampling,
                seen_tokens,
            )
        }
    }
}

impl GenerationBackend for Glm5FullModel {
    fn vocab_size(&self) -> usize {
        self.embed_head.vocab_size()
    }

    fn has_mtp(&self) -> bool {
        Glm5FullModel::has_mtp(self)
    }

    fn reset_state(&mut self) -> Result<(), String> {
        self.reset_kv_cache()
    }

    fn forward_target_batch(
        &mut self,
        token_ids: &[u32],
        commit_immediately: bool,
        logits_mode: LogitsMode,
    ) -> Result<TargetBatchOutput, String> {
        Glm5FullModel::forward_target_batch(self, token_ids, commit_immediately, logits_mode)
    }

    fn commit_or_rollback_target(&mut self, commit_count: usize) -> Result<(), String> {
        Glm5FullModel::commit_or_rollback_target(self, commit_count)
    }

    fn step_mtp(
        &mut self,
        token_id: u32,
        prev_hidden: &[f32],
        is_first_iter: bool,
        compute_logits: bool,
    ) -> Result<MtpStepOutput, String> {
        Glm5FullModel::step_mtp(self, token_id, prev_hidden, is_first_iter, compute_logits)
    }

    fn sync_mtp_kv_only(&mut self, token_id: u32, prev_hidden: &[f32]) -> Result<(), String> {
        Glm5FullModel::sync_mtp_kv_only(self, token_id, prev_hidden)
    }

    fn sync_mtp_kv_batch(&mut self, items: &[(u32, &[f32])]) -> Result<(), String> {
        Glm5FullModel::sync_mtp_kv_batch(self, items)
    }

    fn mtp_kv_len(&self) -> usize {
        Glm5FullModel::mtp_kv_len(self)
    }

    fn rollback_mtp_kv(&mut self, new_len: usize) {
        Glm5FullModel::rollback_mtp_kv(self, new_len)
    }

    fn set_prefill_mode(&mut self, in_prefill: bool) {
        self.in_prefill = in_prefill;
    }

    fn on_prefill_complete(&mut self) {
        self.in_prefill = false;
        self.profile.reset_timing_only();
    }

    fn supports_fast_gpu_sampling(&self) -> bool {
        self.is_fast_gpu_sampling_available()
    }

    fn forward_target_batch_sampled(
        &mut self,
        token_ids: &[u32],
        commit_immediately: bool,
        logits_mode: LogitsMode,
        sampling: &SamplingConfig,
        prefix_seen: &[u32],
    ) -> Result<FastTargetOutput, String> {
        Glm5FullModel::forward_target_batch_sampled(
            self,
            token_ids,
            commit_immediately,
            logits_mode,
            sampling,
            prefix_seen,
        )
    }

    fn step_mtp_sampled(
        &mut self,
        token_id: u32,
        prev_hidden: &[f32],
        is_first_iter: bool,
        compute_logits: bool,
        sampling: &SamplingConfig,
        seen_tokens: &[u32],
    ) -> Result<FastMtpOutput, String> {
        Glm5FullModel::step_mtp_sampled(
            self,
            token_id,
            prev_hidden,
            is_first_iter,
            compute_logits,
            sampling,
            seen_tokens,
        )
    }

    fn step_mtp_with_kv_sync(
        &mut self,
        sync_token_id: u32,
        sync_prev_hidden: &[f32],
        token_id: u32,
        prev_hidden: &[f32],
        is_first_iter: bool,
        compute_logits: bool,
        sampling: &SamplingConfig,
        seen_tokens: &[u32],
    ) -> Result<FastMtpOutput, String> {
        Glm5FullModel::step_mtp_with_kv_sync(
            self,
            sync_token_id,
            sync_prev_hidden,
            token_id,
            prev_hidden,
            is_first_iter,
            compute_logits,
            sampling,
            seen_tokens,
        )
    }

    fn step_mtp_with_kv_sync_batch(
        &mut self,
        sync_items: &[(u32, &[f32])],
        token_id: u32,
        prev_hidden: &[f32],
        is_first_iter: bool,
        compute_logits: bool,
        sampling: &SamplingConfig,
        seen_tokens: &[u32],
    ) -> Result<FastMtpOutput, String> {
        Glm5FullModel::step_mtp_with_kv_sync_batch(
            self,
            sync_items,
            token_id,
            prev_hidden,
            is_first_iter,
            compute_logits,
            sampling,
            seen_tokens,
        )
    }
}

/// Exact $T_{\text{cal}} = 0.50$ odds-sharpening calibration for greedy `mtp_chain_conf`:
/// maps raw softmax `p` to `1 / (1 + ((1 - p) / p)^2)` (`0.50 -> 0.50`, `0.60 -> 0.69`,
/// `0.70 -> 0.84`, `0.80 -> 0.94`), aligning conservative raw argmax probabilities with empirical
/// greedy target-agreement rates for `B=3`/`B=4` chaining (100% lossless!).
#[inline]
fn calibrate_greedy_chain_prob(p: f32) -> f32 {
    let p = if p.is_finite() {
        p.clamp(1e-6, 1.0 - 1e-6)
    } else {
        1e-6
    };
    let r = (1.0 - p) / p;
    1.0 / (1.0 + r * r)
}

/// Reason why generation terminated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    Eos(u32),
    MaxNewTokens,
    EmptyPrompt,
}

/// High-level generation settings for [`Glm5GenerationRunner`].
#[derive(Clone, Debug)]
pub struct GenerateConfig {
    /// Maximum number of new tokens to generate (excluding EOS if `stop_on_eos` triggers).
    pub max_new_tokens: usize,
    /// Speculative verification batch size (`1..=8`): `1` = pure decode; `4` or `8` = N-gram / Layer 45 MTP
    /// drafts up to `spec_batch - 1` tokens and target verifies in ONE pass.
    pub spec_batch: usize,
    /// Token sampling configuration (temperature, top_p, top_k, repetition_penalty, seed).
    pub sampling: SamplingConfig,
    /// Stop / EOS token IDs (defaults to `GLM-5.3-Flash` `[154820, 154827, 154829]`).
    pub eos_token_ids: Vec<u32>,
    /// Optional cache-aware MTP draft steering strength (`0.0` = disabled).
    pub cache_bonus_lambda: f32,
    /// Warm Layer 45 MTP's KV cache on prompt tokens during prefill when `spec_batch > 1`.
    pub prefill_mtp: bool,
    /// Omit special/control tokens when streaming decoded text pieces.
    pub skip_special_tokens: bool,
    /// Reset KV/KDA caches before prefill (default `true`).
    pub reset_cache_before_generate: bool,
    /// Enable zero-overhead rolling hash N-gram suffix drafting on greedy mode (default `true`).
    pub use_ngram_draft: bool,
    /// Minimum greedy softmax confidence to continue drafting additional MTP tokens (`0.0` = always draft full `spec_batch - 1`, default `0.02`).
    pub mtp_min_conf: f32,
    /// Minimum cumulative confidence (`prod_{i=0..=step} conf_i`) required to append chained MTP
    /// drafts `step >= 1` (`d_1, d_2, ...`) and to invoke the next chained MTP step (`0.0` = disabled).
    /// Prevents low-probability chained drafts from inflating CPU/NVMe MoE batch width while
    /// preserving full `B=3`/`B=4` bursts on high-confidence syntax/boilerplate (100% lossless!).
    pub mtp_chain_conf: f32,
    /// Log the first 8 speculative rounds (`[MTP-DBG] draft_ids=... target_ids=... accept=k/n`) to stderr.
    pub debug_mtp: bool,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 256,
            spec_batch: 4,
            sampling: SamplingConfig::default(),
            eos_token_ids: EOS_TOKEN_IDS.to_vec(),
            cache_bonus_lambda: 0.0,
            prefill_mtp: true,
            skip_special_tokens: true,
            reset_cache_before_generate: true,
            use_ngram_draft: true,
            mtp_min_conf: 0.02,
            mtp_chain_conf: 0.0,
            debug_mtp: false,
        }
    }
}

/// End-to-end generation telemetry returned by [`Glm5GenerationRunner::generate_streaming`].
#[derive(Clone, Debug)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tps: f64,
    pub mean_mtp_accept: f64,
    pub vram_hit_rate: f64,
    pub ram_hit_rate: f64,
    pub ssd_miss_rate: f64,
    pub mtp_rounds: usize,
    pub stop_reason: StopReason,
    pub generated_token_ids: Vec<u32>,
}

/// Stateful autoregressive + `B=1..=8` Layer 45 MTP / N-gram speculative generation driver.
pub struct Glm5GenerationRunner<'a, B: GenerationBackend = Glm5FullModel> {
    backend: &'a mut B,
}

impl<'a, B: GenerationBackend> Glm5GenerationRunner<'a, B> {
    pub fn new(backend: &'a mut B) -> Self {
        Self { backend }
    }

    pub fn backend(&self) -> &B {
        self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        self.backend
    }

    /// Format a `GLM-5.3-Flash` coding prompt with `tokenizer` and stream generated tokens.
    pub fn generate_coding_prompt_streaming<F>(
        &mut self,
        tokenizer: &Glm5Tokenizer,
        system: &str,
        user: &str,
        effort: ReasoningEffort,
        config: &GenerateConfig,
        on_token: F,
    ) -> Result<GenerateStats, String>
    where
        F: FnMut(u32, &str),
    {
        let prompt_ids = tokenizer.format_coding_prompt_with_effort(system, user, effort);
        self.generate_streaming(&prompt_ids, Some(tokenizer), config, on_token)
    }

    /// Run full prompt prefill (chunks of `8`) + streaming decode (`spec_batch = 1..=8`,
    /// N-gram suffix + Layer 45 MTP lossless speculative decoding with atomic KDA + MLA + MTP rollback).
    pub fn generate_streaming<F>(
        &mut self,
        prompt_tokens: &[u32],
        tokenizer: Option<&Glm5Tokenizer>,
        config: &GenerateConfig,
        mut on_token: F,
    ) -> Result<GenerateStats, String>
    where
        F: FnMut(u32, &str),
    {
        if prompt_tokens.is_empty() {
            return Ok(GenerateStats {
                prompt_tokens: 0,
                generated_tokens: 0,
                prefill_ms: 0.0,
                decode_ms: 0.0,
                decode_tps: 0.0,
                mean_mtp_accept: 0.0,
                vram_hit_rate: 0.0,
                ram_hit_rate: 0.0,
                ssd_miss_rate: 0.0,
                mtp_rounds: 0,
                stop_reason: StopReason::EmptyPrompt,
                generated_token_ids: Vec::new(),
            });
        }

        if config.reset_cache_before_generate {
            self.backend.reset_state()?;
        }

        let spec_batch = config.spec_batch.clamp(1, MAX_BATCH);
        let greedy_mode = config.sampling.temperature <= 0.0;
        let use_mtp = spec_batch > 1 && self.backend.has_mtp();
        let use_ngram = spec_batch > 1 && config.use_ngram_draft && greedy_mode;
        let use_spec = use_mtp || use_ngram;
        let can_fast_gpu = self.backend.supports_fast_gpu_sampling()
            && (config.sampling.top_k == 0 || config.sampling.top_k <= 64);
        let mut rng = Rng::new(config.sampling.seed);

        let mut total_vram_hits = 0u64;
        let mut total_ram_hits = 0u64;
        let mut total_ssd_misses = 0u64;

        // --------------------------------------------------------------------
        // 1. Batched Prefill (chunks of <= 8 tokens, causal KDA WY + MLA)
        // --------------------------------------------------------------------
        let t_prefill = Instant::now();
        self.backend.set_prefill_mode(true);
        let n_prompt = prompt_tokens.len();
        let mut last_hidden: Vec<f32> = Vec::new();
        let mut first_tok_opt: Option<u32> = None;
        let mut prompt_hiddens: Vec<Vec<f32>> = if use_mtp && config.prefill_mtp {
            Vec::with_capacity(n_prompt)
        } else {
            Vec::new()
        };

        let mut pos = 0usize;
        while pos < n_prompt {
            let chunk_end = (pos + MAX_BATCH).min(n_prompt);
            let is_last = chunk_end == n_prompt;
            let mode = if is_last {
                LogitsMode::LastOnly
            } else {
                LogitsMode::None
            };
            if can_fast_gpu {
                let out = self.backend.forward_target_batch_sampled(
                    &prompt_tokens[pos..chunk_end],
                    true,
                    mode,
                    &config.sampling,
                    &[],
                )?;
                total_vram_hits += out.vram_hits;
                total_ram_hits += out.ram_hits;
                total_ssd_misses += out.ssd_misses;

                if use_mtp && config.prefill_mtp {
                    for h in &out.hidden_states {
                        prompt_hiddens.push(h.clone());
                    }
                }
                if is_last {
                    last_hidden = out.hidden_states.into_iter().last().unwrap();
                    let tok = match out.sampled.into_iter().next().unwrap() {
                        SampledLogits::Greedy { token_id, .. } => token_id,
                        SampledLogits::TopK(pairs) => {
                            let dist = config.sampling.topk_to_sparse_probs(&pairs);
                            sample_sparse_categorical(&dist, &mut rng)
                        }
                    };
                    first_tok_opt = Some(tok);
                }
            } else {
                let out = self
                    .backend
                    .forward_target_batch(&prompt_tokens[pos..chunk_end], true, mode)?;
                total_vram_hits += out.vram_hits;
                total_ram_hits += out.ram_hits;
                total_ssd_misses += out.ssd_misses;

                if use_mtp && config.prefill_mtp {
                    for h in &out.hidden_states {
                        prompt_hiddens.push(h.clone());
                    }
                }
                if is_last {
                    last_hidden = out.hidden_states.into_iter().last().unwrap();
                    let first_logits = out.logits.into_iter().next().unwrap();
                    first_tok_opt = Some(config.sampling.sample_single_fast(
                        &first_logits,
                        &[],
                        &mut rng,
                    ));
                }
            }
            pos = chunk_end;
        }

        // Warm Layer 45 MTP KV cache on `(prompt[i+1], h[i])` for `i = 0..n_prompt-1` in B<=8 batches!
        if use_mtp && config.prefill_mtp && n_prompt > 1 {
            let sync_items: Vec<(u32, &[f32])> = (0..(n_prompt - 1))
                .map(|i| (prompt_tokens[i + 1], prompt_hiddens[i].as_slice()))
                .collect();
            self.backend.sync_mtp_kv_batch(&sync_items)?;
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        self.backend.on_prefill_complete();

        // --------------------------------------------------------------------
        // 2. Sample First Token + Decode Loop (`spec_batch = 1..=8`, N-gram + MTP)
        // --------------------------------------------------------------------
        let t_decode = Instant::now();
        // `all_seen` tracks prompt + generated tokens for N-gram suffix drafting;
        // `rep_seen` tracks ONLY generated ordinary tokens (`< BASE_VOCAB_SIZE`) so repetition
        // penalty NEVER penalizes prompt identifiers (`RingBuffer`, `push`, `pop`) or `EOS(154827)`!
        let mut all_seen: Vec<u32> = prompt_tokens.to_vec();
        let mut rep_seen: Vec<u32> = Vec::with_capacity(config.max_new_tokens.min(1024));
        let mut generated_ids: Vec<u32> = Vec::with_capacity(config.max_new_tokens.min(1024));
        let mut prev_decoded_len = 0usize;
        let mut stop_reason = StopReason::MaxNewTokens;
        let mut ngram = NgramSuffixDrafter::new();
        let mut pending_mtp_sync: Vec<(u32, Vec<f32>)> = Vec::new();

        let is_eos = |tok: u32| -> bool { config.eos_token_ids.contains(&tok) };

        let mut emit_token = |tok: u32,
                              gen_ids: &mut Vec<u32>,
                              seen: &mut Vec<u32>,
                              rep: &mut Vec<u32>,
                              prev_len: &mut usize|
         -> Option<StopReason> {
            if is_eos(tok) {
                return Some(StopReason::Eos(tok));
            }
            gen_ids.push(tok);
            seen.push(tok);
            if (tok as usize) < BASE_VOCAB_SIZE {
                rep.push(tok);
            }
            if let Some(tz) = tokenizer {
                let full = if config.skip_special_tokens {
                    tz.decode_skip_special(gen_ids)
                } else {
                    tz.decode(gen_ids)
                };
                // Avoid emitting a trailing U+FFFD replacement char mid multi-byte UTF-8 sequence.
                let safe_end = if full.ends_with('\u{FFFD}') {
                    full.len() - '\u{FFFD}'.len_utf8()
                } else {
                    full.len()
                };
                if safe_end > *prev_len
                    && full.is_char_boundary(*prev_len)
                    && full.is_char_boundary(safe_end)
                {
                    on_token(tok, &full[*prev_len..safe_end]);
                    *prev_len = safe_end;
                } else {
                    on_token(tok, "");
                }
            } else {
                on_token(tok, "");
            }
            if gen_ids.len() >= config.max_new_tokens {
                return Some(StopReason::MaxNewTokens);
            }
            None
        };

        let mut mtp_rounds = 0usize;
        let mut mtp_total_accepted = 0usize;

        if config.max_new_tokens > 0 {
            let first_tok = first_tok_opt.unwrap();

            if let Some(reason) = emit_token(
                first_tok,
                &mut generated_ids,
                &mut all_seen,
                &mut rep_seen,
                &mut prev_decoded_len,
            ) {
                stop_reason = reason;
            } else {
                let mut t_last = first_tok;
                let mut h_prev = last_hidden;

                'decode: while generated_ids.len() < config.max_new_tokens {
                    let remaining = config.max_new_tokens - generated_ids.len();
                    let max_draft = (spec_batch - 1).min(remaining.saturating_sub(1));

                    let mut draft_tokens: Vec<u32> = Vec::new();
                    let mut draft_confs: Vec<f32> = Vec::new();
                    let mut draft_dense_probs: Vec<Vec<f32>> = Vec::new();
                    let mut draft_sparse_probs: Vec<Vec<(u32, f32)>> = Vec::new();
                    let mut mtp_draft_steps = 0usize;
                    let mut mtp_base = 0usize;
                    let mut draft_src = "none";

                    if use_spec && max_draft > 0 {
                        if use_ngram {
                            ngram.ingest(&all_seen);
                            let cand = ngram.propose(&all_seen, max_draft, &config.eos_token_ids);
                            if cand.len() >= 2 {
                                draft_tokens = cand;
                                draft_src = "ngram";
                                mtp_base = self.backend.mtp_kv_len();
                            }
                        }

                        if draft_tokens.is_empty() && use_mtp {
                            // Lazily flush any deferred MTP KV entries from prior N-gram / full-accept rounds.
                            // When fast GPU sampling is active (without dense cache-steering), hold back up to
                            // `MAX_BATCH - 1 = 7` pending sync entries so `step == 0` fuses them with `cur_tok`
                            // through a single `B <= 8` `eh_proj` pass (saving 64 MiB BF16 VRAM reads!).
                            let mut fused_sync_items: Vec<(u32, Vec<f32>)> = Vec::new();
                            if config.prefill_mtp {
                                let can_fuse = !pending_mtp_sync.is_empty()
                                    && can_fast_gpu
                                    && config.cache_bonus_lambda <= 0.0;
                                if can_fuse {
                                    let max_fuse = MAX_BATCH - 1;
                                    if pending_mtp_sync.len() > max_fuse {
                                        let split = pending_mtp_sync.len() - max_fuse;
                                        let leading: Vec<(u32, Vec<f32>)> =
                                            pending_mtp_sync.drain(..split).collect();
                                        let refs: Vec<(u32, &[f32])> = leading
                                            .iter()
                                            .map(|(t, h)| (*t, h.as_slice()))
                                            .collect();
                                        self.backend.sync_mtp_kv_batch(&refs)?;
                                    }
                                    fused_sync_items = std::mem::take(&mut pending_mtp_sync);
                                } else if !pending_mtp_sync.is_empty() {
                                    let drained: Vec<(u32, Vec<f32>)> =
                                        std::mem::take(&mut pending_mtp_sync);
                                    let refs: Vec<(u32, &[f32])> = drained
                                        .iter()
                                        .map(|(t, h)| (*t, h.as_slice()))
                                        .collect();
                                    self.backend.sync_mtp_kv_batch(&refs)?;
                                }
                            } else {
                                pending_mtp_sync.clear();
                            }

                            mtp_base = self.backend.mtp_kv_len() + fused_sync_items.len();
                            draft_src = "mtp";
                            let mut cur_tok = t_last;
                            let mut cur_h = h_prev.clone();
                            let mut draft_rep_seen = rep_seen.clone();
                            let mut cum_conf = 1.0f32;

                            for step in 0..max_draft {
                                let cache_scores = if config.cache_bonus_lambda > 0.0 {
                                    self.backend.draft_cache_hit_scores(step)
                                } else {
                                    None
                                };
                                let use_fast_step = can_fast_gpu && cache_scores.is_none();

                                let (d_tok, top1_conf, tok_prob, next_h) = if use_fast_step {
                                    let mo = if step == 0 {
                                        let sync_batch = std::mem::take(&mut fused_sync_items);
                                        if !sync_batch.is_empty() {
                                            let sync_refs: Vec<(u32, &[f32])> = sync_batch
                                                .iter()
                                                .map(|(t, h)| (*t, h.as_slice()))
                                                .collect();
                                            self.backend.step_mtp_with_kv_sync_batch(
                                                &sync_refs,
                                                cur_tok,
                                                &cur_h,
                                                true,
                                                true,
                                                &config.sampling,
                                                &draft_rep_seen,
                                            )?
                                        } else {
                                            self.backend.step_mtp_sampled(
                                                cur_tok,
                                                &cur_h,
                                                true,
                                                true,
                                                &config.sampling,
                                                &draft_rep_seen,
                                            )?
                                        }
                                    } else {
                                        self.backend.step_mtp_sampled(
                                            cur_tok,
                                            &cur_h,
                                            false,
                                            true,
                                            &config.sampling,
                                            &draft_rep_seen,
                                        )?
                                    };
                                    total_vram_hits += mo.vram_hits;
                                    total_ram_hits += mo.ram_hits;
                                    total_ssd_misses += mo.ssd_misses;
                                    match mo.sampled.unwrap() {
                                        SampledLogits::Greedy {
                                            token_id,
                                            confidence,
                                        } => (token_id, confidence, confidence, mo.next_hidden),
                                        SampledLogits::TopK(pairs) => {
                                            let dist = config.sampling.topk_to_sparse_probs(&pairs);
                                            let tok = sample_sparse_categorical(&dist, &mut rng);
                                            let (top1_p, tok_p) =
                                                raw_topk_conf_and_prob(&pairs, tok);
                                            draft_sparse_probs.push(dist);
                                            (tok, top1_p, tok_p, mo.next_hidden)
                                        }
                                    }
                                } else {
                                    let mo = self.backend.step_mtp(
                                        cur_tok,
                                        &cur_h,
                                        step == 0,
                                        true,
                                    )?;
                                    total_vram_hits += mo.vram_hits;
                                    total_ram_hits += mo.ram_hits;
                                    total_ssd_misses += mo.ssd_misses;
                                    let d_logits = mo.logits.as_ref().unwrap();
                                    if greedy_mode && cache_scores.is_none() {
                                        let SampledLogits::Greedy {
                                            token_id,
                                            confidence,
                                        } = sample_single_logits_cpu(
                                            d_logits,
                                            &config.sampling,
                                            &draft_rep_seen,
                                        )
                                        else {
                                            unreachable!()
                                        };
                                        (token_id, confidence, confidence, mo.next_hidden)
                                    } else {
                                        let raw_q = config
                                            .sampling
                                            .logits_to_probs(d_logits, &draft_rep_seen);
                                        let q = if let Some(hits) = cache_scores {
                                            steer_draft_probs(
                                                &raw_q,
                                                &hits,
                                                config.cache_bonus_lambda,
                                            )
                                        } else {
                                            raw_q
                                        };
                                        let tok = if greedy_mode {
                                            q.iter().position(|&p| p > 0.5).unwrap_or(0) as u32
                                        } else {
                                            sample_categorical(&q, &mut rng)
                                        };
                                        let (top1_p, tok_p) = raw_dense_conf_and_prob(
                                            d_logits,
                                            &draft_rep_seen,
                                            config.sampling.repetition_penalty,
                                            tok,
                                        );
                                        draft_dense_probs.push(q);
                                        (tok, top1_p, tok_p, mo.next_hidden)
                                    }
                                };

                                mtp_draft_steps += 1;
                                let step_chain_prob = if greedy_mode {
                                    calibrate_greedy_chain_prob(tok_prob)
                                } else {
                                    tok_prob
                                };
                                cum_conf *= step_chain_prob;
                                // Gate BEFORE pushing: reject low-confidence drafts (`top1_conf < mtp_min_conf`)
                                // and chained drafts (`step >= 1 && cum_conf < mtp_chain_conf`). On `step == 0`,
                                // leaving `draft_tokens` empty triggers fast high-precision `CAP B=1` (full-width
                                // `keep_k = 2048`, Pure-Q2 Ranks #1..#2 exact + `max_renorm <= 1.25`, preserving
                                // `adaptive_k` in fast mode) instead of wasting a doomed `B=2` pass!
                                if (config.mtp_min_conf > 0.0 && top1_conf < config.mtp_min_conf)
                                    || (step >= 1
                                        && config.mtp_chain_conf > 0.0
                                        && cum_conf < config.mtp_chain_conf)
                                {
                                    if draft_sparse_probs.len() > draft_tokens.len() {
                                        draft_sparse_probs.pop();
                                    }
                                    if draft_dense_probs.len() > draft_tokens.len() {
                                        draft_dense_probs.pop();
                                    }
                                    break;
                                }

                                draft_tokens.push(d_tok);
                                if config.debug_mtp {
                                    draft_confs.push(top1_conf);
                                }
                                if (d_tok as usize) < BASE_VOCAB_SIZE {
                                    draft_rep_seen.push(d_tok);
                                }
                                cur_tok = d_tok;
                                cur_h = next_h;

                                if is_eos(d_tok) {
                                    break;
                                }
                                if greedy_mode && draft_dense_probs.is_empty() {
                                    // If accepted `d_0` (or `d_0, d_1`) triggers a 4/3-gram suffix match on greedy,
                                    // extend remaining draft slots for free BEFORE checking `mtp_chain_conf` so
                                    // zero-cost suffix extensions aren't blocked when `cum_conf < mtp_chain_conf`!
                                    if use_ngram && step <= 1 && draft_tokens.len() < max_draft {
                                        let ext = ngram.propose_after_extra(
                                            &all_seen,
                                            &draft_tokens,
                                            max_draft - draft_tokens.len(),
                                            &config.eos_token_ids,
                                        );
                                        if !ext.is_empty() {
                                            draft_src = "mtp+ngram";
                                            draft_tokens.extend_from_slice(&ext);
                                            break;
                                        }
                                    }
                                }
                                // Skip invoking the next chained MTP step if cumulative confidence
                                // is already below `mtp_chain_conf` (impossible to pass!).
                                if config.mtp_chain_conf > 0.0 && cum_conf < config.mtp_chain_conf {
                                    break;
                                }
                            }
                        }
                    }

                    if draft_tokens.is_empty() {
                        // Confidence-Adaptive Precision (CAP): when Layer 45 MTP has low confidence
                        // (`conf < mtp_min_conf`) and emits 0 drafts, this `B=1` token is a high-entropy
                        // decision point (algorithm choice, API, control flow). Passing `LogitsMode::LastOnly`
                        // triggers full-width Pure-Q2 (`keep_k=2048, top_k=8`, Ranks #1..#2 exact Q2,
                        // `max_renorm <= 1.25`, preserving `adaptive_k` in fast mode or 100% exact Top-8
                        // in `--exact` mode) on ONLY this 1 critical token, while high-confidence `B>1`
                        // batches run at full speed!
                        let (next_tok, next_h) = if can_fast_gpu {
                            let out = self.backend.forward_target_batch_sampled(
                                &[t_last],
                                true,
                                LogitsMode::LastOnly,
                                &config.sampling,
                                &rep_seen,
                            )?;
                            total_vram_hits += out.vram_hits;
                            total_ram_hits += out.ram_hits;
                            total_ssd_misses += out.ssd_misses;
                            let tok = match out.sampled.into_iter().next().unwrap() {
                                SampledLogits::Greedy { token_id, .. } => token_id,
                                SampledLogits::TopK(pairs) => {
                                    let dist = config.sampling.topk_to_sparse_probs(&pairs);
                                    sample_sparse_categorical(&dist, &mut rng)
                                }
                            };
                            (tok, out.hidden_states.into_iter().next().unwrap())
                        } else {
                            let out = self.backend.forward_target_batch(
                                &[t_last],
                                true,
                                LogitsMode::LastOnly,
                            )?;
                            total_vram_hits += out.vram_hits;
                            total_ram_hits += out.ram_hits;
                            total_ssd_misses += out.ssd_misses;
                            let tok = config.sampling.sample_single_fast(
                                &out.logits[0],
                                &rep_seen,
                                &mut rng,
                            );
                            (tok, out.hidden_states.into_iter().next().unwrap())
                        };

                        if use_mtp && config.prefill_mtp && mtp_draft_steps == 0 {
                            pending_mtp_sync.push((t_last, h_prev));
                        }
                        h_prev = next_h;
                        t_last = next_tok;

                        if let Some(reason) = emit_token(
                            next_tok,
                            &mut generated_ids,
                            &mut all_seen,
                            &mut rep_seen,
                            &mut prev_decoded_len,
                        ) {
                            stop_reason = reason;
                            break 'decode;
                        }
                    } else {
                        // Speculative B = 1 + k_draft verification pass (deferred commit!)
                        let k_draft = draft_tokens.len();
                        let mut verify_ids = Vec::with_capacity(1 + k_draft);
                        verify_ids.push(t_last);
                        verify_ids.extend_from_slice(&draft_tokens);

                        let (acc, emitted_tokens, final_token, target_hiddens, dbg_target_ids) =
                            if greedy_mode && draft_dense_probs.is_empty() {
                                let (target_hiddens, target_ids, drop_r0_mask) = if can_fast_gpu {
                                    let v_out = self.backend.forward_target_batch_sampled(
                                        &verify_ids,
                                        false,
                                        LogitsMode::All,
                                        &config.sampling,
                                        &rep_seen,
                                    )?;
                                    total_vram_hits += v_out.vram_hits;
                                    total_ram_hits += v_out.ram_hits;
                                    total_ssd_misses += v_out.ssd_misses;
                                    let tids: Vec<u32> = v_out
                                        .sampled
                                        .into_iter()
                                        .map(|s| match s {
                                            SampledLogits::Greedy { token_id, .. } => token_id,
                                            SampledLogits::TopK(p) => p.first().map_or(0, |&(id, _)| id),
                                        })
                                        .collect();
                                    (v_out.hidden_states, tids, v_out.dropped_rank0_mask)
                                } else {
                                    let v_out = self.backend.forward_target_batch(
                                        &verify_ids,
                                        false,
                                        LogitsMode::All,
                                    )?;
                                    total_vram_hits += v_out.vram_hits;
                                    total_ram_hits += v_out.ram_hits;
                                    total_ssd_misses += v_out.ssd_misses;
                                    let mut tids = Vec::with_capacity(1 + k_draft);
                                    let mut prefix_rep_seen = rep_seen.clone();
                                    for i in 0..=k_draft {
                                        tids.push(config.sampling.sample_single_fast(
                                            &v_out.logits[i],
                                            &prefix_rep_seen,
                                            &mut rng,
                                        ));
                                        if i < k_draft && (draft_tokens[i] as usize) < BASE_VOCAB_SIZE {
                                            prefix_rep_seen.push(draft_tokens[i]);
                                        }
                                    }
                                    (v_out.hidden_states, tids, v_out.dropped_rank0_mask)
                                };

                                // Rank-1 Integrity-Guarded Speculative Commit: never commit a draft
                                // token `t = acc + 1` (or sample `final_tok` from it) if ANY MoE
                                // layer dropped its Rank #1 expert or lost >35% routing weight!
                                let mut max_clean_acc = 0usize;
                                while max_clean_acc < k_draft
                                    && (drop_r0_mask & (1u8 << (max_clean_acc + 1))) == 0
                                {
                                    max_clean_acc += 1;
                                }
                                let mut acc = 0usize;
                                let mut emitted = Vec::with_capacity(max_clean_acc + 1);
                                while acc < max_clean_acc && target_ids[acc] == draft_tokens[acc] {
                                    emitted.push(draft_tokens[acc]);
                                    acc += 1;
                                }
                                let final_tok = target_ids[acc];
                                emitted.push(final_tok);
                                (acc, emitted, final_tok, target_hiddens, target_ids)
                            } else if !draft_sparse_probs.is_empty() && can_fast_gpu {
                                let v_out = self.backend.forward_target_batch_sampled(
                                    &verify_ids,
                                    false,
                                    LogitsMode::All,
                                    &config.sampling,
                                    &rep_seen,
                                )?;
                                total_vram_hits += v_out.vram_hits;
                                total_ram_hits += v_out.ram_hits;
                                total_ssd_misses += v_out.ssd_misses;

                                let mut max_clean_acc = 0usize;
                                while max_clean_acc < k_draft
                                    && (v_out.dropped_rank0_mask & (1u8 << (max_clean_acc + 1))) == 0
                                {
                                    max_clean_acc += 1;
                                }

                                let mut target_sparse = Vec::with_capacity(1 + k_draft);
                                let mut dbg_tids = Vec::with_capacity(1 + k_draft);
                                for s in v_out.sampled {
                                    match s {
                                        SampledLogits::TopK(pairs) => {
                                            dbg_tids.push(pairs.first().map_or(0, |&(id, _)| id));
                                            target_sparse
                                                .push(config.sampling.topk_to_sparse_probs(&pairs));
                                        }
                                        SampledLogits::Greedy { token_id, .. } => {
                                            dbg_tids.push(token_id);
                                            target_sparse.push(vec![(token_id, 1.0)]);
                                        }
                                    }
                                }
                                let (acc, emitted, final_tok) = if max_clean_acc == 0 {
                                    let tok = sample_sparse_categorical(&target_sparse[0], &mut rng);
                                    (0, vec![tok], tok)
                                } else {
                                    lossless_rejection_sample_sparse(
                                        &draft_tokens[..max_clean_acc],
                                        &draft_sparse_probs[..max_clean_acc],
                                        &target_sparse[..=max_clean_acc],
                                        &mut rng,
                                    )
                                };
                                (acc, emitted, final_tok, v_out.hidden_states, dbg_tids)
                            } else {
                                let v_out = self.backend.forward_target_batch(
                                    &verify_ids,
                                    false,
                                    LogitsMode::All,
                                )?;
                                total_vram_hits += v_out.vram_hits;
                                total_ram_hits += v_out.ram_hits;
                                total_ssd_misses += v_out.ssd_misses;

                                let mut max_clean_acc = 0usize;
                                while max_clean_acc < k_draft
                                    && (v_out.dropped_rank0_mask & (1u8 << (max_clean_acc + 1))) == 0
                                {
                                    max_clean_acc += 1;
                                }

                                let mut target_probs = Vec::with_capacity(1 + k_draft);
                                let mut dbg_tids = Vec::with_capacity(1 + k_draft);
                                let mut prefix_rep_seen = rep_seen.clone();
                                for i in 0..=k_draft {
                                    let tp = config
                                        .sampling
                                        .logits_to_probs(&v_out.logits[i], &prefix_rep_seen);
                                    let top1 = tp
                                        .iter()
                                        .enumerate()
                                        .max_by(|a, b| a.1.total_cmp(b.1))
                                        .map_or(0, |(idx, _)| idx as u32);
                                    dbg_tids.push(top1);
                                    target_probs.push(tp);
                                    if i < k_draft && (draft_tokens[i] as usize) < BASE_VOCAB_SIZE {
                                        prefix_rep_seen.push(draft_tokens[i]);
                                    }
                                }
                                if max_clean_acc == 0 {
                                    let tok = sample_categorical(&target_probs[0], &mut rng);
                                    (0, vec![tok], tok, v_out.hidden_states, dbg_tids)
                                } else {
                                    let res = lossless_rejection_sample(
                                        &draft_tokens[..max_clean_acc],
                                        &draft_dense_probs[..max_clean_acc],
                                        &target_probs[..=max_clean_acc],
                                        &mut rng,
                                    );
                                    (
                                        res.accept_count,
                                        res.emitted_tokens,
                                        res.final_token,
                                        v_out.hidden_states,
                                        dbg_tids,
                                    )
                                }
                            };

                        if config.debug_mtp && mtp_rounds < 8 {
                            let conf_s: Vec<String> = draft_confs.iter().map(|c| format!("{c:.2}")).collect();
                            eprintln!(
                                "[MTP-DBG] round={} src={} draft_ids={:?} confs=[{}] target_ids={:?} accept={}/{}",
                                mtp_rounds, draft_src, draft_tokens, conf_s.join(","), dbg_target_ids, acc, k_draft
                            );
                        }

                        mtp_rounds += 1;
                        mtp_total_accepted += acc;

                        // Emit accepted prefix + final/bonus token, stopping immediately on EOS or
                        // `max_new_tokens`, and compute exact `target_commit`.
                        let mut done = false;
                        let mut target_commit = acc + 1;
                        for (idx, &tok) in emitted_tokens.iter().enumerate() {
                            if let Some(reason) = emit_token(
                                tok,
                                &mut generated_ids,
                                &mut all_seen,
                                &mut rep_seen,
                                &mut prev_decoded_len,
                            ) {
                                stop_reason = reason;
                                target_commit = idx + 1;
                                done = true;
                                break;
                            }
                        }

                        // Atomic commit/rollback across ALL 34 KDA + 11 MLA + Layer 45 MTP!
                        // Keep only MTP KV slot 0 (which used exact target `h_prev`); sync accepted
                        // tokens `1..target_commit` lazily with true `target_hiddens` to prevent drift.
                        self.backend.commit_or_rollback_target(target_commit)?;
                        if use_mtp {
                            let mtp_keep = 1usize.min(target_commit).min(mtp_draft_steps);
                            if mtp_draft_steps > 0 {
                                self.backend.rollback_mtp_kv(mtp_base + mtp_keep);
                            }
                            if !done && config.prefill_mtp {
                                for j in mtp_keep..target_commit {
                                    if j == 0 {
                                        pending_mtp_sync.push((t_last, h_prev.clone()));
                                    } else {
                                        pending_mtp_sync.push((
                                            draft_tokens[j - 1],
                                            target_hiddens[j - 1].clone(),
                                        ));
                                    }
                                }
                            }
                        }

                        if done {
                            break 'decode;
                        }

                        h_prev = target_hiddens[acc].clone();
                        t_last = final_token;
                    }
                }
            }
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let gen_count = generated_ids.len();
        let decode_tps = if decode_ms > 0.0 && gen_count > 0 {
            (gen_count as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let mean_mtp_accept = if mtp_rounds > 0 {
            (mtp_total_accepted as f64) / (mtp_rounds as f64)
        } else {
            0.0
        };
        let total_tier_events = total_vram_hits + total_ram_hits + total_ssd_misses;
        let (vram_hit_rate, ram_hit_rate, ssd_miss_rate) = if total_tier_events > 0 {
            let denom = total_tier_events as f64;
            (
                (total_vram_hits as f64) / denom,
                (total_ram_hits as f64) / denom,
                (total_ssd_misses as f64) / denom,
            )
        } else {
            (0.0, 0.0, 0.0)
        };

        Ok(GenerateStats {
            prompt_tokens: n_prompt,
            generated_tokens: gen_count,
            prefill_ms,
            decode_ms,
            decode_tps,
            mean_mtp_accept,
            vram_hit_rate,
            ram_hit_rate,
            ssd_miss_rate,
            mtp_rounds,
            stop_reason,
            generated_token_ids: generated_ids,
        })
    }
}

/// Silence unused helper warning if callers only inspect one of the two predicates.
#[allow(dead_code)]
fn _check_layer_partition_helpers(l: usize) -> bool {
    is_kda_layer_idx(l) || is_mla_layer_idx(l)
}

#[allow(dead_code)]
fn _next_uniform_helper(rng: &mut Rng) -> f64 {
    next_uniform_f64(rng)
}

// ============================================================================
// 8. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use flact_compile::backbone_compile::{
        write_backbone_file, BbTensorRecord, BB_Q4_GROUP_SIZE, LAYER_IDX_EMBED_HEAD,
        LAYER_IDX_FINAL_NORM,
    };
    use flact_core::q4::encode_row_q4;
    use std::fs::File;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(prefix: &str) -> Self {
            let id = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "flact_full_model_{prefix}_{}_{}",
                std::process::id(),
                id
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (x as f64, y as f64);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        if na == 0.0 || nb == 0.0 {
            0.0
        } else {
            dot / (na.sqrt() * nb.sqrt())
        }
    }

    fn f32_to_bf16_u16(v: f32) -> u16 {
        let bits = v.to_bits();
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return ((bits >> 16) | 0x0040) as u16;
        }
        let lsb = (bits >> 16) & 1;
        (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
    }

    fn encode_matrix_q4_group(
        name: &str,
        mat: &[f32],
        rows: usize,
        cols: usize,
        group_size: usize,
    ) -> BbTensorRecord {
        let gpr = cols / group_size;
        let row_bytes = cols / 2;
        let gb = group_size / 2;
        let mut packed = vec![0u8; rows * row_bytes];
        let mut scales = vec![0.0f32; rows * gpr];
        for r in 0..rows {
            for gi in 0..gpr {
                let c0 = gi * group_size;
                scales[r * gpr + gi] = encode_row_q4(
                    &mat[r * cols + c0..r * cols + c0 + group_size],
                    &mut packed[r * row_bytes + gi * gb..r * row_bytes + (gi + 1) * gb],
                );
            }
        }
        BbTensorRecord {
            name: name.to_string(),
            encoding: BbEncoding::Q4LloydGroup,
            shape: vec![rows, cols],
            group_size: group_size as u32,
            data: packed,
            scales,
        }
    }

    fn encode_matrix_bf16(name: &str, mat: &[f32], rows: usize, cols: usize) -> BbTensorRecord {
        let mut data = Vec::with_capacity(mat.len() * 2);
        for &v in mat {
            data.extend_from_slice(&f32_to_bf16_u16(v).to_le_bytes());
        }
        BbTensorRecord {
            name: name.to_string(),
            encoding: BbEncoding::Bf16,
            shape: vec![rows, cols],
            group_size: 0,
            data,
            scales: Vec::new(),
        }
    }

    fn encode_vec_f32(name: &str, v: &[f32]) -> BbTensorRecord {
        let mut data = Vec::with_capacity(v.len() * 4);
        for &x in v {
            data.extend_from_slice(&x.to_le_bytes());
        }
        BbTensorRecord {
            name: name.to_string(),
            encoding: BbEncoding::F32,
            shape: vec![v.len()],
            group_size: 0,
            data,
            scales: Vec::new(),
        }
    }

    #[test]
    fn test_embed_head_q4_and_bf16_zero_copy_lookup_and_lm_head() {
        let vocab = 64usize;
        let hidden = GLM5_HIDDEN; // 4096
        let mut rng = Rng::new(0xE3B3_D001);

        let embed_f32: Vec<f32> = (0..vocab * hidden)
            .map(|_| rng.next_normal() * 0.05)
            .collect();
        let lm_head_f32: Vec<f32> = (0..vocab * hidden)
            .map(|_| rng.next_normal() * 0.04)
            .collect();
        let norm_w: Vec<f32> = (0..hidden)
            .map(|i| 0.8 + 0.4 * ((i % 17) as f32 / 16.0))
            .collect();

        let head_rec_q4 =
            encode_matrix_q4_group("lm_head.weight", &lm_head_f32, vocab, hidden, BB_Q4_GROUP_SIZE);

        // --- Variant A: Q4LloydGroup embed_tokens + Q4LloydGroup lm_head ---
        let dir_q4 = TempDirGuard::new("embed_q4");
        let emb_rec_q4 = encode_matrix_q4_group(
            "embed_tokens.weight",
            &embed_f32,
            vocab,
            hidden,
            BB_Q4_GROUP_SIZE,
        );
        write_backbone_file(
            &dir_q4.path().join("embed_head.flact_bb"),
            LAYER_IDX_EMBED_HEAD,
            BbLayerKind::GlobalEmbedHead,
            BB_Q4_GROUP_SIZE as u32,
            &[emb_rec_q4, head_rec_q4],
        )
        .expect("write q4 embed_head");
        write_backbone_file(
            &dir_q4.path().join("final_norm.flact_bb"),
            LAYER_IDX_FINAL_NORM,
            BbLayerKind::GlobalFinalNorm,
            BB_Q4_GROUP_SIZE as u32,
            &[encode_vec_f32("norm.weight", &norm_w)],
        )
        .expect("write final_norm");

        let store_q4 = EmbedHeadStore::load_with_options(dir_q4.path(), false, 4)
            .expect("load Q4 EmbedHeadStore");
        assert_eq!(store_q4.vocab_size(), vocab);
        assert_eq!(store_q4.hidden_size(), hidden);
        assert_eq!(store_q4.embed_encoding(), BbEncoding::Q4LloydGroup);

        let mut row_out = [0.0f32; GLM5_HIDDEN];
        for &tok in &[0u32, 17, 42, 63] {
            store_q4.lookup_embed(tok, &mut row_out);
            let r = tok as usize;
            let cos = cosine(&row_out, &embed_f32[r * hidden..(r + 1) * hidden]);
            assert!(
                cos > 0.994,
                "Q4 embed row {tok} cosine too low: {cos:.6}"
            );
        }

        // Verify 4-stream init + Sum/Mean collapse + RMSNorm invariance
        let mut x4 = [0.0f32; HC_DIM];
        init_4stream_from_embed(&row_out, &mut x4);
        for s in 0..HC_MULT {
            assert_eq!(&x4[s * hidden..(s + 1) * hidden], &row_out[..]);
        }
        let mut h_sum = [0.0f32; GLM5_HIDDEN];
        let mut h_mean = [0.0f32; GLM5_HIDDEN];
        reduce_4stream_to_hidden(&x4, MhcStreamReduce::Sum, &mut h_sum);
        reduce_4stream_to_hidden(&x4, MhcStreamReduce::Mean, &mut h_mean);
        for d in 0..hidden {
            assert!((h_sum[d] - 4.0 * row_out[d]).abs() < 1e-5);
            assert!((h_mean[d] - row_out[d]).abs() < 1e-6);
        }
        let mut n_sum = vec![0.0f32; hidden];
        let mut n_mean = vec![0.0f32; hidden];
        store_q4.apply_final_norm(&h_sum, &mut n_sum);
        store_q4.apply_final_norm(&h_mean, &mut n_mean);
        assert!(
            cosine(&n_sum, &n_mean) > 0.99999,
            "final RMSNorm should be scale-invariant across Sum vs Mean collapse"
        );

        // Verify B=4 lm_head logits match FP32 reference (> 0.994 cosine)
        let batch = 4usize;
        let x_batch: Vec<f32> = (0..batch * hidden)
            .map(|_| rng.next_normal() * 0.5)
            .collect();
        let mut got_logits = vec![0.0f32; batch * vocab];
        store_q4
            .project_lm_head_batch(&x_batch, batch, &mut got_logits)
            .expect("project_lm_head_batch");
        for b in 0..batch {
            let xb = &x_batch[b * hidden..(b + 1) * hidden];
            let mut ref_logits = vec![0.0f32; vocab];
            for r in 0..vocab {
                let mut dot = 0.0f64;
                for c in 0..hidden {
                    dot += (lm_head_f32[r * hidden + c] as f64) * (xb[c] as f64);
                }
                ref_logits[r] = dot as f32;
            }
            let cos = cosine(&got_logits[b * vocab..(b + 1) * vocab], &ref_logits);
            assert!(
                cos > 0.994,
                "lm_head batch {b} logits cosine vs FP32 ref too low: {cos:.6}"
            );
        }

        // --- Variant B: Bf16 embed_tokens (exact BF16 round-trip, cos == 1.000) ---
        let dir_bf16 = TempDirGuard::new("embed_bf16");
        let emb_rec_bf16 = encode_matrix_bf16("embed_tokens.weight", &embed_f32, vocab, hidden);
        let head_rec_q4_b =
            encode_matrix_q4_group("lm_head.weight", &lm_head_f32, vocab, hidden, BB_Q4_GROUP_SIZE);
        write_backbone_file(
            &dir_bf16.path().join("embed_head.flact_bb"),
            LAYER_IDX_EMBED_HEAD,
            BbLayerKind::GlobalEmbedHead,
            BB_Q4_GROUP_SIZE as u32,
            &[emb_rec_bf16, head_rec_q4_b],
        )
        .expect("write bf16 embed_head");
        write_backbone_file(
            &dir_bf16.path().join("final_norm.flact_bb"),
            LAYER_IDX_FINAL_NORM,
            BbLayerKind::GlobalFinalNorm,
            BB_Q4_GROUP_SIZE as u32,
            &[encode_vec_f32("norm.weight", &norm_w)],
        )
        .expect("write final_norm bf16");

        let store_bf16 = EmbedHeadStore::load_with_options(dir_bf16.path(), false, 4)
            .expect("load Bf16 EmbedHeadStore");
        assert_eq!(store_bf16.embed_encoding(), BbEncoding::Bf16);
        for &tok in &[0u32, 13, 63] {
            store_bf16.lookup_embed(tok, &mut row_out);
            let r = tok as usize;
            let expected_bf16: Vec<f32> = embed_f32[r * hidden..(r + 1) * hidden]
                .iter()
                .map(|&v| bf16_to_f32(f32_to_bf16_u16(v)))
                .collect();
            assert_eq!(&row_out[..], &expected_bf16[..], "Bf16 embed lookup must be bit-exact");
            let cos = cosine(&row_out, &embed_f32[r * hidden..(r + 1) * hidden]);
            assert!(cos > 0.99999, "Bf16 embed cosine expected ~1.000, got {cos:.7}");
        }
    }

    #[test]
    fn test_dense_kda_inter12288_and_sampling_top_p() {
        // 1. Verify SamplingConfig: greedy, top_p nucleus, top_k, and repetition penalty
        let logits = vec![1.0f32, 4.2, 3.8, 0.5, -2.0, -3.5, 2.5, -1.0];

        // Greedy (`temperature <= 0.0`) deterministically picks argmax regardless of RNG seed
        let greedy_cfg = SamplingConfig::greedy();
        for seed in [1u64, 99, 12345] {
            let mut rng = Rng::new(seed);
            let (tok, probs) = greedy_cfg.sample_from_logits(&logits, &[], &mut rng);
            assert_eq!(tok, 1, "greedy must pick index 1 (logit 4.2)");
            assert_eq!(probs[1], 1.0);
            assert_eq!(probs.iter().sum::<f32>(), 1.0);
        }

        // Repetition penalty: penalizing token 1 (4.2 -> 4.2/1.5 = 2.8) flips argmax to token 2 (3.8),
        // and penalizing negative logit token 4 (-2.0 -> -2.0*1.5 = -3.0) makes it more negative!
        let mut pen_logits = logits.clone();
        SamplingConfig::apply_repetition_penalty(&mut pen_logits, &[1, 1, 4], 1.5);
        assert!((pen_logits[1] - 4.2 / 1.5).abs() < 1e-5, "duplicate seen token must be penalized once");
        assert!((pen_logits[4] - (-2.0 * 1.5)).abs() < 1e-5, "negative logit must multiply by penalty");
        let rep_cfg = SamplingConfig {
            temperature: 0.0,
            repetition_penalty: 1.5,
            ..SamplingConfig::greedy()
        };
        let mut rng_rep = Rng::new(7);
        let tok_after_rep = rep_cfg.sample_single_fast(&logits, &[1], &mut rng_rep);
        assert_eq!(tok_after_rep, 2, "repetition penalty should steer argmax from 1 -> 2");

        // Nucleus top_p: keep only tokens inside top_p mass and renormalize strictly to 1.0
        let topp_cfg = SamplingConfig {
            temperature: 0.8,
            top_p: 0.65,
            top_k: 0,
            repetition_penalty: 1.0,
            seed: 42,
        };
        let probs_p = topp_cfg.logits_to_probs(&logits, &[]);
        let sum_p: f32 = probs_p.iter().sum();
        assert!((sum_p - 1.0).abs() < 1e-5, "top_p probs must sum to 1.0, got {sum_p}");
        assert!(probs_p[1] > 0.0 && probs_p[2] > 0.0, "top two tokens must survive nucleus");
        assert_eq!(probs_p[4], 0.0, "tail token -2.0 must be zeroed by top_p=0.65");
        assert_eq!(probs_p[5], 0.0, "tail token -3.5 must be zeroed by top_p=0.65");

        // top_k = 2 keeps at most 2 nonzero entries
        let topk_cfg = SamplingConfig {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 2,
            repetition_penalty: 1.0,
            seed: 42,
        };
        let probs_k = topk_cfg.logits_to_probs(&logits, &[]);
        let nz = probs_k.iter().filter(|&&p| p > 0.0).count();
        assert_eq!(nz, 2, "top_k=2 must keep exactly 2 nonzero probabilities");
        assert!(probs_k[1] > 0.0 && probs_k[2] > 0.0);

        // 2. Verify GLM-5.3-Flash Dense SwiGLU clamp (`gate.clamp(max=10.0)`, `up.clamp(-10.0, 10.0)`)
        let expected_s10 = GLM5_SWIGLU_LIMIT / (1.0 + (-GLM5_SWIGLU_LIMIT).exp());
        assert!((silu_clamped(50.0) - expected_s10).abs() < 1e-6);
        assert!((silu_clamped(10.5) - expected_s10).abs() < 1e-6);
        assert!(silu_clamped(-50.0).abs() < 1e-6);
        let expected_s2 = 2.0f32 / (1.0 + (-2.0f32).exp());
        assert!((silu_clamped(2.0) - expected_s2).abs() < 1e-6);

        // Verify exact clamping in `dense_swiglu_f32` when gate dot >> 10.0
        {
            let h = 4usize;
            let inter = 2usize;
            // gate row 0 dot x = 100.0 -> silu(10.0) (clamped!), row 1 dot x = 1.0
            let gate = vec![25.0, 25.0, 25.0, 25.0, 0.25, 0.25, 0.25, 0.25];
            let up = vec![1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0];
            let down = vec![
                1.0, 0.0,
                0.0, 1.0,
                1.0, 1.0,
                0.0, 0.0,
            ];
            let x = [1.0f32, 1.0, 1.0, 1.0];
            let mut out = [0.0f32; 4];
            dense_swiglu_f32(&gate, &up, &down, h, inter, &x, &mut out);
            let s1 = 1.0f32 / (1.0 + (-1.0f32).exp());
            assert!((out[0] - expected_s10 * 1.0).abs() < 1e-5, "expected silu(10.0), got {}", out[0]);
            assert!((out[1] - s1 * 2.0).abs() < 1e-5, "expected 2*silu(1), got {}", out[1]);
            assert!((out[2] - (expected_s10 + s1 * 2.0)).abs() < 1e-5);
            assert_eq!(out[3], 0.0);
        }

        // Verify full-width `inter = 12288` (`GLM5_DENSE_INTER`) CpuSwiGluMlp Q4Group vs F32 reference!
        // Use hidden = 256 (multiple of BB_Q4_GROUP_SIZE = 256) and exact inter = 12288 so all 12,288
        // dense SwiGLU neurons execute cleanly in milliseconds in debug/release tests.
        let h_test = 256usize;
        let inter_full = GLM5_DENSE_INTER; // 12,288!
        let mut rng = Rng::new(0xD35E_1228);
        let gate_w: Vec<f32> = (0..inter_full * h_test)
            .map(|_| rng.next_normal() * 0.25)
            .collect();
        let up_w: Vec<f32> = (0..inter_full * h_test)
            .map(|_| rng.next_normal() * 0.05)
            .collect();
        let down_w: Vec<f32> = (0..h_test * inter_full)
            .map(|_| rng.next_normal() * 0.02)
            .collect();
        let x_in: Vec<f32> = (0..h_test).map(|_| rng.next_normal() * 2.0).collect();

        let mut ref_out = vec![0.0f32; h_test];
        dense_swiglu_f32(&gate_w, &up_w, &down_w, h_test, inter_full, &x_in, &mut ref_out);

        let dir_dense = TempDirGuard::new("dense_12288");
        let bb_path = dir_dense.path().join("layer_0.flact_bb");
        write_backbone_file(
            &bb_path,
            0,
            BbLayerKind::DenseKda,
            BB_Q4_GROUP_SIZE as u32,
            &[
                encode_matrix_q4_group("mlp.gate_proj.weight", &gate_w, inter_full, h_test, 256),
                encode_matrix_q4_group("mlp.up_proj.weight", &up_w, inter_full, h_test, 256),
                encode_matrix_q4_group("mlp.down_proj.weight", &down_w, h_test, inter_full, 256),
            ],
        )
        .expect("write dense 12288 bb");

        let bb = FlactBackbone::open(&bb_path).expect("open dense bb");
        let mlp = CpuSwiGluMlp::from_bb(&bb, "mlp.").expect("load CpuSwiGluMlp 12288");
        assert_eq!(mlp.inter, GLM5_DENSE_INTER);
        assert_eq!(mlp.hidden, h_test);

        let mut q4_out = vec![0.0f32; h_test];
        mlp.eval(&x_in, &mut q4_out);
        let cos = cosine(&q4_out, &ref_out);
        assert!(
            cos > 0.985,
            "Dense SwiGLU (inter=12288) Q4Group vs F32 ref cosine too low: {cos:.5}"
        );
    }

    // ------------------------------------------------------------------------
    // Synthetic 2-Layer (1 KDA-style recurrent + 1 MLA-style KV cache) + MTP
    // backend for verifying the complete B=4 draft -> verify -> lossless
    // rejection sampling -> atomic KDA/MLA/MTP rollback generation loop!
    // ------------------------------------------------------------------------
    struct Synthetic2LayerMtpModel {
        vocab: usize,
        eos_token: u32,
        /// Target hidden trajectory dimension
        dim: usize,
        /// Layer 0: recurrent KDA-like state `[dim]` + deferred WY pending delta
        kda_state: Vec<f32>,
        kda_pending_deltas: Vec<Vec<f32>>,
        /// Layer 1: MLA-like KV cache `[seq_len][dim]`
        mla_cache: Vec<Vec<f32>>,
        /// Layer 45 MTP: KV cache `[mtp_len][dim]`
        mtp_cache: Vec<Vec<f32>>,
        /// Base committed length for pending speculative verify
        pending_base: Option<usize>,
        /// Target deterministic script (produces EOS at end) + noise weights
        target_len_to_eos: usize,
        /// Controls when MTP intentionally disagrees with Target so rejections + rollbacks happen!
        mtp_mismatch_positions: Vec<usize>,
    }

    impl Synthetic2LayerMtpModel {
        fn new(vocab: usize, eos_token: u32, target_len_to_eos: usize) -> Self {
            Self {
                vocab,
                eos_token,
                dim: 16,
                kda_state: vec![0.0; 16],
                kda_pending_deltas: Vec::new(),
                mla_cache: Vec::new(),
                mtp_cache: Vec::new(),
                pending_base: None,
                target_len_to_eos,
                // Force mismatches at positions 2 and 6 to test acc=0, acc=1, acc=2, acc=3!
                mtp_mismatch_positions: vec![2, 6],
            }
        }

        fn embed_vec(&self, tok: u32) -> Vec<f32> {
            (0..self.dim)
                .map(|d| (((tok as usize * 31 + d * 17) % 97) as f32 - 48.0) * 0.02)
                .collect()
        }

        fn target_logits_from_state(&self, pos_after_tok: usize, kda: &[f32], kv_len: usize) -> Vec<f32> {
            // Deterministic logits that depend on BOTH exact KDA state checksum and KV cache length
            // (so any KDA/MLA rollback corruption immediately alters logits!).
            let state_sig: f32 = kda.iter().sum();
            let mut logits = vec![-2.0f32; self.vocab];
            for v in 0..self.vocab {
                logits[v] += 0.05 * ((v as f32 * 0.37 + state_sig).sin());
            }
            let target_tok = if pos_after_tok >= self.target_len_to_eos {
                self.eos_token as usize
            } else {
                // Deterministic non-EOS token in 1..(vocab-1)
                let base = (pos_after_tok * 7 + kv_len * 3 + 5) % (self.vocab - 2) + 1;
                if base == self.eos_token as usize {
                    (base + 1) % self.vocab
                } else {
                    base
                }
            };
            logits[target_tok] = 9.0;
            logits[(target_tok + 1) % self.vocab] = 3.0;
            logits
        }
    }

    impl GenerationBackend for Synthetic2LayerMtpModel {
        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn has_mtp(&self) -> bool {
            true
        }

        fn reset_state(&mut self) -> Result<(), String> {
            self.kda_state.fill(0.0);
            self.kda_pending_deltas.clear();
            self.mla_cache.clear();
            self.mtp_cache.clear();
            self.pending_base = None;
            Ok(())
        }

        fn forward_target_batch(
            &mut self,
            token_ids: &[u32],
            commit_immediately: bool,
            logits_mode: LogitsMode,
        ) -> Result<TargetBatchOutput, String> {
            let batch = token_ids.len();
            let base_len = self.mla_cache.len();
            let mut cur_kda = self.kda_state.clone();
            let mut deltas = Vec::with_capacity(batch);
            let mut hiddens = Vec::with_capacity(batch);
            let mut all_logits = Vec::with_capacity(batch);

            for (t, &tok) in token_ids.iter().enumerate() {
                let emb = self.embed_vec(tok);
                // Layer 0 (KDA): decaying recurrent update s_{t} = 0.9 * s_{t-1} + emb
                let mut next_kda = vec![0.0f32; self.dim];
                for d in 0..self.dim {
                    next_kda[d] = 0.9 * cur_kda[d] + emb[d];
                }
                deltas.push(next_kda.clone());
                cur_kda = next_kda;

                // Layer 1 (MLA): append to KV cache & compute causal mean attention
                self.mla_cache.push(cur_kda.clone());
                let kv_len = self.mla_cache.len();
                let mut attn = vec![0.0f32; self.dim];
                for past in &self.mla_cache {
                    for d in 0..self.dim {
                        attn[d] += past[d] / (kv_len as f32);
                    }
                }
                let mut h = vec![0.0f32; self.dim];
                for d in 0..self.dim {
                    h[d] = cur_kda[d] + 0.25 * attn[d];
                }

                let pos_after = base_len + t + 1;
                let want_logits = match logits_mode {
                    LogitsMode::None => false,
                    LogitsMode::LastOnly => t + 1 == batch,
                    LogitsMode::All => true,
                };
                if want_logits {
                    all_logits.push(self.target_logits_from_state(pos_after, &cur_kda, kv_len));
                }
                hiddens.push(h);
            }

            if commit_immediately {
                self.kda_state = cur_kda;
                self.kda_pending_deltas.clear();
            } else {
                // Leave `self.kda_state` IMMUTABLE until `commit_or_rollback_target`!
                self.kda_pending_deltas = deltas;
                self.pending_base = Some(base_len);
            }

            Ok(TargetBatchOutput {
                hidden_states: hiddens,
                logits: all_logits,
                // Simulate realistic 3-tier hits (2 VRAM, 5 RAM, 1 SSD per batch)
                vram_hits: 2 * batch as u64,
                ram_hits: 5 * batch as u64,
                ssd_misses: batch as u64,
                ssd_dropped: 0,
                dropped_rank0_mask: 0,
            })
        }

        fn commit_or_rollback_target(&mut self, commit_count: usize) -> Result<(), String> {
            let base = self
                .pending_base
                .take()
                .ok_or_else(|| "no pending verify in synthetic model".to_string())?;
            if commit_count > 0 {
                self.kda_state = self.kda_pending_deltas[commit_count - 1].clone();
            }
            self.kda_pending_deltas.clear();
            self.mla_cache.truncate(base + commit_count);
            Ok(())
        }

        fn step_mtp(
            &mut self,
            token_id: u32,
            prev_hidden: &[f32],
            _is_first_iter: bool,
            compute_logits: bool,
        ) -> Result<MtpStepOutput, String> {
            let emb = self.embed_vec(token_id);
            let mut h_mtp = vec![0.0f32; self.dim];
            for d in 0..self.dim {
                h_mtp[d] = 0.5 * emb[d] + 0.5 * prev_hidden[d];
            }
            self.mtp_cache.push(h_mtp.clone());
            // MTP position corresponds to predicting token after target position `mtp_cache.len() + 1`
            let predicted_pos = self.mtp_cache.len() + 1;
            let logits = if compute_logits {
                let mut l = self.target_logits_from_state(predicted_pos, &h_mtp, predicted_pos);
                // Intentionally perturb chosen mismatch positions so speculative rejection + rollback is exercised!
                if self.mtp_mismatch_positions.contains(&predicted_pos) {
                    let wrong_tok = (predicted_pos * 13 + 3) % (self.vocab - 1);
                    for v in &mut l {
                        *v = -2.0;
                    }
                    l[wrong_tok] = 9.0;
                    l[(wrong_tok + 2) % self.vocab] = 3.0;
                }
                Some(l)
            } else {
                None
            };
            Ok(MtpStepOutput {
                next_hidden: h_mtp,
                logits,
                vram_hits: 1,
                ram_hits: 3,
                ssd_misses: 0,
            })
        }

        fn mtp_kv_len(&self) -> usize {
            self.mtp_cache.len()
        }

        fn rollback_mtp_kv(&mut self, new_len: usize) {
            self.mtp_cache.truncate(new_len);
        }
    }

    fn touch_bytes(path: &Path, bytes: &[u8]) {
        let mut f = File::create(path).expect("create stub file");
        f.write_all(bytes).expect("write stub bytes");
    }

    #[test]
    fn test_compiled_inventory_scan_and_synthetic_mtp_generation_loop() {
        // --- Part A: CompiledModelInventory::scan across empty, partial, and complete 48-unit dirs ---
        let inv_dir = TempDirGuard::new("inventory_48");
        let inv_empty = CompiledModelInventory::scan(inv_dir.path());
        assert_eq!(inv_empty.ready_units, 0);
        assert_eq!(inv_empty.total_units, 48);
        assert!(!inv_empty.full_45l_ready);
        assert!(!inv_empty.mtp_ready);
        assert_eq!(inv_empty.missing_units().len(), 48);

        // Partial: embed_head + final_norm + L0..L2 + L3 backbone WITHOUT L3 .flact2 -> L3 not ready!
        touch_bytes(&inv_dir.path().join("embed_head.flact_bb"), &[1u8; 64]);
        touch_bytes(&inv_dir.path().join("final_norm.flact_bb"), &[1u8; 64]);
        for l in 0..3 {
            touch_bytes(&inv_dir.path().join(format!("layer_{l}.flact_bb")), &[2u8; 128]);
        }
        touch_bytes(&inv_dir.path().join("layer_3.flact_bb"), &[3u8; 128]);
        let inv_partial = CompiledModelInventory::scan(inv_dir.path());
        assert_eq!(inv_partial.ready_units, 5);
        assert!(!inv_partial.moe_layers[0].ready, "MoE L3 must require both .flact_bb and .flact2");
        assert!(!inv_partial.full_45l_ready);

        // Complete all 48 units (L3..L44 MoE + L45 MTP)
        for l in 3..=45 {
            touch_bytes(&inv_dir.path().join(format!("layer_{l}.flact_bb")), &[4u8; 256]);
            touch_bytes(&inv_dir.path().join(format!("layer_{l}.flact2")), &[5u8; 512]);
            touch_bytes(
                &inv_dir.path().join(format!("layer_{l}_coding_q4.flact4")),
                &[6u8; 128],
            );
        }
        let inv_full = CompiledModelInventory::scan(inv_dir.path());
        assert_eq!(inv_full.ready_units, 48);
        assert!(inv_full.full_45l_ready);
        assert!(inv_full.mtp_ready);
        assert!(inv_full.missing_units().is_empty());
        assert!(inv_full.total_bytes > 0);
        assert!(inv_full.summary_line().contains("48/48 units"));

        // --- Part B: End-to-End 2-Layer (KDA + MLA) + Native MTP B=4 Speculative Generation Loop ---
        let vocab = 32usize;
        let eos_id = 31u32;
        let prompt = vec![3u32, 9, 14];
        // Target produces 10 tokens then EOS (at total position 3 + 10 = 13)
        let target_eos_pos = 13usize;

        // 1. Greedy pure decode (`spec_batch = 1`) reference
        let mut model_b1 = Synthetic2LayerMtpModel::new(vocab, eos_id, target_eos_pos);
        let cfg_b1 = GenerateConfig {
            max_new_tokens: 32,
            spec_batch: 1,
            sampling: SamplingConfig::greedy(),
            eos_token_ids: vec![eos_id],
            ..GenerateConfig::default()
        };
        let mut streamed_b1 = Vec::new();
        let stats_b1 = Glm5GenerationRunner::new(&mut model_b1)
            .generate_streaming(&prompt, None, &cfg_b1, |tok, _| streamed_b1.push(tok))
            .expect("B=1 generation");
        assert_eq!(stats_b1.stop_reason, StopReason::Eos(eos_id));
        assert_eq!(stats_b1.prompt_tokens, prompt.len());
        assert_eq!(stats_b1.generated_tokens, streamed_b1.len());
        assert!(stats_b1.generated_tokens >= 8);

        // 2. Greedy speculative `spec_batch = 4` (MTP drafts 3 -> Target verifies B=4 -> lossless_rejection_sample -> atomic rollback!)
        let mut model_b4 = Synthetic2LayerMtpModel::new(vocab, eos_id, target_eos_pos);
        let cfg_b4 = GenerateConfig {
            max_new_tokens: 32,
            spec_batch: 4,
            sampling: SamplingConfig::greedy(),
            eos_token_ids: vec![eos_id],
            ..GenerateConfig::default()
        };
        let mut streamed_b4 = Vec::new();
        let stats_b4 = Glm5GenerationRunner::new(&mut model_b4)
            .generate_streaming(&prompt, None, &cfg_b4, |tok, _| streamed_b4.push(tok))
            .expect("B=4 speculative generation");

        assert_eq!(stats_b4.stop_reason, StopReason::Eos(eos_id));
        assert_eq!(
            streamed_b4, streamed_b1,
            "Speculative B=4 with KDA/MLA/MTP rollback must produce IDENTICAL tokens to B=1 greedy!"
        );
        assert_eq!(stats_b4.generated_token_ids, streamed_b1);
        assert!(stats_b4.mtp_rounds > 0, "must have run speculative MTP rounds");
        assert!(
            stats_b4.mean_mtp_accept > 0.0,
            "must accept matching MTP drafts (got {:.2})",
            stats_b4.mean_mtp_accept
        );
        assert!(stats_b4.decode_tps > 0.0);
        let rate_sum = stats_b4.vram_hit_rate + stats_b4.ram_hit_rate + stats_b4.ssd_miss_rate;
        assert!(
            (rate_sum - 1.0).abs() < 1e-6,
            "tier hit/miss rates must sum to 1.0, got {rate_sum}"
        );
        // Verify KDA & MLA states stayed synchronized with B=1 reference!
        assert_eq!(
            model_b4.mla_cache.len(),
            model_b1.mla_cache.len(),
            "MLA KV cache length drifted after speculative rollbacks"
        );
        for d in 0..model_b4.dim {
            assert!(
                (model_b4.kda_state[d] - model_b1.kda_state[d]).abs() < 1e-5,
                "KDA recurrent state drifted at dim {d}: {} vs {}",
                model_b4.kda_state[d],
                model_b1.kda_state[d]
            );
        }

        // 3. Stochastic (`temperature = 0.7, top_p = 0.95`) B=4 MTP generation terminates cleanly at EOS
        let mut model_stoch = Synthetic2LayerMtpModel::new(vocab, eos_id, target_eos_pos);
        let cfg_stoch = GenerateConfig {
            max_new_tokens: 32,
            spec_batch: 4,
            sampling: SamplingConfig {
                temperature: 0.7,
                top_p: 0.95,
                top_k: 8,
                repetition_penalty: 1.05,
                seed: 0xC0DE_2026,
            },
            eos_token_ids: vec![eos_id],
            ..GenerateConfig::default()
        };
        let stats_stoch = Glm5GenerationRunner::new(&mut model_stoch)
            .generate_streaming(&prompt, None, &cfg_stoch, |tok, _| {
                assert!((tok as usize) < vocab && tok != eos_id);
            })
            .expect("stochastic B=4 generation");
        assert_eq!(stats_stoch.stop_reason, StopReason::Eos(eos_id));
        assert!(stats_stoch.generated_tokens > 0);
        assert!(stats_stoch.mtp_rounds > 0);
    }

    #[test]
    fn test_f32_to_f16_bits_ieee754_exact() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-1.0), 0xBC00);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits(-65504.0), 0xFBFF);
        // Overflow -> +/- inf
        assert_eq!(f32_to_f16_bits(65520.0), 0x7C00);
        assert_eq!(f32_to_f16_bits(-100000.0), 0xFC00);
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
        // NaN preserves NaN exponent & non-zero payload
        let nan_bits = f32_to_f16_bits(f32::NAN);
        assert_eq!(nan_bits & 0x7C00, 0x7C00);
        assert_ne!(nan_bits & 0x03FF, 0);
        // Smallest positive subnormal: 2^-24 = 5.9604645e-8 -> 0x0001
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16_bits(-2.0f32.powi(-24)), 0x8001);
        // Halfway to smallest subnormal (2^-25) rounds to even (0x0000)
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-25)), 0x0000);
        // Largest subnormal -> smallest normal (2^-14 = 0x0400)
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-14)), 0x0400);
        // Round-to-nearest-even normal tie: 1.0 + 2^-11 (half ULP) -> 0x3C00 (even),
        // 1.0 + 3*2^-11 -> 0x3C02 (even)
        assert_eq!(f32_to_f16_bits(1.0 + 2.0f32.powi(-11)), 0x3C00);
        assert_eq!(f32_to_f16_bits(1.0 + 3.0 * 2.0f32.powi(-11)), 0x3C02);
    }

    #[test]
    fn test_hotmap_json_save_load_and_legacy_compat() {
        let dir = TempDirGuard::new("hotmap_json");
        let path = dir.path().join("coding_hotmap.json");
        let mut prof = RuntimeProfile::default();
        // Slot 0 = layer 3: expert 7 hit 3x, expert 42 hit 2x, expert 1 hit 1x
        prof.record_route(0, &[(7, 0.5), (42, 0.3), (1, 0.2)]);
        prof.record_route(0, &[(7, 0.6), (42, 0.4)]);
        prof.record_route(0, &[(7, 1.0)]);
        // Slot 1 = layer 4: expert 10 hit 1x, expert 3 hit 1x (tie breaks ascending -> 3, 10)
        prof.record_route(1, &[(10, 0.5), (3, 0.5)]);

        prof.save_hotmap_json(&path, &[3, 4]).expect("save_hotmap_json");
        let loaded = load_hotmap_json(&path).expect("load_hotmap_json");
        assert_eq!(loaded.get(&3).map(Vec::as_slice), Some(&[7, 42, 1][..]));
        assert_eq!(loaded.get(&4).map(Vec::as_slice), Some(&[3, 10][..]));

        // Also confirm legacy CodingHotmap `{ "profile": "...", "layers": { "5": { "q4": [9, 2], "q3": [4] } } }` parses!
        let legacy_path = dir.path().join("legacy_hotmap.json");
        fs::write(
            &legacy_path,
            r#"{"profile":"coding-88gb","layers":{"5":{"q4":[9,2],"q3":[4,1]}}}"#,
        )
        .unwrap();
        let legacy = load_hotmap_json(&legacy_path).expect("parse legacy hotmap");
        assert_eq!(legacy.get(&5).map(Vec::as_slice), Some(&[9, 2, 4, 1][..]));
    }

    #[test]
    fn test_ngram_suffix_drafter_and_b8_speculative_invariance() {
        // 1. Direct NgramSuffixDrafter checks: 4-gram > 3-gram (no noisy 2-grams!), extra extension,
        //    control-token guard, and EOS stop
        let mut drafter = NgramSuffixDrafter::new();
        let seq = vec![10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30, 40];
        drafter.ingest(&seq);
        // 4-gram [10, 20, 30, 40] -> continues with [50, 60, 70] (stops at EOS=70)
        let prop = drafter.propose(&seq, 5, &[70]);
        assert_eq!(prop, vec![50, 60, 70]);

        // 2-gram-only suffix must NOT fire; 3-gram-only standalone propose must NOT bypass MTP,
        // while post-MTP `propose_after_extra` matches 3-gram (and out-of-bounds short prefix safely returns empty)!
        assert!(drafter.propose(&[88, 30, 40], 3, &[70]).is_empty());
        assert!(drafter.propose(&[20, 30, 40], 3, &[70]).is_empty());
        assert!(drafter.propose_after_extra(&[20, 30], &[40], 3, &[70]).is_empty());
        let seq_3g = vec![10, 20, 30, 40, 50, 60, 70, 99, 88, 20, 30, 40];
        assert_eq!(
            drafter.propose_after_extra(&seq_3g[..seq_3g.len() - 1], &[40], 3, &[70]),
            vec![50, 60, 70]
        );

        // Extra extension after MTP d_0 = 40 on prefix ending with [10, 20, 30]
        let prefix = &seq[..seq.len() - 1];
        let ext = drafter.propose_after_extra(prefix, &[40], 3, &[999]);
        assert_eq!(ext, vec![50, 60, 70]);

        // Verify repetition penalty NEVER penalizes special/EOS tokens (`>= BASE_VOCAB_SIZE`)!
        let mut eos_logits = vec![2.0f32; VOCAB_SIZE];
        SamplingConfig::apply_repetition_penalty(&mut eos_logits, &[10, 154_827], 1.5);
        assert!((eos_logits[10] - 2.0 / 1.5).abs() < 1e-5);
        assert!((eos_logits[154_827] - 2.0).abs() < 1e-6);

        // 2. Sparse top-K probabilities & lossless rejection sampling
        let scfg = SamplingConfig {
            temperature: 0.6,
            top_p: 0.9,
            top_k: 4,
            repetition_penalty: 1.0,
            seed: 7,
        };
        let sp = scfg.topk_to_sparse_probs(&[(5, 6.0), (2, 5.0), (9, 2.0), (1, -1.0), (8, -5.0)]);
        let sum_sp: f32 = sp.iter().map(|&(_, p)| p).sum();
        assert!((sum_sp - 1.0).abs() < 1e-5);
        assert!(sp.len() <= 4);
        let mut rng = Rng::new(123);
        let (acc_s, em_s, fin_s) =
            lossless_rejection_sample_sparse(&[5, 2], &[sp.clone(), sp.clone()], &[sp.clone(), sp.clone(), sp.clone()], &mut rng);
        assert_eq!(acc_s, 2, "identical draft/target sparse distributions must accept 100%");
        assert_eq!(em_s.len(), 3);
        assert_eq!(em_s[2], fin_s);

        // 3. End-to-end B=8 greedy generation with BOTH N-gram + MTP + deferred sync matches B=1 identically!
        let vocab = 32usize;
        let eos_id = 31u32;
        // Prompt with repeating 4-gram to trigger N-gram suffix proposals alongside MTP
        let prompt = vec![3u32, 9, 14, 21, 5, 12, 19, 3, 9, 14];
        let target_eos_pos = prompt.len() + 18;

        let mut model_b1 = Synthetic2LayerMtpModel::new(vocab, eos_id, target_eos_pos);
        let cfg_b1 = GenerateConfig {
            max_new_tokens: 40,
            spec_batch: 1,
            sampling: SamplingConfig::greedy(),
            eos_token_ids: vec![eos_id],
            ..GenerateConfig::default()
        };
        let mut streamed_b1 = Vec::new();
        let stats_b1 = Glm5GenerationRunner::new(&mut model_b1)
            .generate_streaming(&prompt, None, &cfg_b1, |tok, _| streamed_b1.push(tok))
            .expect("B=1 ref");

        let mut model_b8 = Synthetic2LayerMtpModel::new(vocab, eos_id, target_eos_pos);
        let cfg_b8 = GenerateConfig {
            max_new_tokens: 40,
            spec_batch: 8,
            sampling: SamplingConfig::greedy(),
            eos_token_ids: vec![eos_id],
            use_ngram_draft: true,
            ..GenerateConfig::default()
        };
        let mut streamed_b8 = Vec::new();
        let stats_b8 = Glm5GenerationRunner::new(&mut model_b8)
            .generate_streaming(&prompt, None, &cfg_b8, |tok, _| streamed_b8.push(tok))
            .expect("B=8 speculative");

        assert_eq!(stats_b8.stop_reason, stats_b1.stop_reason);
        assert_eq!(
            streamed_b8, streamed_b1,
            "B=8 speculative (N-gram + MTP + deferred sync) must be bit-exact with B=1 greedy!"
        );
        assert_eq!(model_b8.mla_cache.len(), model_b1.mla_cache.len());
        for d in 0..model_b8.dim {
            assert!((model_b8.kda_state[d] - model_b1.kda_state[d]).abs() < 1e-5);
        }

        // 4. EV-gated `mtp_chain_conf` (chaining gated by cumulative confidence) stays 100% bit-exact with B=1!
        let mut model_gated = Synthetic2LayerMtpModel::new(vocab, eos_id, target_eos_pos);
        let cfg_gated = GenerateConfig {
            max_new_tokens: 40,
            spec_batch: 4,
            sampling: SamplingConfig::greedy(),
            eos_token_ids: vec![eos_id],
            use_ngram_draft: false,
            mtp_min_conf: 0.10,
            mtp_chain_conf: 0.65,
            ..GenerateConfig::default()
        };
        let mut streamed_gated = Vec::new();
        let stats_gated = Glm5GenerationRunner::new(&mut model_gated)
            .generate_streaming(&prompt, None, &cfg_gated, |tok, _| streamed_gated.push(tok))
            .expect("B=4 mtp_chain_conf gated");
        assert_eq!(stats_gated.stop_reason, stats_b1.stop_reason);
        assert_eq!(
            streamed_gated, streamed_b1,
            "EV-gated mtp_chain_conf speculative decode must match B=1 bit-exactly!"
        );
        assert_eq!(model_gated.mla_cache.len(), model_b1.mla_cache.len());
        for d in 0..model_gated.dim {
            assert!((model_gated.kda_state[d] - model_b1.kda_state[d]).abs() < 1e-5);
        }

        // 5. Impossible `mtp_min_conf > 1.0` forcing `step == 0` CAP `B=1` fallback on EVERY step
        //    must stay 100% bit-exact with B=1 and keep exact MTP/MLA/KDA KV alignment!
        let mut model_cap = Synthetic2LayerMtpModel::new(vocab, eos_id, target_eos_pos);
        let cfg_cap = GenerateConfig {
            max_new_tokens: 40,
            spec_batch: 4,
            sampling: SamplingConfig::greedy(),
            eos_token_ids: vec![eos_id],
            use_ngram_draft: false,
            mtp_min_conf: 1.01,
            mtp_chain_conf: 0.99,
            ..GenerateConfig::default()
        };
        let mut streamed_cap = Vec::new();
        let stats_cap = Glm5GenerationRunner::new(&mut model_cap)
            .generate_streaming(&prompt, None, &cfg_cap, |tok, _| streamed_cap.push(tok))
            .expect("B=4 CAP B=1 fallback");
        assert_eq!(stats_cap.mtp_rounds, 0, "step==0 gating must trigger CAP B=1");
        assert_eq!(stats_cap.stop_reason, stats_b1.stop_reason);
        assert_eq!(
            streamed_cap, streamed_b1,
            "step==0 CAP B=1 fallback must match B=1 bit-exactly!"
        );
        assert_eq!(model_cap.mla_cache.len(), model_b1.mla_cache.len());
        assert_eq!(model_cap.mtp_kv_len(), model_b1.mla_cache.len() - 1);
        for d in 0..model_cap.dim {
            assert!((model_cap.kda_state[d] - model_b1.kda_state[d]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_lossless_cool_load_lookahead_and_fused_mtp_kv_sync() {
        // 1. Tiered dynamic RamQ2 seed_hits: top third -> 3, mid third -> 2, bottom third -> 1
        let n_dyn = 30usize;
        for r in 0..10 {
            assert_eq!(tiered_dynamic_q2_seed_hits(r, n_dyn), 3);
        }
        for r in 10..20 {
            assert_eq!(tiered_dynamic_q2_seed_hits(r, n_dyn), 2);
        }
        for r in 20..30 {
            assert_eq!(tiered_dynamic_q2_seed_hits(r, n_dyn), 1);
        }
        assert_eq!(tiered_dynamic_q2_seed_hits(0, 3), 3);
        assert_eq!(tiered_dynamic_q2_seed_hits(1, 3), 2);
        assert_eq!(tiered_dynamic_q2_seed_hits(2, 3), 1);
        assert_eq!(tiered_dynamic_q2_seed_hits(0, 0), 1);

        // 1b. Tiered dynamic RamQ2Half seed_hits: upper half -> 2, lower half -> 1
        let n_q2h = 24usize;
        for r in 0..12 {
            assert_eq!(tiered_dynamic_q2_half_seed_hits(r, n_q2h), 2);
        }
        for r in 12..24 {
            assert_eq!(tiered_dynamic_q2_half_seed_hits(r, n_q2h), 1);
        }
        assert_eq!(tiered_dynamic_q2_half_seed_hits(0, 0), 1);

        // 1c. Proportional RAM water-filling across (RamQ2, RamQ2Half, RamSign1) + legacy cap resolution
        let mut hm = HotmapData::default();
        hm.layers.insert(3, (0..260).collect());
        hm.layers.insert(4, (0..110).collect());
        let (q2_caps, q2h_caps, s1_caps) =
            allocate_proportional_ram_caps(&[3, 4], &[8, 8], 70, 24, 0, &hm);
        assert_eq!(q2_caps.iter().sum::<usize>(), 140);
        assert_eq!(q2h_caps.iter().sum::<usize>(), 48);
        assert_eq!(s1_caps, vec![0, 0]);
        assert!(q2_caps[0] > q2_caps[1], "flatter layer L3 must receive more RamQ2 slots than skewed L4");
        assert!(q2h_caps[0] >= q2h_caps[1], "flatter layer L3 must receive >= RamQ2Half slots");
        let mut cfg_legacy = ModelLoadConfig::default();
        cfg_legacy.max_ram_experts_per_layer = 60;
        assert_eq!(cfg_legacy.effective_ram_tier_caps(), (60, 0, 0));
        let mut cfg_q2h = ModelLoadConfig::default();
        cfg_q2h.max_ram_q2_half_per_layer = 24;
        assert_eq!(cfg_q2h.effective_ram_tier_caps(), (74, 24, 0));

        // 2. NVMe thermal reader smoke check (never panics on macOS or Linux without NVMe hwmon)
        let _ = read_nvme_controller_temp_mc();

        // 3. Lookahead prefetch filtering with `next_top8_wts` + `AdaptiveK::tau_min`
        let mut nids = [0i32; MAX_BATCH * GLM5_TOP_K];
        let mut nwts = [0.0f32; MAX_BATCH * GLM5_TOP_K];
        // Token 0: sum = 2.5 -> fracs = [0.40, 0.20, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04]
        nids[0..8].copy_from_slice(&[11, 22, 33, 44, 55, 66, 77, 88]);
        nwts[0..8].copy_from_slice(&[1.00, 0.50, 0.25, 0.20, 0.175, 0.15, 0.125, 0.10]);
        // Token 1: Rank #1 = 22 (dup of t0 Rank #2, promoted to sacred!), Rank #2 = 99 (frac = 0.12 < 0.15 -> filtered!)
        nids[8..16].copy_from_slice(&[22, 99, 101, 102, 103, 104, 105, 106]);
        nwts[8..16].copy_from_slice(&[1.20, 0.30, 0.25, 0.20, 0.175, 0.15, 0.125, 0.10]);

        let mut out_ids = [0usize; MAX_BATCH * GLM5_TOP_K];
        let mut out_sacred = [false; MAX_BATCH * GLM5_TOP_K];
        let n = select_lookahead_prefetch_candidates(
            &nids,
            &nwts,
            2,
            3,
            1,
            0.15,
            &mut out_ids,
            &mut out_sacred,
        );
        // Expected: t0 keeps 11 (Rank #1, sacred) and 22 (frac 0.20 >= 0.15); 33 dropped (0.10 < 0.15);
        // t1 sees 22 as Rank #1 (marks sacred!) and drops 99 (0.12 < 0.15).
        assert_eq!(&out_ids[..n], &[11, 22]);
        assert_eq!(&out_sacred[..n], &[true, true]);

        // Confidence/margin gate when `tau_min > 0.0`: flat uniform `[0.25; 8]` (`frac0=0.125 < 0.15`,
        // `margin=0.0 < 0.015`) is gated out to cut `pf_miss`, whereas `tau_min == 0.0` (exact mode)
        // bypasses the gate and emits all 8 weight-sorted ranks!
        nwts[0..8].copy_from_slice(&[0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25]);
        let n_gated = select_lookahead_prefetch_candidates(
            &nids,
            &nwts,
            1,
            3,
            0,
            0.20,
            &mut out_ids,
            &mut out_sacred,
        );
        assert_eq!(n_gated, 0, "flat uniform lookahead must be gated out when tau_min > 0");

        let n_exact = select_lookahead_prefetch_candidates(
            &nids,
            &nwts,
            1,
            1,
            0,
            0.0,
            &mut out_ids,
            &mut out_sacred,
        );
        assert_eq!(&out_ids[..n_exact], &[11, 22, 33, 44, 55, 66, 77, 88]);
        assert!(out_sacred[0]);
        assert!(out_sacred[1..n_exact].iter().all(|&s| !s));

        // 4. End-to-end `step_mtp_with_kv_sync` fusion inside `generate_streaming`:
        //    wrap `Synthetic2LayerMtpModel` with `supports_fast_gpu_sampling() == true` and count
        //    fused `step_mtp_with_kv_sync` invocations; verify bit-exact parity & exact KV alignment vs B=1!
        struct FastGpuSyntheticWrapper {
            inner: Synthetic2LayerMtpModel,
            fused_sync_calls: usize,
        }
        impl GenerationBackend for FastGpuSyntheticWrapper {
            fn vocab_size(&self) -> usize {
                self.inner.vocab_size()
            }
            fn has_mtp(&self) -> bool {
                self.inner.has_mtp()
            }
            fn reset_state(&mut self) -> Result<(), String> {
                self.inner.reset_state()
            }
            fn forward_target_batch(
                &mut self,
                token_ids: &[u32],
                commit_immediately: bool,
                logits_mode: LogitsMode,
            ) -> Result<TargetBatchOutput, String> {
                self.inner
                    .forward_target_batch(token_ids, commit_immediately, logits_mode)
            }
            fn commit_or_rollback_target(&mut self, commit_count: usize) -> Result<(), String> {
                self.inner.commit_or_rollback_target(commit_count)
            }
            fn step_mtp(
                &mut self,
                token_id: u32,
                prev_hidden: &[f32],
                is_first_iter: bool,
                compute_logits: bool,
            ) -> Result<MtpStepOutput, String> {
                self.inner
                    .step_mtp(token_id, prev_hidden, is_first_iter, compute_logits)
            }
            fn mtp_kv_len(&self) -> usize {
                self.inner.mtp_kv_len()
            }
            fn rollback_mtp_kv(&mut self, new_len: usize) {
                self.inner.rollback_mtp_kv(new_len)
            }
            fn supports_fast_gpu_sampling(&self) -> bool {
                true
            }
            fn step_mtp_with_kv_sync(
                &mut self,
                sync_token_id: u32,
                sync_prev_hidden: &[f32],
                token_id: u32,
                prev_hidden: &[f32],
                is_first_iter: bool,
                compute_logits: bool,
                sampling: &SamplingConfig,
                seen_tokens: &[u32],
            ) -> Result<FastMtpOutput, String> {
                self.fused_sync_calls += 1;
                self.inner.step_mtp_with_kv_sync(
                    sync_token_id,
                    sync_prev_hidden,
                    token_id,
                    prev_hidden,
                    is_first_iter,
                    compute_logits,
                    sampling,
                    seen_tokens,
                )
            }
        }

        let vocab = 32usize;
        let eos_id = 31u32;
        let prompt = vec![3u32, 9, 14, 21, 5, 12, 19, 3, 9, 14];
        let target_eos_pos = prompt.len() + 18;

        let mut model_ref = Synthetic2LayerMtpModel::new(vocab, eos_id, target_eos_pos);
        let cfg_ref = GenerateConfig {
            max_new_tokens: 40,
            spec_batch: 1,
            sampling: SamplingConfig::greedy(),
            eos_token_ids: vec![eos_id],
            ..GenerateConfig::default()
        };
        let mut out_ref = Vec::new();
        let stats_ref = Glm5GenerationRunner::new(&mut model_ref)
            .generate_streaming(&prompt, None, &cfg_ref, |tok, _| out_ref.push(tok))
            .expect("B=1 ref");

        let mut fast_wrapper = FastGpuSyntheticWrapper {
            inner: Synthetic2LayerMtpModel::new(vocab, eos_id, target_eos_pos),
            fused_sync_calls: 0,
        };
        let cfg_fast = GenerateConfig {
            max_new_tokens: 40,
            spec_batch: 4,
            sampling: SamplingConfig::greedy(),
            eos_token_ids: vec![eos_id],
            use_ngram_draft: true,
            prefill_mtp: true,
            ..GenerateConfig::default()
        };
        let mut out_fast = Vec::new();
        let stats_fast = Glm5GenerationRunner::new(&mut fast_wrapper)
            .generate_streaming(&prompt, None, &cfg_fast, |tok, _| out_fast.push(tok))
            .expect("B=4 fast GPU fused sync");

        assert!(
            fast_wrapper.fused_sync_calls > 0,
            "expected fused step_mtp_with_kv_sync to fire on accepted/ngram rounds"
        );
        assert_eq!(stats_fast.stop_reason, stats_ref.stop_reason);
        assert_eq!(
            out_fast, out_ref,
            "fused B=2 step_mtp_with_kv_sync must produce bit-identical tokens to B=1!"
        );
        assert_eq!(fast_wrapper.inner.mla_cache.len(), model_ref.mla_cache.len());
        for d in 0..model_ref.dim {
            assert!((fast_wrapper.inner.kda_state[d] - model_ref.kda_state[d]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_lookahead_weight_sort_margin_gate_and_smart_prefetch() {
        let mut nids = [0i32; MAX_BATCH * GLM5_TOP_K];
        let mut nwts = [0.0f32; MAX_BATCH * GLM5_TOP_K];
        let mut out_ids = [0usize; MAX_BATCH * GLM5_TOP_K];
        let mut out_sacred = [false; MAX_BATCH * GLM5_TOP_K];

        // 1. Bias-vs-weight ordering fix: bias-sorted index 0 (`eid=10`, wt=0.20) has LOWER weight
        //    than index 1 (`eid=20`, wt=0.60) and index 3 (`eid=40`, wt=0.40)!
        //    Sum = 2.0 -> weight-sorted order: 20 (0.30), 40 (0.20), 10 (0.10), 30 (0.10, idx 2 < idx 4), ...
        nids[0..8].copy_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);
        nwts[0..8].copy_from_slice(&[0.20, 0.60, 0.20, 0.40, 0.15, 0.15, 0.15, 0.15]);
        let n = select_lookahead_prefetch_candidates(
            &nids,
            &nwts,
            1,
            1,
            1, // sacred_rank_all = 1 -> BOTH Rank #1 (20) and Rank #2 (40) tagged sacred!
            0.15,
            &mut out_ids,
            &mut out_sacred,
        );
        assert_eq!(&out_ids[..n], &[20, 40]);
        assert_eq!(&out_sacred[..n], &[true, true]);

        // 2. Tie-break by original index when weights are equal in `sort_token_top8_by_weight`.
        nids[0..8].copy_from_slice(&[90, 80, 70, 60, 50, 40, 30, 20]);
        nwts[0..8].copy_from_slice(&[0.30, 0.50, 0.50, 0.20, 0.20, 0.10, 0.10, 0.10]);
        let sorted = sort_token_top8_by_weight(&nids, &nwts, 0);
        assert_eq!(sorted[0].0, 80); // idx 1 before idx 2 on equal weight 0.50
        assert_eq!(sorted[1].0, 70);
        assert_eq!(sorted[2].0, 90);

        // 3. Tightened confidence/margin gate thresholds (reduces `pf_miss` NVMe pollution):
        //    - t=0 gate (`frac0 >= 0.17 || margin >= 0.025`):
        //      passes on `frac0 >= 0.17` even with small margin (`0.175 - 0.165 = 0.010 < 0.025`)
        nids[0..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        nwts[0..8].copy_from_slice(&[0.175, 0.165, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11]);
        let n_f0 = select_lookahead_prefetch_candidates(
            &nids,
            &nwts,
            1,
            1,
            0,
            0.18, // higher than frac1=0.165 so only Rank #1 is tested
            &mut out_ids,
            &mut out_sacred,
        );
        assert_eq!(&out_ids[..n_f0], &[1]);
        assert_eq!(&out_sacred[..n_f0], &[true]);

        //    - t=0 passes on `margin >= 0.025` even with `frac0 < 0.17` (`0.165 - 0.135 = 0.030 >= 0.025`)
        nwts[0..8].copy_from_slice(&[0.165, 0.135, 0.12, 0.12, 0.12, 0.12, 0.11, 0.11]);
        let n_m0 = select_lookahead_prefetch_candidates(
            &nids,
            &nwts,
            1,
            1,
            0,
            0.15,
            &mut out_ids,
            &mut out_sacred,
        );
        assert_eq!(&out_ids[..n_m0], &[1]);

        //    - t=0 fails when BOTH `frac0 < 0.17` AND `margin < 0.025` (including former 0.155 / 0.020 cases!)
        nwts[0..8].copy_from_slice(&[0.160, 0.140, 0.12, 0.12, 0.12, 0.12, 0.11, 0.11]);
        let n_fail0 = select_lookahead_prefetch_candidates(
            &nids,
            &nwts,
            1,
            1,
            0,
            0.15,
            &mut out_ids,
            &mut out_sacred,
        );
        assert_eq!(n_fail0, 0);

        //    - t=1 stricter gate (`frac0 >= 0.20 || margin >= 0.045`):
        //      t=0 strong (`eid=1`, 0.30); t=1 has `0.185` vs `0.150` (margin 0.035 < 0.045, frac0 < 0.20) -> gated out!
        nwts[0..8].copy_from_slice(&[0.30, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10]);
        nids[8..16].copy_from_slice(&[101, 102, 103, 104, 105, 106, 107, 108]);
        nwts[8..16].copy_from_slice(&[0.15, 0.185, 0.115, 0.11, 0.11, 0.11, 0.11, 0.11]); // index 1 (`102`) has max wt!
        let n_t1_fail = select_lookahead_prefetch_candidates(
            &nids,
            &nwts,
            2,
            1,
            0,
            0.15,
            &mut out_ids,
            &mut out_sacred,
        );
        assert_eq!(&out_ids[..n_t1_fail], &[1]);

        //      t=1 passes on `margin >= 0.045` even with `frac0 < 0.20` (`0.190 - 0.140 = 0.050 >= 0.045`)
        nwts[8..16].copy_from_slice(&[0.14, 0.190, 0.12, 0.11, 0.11, 0.11, 0.11, 0.11]);
        let n_t1_margin = select_lookahead_prefetch_candidates(
            &nids,
            &nwts,
            2,
            1,
            0,
            0.15,
            &mut out_ids,
            &mut out_sacred,
        );
        assert_eq!(&out_ids[..n_t1_margin], &[1, 102]);
        assert_eq!(&out_sacred[..n_t1_margin], &[true, true]);

        //      Raise t=1 max (`eid=102`) to `0.205` -> passes `frac0 >= 0.20` and picks weight-sorted `102` (not index 0 `101`)!
        nwts[8..16].copy_from_slice(&[0.17, 0.205, 0.105, 0.104, 0.104, 0.104, 0.104, 0.104]);
        let n_t1_pass = select_lookahead_prefetch_candidates(
            &nids,
            &nwts,
            2,
            1,
            0,
            0.15,
            &mut out_ids,
            &mut out_sacred,
        );
        assert_eq!(&out_ids[..n_t1_pass], &[1, 102]);
        assert_eq!(&out_sacred[..n_t1_pass], &[true, true]);

        // 4. `build_lookahead_smart_prefetch_request` builds weight-sorted `t0_top_k`, uses
        //    `6.5 MiB` budget at `prefetch_k == 1` vs `13.0 MiB` (`2x`) at `prefetch_k >= 2`,
        //    and still returns `Some(...)` for dual-format tail rescue even when the margin gate
        //    yields `candidates.is_empty()`!
        nwts[0..8].copy_from_slice(&[0.135, 0.145, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12]);
        let mut cands_buf = [(0usize, false, false); MAX_BATCH * GLM5_TOP_K];
        let mut t0_buf = [(0usize, 0.0f32); GLM5_TOP_K];
        let dual_pol = HybridRankPolicy {
            sacred_q2_rank_all: 0,
            sacred_q2_rank_anchor: 0,
            use_sign1_for_non_sacred_ssd: true,
            ..HybridRankPolicy::default()
        };
        let req = build_lookahead_smart_prefetch_request(
            5,
            &nids,
            &nwts,
            1,
            1,
            Some(dual_pol),
            0.15,
            &mut cands_buf,
            &mut t0_buf,
        )
        .expect("dual-format tail rescue must still produce SmartPrefetchRequest");
        assert_eq!(req.next_layer, 5);
        assert!(req.candidates.is_empty());
        assert_eq!(req.t0_top_k[0].0, 2); // weight-sorted Rank #1 (0.145 at original idx 1)
        assert_eq!(req.t0_top_k[1].0, 1); // weight-sorted Rank #2 (0.135 at original idx 0)
        assert_eq!(req.max_experts, 2);
        assert_eq!(req.max_bytes, DEFAULT_PREFETCH_BYTE_BUDGET);

        // With `prefetch_k >= 2`, `max_bytes` doubles to `DEFAULT_PREFETCH_BYTE_BUDGET * 2` (~13.0 MiB)
        // so both `t=0` and `t=1` sacred `.flact2` misses can be prefetched on the same layer.
        nwts[0..8].copy_from_slice(&[0.30, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10]);
        let req_k2 = build_lookahead_smart_prefetch_request(
            6,
            &nids,
            &nwts,
            2,
            2,
            Some(HybridRankPolicy {
                sacred_q2_rank_all: 0,
                sacred_q2_rank_anchor: 0,
                use_sign1_for_non_sacred_ssd: false,
                ..HybridRankPolicy::default()
            }),
            0.15,
            &mut cands_buf,
            &mut t0_buf,
        )
        .expect("prefetch_k=2 must build SmartPrefetchRequest");
        assert_eq!(req_k2.next_layer, 6);
        assert_eq!(req_k2.candidates, &[(1, true, false), (102, true, false)]);
        assert_eq!(req_k2.max_experts, 2);
        assert_eq!(req_k2.max_bytes, DEFAULT_PREFETCH_BYTE_BUDGET * 2);
    }

    #[test]
    fn test_cap_b1_policy_mtp_ngram_ordering_and_b3_drop_mask() {
        // 1. Separated `is_prefill_chunk` vs `is_exact_b1_cap` HybridRankPolicy adjustment:
        let fast_pol = HybridRankPolicy {
            sacred_q2_rank_all: 0,
            sacred_q2_rank_anchor: 0,
            anchor_tokens: 0,
            max_renorm: 1.40,
            use_sign1_for_non_sacred_ssd: true,
            upgrade_q2_half_tokens: 0,
            ..HybridRankPolicy::default()
        };
        let pf_pol = adjust_hybrid_policy_for_exact_or_cap(fast_pol, true);
        assert_eq!(pf_pol.sacred_q2_rank_all, (GLM5_TOP_K - 1) as u8);
        assert_eq!(pf_pol.sacred_q2_rank_anchor, (GLM5_TOP_K - 1) as u8);
        assert!(!pf_pol.use_sign1_for_non_sacred_ssd);
        assert_eq!(pf_pol.upgrade_q2_half_tokens, MAX_BATCH);

        let cap_pol = adjust_hybrid_policy_for_exact_or_cap(fast_pol, false);
        assert_eq!(cap_pol.sacred_q2_rank_all, 1);
        assert_eq!(cap_pol.sacred_q2_rank_anchor, 1);
        assert_eq!(cap_pol.anchor_tokens, 1);
        assert!((cap_pol.max_renorm - 1.25).abs() < 1e-6);
        assert!(!cap_pol.use_sign1_for_non_sacred_ssd);
        assert!(cap_pol.upgrade_q2_half_tokens >= 1);
        assert_eq!(cap_pol.upgrade_q2_half_tokens, 1);

        // CAP handles `sacred_q2_rank_all == u8::MAX` (-> 1), preserves higher `sacred_q2_rank_all` (clamped <= 7),
        // preserves stricter `max_renorm < 1.25`, preserves `anchor_tokens >= 1`, and preserves `upgrade_q2_half_tokens >= 1`.
        let cap_disabled = adjust_hybrid_policy_for_exact_or_cap(
            HybridRankPolicy {
                sacred_q2_rank_all: u8::MAX,
                sacred_q2_rank_anchor: u8::MAX,
                anchor_tokens: 3,
                max_renorm: 1.15,
                use_sign1_for_non_sacred_ssd: true,
                upgrade_q2_half_tokens: 2,
                ..HybridRankPolicy::default()
            },
            false,
        );
        assert_eq!(cap_disabled.sacred_q2_rank_all, 1);
        assert_eq!(cap_disabled.sacred_q2_rank_anchor, 1);
        assert_eq!(cap_disabled.anchor_tokens, 3);
        assert!((cap_disabled.max_renorm - 1.15).abs() < 1e-6);
        assert!(!cap_disabled.use_sign1_for_non_sacred_ssd);
        assert_eq!(cap_disabled.upgrade_q2_half_tokens, 2);

        let cap_wide = adjust_hybrid_policy_for_exact_or_cap(
            HybridRankPolicy {
                sacred_q2_rank_all: 9,
                ..HybridRankPolicy::default()
            },
            false,
        );
        assert_eq!(cap_wide.sacred_q2_rank_all, (GLM5_TOP_K - 1) as u8);

        // 2. `mtp+ngram` extension fires on `B=3` (`spec_batch = 3`) BEFORE the `mtp_chain_conf`
        //    gate, AND `dropped_rank0_mask` safely truncates corrupted `t=2` / `t=1` tokens!
        struct B3VerifyProbeWrapper {
            inner: Synthetic2LayerMtpModel,
            max_verify_batch: usize,
            inject_drop_rank0_mask: u8,
        }
        impl GenerationBackend for B3VerifyProbeWrapper {
            fn vocab_size(&self) -> usize {
                self.inner.vocab_size()
            }
            fn has_mtp(&self) -> bool {
                self.inner.has_mtp()
            }
            fn reset_state(&mut self) -> Result<(), String> {
                self.inner.reset_state()
            }
            fn forward_target_batch(
                &mut self,
                token_ids: &[u32],
                commit_immediately: bool,
                logits_mode: LogitsMode,
            ) -> Result<TargetBatchOutput, String> {
                let mut out =
                    self.inner
                        .forward_target_batch(token_ids, commit_immediately, logits_mode)?;
                if !commit_immediately && token_ids.len() > 1 {
                    self.max_verify_batch = self.max_verify_batch.max(token_ids.len());
                    out.dropped_rank0_mask = self.inject_drop_rank0_mask;
                    // Poison logits & hidden states for every masked speculative slot `t >= 1`
                    // to prove `max_clean_acc` never commits or consumes corrupted tokens!
                    for t in 1..token_ids.len() {
                        if (self.inject_drop_rank0_mask & (1u8 << t)) != 0 {
                            if let Some(l) = out.logits.get_mut(t) {
                                l.fill(-10.0);
                                l[0] = 50.0;
                            }
                            if let Some(h) = out.hidden_states.get_mut(t) {
                                h.fill(999.0);
                            }
                        }
                    }
                }
                Ok(out)
            }
            fn commit_or_rollback_target(&mut self, commit_count: usize) -> Result<(), String> {
                self.inner.commit_or_rollback_target(commit_count)
            }
            fn step_mtp(
                &mut self,
                token_id: u32,
                prev_hidden: &[f32],
                is_first_iter: bool,
                compute_logits: bool,
            ) -> Result<MtpStepOutput, String> {
                self.inner
                    .step_mtp(token_id, prev_hidden, is_first_iter, compute_logits)
            }
            fn mtp_kv_len(&self) -> usize {
                self.inner.mtp_kv_len()
            }
            fn rollback_mtp_kv(&mut self, new_len: usize) {
                self.inner.rollback_mtp_kv(new_len)
            }
        }

        let vocab = 32usize;
        let eos_id = 31u32;
        // Prompt of len 7: first_tok = 16, MTP d_0 = 26 -> completes 3-gram [2, 16, 26] -> 7
        // without any matching 4-gram at [4, 8, 2, 16] so standalone ngram does not preempt MTP!
        let prompt = vec![2u32, 16, 26, 7, 4, 8, 2];
        let target_eos_pos = prompt.len() + 14;

        let mut model_b1 = Synthetic2LayerMtpModel::new(vocab, eos_id, target_eos_pos);
        let cfg_b1 = GenerateConfig {
            max_new_tokens: 32,
            spec_batch: 1,
            sampling: SamplingConfig::greedy(),
            eos_token_ids: vec![eos_id],
            ..GenerateConfig::default()
        };
        let mut ref_out = Vec::new();
        let stats_b1 = Glm5GenerationRunner::new(&mut model_b1)
            .generate_streaming(&prompt, None, &cfg_b1, |tok, _| ref_out.push(tok))
            .expect("B=1 ref");

        // `mtp_chain_conf = 0.999` exceeds synthetic MTP `p(d_0) ~= 0.997`, blocking chained
        // `step == 1`, while free `mtp+ngram` extension MUST still reach `B = 3`!
        let mut probe_ngram = B3VerifyProbeWrapper {
            inner: Synthetic2LayerMtpModel::new(vocab, eos_id, target_eos_pos),
            max_verify_batch: 0,
            inject_drop_rank0_mask: 0,
        };
        let cfg_b3_ngram = GenerateConfig {
            max_new_tokens: 32,
            spec_batch: 3,
            sampling: SamplingConfig::greedy(),
            eos_token_ids: vec![eos_id],
            use_ngram_draft: true,
            mtp_min_conf: 0.50,
            mtp_chain_conf: 0.999,
            ..GenerateConfig::default()
        };
        let mut out_b3_ngram = Vec::new();
        let stats_b3_ngram = Glm5GenerationRunner::new(&mut probe_ngram)
            .generate_streaming(&prompt, None, &cfg_b3_ngram, |tok, _| {
                out_b3_ngram.push(tok)
            })
            .expect("B=3 mtp+ngram");
        assert_eq!(
            probe_ngram.max_verify_batch, 3,
            "mtp+ngram extension must reach B=3 even when p(d_0) < mtp_chain_conf"
        );
        assert_eq!(stats_b3_ngram.stop_reason, stats_b1.stop_reason);
        assert_eq!(out_b3_ngram, ref_out);
        assert_eq!(probe_ngram.inner.mla_cache.len(), model_b1.mla_cache.len());

        // B=3 with `mtp_chain_conf = 0.65` and poisoned `dropped_rank0_mask` (`t=2` and `t=1`)
        // must cleanly truncate `max_clean_acc` and stay 100% bit-exact with B=1!
        for drop_mask in [1u8 << 2, 1u8 << 1] {
            let mut probe_drop = B3VerifyProbeWrapper {
                inner: Synthetic2LayerMtpModel::new(vocab, eos_id, target_eos_pos),
                max_verify_batch: 0,
                inject_drop_rank0_mask: drop_mask,
            };
            let cfg_b3_drop = GenerateConfig {
                max_new_tokens: 32,
                spec_batch: 3,
                sampling: SamplingConfig::greedy(),
                eos_token_ids: vec![eos_id],
                // Disable standalone 4-gram N-gram so every round exercises MTP B=3 chaining
                // (`mtp_chain_conf = 0.65`) and eagerly flushes `pending_mtp_sync`.
                use_ngram_draft: false,
                mtp_min_conf: 0.10,
                mtp_chain_conf: 0.65,
                ..GenerateConfig::default()
            };
            let mut out_drop = Vec::new();
            let stats_drop = Glm5GenerationRunner::new(&mut probe_drop)
                .generate_streaming(&prompt, None, &cfg_b3_drop, |tok, _| out_drop.push(tok))
                .expect("B=3 drop mask");
            assert_eq!(probe_drop.max_verify_batch, 3);
            assert_eq!(stats_drop.stop_reason, stats_b1.stop_reason);
            assert_eq!(
                out_drop, ref_out,
                "B=3 with drop_mask={drop_mask:#b} must stay bit-exact with B=1!"
            );
            assert_eq!(probe_drop.inner.mla_cache.len(), model_b1.mla_cache.len());
            assert!(
                probe_drop.inner.mtp_kv_len() <= model_b1.mla_cache.len() - 1
                    && probe_drop.inner.mtp_kv_len() >= model_b1.mla_cache.len() - 2,
                "MTP KV len {} drifted relative to MLA len {} (drop_mask={drop_mask:#b})",
                probe_drop.inner.mtp_kv_len(),
                model_b1.mla_cache.len()
            );
            if drop_mask == (1u8 << 1) {
                assert_eq!(
                    probe_drop.inner.mtp_kv_len(),
                    model_b1.mla_cache.len() - 1
                );
            }
            for d in 0..model_b1.dim {
                assert!(
                    (probe_drop.inner.kda_state[d] - model_b1.kda_state[d]).abs() < 1e-5
                );
            }
        }
    }

    #[test]
    fn test_vram_autopack_greedy_chain_cal_step1_ngram_b4_and_joint_waterfill() {
        // 1. Greedy odds-sharpening calibration `calibrate_greedy_chain_prob` (T_cal = 0.50):
        //    strictly monotonic on (0, 1) and matches exact values (0.5->0.5, 0.6->0.6923, 0.7->0.8448, 0.8->0.9412).
        let c50 = calibrate_greedy_chain_prob(0.50);
        let c60 = calibrate_greedy_chain_prob(0.60);
        let c70 = calibrate_greedy_chain_prob(0.70);
        let c80 = calibrate_greedy_chain_prob(0.80);
        assert!((c50 - 0.50).abs() < 1e-6, "0.50 -> {c50}");
        assert!((c60 - (9.0 / 13.0)).abs() < 1e-5, "0.60 -> {c60} (~0.6923)");
        assert!((c70 - (49.0 / 58.0)).abs() < 1e-5, "0.70 -> {c70} (~0.8448)");
        assert!((c80 - (16.0 / 17.0)).abs() < 1e-5, "0.80 -> {c80} (~0.9412)");

        let mut prev = -1.0f32;
        for i in 1..100 {
            let p = i as f32 / 100.0;
            let c = calibrate_greedy_chain_prob(p);
            assert!(c.is_finite() && c > prev && c > 0.0 && c < 1.0);
            prev = c;
        }
        assert!(calibrate_greedy_chain_prob(0.0).is_finite());
        assert!(calibrate_greedy_chain_prob(1.0).is_finite());
        assert!(calibrate_greedy_chain_prob(f32::NAN).is_finite());

        // 2. Joint `VRAM -> RAM` water-filling with per-layer `vram_q2_counts`:
        //    identical routing counts on L3 and L4, but L3 already holds 28 experts in VRAM while
        //    L4 holds only 8 -> L4 starts RAM water-filling at rank 8 (higher marginal hit rate
        //    than L3's rank 28) and MUST receive strictly more RamQ2 slots!
        let mut hm = HotmapData::default();
        let counts: Vec<u32> = (0..GLM5_NUM_EXPERTS)
            .map(|r| (10_000.0 / ((r as f64) + 4.0).powf(1.15)).round() as u32)
            .collect();
        hm.layers.insert(3, (0..GLM5_NUM_EXPERTS).collect());
        hm.layers.insert(4, (0..GLM5_NUM_EXPERTS).collect());
        hm.counts.insert(3, counts.clone());
        hm.counts.insert(4, counts);
        let (q2_caps, q2h_caps, s1_caps) =
            allocate_proportional_ram_caps(&[3, 4], &[28, 8], 70, 16, 12, &hm);
        assert_eq!(q2_caps.iter().sum::<usize>(), 140);
        assert_eq!(q2h_caps.iter().sum::<usize>(), 32);
        assert_eq!(s1_caps.iter().sum::<usize>(), 24);
        assert!(
            q2_caps[1] > q2_caps[0],
            "layer with fewer VRAM slots (8 vs 28) must receive more RamQ2 slots: {:?}",
            q2_caps
        );
        assert!(28 + q2_caps[0] + q2h_caps[0] + s1_caps[0] <= GLM5_NUM_EXPERTS);
        assert!(8 + q2_caps[1] + q2h_caps[1] + s1_caps[1] <= GLM5_NUM_EXPERTS);

        // 3. `compute_max_fit_vram_q2` & `plan_vram_q2_per_slot` auto-pack (`usize::MAX`) & clamping:
        let free_sim = 280 * 1024 * 1024 + 500 * BASE2_EXPERT_BYTES + 1234;
        assert_eq!(compute_max_fit_vram_q2(free_sim, VRAM_HEADROOM_BYTES), 500);
        assert_eq!(compute_max_fit_vram_q2(100 * 1024 * 1024, VRAM_HEADROOM_BYTES), 0);

        let moe_layers: Vec<usize> = (3..45).chain(std::iter::once(GLM5_MTP_LAYER)).collect();
        let q4_zero = vec![0usize; moe_layers.len()];
        let auto_plan = plan_vram_q2_per_slot(
            &moe_layers,
            &q4_zero,
            8,
            usize::MAX,
            true,
            500,
            Some(&hm),
        );
        assert_eq!(auto_plan.iter().sum::<usize>(), 500);
        assert_eq!(*auto_plan.last().unwrap(), 0, "MTP with mtp_all_ram=true keeps 0 VramQ2");

        // Explicit extra exceeding `max_fit_q2` clamps gracefully to `max_fit_q2` (never OOMs!)
        let clamped_plan = plan_vram_q2_per_slot(
            &moe_layers,
            &q4_zero,
            8,
            400,
            true,
            420,
            Some(&hm),
        );
        assert_eq!(clamped_plan.iter().sum::<usize>(), 420);

        // Even excessive base `max_vram_q2_per_layer` clamps safely to `max_fit_q2`
        let base_clamped = plan_vram_q2_per_slot(
            &moe_layers,
            &q4_zero,
            16,
            50,
            true,
            200,
            Some(&hm),
        );
        assert_eq!(base_clamped.iter().sum::<usize>(), 200);

        // 4. `L+2` lookahead stricter margin gate (`frac0 >= 0.20 || (frac0 - frac1) >= 0.04`):
        let mut n2ids = [0i32; MAX_BATCH * GLM5_TOP_K];
        let mut n2wts = [0.0f32; MAX_BATCH * GLM5_TOP_K];
        let mut cands = [(0usize, false, false); MAX_BATCH * GLM5_TOP_K];
        let mut t0_buf = [(0usize, 0.0f32); GLM5_TOP_K];
        n2ids[0..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        // frac0 = 0.18 (< 0.20), margin = 0.18 - 0.15 = 0.03 (< 0.04) -> gated out for L+2!
        n2wts[0..8].copy_from_slice(&[0.18, 0.15, 0.12, 0.12, 0.11, 0.11, 0.11, 0.10]);
        assert!(build_lookahead_smart_prefetch_request_next2(
            7, &n2ids, &n2wts, 1, None, 0.14, &mut cands, &mut t0_buf
        )
        .is_none());
        // frac0 = 0.19 (< 0.20), margin = 0.19 - 0.145 = 0.045 (>= 0.04) -> passes L+2!
        n2wts[0..8].copy_from_slice(&[0.19, 0.145, 0.12, 0.12, 0.115, 0.11, 0.10, 0.10]);
        let req2 = build_lookahead_smart_prefetch_request_next2(
            7, &n2ids, &n2wts, 1, None, 0.14, &mut cands, &mut t0_buf,
        )
        .expect("margin >= 0.04 must pass L+2 gate");
        assert_eq!(req2.next_layer, 7);
        assert_eq!(req2.candidates[0], (1, true, false));
        assert_eq!(req2.max_bytes, DEFAULT_PREFETCH_BYTE_BUDGET);

        // 5. `step <= 1` N-gram extension for `B=4` AND batched `sync_mtp_kv_batch` during prefill:
        //    Prompt of len 7: `[16, 26, 6, 16, 4, 8, 2]` -> first_tok = 16, MTP d_0 = 26 (no 3-gram),
        //    MTP d_1 = 6 -> completes 3-gram `[16, 26, 6]` -> free N-gram extends `d_2 = 16`,
        //    reaching `B = 4` verify with ONLY 2 MTP steps on Round 0 and 100% bit-exact vs B=1!
        struct B4Step1NgramProbe {
            inner: Synthetic2LayerMtpModel,
            sync_batch_calls: usize,
            sync_batch_items: usize,
            round0_mtp_calls: usize,
            round0_verify_batch: usize,
            seen_verify: bool,
        }
        impl GenerationBackend for B4Step1NgramProbe {
            fn vocab_size(&self) -> usize {
                self.inner.vocab_size()
            }
            fn has_mtp(&self) -> bool {
                self.inner.has_mtp()
            }
            fn reset_state(&mut self) -> Result<(), String> {
                self.inner.reset_state()
            }
            fn forward_target_batch(
                &mut self,
                token_ids: &[u32],
                commit_immediately: bool,
                logits_mode: LogitsMode,
            ) -> Result<TargetBatchOutput, String> {
                if !commit_immediately && !self.seen_verify {
                    self.seen_verify = true;
                    self.round0_verify_batch = token_ids.len();
                }
                self.inner
                    .forward_target_batch(token_ids, commit_immediately, logits_mode)
            }
            fn commit_or_rollback_target(&mut self, commit_count: usize) -> Result<(), String> {
                self.inner.commit_or_rollback_target(commit_count)
            }
            fn step_mtp(
                &mut self,
                token_id: u32,
                prev_hidden: &[f32],
                is_first_iter: bool,
                compute_logits: bool,
            ) -> Result<MtpStepOutput, String> {
                if compute_logits && !self.seen_verify {
                    self.round0_mtp_calls += 1;
                }
                self.inner
                    .step_mtp(token_id, prev_hidden, is_first_iter, compute_logits)
            }
            fn sync_mtp_kv_batch(&mut self, items: &[(u32, &[f32])]) -> Result<(), String> {
                self.sync_batch_calls += 1;
                self.sync_batch_items += items.len();
                for &(tok, h) in items {
                    self.inner.sync_mtp_kv_only(tok, h)?;
                }
                Ok(())
            }
            fn mtp_kv_len(&self) -> usize {
                self.inner.mtp_kv_len()
            }
            fn rollback_mtp_kv(&mut self, new_len: usize) {
                self.inner.rollback_mtp_kv(new_len)
            }
        }

        let vocab = 32usize;
        let eos_id = 31u32;
        let prompt = vec![16u32, 26, 6, 16, 4, 8, 2];
        let target_eos_pos = prompt.len() + 14;

        let mut model_b1 = Synthetic2LayerMtpModel::new(vocab, eos_id, target_eos_pos);
        let cfg_b1 = GenerateConfig {
            max_new_tokens: 32,
            spec_batch: 1,
            sampling: SamplingConfig::greedy(),
            eos_token_ids: vec![eos_id],
            ..GenerateConfig::default()
        };
        let mut ref_out = Vec::new();
        let stats_b1 = Glm5GenerationRunner::new(&mut model_b1)
            .generate_streaming(&prompt, None, &cfg_b1, |tok, _| ref_out.push(tok))
            .expect("B=1 ref");

        let mut probe_b4 = B4Step1NgramProbe {
            inner: Synthetic2LayerMtpModel::new(vocab, eos_id, target_eos_pos),
            sync_batch_calls: 0,
            sync_batch_items: 0,
            round0_mtp_calls: 0,
            round0_verify_batch: 0,
            seen_verify: false,
        };
        let cfg_b4 = GenerateConfig {
            max_new_tokens: 32,
            spec_batch: 4,
            sampling: SamplingConfig::greedy(),
            eos_token_ids: vec![eos_id],
            use_ngram_draft: true,
            prefill_mtp: true,
            mtp_min_conf: 0.20,
            mtp_chain_conf: 0.50,
            ..GenerateConfig::default()
        };
        let mut out_b4 = Vec::new();
        let stats_b4 = Glm5GenerationRunner::new(&mut probe_b4)
            .generate_streaming(&prompt, None, &cfg_b4, |tok, _| out_b4.push(tok))
            .expect("B=4 step<=1 ngram");

        assert!(
            probe_b4.sync_batch_calls >= 1 && probe_b4.sync_batch_items >= prompt.len() - 1,
            "prefill_mtp must batch KV sync via sync_mtp_kv_batch (calls={}, items={})",
            probe_b4.sync_batch_calls,
            probe_b4.sync_batch_items
        );
        assert_eq!(
            probe_b4.round0_mtp_calls, 2,
            "step==1 N-gram extension must stop after 2 MTP steps instead of invoking step==2!"
        );
        assert_eq!(
            probe_b4.round0_verify_batch, 4,
            "step==1 N-gram extension must extend [d_0, d_1] -> [d_0, d_1, d_2] for B=4 verify!"
        );
        assert_eq!(stats_b4.stop_reason, stats_b1.stop_reason);
        assert_eq!(out_b4, ref_out, "B=4 step<=1 N-gram must stay 100% bit-exact with B=1!");
        assert_eq!(probe_b4.inner.mla_cache.len(), model_b1.mla_cache.len());
    }

    #[test]
    fn test_raw_topk_conf_and_prob_temperature_invariant() {
        // 1. High-entropy distribution across 20 tokens where token 0 has exact raw T=1.0
        //    probability p_raw = 0.10 (1 + 19 * exp(z_rest) = 10 => exp(z_rest) = 9/19).
        let z_rest = (9.0f64 / 19.0f64).ln() as f32;
        let mut low_pairs: Vec<(u32, f32)> = Vec::with_capacity(20);
        low_pairs.push((0, 0.0));
        for id in 1..20u32 {
            low_pairs.push((id, z_rest));
        }

        // Low-temperature sampling (T = 0.25, top_p = 0.95) sharply inflates dist[0].1 (> 0.50),
        // which used to disable CAP B=1 fallback!
        let low_t_cfg = SamplingConfig {
            temperature: 0.25,
            top_p: 0.95,
            top_k: 20,
            repetition_penalty: 1.0,
            seed: 42,
        };
        let scaled_dist = low_t_cfg.topk_to_sparse_probs(&low_pairs);
        assert!(
            scaled_dist[0].1 > 0.50,
            "sanity: T=0.25 scaled dist inflates p_raw=0.10 to {} (>0.50)",
            scaled_dist[0].1
        );

        // Temperature-invariant raw helper MUST return top1_p ~= 0.10 (< 0.22)!
        let (top1_p, tok0_p) = raw_topk_conf_and_prob(&low_pairs, 0);
        assert!(
            (top1_p - 0.10).abs() < 1e-4 && top1_p < 0.22,
            "expected raw top1_p ~= 0.10 < 0.22, got {top1_p}"
        );
        assert!((tok0_p - 0.10).abs() < 1e-4, "expected tok0_p ~= 0.10, got {tok0_p}");

        let (top1_p2, tok5_p) = raw_topk_conf_and_prob(&low_pairs, 5);
        assert!((top1_p2 - 0.10).abs() < 1e-4);
        assert!(
            (tok5_p - (9.0f32 / 190.0f32)).abs() < 1e-4,
            "expected tok5_p ~= 9/190, got {tok5_p}"
        );

        // Dense CPU helper matches raw_topk_conf_and_prob identically on the same 20 logits
        let dense_low: Vec<f32> = low_pairs.iter().map(|&(_, z)| z).collect();
        let (d_top1, d_tok5) = raw_dense_conf_and_prob(&dense_low, &[], 1.0, 5);
        assert!((d_top1 - top1_p).abs() < 1e-5, "dense {d_top1} vs topk {top1_p}");
        assert!((d_tok5 - tok5_p).abs() < 1e-5, "dense {d_tok5} vs topk {tok5_p}");

        // 2. Sharp high-confidence logits -> top1_p > 0.90
        let mut sharp_pairs: Vec<(u32, f32)> = Vec::with_capacity(20);
        sharp_pairs.push((7, 10.0));
        for id in 0..20u32 {
            if id != 7 {
                sharp_pairs.push((id, 0.0));
            }
        }
        let (sharp_top1, sharp_tok) = raw_topk_conf_and_prob(&sharp_pairs, 7);
        assert!(sharp_top1 > 0.90, "expected sharp top1_p > 0.90, got {sharp_top1}");
        assert!((sharp_tok - sharp_top1).abs() < 1e-6);

        let mut dense_sharp = vec![0.0f32; 20];
        dense_sharp[7] = 10.0;
        let (ds_top1, ds_tok) = raw_dense_conf_and_prob(&dense_sharp, &[], 1.0, 7);
        assert!(ds_top1 > 0.90 && (ds_top1 - sharp_top1).abs() < 1e-5);
        assert!((ds_tok - sharp_tok).abs() < 1e-5);

        // Repetition penalty is applied in raw_dense_conf_and_prob before raw T=1.0 softmax
        let (ds_pen_top1, _) = raw_dense_conf_and_prob(&dense_sharp, &[7], 2.0, 7);
        assert!(
            ds_pen_top1 < ds_top1,
            "penalized top logit must reduce raw confidence: {ds_pen_top1} vs {ds_top1}"
        );

        // Edge cases: empty slice and missing token
        assert_eq!(raw_topk_conf_and_prob(&[], 0), (0.0, 0.0));
        let (miss_top1, miss_tok) = raw_topk_conf_and_prob(&sharp_pairs, 999);
        assert!(miss_top1 > 0.90 && miss_tok == 0.0);
    }

    #[test]
    fn test_sliding_rep_penalty_plan_exact_64_window() {
        // 1. Primary B=4 sliding-window case: prefix len 70 > 64, extra = [100, 101, 102]
        let prefix: Vec<u32> = (0..70u32).collect();
        let extra = [100u32, 101, 102];
        let batch = 4usize;

        let (common, row_extras) = build_sliding_rep_penalty_plan(&prefix, &extra, batch);
        assert_eq!(row_extras.len(), batch);

        let common_set: HashSet<u32> = common.iter().copied().collect();
        assert_eq!(common_set.len(), common.len(), "common must have zero duplicates");

        for row in 0..batch {
            let extra_set: HashSet<u32> = row_extras[row].iter().copied().collect();
            assert_eq!(
                extra_set.len(),
                row_extras[row].len(),
                "row_extras[{row}] must have zero duplicates"
            );
            assert!(
                common_set.is_disjoint(&extra_set),
                "common and row_extras[{row}] must be strictly disjoint"
            );

            // Exact expected 64-token sliding window: prefix[len-(64-row)..] ++ extra[..row]
            let expected: HashSet<u32> = prefix[prefix.len() - (64 - row)..]
                .iter()
                .copied()
                .chain(extra[..row].iter().copied())
                .collect();
            assert_eq!(expected.len(), 64);

            let actual: HashSet<u32> = common_set.union(&extra_set).copied().collect();
            assert_eq!(
                actual, expected,
                "row {row} union(common, row_extras[{row}]) must match exact 64-token window"
            );
            assert_eq!(common.len() + row_extras[row].len(), 64);
        }

        // Verify exact boundary roll-off: token 6 only in row 0; token 7 in rows 0..=1; token 8 in rows 0..=2
        assert!(row_extras[0].contains(&6) && !common_set.contains(&6));
        for row in 1..batch {
            assert!(!row_extras[row].contains(&6));
        }

        // 2. Duplicates + prefix/extra overlap + special token (>= BASE_VOCAB_SIZE) equivalence vs CPU reference
        let mut dup_prefix: Vec<u32> = (0..70u32).collect();
        dup_prefix[6] = 100; // same token as extra[0] (drops out of prefix at row 1, re-enters via extra[0]!)
        dup_prefix[7] = 20;  // duplicate of a token inside `common`
        let mixed_extra = [100u32, BASE_VOCAB_SIZE as u32 + 7, 20]; // includes EOS-like special token!
        let (m_common, m_extras) = build_sliding_rep_penalty_plan(&dup_prefix, &mixed_extra, 4);
        let m_common_set: HashSet<u32> = m_common.iter().copied().collect();
        assert_eq!(m_common_set.len(), m_common.len());

        let mut cpu_seen = dup_prefix.clone();
        for row in 0..4 {
            let ex_set: HashSet<u32> = m_extras[row].iter().copied().collect();
            assert_eq!(ex_set.len(), m_extras[row].len());
            assert!(m_common_set.is_disjoint(&ex_set));

            let expected_win: HashSet<u32> = cpu_seen[cpu_seen.len().saturating_sub(64)..]
                .iter()
                .copied()
                .filter(|&t| (t as usize) < BASE_VOCAB_SIZE)
                .collect();
            let actual_win: HashSet<u32> = m_common_set.union(&ex_set).copied().collect();
            assert_eq!(
                actual_win, expected_win,
                "mixed/duplicate row {row} must match CPU apply_repetition_penalty window exactly"
            );
            if row < mixed_extra.len() && (mixed_extra[row] as usize) < BASE_VOCAB_SIZE {
                cpu_seen.push(mixed_extra[row]);
            }
        }

        // 3. Fast path: short prefix (len 10) and B=1
        let short_prefix: Vec<u32> = (1..=10u32).collect();
        let (s_common, s_extras) = build_sliding_rep_penalty_plan(&short_prefix, &[50, 51, 52], 4);
        assert_eq!(s_common.len(), 10);
        assert!(s_extras[0].is_empty());
        assert_eq!(s_extras[1], vec![50]);
        assert_eq!(s_extras[2], vec![50, 51]);
        assert_eq!(s_extras[3], vec![50, 51, 52]);

        let (b1_common, b1_extras) = build_sliding_rep_penalty_plan(&prefix, &[], 1);
        assert_eq!(b1_common.len(), 64);
        assert_eq!(b1_extras.len(), 1);
        assert!(b1_extras[0].is_empty());
    }
}
