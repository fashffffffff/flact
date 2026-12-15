//! End-to-End Live Inference Engine for `Qwen4-35B-A3B` (`qwen4exp`) on RTX 4060 8 GB + 32 GB DDR5.
//!
//! Architecture & Numerical Fidelity (matches `llama.cpp` `qwen4exp.cpp` bit-for-bit):
//! - **40 Trunk Layers** (`30` Gated DeltaNet + `10` QSA in exact 3:1 hybrid pattern) + **Layer 40 Native MTP**
//! - **Layer 1 Engram PLE** (`per_layer_token_embd.weight` zero-copy mmap from GGUF + BF16 `ple_key`/`ple_value`
//!   in VRAM + exact `uint64` XOR n-gram hashing with EOS window reset + dilated causal `conv1d`)
//! - **Exact Gated DeltaNet** (`qkv_gate` contiguous `[8192 | 4096]` row-split, exact FP32 `beta_alpha`,
//!   `GDN_FLAG_GATE_SIGMOID | GDN_FLAG_QK_TILED | GDN_FLAG_A_IS_NEG_EXP`, per-layer zero-clone WY buffers
//!   for exact `B = 1..=4` speculative verification & atomic rollback/commit)
//! - **Exact QSA BF16 KV Cache** (`16` Q / `2` KV heads, `head_dim = 256`, RoPE `64`, `theta = 10M`,
//!   interleaved `sigmoid(q_gate)`)
//! - **Overlapped Hybrid GPU Hot-VRAM + CPU Cold-RAM MoE**:
//!   - Auto-packs maximum router-norm-ranked hot experts (`Q4 + Q3 + Q2`) into remaining VRAM
//!     while preserving configurable driver/scratch headroom (`280 MiB` default)
//!   - Overlaps GPU `qwen4_gpu_moe_fast_b` (hot VRAM experts) concurrently with CPU DDR5 VEX AVX-VNNI
//!     `run_qwen4_cold_experts_masked_add_with_scratch` (`Q3`, zero SSD!) using GPU's exact WHT-quantized
//!     activations (`moe_xi8`, `moe_xsc`)
//! - **Lossless 16k-Shortlist Layer 40 MTP Speculative Decoding**:
//!   - All 256 Layer 40 MTP Base-2b experts resident in VRAM (zero CPU cold misses)
//!   - Drafts `K = 1..=3` tokens over the `16,384`-token shortlist, verifies `[t_last, d0..d_{K-1}]` in ONE
//!     `B = 1 + K` full-vocab (`248,320`) target pass via GPU argmax (greedy) or exact
//!     `verify_shortlist_draft_lossless_sparse` (sampling, `0.000000` bias)
//! - **Multi-Turn Prefix Cache Reuse**: tracks committed `token_history` so multi-turn chat and HTTP
//!   conversations extending the same prefix only prefill the new tokens.

use crate::cpu_cold::{Q4_MTP_LAYER, Q4_NUM_LAYERS};
use crate::gguf::{EngramPleView, GgufArray, GgufValue, SplitGguf};
use crate::tokenizer::{ChatMessage, Qwen4Tokenizer};
use flact_core::wht::Rng;
use std::path::{Path, PathBuf};

// ============================================================================
// Constants & Default Paths
// ============================================================================

pub const DEFAULT_DATA_DIR: &str = "./qwen4-compiled";
pub const DEFAULT_GGUF_PATH: &str = "./Qwen4-35B-A3B-00001-of-00002.gguf";

/// Resolve default Qwen4 compiled data directory (`FLACT_QWEN4_DATA_DIR`, `$HOME/flact-qwen4-data`, or `./qwen4-compiled`).
pub fn resolve_default_data_dir() -> PathBuf {
    if let Ok(p) = std::env::var("FLACT_QWEN4_DATA_DIR") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let cand = PathBuf::from(&home).join("flact-qwen4-data");
        if cand.join("qwen4_backbone.fqbb").exists() {
            return cand;
        }
    }
    PathBuf::from(DEFAULT_DATA_DIR)
}

/// Resolve default Qwen4 GGUF shard 1 path (`FLACT_QWEN4_GGUF` or `./Qwen4-35B-A3B-00001-of-00002.gguf`).
pub fn resolve_default_gguf_path() -> PathBuf {
    if let Ok(p) = std::env::var("FLACT_QWEN4_GGUF") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    PathBuf::from(DEFAULT_GGUF_PATH)
}

pub const TRUNK_LAYERS: usize = Q4_NUM_LAYERS; // 40
pub const MTP_LAYER_IDX: usize = Q4_MTP_LAYER; // 40
pub const DEFAULT_MAX_CTX: usize = 131_072;
pub const DEFAULT_INIT_KV_CAP: usize = 16_384;
pub const DEFAULT_MTP_KV_RING_CAP: usize = 8_192;
pub const DEFAULT_CPU_THREADS: usize = 8;
pub const DEFAULT_VRAM_HEADROOM_MIB: usize = 380;
pub const DEFAULT_MTP_DRAFT_K: usize = 3;
pub const DEFAULT_MTP_SHORTLIST_K: usize = 98_304;
pub const DEFAULT_MAX_VRAM_Q4: usize = 12;
pub const DEFAULT_LIVE_KEEP_K: usize = 512;
pub const EXPERT_PROFILE_MAGIC: [u8; 8] = *b"FLCTEP01";

/// Quantized QSA KV-cache storage mode (10 trunk QSA layers; Layer 40 MTP uses a fixed 8K Q8_0 ring).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvCacheMode {
    /// Group-32 `Q8_0` Keys (`272 B/head`, `cos > 0.9999`) + `Q4_0` Values (`144 B/head`): `832 B/tok/L` (`2.46×` smaller than BF16).
    K8V4,
    /// Group-32 `Q8_0` Keys + `Q8_0` Values: `1,088 B/tok/L` (`1.88×` smaller than BF16, virtually lossless).
    Q8_0,
    /// Group-32 `Q4_0` Keys + `Q4_0` Values: `576 B/tok/L` (`3.56×` smaller than BF16, max VRAM experts at 128K).
    Q4_0,
    /// Legacy uncompressed `BF16` Keys + Values: `2,048 B/tok/L`.
    Bf16,
}

impl Default for KvCacheMode {
    fn default() -> Self {
        Self::K8V4
    }
}

impl KvCacheMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "k8v4" | "q8q4" | "mixed" => Ok(Self::K8V4),
            "q8" | "q8_0" | "int8" => Ok(Self::Q8_0),
            "q4" | "q4_0" | "int4" => Ok(Self::Q4_0),
            "bf16" | "f16" => Ok(Self::Bf16),
            _ => Err(format!("invalid --kv mode '{s}' (expected k8v4, q8, q4, or bf16)")),
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::K8V4 => "k8v4",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Bf16 => "bf16",
        }
    }

    #[inline]
    pub const fn k_fmt_id(self) -> i32 {
        match self {
            Self::Bf16 => 0,
            Self::K8V4 | Self::Q8_0 => 1,
            Self::Q4_0 => 2,
        }
    }

    #[inline]
    pub const fn v_fmt_id(self) -> i32 {
        match self {
            Self::Bf16 => 0,
            Self::Q8_0 => 1,
            Self::K8V4 | Self::Q4_0 => 2,
        }
    }

    /// Bytes per token per QSA layer for K (`2` KV heads × head_bytes).
    #[inline]
    pub const fn k_tok_bytes(self) -> usize {
        match self {
            Self::Bf16 => 2 * 512,
            Self::K8V4 | Self::Q8_0 => 2 * 272,
            Self::Q4_0 => 2 * 144,
        }
    }

    /// Bytes per token per QSA layer for V (`2` KV heads × head_bytes).
    #[inline]
    pub const fn v_tok_bytes(self) -> usize {
        match self {
            Self::Bf16 => 2 * 512,
            Self::Q8_0 => 2 * 272,
            Self::K8V4 | Self::Q4_0 => 2 * 144,
        }
    }

    /// Total K+V bytes per token per QSA layer.
    #[inline]
    pub const fn bytes_per_tok_layer(self) -> usize {
        self.k_tok_bytes() + self.v_tok_bytes()
    }
}

/// Zero-cost prompt/history N-gram suffix lookup for lossless greedy speculative drafting.
///
/// Searches backwards over the last `8,192` tokens of `history` for an exact 4-gram (then 3-gram)
/// match ending at `[..., history[len-2], history[len-1], last_tok]` and returns `(count, draft_buf)`
/// when at least 2 continuation tokens follow the match.
pub fn lookup_ngram_suffix(
    history: &[u32],
    last_tok: u32,
    max_draft: usize,
) -> Option<(usize, [u32; 3])> {
    let cap = max_draft.min(3);
    if cap < 2 || history.len() < 5 {
        return None;
    }
    let hlen = history.len();
    let window_start = hlen.saturating_sub(8192);
    // Try 4-gram match first (`[h[len-3], h[len-2], h[len-1], last_tok]`), then 3-gram.
    for n in [4usize, 3usize] {
        let hist_need = n - 1;
        if hlen < hist_need + 3 {
            continue;
        }
        let pat = &history[hlen - hist_need..hlen];
        // Match position `end_idx` represents where `last_tok` appeared in `history`;
        // need at least 2 continuation tokens after `end_idx` (`end_idx + 2 < hlen`).
        let search_hi = hlen.saturating_sub(3);
        let search_lo = (window_start + hist_need).min(search_hi);
        let mut end_idx = search_hi;
        while end_idx >= search_lo {
            if history[end_idx] == last_tok && &history[end_idx - hist_need..end_idx] == pat {
                let avail = hlen - 1 - end_idx;
                let take = avail.min(cap);
                if take >= 2 {
                    let mut out = [0u32; 3];
                    out[..take].copy_from_slice(&history[end_idx + 1..end_idx + 1 + take]);
                    return Some((take, out));
                }
            }
            if end_idx == 0 {
                break;
            }
            end_idx -= 1;
        }
    }
    None
}

pub const DEFAULT_PLE_LAYER: usize = 1;
pub const DEFAULT_PLE_NGRAM_SIZE: usize = 3;
pub const DEFAULT_PLE_HEADS_PER_NGRAM: usize = 8;
pub const DEFAULT_PLE_N_HEADS: usize = 16;
pub const DEFAULT_PLE_HEAD_DIM: usize = 128;
pub const DEFAULT_PLE_CONV_KERNEL: usize = 4;
pub const DEFAULT_PLE_EOS_TOKEN_ID: u32 = 248_044;

pub const DEFAULT_RMS_EPS: f32 = 1e-6;
pub const DEFAULT_ROPE_THETA: f32 = 10_000_000.0;
pub const DEFAULT_ROPE_DIM: i32 = 64;

// ============================================================================
// Configuration, Sampling, and Telemetry Types (Cross-Platform)
// ============================================================================

/// Configuration for loading [`Qwen4LiveEngine`].
#[derive(Clone, Debug)]
pub struct Qwen4LiveConfig {
    /// Directory containing `qwen4_backbone.fqbb` and `qwen4_layer_0..40.fqe`.
    pub data_dir: PathBuf,
    /// Path to GGUF shard 1 (additional shards like `-00002-of-00002.gguf` are auto-discovered).
    pub gguf_path: PathBuf,
    /// Optional explicit list of GGUF shard paths; when empty, auto-discovered from `gguf_path`.
    pub gguf_paths: Vec<PathBuf>,
    /// Active neurons kept per MoE expert (`180` = 2D-35% sparsity, `512` = dense).
    pub keep_k: usize,
    /// Maximum QSA KV-cache context length (default `8192` tokens).
    pub max_ctx: usize,
    /// CPU worker threads for DDR5 cold-RAM MoE execution (default `8`).
    pub cpu_threads: usize,
    /// VRAM headroom reserved after packing hot experts (default `280` MiB).
    pub vram_headroom_mib: usize,
    /// Enable Layer 40 MTP speculative decoding by default.
    pub enable_mtp: bool,
    /// Default number of MTP draft tokens per speculative round (`1..=3`, default `3`).
    pub mtp_draft_k: usize,
    /// Allow 2-bit `Q2` experts in VRAM (default `false` -> 100% `Q4 + Q3` everywhere for max quality).
    pub allow_q2: bool,
    /// Maximum `Q4` experts/layer packed into VRAM (default `20`).
    pub max_vram_q4: usize,
    /// Optional cap on total VRAM experts/layer (`None` = auto-fill VRAM; `Some(0)` = 100% CPU Q3).
    pub max_vram_experts: Option<usize>,
    /// Force `B = 1` chunking during prompt prefill (diagnostic parity check vs `B = 4` / chunked).
    pub prefill_b1: bool,
    /// Force `B = 4` decode-style chunking during prompt prefill (disables Tensor Core chunked prefill).
    pub prefill_b4: bool,
    /// Use 2-bit `Base-2b` (`Q2`) for PCIe-streamed cold experts during Tensor Core prefill (`+15-20%` prefill tok/s).
    pub prefill_cold_q2: bool,
    /// Runtime multilingual MTP shortlist size (default `32768`; `0` uses full `248k` `lm_head`).
    pub mtp_shortlist_k: usize,
    /// Pin all 256 Layer 40 MTP experts at 3-bit `Q3` (`Base-2b + LSB-1b`) instead of 2-bit `Q2` (default `true`).
    pub mtp_use_q3: bool,
    /// Optional `FLCTEP01` 40x256 expert activation frequency profile path (auto-detects `<data_dir>/expert_profile.flctep`).
    pub expert_profile_path: Option<PathBuf>,
    /// Optional output path to save/merge observed router activation counts as `FLCTEP01`.
    pub save_profile_path: Option<PathBuf>,
    /// QSA KV-cache quantization format (`K8V4` default, `Q8_0`, `Q4_0`, or `Bf16`).
    pub kv_mode: KvCacheMode,
    /// Confidence-gated adaptive MTP draft length (`K ∈ {1..=mtp_draft_k}` based on exact draft prob).
    pub adaptive_mtp: bool,
    /// Zero-cost N-gram prompt/history suffix drafting in greedy mode before invoking Layer 40 MTP.
    pub enable_suffix_draft: bool,
}

impl Default for Qwen4LiveConfig {
    fn default() -> Self {
        Self {
            data_dir: PathBuf::from(DEFAULT_DATA_DIR),
            gguf_path: PathBuf::from(DEFAULT_GGUF_PATH),
            gguf_paths: Vec::new(),
            keep_k: DEFAULT_LIVE_KEEP_K,
            max_ctx: DEFAULT_MAX_CTX,
            cpu_threads: DEFAULT_CPU_THREADS,
            vram_headroom_mib: DEFAULT_VRAM_HEADROOM_MIB,
            enable_mtp: true,
            mtp_draft_k: DEFAULT_MTP_DRAFT_K,
            allow_q2: false,
            max_vram_q4: DEFAULT_MAX_VRAM_Q4,
            max_vram_experts: None,
            prefill_b1: false,
            prefill_b4: false,
            prefill_cold_q2: false,
            mtp_shortlist_k: DEFAULT_MTP_SHORTLIST_K,
            mtp_use_q3: true,
            expert_profile_path: None,
            save_profile_path: None,
            kv_mode: KvCacheMode::default(),
            adaptive_mtp: true,
            enable_suffix_draft: true,
        }
    }
}

/// Per-request decoding and sampling parameters.
#[derive(Clone, Debug)]
pub struct SamplingParams {
    /// Sampling temperature (`<= 0.0` selects exact greedy argmax).
    pub temperature: f32,
    /// Nucleus sampling cumulative probability threshold (`0.0..=1.0`, default `0.95`).
    pub top_p: f32,
    /// Top-K truncation before softmax (`0` disables top-k filtering, default `20`).
    pub top_k: usize,
    /// Maximum number of new tokens to generate.
    pub max_tokens: usize,
    /// Deterministic PRNG seed for stochastic sampling / speculative rejection sampling.
    pub seed: u64,
    /// Optional stop strings (generation halts cleanly without emitting the stop string).
    pub stop_strings: Vec<String>,
    /// Optional per-request override for Layer 40 MTP speculative decoding.
    pub enable_mtp: Option<bool>,
    /// Optional per-request override for MTP draft burst length (`1..=3`).
    pub mtp_draft_k: Option<usize>,
    /// Capture Top-10 first-token logits after prompt prefill (used by `--verify`).
    pub capture_first_top10: bool,
    /// Omit special/control token bytes when decoding streamed output text.
    pub skip_special_tokens: bool,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.95,
            top_k: 20,
            max_tokens: 512,
            seed: 42,
            stop_strings: Vec::new(),
            enable_mtp: None,
            mtp_draft_k: None,
            capture_first_top10: false,
            skip_special_tokens: true,
        }
    }
}

impl SamplingParams {
    pub fn greedy(max_tokens: usize) -> Self {
        Self {
            temperature: 0.0,
            max_tokens,
            ..Self::default()
        }
    }

    pub fn chat_default(max_tokens: usize) -> Self {
        Self {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            max_tokens,
            ..Self::default()
        }
    }
}

/// Summary printed / exposed after loading [`Qwen4LiveEngine`].
#[derive(Clone, Debug)]
pub struct EngineLoadSummary {
    pub load_secs: f64,
    pub vram_used_gib: f64,
    pub vram_total_gib: f64,
    pub vram_free_mib: f64,
    pub vram_q4_per_layer: usize,
    pub vram_q3_per_layer: usize,
    pub vram_q2_per_layer: usize,
    pub vram_experts_per_layer: usize,
    pub max_ctx: usize,
    pub init_kv_cap: usize,
    pub mtp_kv_ring_cap: usize,
    pub kv_mode: KvCacheMode,
    pub keep_k: usize,
    pub ple_enabled: bool,
    pub mtp_enabled: bool,
    pub mtp_shortlist_k: usize,
    pub mtp_q3: bool,
    pub profile_loaded: bool,
    pub vocab_size: usize,
    pub gguf_shards: Vec<PathBuf>,
}

/// Per-generation latency, throughput, cache-hit, and MTP acceptance telemetry.
#[derive(Clone, Debug, Default)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub prefilled_tokens: usize,
    pub prefill_secs: f64,
    pub prefill_tps: f64,
    pub generated_tokens: usize,
    pub decode_secs: f64,
    pub decode_tps: f64,
    pub total_vram_expert_hits: usize,
    pub total_expert_slots: usize,
    pub vram_hit_pct: f64,
    pub mtp_rounds: usize,
    pub mtp_drafted: usize,
    pub mtp_accepted_drafts: usize,
    pub mtp_avg_emitted_per_round: f64,
    pub finish_reason: String,
    pub generated_token_ids: Vec<u32>,
    /// Optional `(token_id, decoded_piece, logit)` top-10 table from the last prompt token.
    pub first_token_top10: Vec<(u32, String, f32)>,
}

/// Result of a prompt prefill call.
#[derive(Clone, Debug, Default)]
pub struct PrefillStats {
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub prefilled_tokens: usize,
    pub elapsed_secs: f64,
    pub vram_hits: usize,
    pub total_slots: usize,
}

// ============================================================================
// Multi-Shard GGUF Auto-Discovery
// ============================================================================

/// Auto-discover all sibling GGUF shards from a single shard path such as
/// `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`.
///
/// Always returns shards sorted in ascending order `1..=N` when all shards exist,
/// falling back cleanly to `vec![first_shard.to_path_buf()]` for single-file GGUFs.
pub fn discover_gguf_shards(first_shard: &Path) -> Vec<PathBuf> {
    let Some(file_name) = first_shard.file_name().and_then(|s| s.to_str()) else {
        return vec![first_shard.to_path_buf()];
    };
    let Some(stem) = file_name.strip_suffix(".gguf") else {
        return vec![first_shard.to_path_buf()];
    };
    let Some(of_pos) = stem.rfind("-of-") else {
        return vec![first_shard.to_path_buf()];
    };
    let total_str = &stem[of_pos + 4..];
    if total_str.is_empty() || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return vec![first_shard.to_path_buf()];
    }
    let before_of = &stem[..of_pos];
    let Some(dash_pos) = before_of.rfind('-') else {
        return vec![first_shard.to_path_buf()];
    };
    let idx_str = &before_of[dash_pos + 1..];
    if idx_str.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return vec![first_shard.to_path_buf()];
    }
    let Ok(total) = total_str.parse::<usize>() else {
        return vec![first_shard.to_path_buf()];
    };
    if total <= 1 || total > 1024 {
        return vec![first_shard.to_path_buf()];
    }

    let prefix = &before_of[..dash_pos];
    let width = idx_str.len();
    let parent = first_shard.parent().unwrap_or_else(|| Path::new(""));
    let mut found = Vec::with_capacity(total);
    for shard_num in 1..=total {
        let name = format!("{prefix}-{shard_num:0width$}-of-{total_str}.gguf");
        let candidate = parent.join(name);
        if candidate.exists() {
            found.push(candidate);
        }
    }
    if found.is_empty() {
        vec![first_shard.to_path_buf()]
    } else {
        found
    }
}

// ============================================================================
// Multilingual Cyrillic + English + Code Runtime MTP Shortlist & Expert Profile
// ============================================================================

/// Build a strictly sorted, unique multilingual shortlist of `<= target_k` token IDs for
/// Layer 40 MTP drafting:
/// 1. All special/control/stop tokens (`eos`, `pad`, `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, etc.)
/// 2. All vocabulary tokens containing any Cyrillic scalar (`U+0400..=U+04FF`, covering Russian/etc.)
/// 3. Remaining slots filled with the lowest BPE IDs `0, 1, 2, ...` (English, ASCII, code, digits, raw bytes)
pub fn build_multilingual_shortlist_ids(
    tokenizer: &Qwen4Tokenizer,
    vocab_size: usize,
    target_k: usize,
) -> Vec<u32> {
    use std::collections::BTreeSet;

    let cap = target_k.min(vocab_size);
    if cap == 0 {
        return Vec::new();
    }
    let mut set = BTreeSet::<u32>::new();

    // 1. Stop, special, and control tokens
    for id in [tokenizer.eos_id(), tokenizer.pad_id()] {
        if (id as usize) < vocab_size && set.len() < cap {
            set.insert(id);
        }
    }
    for name in [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
    ] {
        if let Some(id) = tokenizer.special_token_id(name) {
            if (id as usize) < vocab_size && set.len() < cap {
                set.insert(id);
            }
        }
    }
    for id in 0..vocab_size {
        if set.len() >= cap {
            break;
        }
        if tokenizer.is_special_token(id as u32) {
            set.insert(id as u32);
        }
    }

    // 2. All Russian Cyrillic tokens (`А-Я`, `а-я`, `Ё`, `ё`, ~18,519 tokens -> 100% of Russian!)
    let is_ru_cyr = |c: char| {
        ('\u{0410}'..='\u{044F}').contains(&c) || c == '\u{0401}' || c == '\u{0451}'
    };
    for id in 0..vocab_size {
        if set.len() >= cap {
            break;
        }
        let bytes = tokenizer.token_bytes(id as u32, true);
        if bytes.is_empty() {
            continue;
        }
        if let Ok(s) = std::str::from_utf8(bytes) {
            if s.chars().any(is_ru_cyr) {
                set.insert(id as u32);
            }
        }
    }

    // 3. Compact Math / Typography / Superscript / Latin-Ext tokens (`²`, `³`, `≡`, `∀`, `→`, `—`, `«`, `»`)
    for id in 0..vocab_size {
        if set.len() >= cap {
            break;
        }
        let bytes = tokenizer.token_bytes(id as u32, true);
        if bytes.is_empty() || bytes.len() > 6 {
            continue;
        }
        if let Ok(s) = std::str::from_utf8(bytes) {
            if s.chars().count() <= 3
                && s.chars().any(|c| {
                    let u = c as u32;
                    (0x00A0..=0x024F).contains(&u) || (0x2000..=0x27FF).contains(&u)
                })
            {
                set.insert(id as u32);
            }
        }
    }

    // 4. Pure-ASCII tokens in ascending BPE ID order (English, code identifiers, Markdown, digits,
    //    skipping ~66k CJK/JP/KR and ~23k non-Latin scripts so `96K` covers ASCII up to ID ~90,000!)
    for id in 0..vocab_size {
        if set.len() >= cap {
            break;
        }
        let bytes = tokenizer.token_bytes(id as u32, true);
        if !bytes.is_empty() && bytes.iter().all(|&b| b < 128) {
            set.insert(id as u32);
        }
    }

    // 5. Fill any remaining slots with lowest BPE IDs (single bytes, fallback tokens)
    for id in 0..vocab_size {
        if set.len() >= cap {
            break;
        }
        set.insert(id as u32);
    }

    set.into_iter().collect()
}

/// Load a `FLCTEP01` `40 x 256` expert activation frequency profile from disk.
pub fn load_expert_profile(path: &Path) -> Result<[[u64; 256]; TRUNK_LAYERS], String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read profile {:?}: {e}", path))?;
    let expected = 16 + TRUNK_LAYERS * 256 * 8;
    if bytes.len() != expected || bytes[0..8] != EXPERT_PROFILE_MAGIC {
        return Err(format!(
            "invalid FLCTEP01 profile {:?} (len={}, expected={expected})",
            path,
            bytes.len()
        ));
    }
    let layers = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let experts = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    if layers != TRUNK_LAYERS || experts != 256 {
        return Err(format!(
            "profile shape mismatch: {layers}x{experts} != {TRUNK_LAYERS}x256"
        ));
    }
    let mut out = [[0u64; 256]; TRUNK_LAYERS];
    let mut off = 16usize;
    for row in &mut out {
        for slot in row.iter_mut() {
            *slot = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
            off += 8;
        }
    }
    Ok(out)
}

/// Save (merging with any existing file) a `FLCTEP01` `40 x 256` expert activation profile atomically.
pub fn save_expert_profile(
    path: &Path,
    counts: &[[u64; 256]; TRUNK_LAYERS],
) -> Result<(), String> {
    let mut merged = *counts;
    if let Ok(prev) = load_expert_profile(path) {
        for l in 0..TRUNK_LAYERS {
            for e in 0..256 {
                merged[l][e] = merged[l][e].saturating_add(prev[l][e]);
            }
        }
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {:?}: {e}", parent))?;
    }
    let mut buf = Vec::with_capacity(16 + TRUNK_LAYERS * 256 * 8);
    buf.extend_from_slice(&EXPERT_PROFILE_MAGIC);
    buf.extend_from_slice(&(TRUNK_LAYERS as u32).to_le_bytes());
    buf.extend_from_slice(&256u32.to_le_bytes());
    for row in &merged {
        for &v in row {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    let tmp = path.with_extension("flctep.tmp");
    std::fs::write(&tmp, &buf).map_err(|e| format!("write {:?}: {e}", tmp))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("rename {:?} -> {:?}: {e}", tmp, path))?;
    Ok(())
}

// ============================================================================
// Exact Engram PLE Metadata & N-Gram Hashing (`qwen4exp.cpp` lines 1634-1660)
// ============================================================================

fn read_u64_array(val: &GgufValue) -> Option<Vec<u64>> {
    match val {
        GgufValue::Array(GgufArray::U64(v)) => Some(v.clone()),
        GgufValue::Array(GgufArray::U32(v)) => Some(v.iter().map(|&x| x as u64).collect()),
        GgufValue::Array(GgufArray::I64(v)) => Some(v.iter().map(|&x| x as u64).collect()),
        GgufValue::Array(GgufArray::I32(v)) => {
            if v.iter().all(|&x| x >= 0) {
                Some(v.iter().map(|&x| x as u64).collect())
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Parsed `qwen4exp` Per-Layer Embedding (Engram PLE) metadata matching `qwen4exp.cpp`.
#[derive(Clone, Debug)]
pub struct PleMeta {
    pub layer_idx: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub eos_token_id: u32,
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
    pub scale: f32,
}

impl PleMeta {
    /// Extract PLE metadata from an open [`SplitGguf`]. Returns `Ok(None)` if the GGUF
    /// does not contain a PLE table (`per_layer_token_embd.weight`).
    pub fn from_gguf(gguf: &SplitGguf) -> Result<Option<Self>, String> {
        let Ok(ple_view) = gguf.engram_ple_view() else {
            return Ok(None);
        };
        let total_rows = ple_view.num_rows() as u64;

        let layer_idx = gguf
            .kv("qwen4exp.ple.layers")
            .and_then(read_u64_array)
            .and_then(|v| v.first().copied())
            .map(|x| x as usize)
            .unwrap_or(DEFAULT_PLE_LAYER);

        let ngram_size = gguf
            .kv("qwen4exp.ple.ngram_size")
            .and_then(|v| v.as_u32())
            .map(|x| x as usize)
            .unwrap_or(DEFAULT_PLE_NGRAM_SIZE);
        let heads_per_ngram = gguf
            .kv("qwen4exp.ple.heads_per_ngram")
            .and_then(|v| v.as_u32())
            .map(|x| x as usize)
            .unwrap_or(DEFAULT_PLE_HEADS_PER_NGRAM);
        let n_heads = ngram_size.saturating_sub(1) * heads_per_ngram;
        let head_dim = gguf
            .kv("qwen4exp.embedding_length_per_layer")
            .and_then(|v| v.as_u32())
            .map(|x| x as usize)
            .unwrap_or(DEFAULT_PLE_HEAD_DIM);
        let conv_kernel = gguf
            .kv("qwen4exp.ple.conv_kernel")
            .and_then(|v| v.as_u32())
            .map(|x| x as usize)
            .unwrap_or(DEFAULT_PLE_CONV_KERNEL);
        let eos_token_id = gguf
            .kv("qwen4exp.ple.eos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(DEFAULT_PLE_EOS_TOKEN_ID);

        if ngram_size < 2 || ngram_size > 8 {
            return Err(format!("unsupported PLE ngram_size {ngram_size}"));
        }
        if n_heads == 0 || n_heads * head_dim != 2048 || head_dim != EngramPleView::ROW_ELEMS {
            return Err(format!(
                "unsupported PLE shape: n_heads={n_heads}, head_dim={head_dim} (expected 16 x 128)"
            ));
        }

        let layer_multipliers = gguf
            .kv("qwen4exp.ple.layer_multipliers")
            .and_then(read_u64_array)
            .ok_or_else(|| "missing GGUF KV 'qwen4exp.ple.layer_multipliers'".to_string())?;
        let head_offsets = gguf
            .kv("qwen4exp.ple.head_offsets")
            .and_then(read_u64_array)
            .ok_or_else(|| "missing GGUF KV 'qwen4exp.ple.head_offsets'".to_string())?;
        let head_vocab_sizes = gguf
            .kv("qwen4exp.ple.head_vocab_sizes")
            .and_then(read_u64_array)
            .ok_or_else(|| "missing GGUF KV 'qwen4exp.ple.head_vocab_sizes'".to_string())?;

        if layer_multipliers.len() < ngram_size {
            return Err(format!(
                "qwen4exp.ple.layer_multipliers len {} < ngram_size {}",
                layer_multipliers.len(),
                ngram_size
            ));
        }
        if head_offsets.len() < n_heads || head_vocab_sizes.len() < n_heads {
            return Err(format!(
                "qwen4exp.ple head tables too short: offsets={} vocab={} (need {n_heads})",
                head_offsets.len(),
                head_vocab_sizes.len()
            ));
        }
        for h in 0..n_heads {
            if head_vocab_sizes[h] == 0 {
                return Err(format!("qwen4exp.ple.head_vocab_sizes[{h}] == 0"));
            }
            if head_offsets[h].saturating_add(head_vocab_sizes[h]) > total_rows {
                return Err(format!(
                    "PLE head {h} range [{}..{}] exceeds per_layer_token_embd rows ({total_rows})",
                    head_offsets[h],
                    head_offsets[h].saturating_add(head_vocab_sizes[h])
                ));
            }
        }

        let scale = if gguf.tensor_info("per_layer_token_embd.scale").is_some() {
            let (_, s) = gguf.load_tensor_f32("per_layer_token_embd.scale")?;
            s.first().copied().unwrap_or(1.0)
        } else {
            1.0
        };

        Ok(Some(Self {
            layer_idx,
            ngram_size,
            heads_per_ngram,
            n_heads,
            head_dim,
            conv_kernel,
            eos_token_id,
            layer_multipliers: layer_multipliers[..ngram_size].to_vec(),
            head_offsets: head_offsets[..n_heads].to_vec(),
            head_vocab_sizes: head_vocab_sizes[..n_heads].to_vec(),
            scale,
        }))
    }

    /// Number of historical frames required by the dilated depthwise causal conv (`(K - 1) * dilation`).
    #[inline]
    pub const fn conv_hist_frames(&self) -> usize {
        self.conv_kernel.saturating_sub(1) * self.ngram_size
    }

    /// Compute exact PLE gather row indices `[batch * n_heads]` matching `qwen4exp.cpp` lines 1634-1660.
    ///
    /// - `history`: all previously committed tokens `0..start_pos`
    /// - `batch_tokens`: the `batch` tokens at positions `start_pos .. start_pos + batch`
    /// - EOS in any predecessor resets that position and all earlier positions in the window to `eos_token_id`
    /// - The token itself (`ctx[0]`) NEVER cuts its own predecessor window, even if `ctx[0] == eos_token_id`
    pub fn compute_rows(
        &self,
        history: &[u32],
        batch_tokens: &[u32],
        start_pos: usize,
        out_rows: &mut [usize],
    ) {
        let batch = batch_tokens.len();
        debug_assert!(out_rows.len() >= batch * self.n_heads);
        let eos = self.eos_token_id as u64;

        for (i, &tok) in batch_tokens.iter().enumerate() {
            let mut ctx = [0u64; 8];
            ctx[0] = tok as u64;
            let mut cut = false;
            for s in 1..self.ngram_size {
                if cut {
                    ctx[s] = eos;
                    continue;
                }
                let prev_opt = if s <= i {
                    Some(batch_tokens[i - s])
                } else {
                    let back = s - i;
                    if start_pos >= back {
                        history.get(start_pos - back).copied()
                    } else {
                        None
                    }
                };
                match prev_opt {
                    Some(prev_tok) if (prev_tok as u64) != eos => {
                        ctx[s] = prev_tok as u64;
                    }
                    _ => {
                        cut = true;
                        ctx[s] = eos;
                    }
                }
            }

            for n in 2..=self.ngram_size {
                let mut mixed = ctx[0].wrapping_mul(self.layer_multipliers[0]);
                for j in 1..n {
                    mixed ^= ctx[j].wrapping_mul(self.layer_multipliers[j]);
                }
                let base = (n - 2) * self.heads_per_ngram;
                for g in 0..self.heads_per_ngram {
                    let h_i = base + g;
                    let row = (mixed % self.head_vocab_sizes[h_i]) + self.head_offsets[h_i];
                    out_rows[i * self.n_heads + h_i] = row as usize;
                }
            }
        }
    }

    /// Gather `batch * 16` rows of `128` floats from zero-copy [`EngramPleView`] into `out_emb[batch * 2048]`.
    pub fn gather_embeddings(
        &self,
        view: &EngramPleView<'_>,
        rows: &[usize],
        batch: usize,
        out_emb: &mut [f32],
    ) {
        debug_assert!(out_emb.len() >= batch * self.n_heads * self.head_dim);
        let mut head_buf = [0.0f32; EngramPleView::ROW_ELEMS];
        let apply_scale = (self.scale - 1.0).abs() > 1e-7;
        for i in 0..batch {
            let tok_base = i * self.n_heads * self.head_dim;
            for h in 0..self.n_heads {
                let row_idx = rows[i * self.n_heads + h];
                view.lookup_row(row_idx, &mut head_buf);
                let dst = &mut out_emb[tok_base + h * self.head_dim..tok_base + (h + 1) * self.head_dim];
                if apply_scale {
                    let sc = self.scale;
                    for d in 0..EngramPleView::ROW_ELEMS {
                        dst[d] = head_buf[d] * sc;
                    }
                } else {
                    dst.copy_from_slice(&head_buf);
                }
            }
        }
    }
}

// ============================================================================
// Fast Exact Sampling & Top-K Helpers (Cross-Platform)
// ============================================================================

/// Return the top-`k` `(token_id, logit)` pairs sorted by descending logit.
pub fn top_k_logits_info(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    if logits.is_empty() || k == 0 {
        return Vec::new();
    }
    let keep = k.min(logits.len());
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(keep + 1);
    let mut min_val = f32::NEG_INFINITY;
    let mut min_pos = 0usize;

    for (idx, &v) in logits.iter().enumerate() {
        let val = if v.is_nan() { f32::NEG_INFINITY } else { v };
        if best.len() < keep {
            best.push((idx as u32, val));
            if best.len() == keep {
                min_pos = 0;
                min_val = best[0].1;
                for (j, item) in best.iter().enumerate().skip(1) {
                    if item.1 < min_val {
                        min_val = item.1;
                        min_pos = j;
                    }
                }
            }
        } else if val > min_val {
            best[min_pos] = (idx as u32, val);
            min_pos = 0;
            min_val = best[0].1;
            for (j, item) in best.iter().enumerate().skip(1) {
                if item.1 < min_val {
                    min_val = item.1;
                    min_pos = j;
                }
            }
        }
    }
    best.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    best
}

/// Fast argmax over a logit slice.
#[inline]
pub fn argmax_f32(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

/// Extract the surviving `(index, prob)` distribution after temperature, `top_k`, and `top_p`.
/// Runs in `~0.15 ms` even on `248,320`-vocab logits by avoiding full sorting.
fn sparse_filtered_probs(logits: &[f32], temperature: f32, top_k: usize, top_p: f32) -> Vec<(usize, f32)> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }
    if temperature <= 0.0 {
        return vec![(argmax_f32(logits) as usize, 1.0)];
    }

    let mut cands: Vec<(usize, f32)> = if top_k > 0 && top_k <= 64 && top_k < n {
        top_k_logits_info(logits, top_k)
            .into_iter()
            .map(|(id, v)| (id as usize, v))
            .collect()
    } else {
        let mut max_l = f32::NEG_INFINITY;
        for &v in logits {
            if v > max_l {
                max_l = v;
            }
        }
        if !max_l.is_finite() {
            return vec![(0, 1.0)];
        }
        // Any logit more than 25 * T below max has probability < exp(-25) = 1.4e-11 (0 in f32).
        let cutoff = max_l - 25.0 * temperature;
        let mut list: Vec<(usize, f32)> = Vec::with_capacity(256);
        for (i, &v) in logits.iter().enumerate() {
            if v >= cutoff {
                list.push((i, v));
            }
        }
        list.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if top_k > 0 && list.len() > top_k {
            list.truncate(top_k);
        }
        list
    };

    if cands.is_empty() {
        return vec![(argmax_f32(logits) as usize, 1.0)];
    }

    let inv_t = 1.0 / (temperature as f64);
    let max_z = (cands[0].1 as f64) * inv_t;
    let mut probs_f64: Vec<f64> = Vec::with_capacity(cands.len());
    let mut sum = 0.0f64;
    for &(_, v) in &cands {
        let e = ((v as f64) * inv_t - max_z).exp();
        probs_f64.push(e);
        sum += e;
    }
    let inv_sum = 1.0 / sum.max(1e-30);
    for p in &mut probs_f64 {
        *p *= inv_sum;
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &p in &probs_f64 {
            keep += 1;
            cum += p;
            if cum >= top_p as f64 {
                break;
            }
        }
        cands.truncate(keep);
        probs_f64.truncate(keep);
        let kept_sum: f64 = probs_f64.iter().sum();
        let inv_k = 1.0 / kept_sum.max(1e-30);
        for p in &mut probs_f64 {
            *p *= inv_k;
        }
    }

    cands
        .into_iter()
        .zip(probs_f64)
        .map(|((idx, _), p)| (idx, p as f32))
        .collect()
}

/// Sparse `(token_id, prob)` representation sorted ascending by `token_id`, containing only
/// surviving non-zero entries after temperature, `top_k`, and `top_p`.
#[cfg(any(flact_cuda, test))]
fn sparse_filtered_probs_sorted_ids(
    logits: &[f32],
    id_map: Option<&[u32]>,
    temperature: f32,
    top_k: usize,
    top_p: f32,
) -> Vec<(u32, f32)> {
    let mut out: Vec<(u32, f32)> = sparse_filtered_probs(logits, temperature, top_k, top_p)
        .into_iter()
        .map(|(idx, p)| {
            let tok = match id_map {
                Some(m) => m[idx],
                None => idx as u32,
            };
            (tok, p)
        })
        .collect();
    out.sort_unstable_by_key(|&(id, _)| id);
    out
}

/// Bit-exact sparse `(token_id, prob)` construction from GPU-extracted descending Top-K pairs
/// `(ids[0..k], vals[0..k])`, applying identical `-25*T` cutoff, `f64` softmax, `top_p` nucleus
/// truncation, renormalization, `id_map` mapping, and ascending `token_id` sort!
#[cfg(any(flact_cuda, test))]
fn sparse_filtered_probs_from_topk(
    ids: &[i32],
    vals: &[f32],
    id_map: Option<&[u32]>,
    temperature: f32,
    top_p: f32,
) -> Vec<(u32, f32)> {
    debug_assert_eq!(ids.len(), vals.len());
    if ids.is_empty() || !vals[0].is_finite() {
        let tok0 = match id_map {
            Some(m) if !m.is_empty() => m[0],
            _ => 0,
        };
        return vec![(tok0, 1.0)];
    }
    let max_l = vals[0];
    let cutoff = max_l - 25.0 * temperature;
    let inv_t = 1.0 / (temperature as f64);
    let max_z = (max_l as f64) * inv_t;

    let mut kept_ids: Vec<usize> = Vec::with_capacity(ids.len());
    let mut probs_f64: Vec<f64> = Vec::with_capacity(ids.len());
    let mut sum = 0.0f64;
    for (&raw_id, &v) in ids.iter().zip(vals.iter()) {
        if !v.is_finite() || v < cutoff || raw_id < 0 {
            break;
        }
        let e = ((v as f64) * inv_t - max_z).exp();
        kept_ids.push(raw_id as usize);
        probs_f64.push(e);
        sum += e;
    }
    if kept_ids.is_empty() {
        let idx0 = ids[0].max(0) as usize;
        let tok0 = match id_map {
            Some(m) => m[idx0],
            None => idx0 as u32,
        };
        return vec![(tok0, 1.0)];
    }
    let inv_sum = 1.0 / sum.max(1e-30);
    for p in &mut probs_f64 {
        *p *= inv_sum;
    }
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &p in &probs_f64 {
            keep += 1;
            cum += p;
            if cum >= top_p as f64 {
                break;
            }
        }
        kept_ids.truncate(keep);
        probs_f64.truncate(keep);
        let kept_sum: f64 = probs_f64.iter().sum();
        let inv_k = 1.0 / kept_sum.max(1e-30);
        for p in &mut probs_f64 {
            *p *= inv_k;
        }
    }
    let mut out: Vec<(u32, f32)> = kept_ids
        .into_iter()
        .zip(probs_f64)
        .map(|(idx, p)| {
            let tok = match id_map {
                Some(m) => m[idx],
                None => idx as u32,
            };
            (tok, p as f32)
        })
        .collect();
    out.sort_unstable_by_key(|&(id, _)| id);
    out
}

#[inline]
fn next_uniform_f64_live(rng: &mut Rng) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn lookup_sorted_prob(dist: &[(u32, f32)], tok: u32) -> f64 {
    match dist.binary_search_by_key(&tok, |&(id, _)| id) {
        Ok(i) => dist[i].1.max(0.0) as f64,
        Err(_) => 0.0,
    }
}

/// Sample a token from a sparse `(token_id, prob)` slice sorted ascending by `token_id`.
/// Bit-for-bit identical (same CDF order and RNG draw) to dense `sample_categorical`.
pub fn sample_sparse_categorical(dist: &[(u32, f32)], rng: &mut Rng) -> u32 {
    if dist.is_empty() {
        return 0;
    }
    let u = next_uniform_f64_live(rng);
    let mut acc = 0.0f64;
    let mut last_id = dist[0].0;
    for &(id, p) in dist {
        let pf = p.max(0.0) as f64;
        if pf > 0.0 {
            last_id = id;
            acc += pf;
            if u < acc {
                return id;
            }
        }
    }
    last_id
}

/// Zero-allocation sparse lossless speculative rejection sampler operating directly on
/// `top_k`/`top_p`-filtered sparse distributions (`<= top_k` entries instead of `248,320`).
/// Bit-for-bit identical to dense `verify_shortlist_draft_lossless_sparse` (`0.000000` bias).
pub fn verify_sparse_draft_lossless(
    draft_tokens: &[u32],
    draft_sparse: &[Vec<(u32, f32)>],
    target_sparse: &[Vec<(u32, f32)>],
    rng: &mut Rng,
) -> (usize, Vec<u32>) {
    let b = draft_tokens.len();
    debug_assert_eq!(draft_sparse.len(), b);
    debug_assert_eq!(target_sparse.len(), b + 1);

    let mut emitted = Vec::with_capacity(b + 1);
    for i in 0..b {
        let tok = draft_tokens[i];
        let p = &target_sparse[i];
        let q = &draft_sparse[i];
        let px = lookup_sorted_prob(p, tok);
        let qx = lookup_sorted_prob(q, tok);
        let accept_prob = if qx <= 0.0 {
            if px > 0.0 { 1.0 } else { 0.0 }
        } else {
            (px / qx).min(1.0)
        };
        let u = next_uniform_f64_live(rng);
        if u < accept_prob {
            emitted.push(tok);
        } else {
            // Residual `max(0, P(v) - Q(v))` can only be positive on the support of `P`!
            let mut sum_res = 0.0f64;
            for &(id, pv) in p {
                let diff = (pv.max(0.0) as f64) - lookup_sorted_prob(q, id);
                if diff > 0.0 {
                    sum_res += diff;
                }
            }
            let final_tok = if sum_res <= 1e-15 {
                sample_sparse_categorical(p, rng)
            } else {
                let u_res = next_uniform_f64_live(rng) * sum_res;
                let mut acc = 0.0f64;
                let mut last_id = p[0].0;
                let mut chosen = None;
                for &(id, pv) in p {
                    let diff = (pv.max(0.0) as f64) - lookup_sorted_prob(q, id);
                    if diff > 0.0 {
                        last_id = id;
                        acc += diff;
                        if u_res < acc {
                            chosen = Some(id);
                            break;
                        }
                    }
                }
                chosen.unwrap_or(last_id)
            };
            emitted.push(final_tok);
            return (i, emitted);
        }
    }

    let bonus = sample_sparse_categorical(&target_sparse[b], rng);
    emitted.push(bonus);
    (b, emitted)
}

/// Fast dense probability vector (`[logits.len()]`) with `temperature`, `top_k`, and `top_p`.
pub fn fast_logits_to_probs(logits: &[f32], temperature: f32, top_k: usize, top_p: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; logits.len()];
    for (idx, p) in sparse_filtered_probs(logits, temperature, top_k, top_p) {
        out[idx] = p;
    }
    out
}

/// Fast single-token sampling from `logits` with `temperature`, `top_k`, and `top_p`.
pub fn sample_from_logits(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut Rng,
) -> u32 {
    if temperature <= 0.0 {
        return argmax_f32(logits);
    }
    let cands = sparse_filtered_probs(logits, temperature, top_k, top_p);
    if cands.is_empty() {
        return 0;
    }
    let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let mut acc = 0.0f64;
    let mut last_idx = cands[0].0;
    for &(idx, p) in &cands {
        let pf = (p.max(0.0)) as f64;
        if pf > 0.0 {
            last_idx = idx;
            acc += pf;
            if u < acc {
                return idx as u32;
            }
        }
    }
    last_idx as u32
}

// ============================================================================
// Stop-String Safe Stream Buffer
// ============================================================================

#[cfg(any(flact_cuda, test))]
struct StopStringStream<F: FnMut(&str)> {
    stop_strings: Vec<String>,
    max_stop_bytes: usize,
    pending: String,
    full_output: String,
    on_piece: F,
}

#[cfg(any(flact_cuda, test))]
impl<F: FnMut(&str)> StopStringStream<F> {
    fn new(stop_strings: &[String], on_piece: F) -> Self {
        let filtered: Vec<String> = stop_strings
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect();
        let max_stop_bytes = filtered.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stop_strings: filtered,
            max_stop_bytes,
            pending: String::new(),
            full_output: String::new(),
            on_piece,
        }
    }

    /// Push a decoded UTF-8 piece. Returns `true` if a stop string was matched.
    fn push(&mut self, piece: &str) -> bool {
        if piece.is_empty() {
            return false;
        }
        if self.stop_strings.is_empty() {
            self.full_output.push_str(piece);
            (self.on_piece)(piece);
            return false;
        }

        self.pending.push_str(piece);
        let mut earliest: Option<usize> = None;
        for s in &self.stop_strings {
            if let Some(pos) = self.pending.find(s.as_str()) {
                earliest = Some(match earliest {
                    Some(cur) => cur.min(pos),
                    None => pos,
                });
            }
        }
        if let Some(pos) = earliest {
            if pos > 0 {
                let emit = &self.pending[..pos];
                self.full_output.push_str(emit);
                (self.on_piece)(emit);
            }
            self.pending.clear();
            return true;
        }

        let keep_tail = self.max_stop_bytes.saturating_sub(1);
        if self.pending.len() > keep_tail {
            let mut cut = self.pending.len() - keep_tail;
            while cut > 0 && !self.pending.is_char_boundary(cut) {
                cut -= 1;
            }
            if cut > 0 {
                let emit = &self.pending[..cut];
                self.full_output.push_str(emit);
                (self.on_piece)(emit);
                self.pending.drain(..cut);
            }
        }
        false
    }

    fn flush(&mut self) {
        if !self.pending.is_empty() {
            self.full_output.push_str(&self.pending);
            (self.on_piece)(&self.pending);
            self.pending.clear();
        }
    }

    fn into_output(self) -> String {
        self.full_output
    }
}

// ============================================================================
// CUDA Live Inference Engine (`#[cfg(flact_cuda)]`)
// ============================================================================

#[cfg(flact_cuda)]
mod cuda_engine {
    use super::*;
    use crate::compile::{FqbbDtype, FqbbFile, FqeLayer, QWEN4_HIDDEN, QWEN4_NUM_EXPERTS};
    use crate::cpu_cold::{
        run_qwen4_cold_experts_masked_add_with_scratch, Qwen4ColdExpertView, Qwen4CpuScratch,
        Qwen4QuantInputBatch, Q4_HIDDEN, Q4_MAX_BATCH,
    };
    use crate::gpu::ffi::*;
    use crate::gpu::{
        check_cuda, vram_mem_info, CublasHandle, CudaBuf, CudaEvent, CudaGraph, CudaStream,
        PinnedBuf,
    };
    use crate::runtime::{qwen4_layer_kind, Qwen4LayerKind};
    use crate::tokenizer::StreamingUtf8Decoder;
    use flact_core::wht::rademacher_signs;
    use flact_engine::tier_dispatcher::CpuSpinPool;
    use std::ffi::c_void;
    use std::ptr;
    use std::time::Instant;

    /// Exact Qwen4-35B-A3B Gated DeltaNet flags (`qwen4exp.cpp` line 729: `sigmoid(z)` gate!).
    const GDN_FLAGS: u32 = GDN_FLAG_GATE_SIGMOID | GDN_FLAG_QK_TILED | GDN_FLAG_A_IS_NEG_EXP;

    /// Scratch bytes allocated for `qwen4_gpu_mtp_eh_proj_b` (generous 1 MiB covers `batch <= 4`).
    const MTP_EH_SCRATCH_BYTES: usize = 1024 * 1024;

    /// Prefill weight dequant tile capacity (`8 MiB` = `2048 * 2048` FP16 elements; >= `6 MiB` MoE SPLIT_K=3 partials, >= `4.26 MiB` HC).
    const PF_W_TILE_HALVES: usize = 2048 * 2048;
    /// Max tokens per PLE sub-chunk during chunked prefill (caps PLE scratch to `~59 MiB` even at `T = 2048`).
    const PF_PLE_SUB_CHUNK: usize = 512;
    /// Number of pinned host + device double-buffer slots for zero-stall PCIe cold expert streaming.
    const PF_COLD_SLOTS: usize = 4;

    #[inline]
    const fn align256(n: usize) -> usize {
        (n + 255) & !255
    }

    #[inline]
    fn pf_gemm_mat_rows(
        cublas: *mut c_void,
        mat: &GpuQ4Mat,
        row_off: usize,
        rows: i32,
        t: i32,
        d_x_fp16: *const u16,
        d_w_fp16_tile: *mut u16,
        d_out_f32: *mut f32,
        ld_out: i32,
        s: *mut c_void,
        op: &'static str,
    ) -> Result<(), String> {
        let cols = mat.cols as usize;
        let tile_rows = ((PF_W_TILE_HALVES / cols).min(4096) & !3).max(4) as i32;
        match mat.dtype {
            FqbbDtype::Q4Row => {
                let d_ptr = unsafe { mat.data.as_ptr().add(row_off * (cols / 2)) };
                let s_ptr = unsafe { mat.scales_f32.as_ptr().add(row_off) };
                check_cuda(
                    unsafe {
                        qwen4_pf_q4_gemm(
                            cublas,
                            d_ptr,
                            s_ptr,
                            rows,
                            mat.cols,
                            t,
                            d_x_fp16,
                            d_w_fp16_tile,
                            tile_rows,
                            d_out_f32,
                            ld_out,
                            s,
                        )
                    },
                    op,
                )
            }
            FqbbDtype::Q4G32 => {
                let d_ptr = unsafe { mat.data.as_ptr().add(row_off * (cols / 2)) };
                let s_ptr = unsafe { mat.scales_f16.as_ptr().add(row_off * (cols / 32)) };
                check_cuda(
                    unsafe {
                        qwen4_pf_q4g32_gemm(
                            cublas,
                            d_ptr,
                            s_ptr,
                            rows,
                            mat.cols,
                            t,
                            d_x_fp16,
                            d_w_fp16_tile,
                            tile_rows,
                            d_out_f32,
                            ld_out,
                            s,
                        )
                    },
                    op,
                )
            }
            FqbbDtype::Q8G32 => {
                let d_ptr = unsafe { mat.data.as_ptr().add(row_off * cols) as *const i8 };
                let s_ptr = unsafe { mat.scales_f16.as_ptr().add(row_off * (cols / 32)) };
                check_cuda(
                    unsafe {
                        qwen4_pf_q8g32_gemm(
                            cublas,
                            d_ptr,
                            s_ptr,
                            rows,
                            mat.cols,
                            t,
                            d_x_fp16,
                            d_w_fp16_tile,
                            tile_rows,
                            d_out_f32,
                            ld_out,
                            s,
                        )
                    },
                    op,
                )
            }
            other => Err(format!("{op}: unsupported prefill matrix dtype {other:?}")),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn pf_hc_pre_dispatch(
        cublas: *mut c_void,
        hc: &GpuHcBlock,
        d_x4: *const f32,
        t: i32,
        eps: f32,
        d_xn_fp16: *mut u16,
        d_lo_f32: *mut f32,
        d_lo_fp16: *mut u16,
        d_gate_f32: *mut f32,
        d_w_fp16_tile: *mut u16,
        d_mixed_out: *mut f32,
        d_inject_out: *mut f32,
        s: *mut c_void,
        op: &'static str,
    ) -> Result<(), String> {
        match (hc.down.dtype, hc.up.dtype) {
            (FqbbDtype::Q4Row, FqbbDtype::Q4Row) => check_cuda(
                unsafe {
                    qwen4_pf_hc_pre_q4(
                        cublas,
                        d_x4,
                        hc.norm.as_ptr(),
                        hc.down.data.as_ptr(),
                        hc.down.scales_f32.as_ptr(),
                        hc.up.data.as_ptr(),
                        hc.up.scales_f32.as_ptr(),
                        t,
                        eps,
                        ptr::null_mut(),
                        d_xn_fp16,
                        d_lo_f32,
                        d_lo_fp16,
                        d_gate_f32,
                        d_w_fp16_tile,
                        d_mixed_out,
                        d_inject_out,
                        s,
                    )
                },
                op,
            ),
            (FqbbDtype::Q4G32, FqbbDtype::Q4G32) => check_cuda(
                unsafe {
                    qwen4_pf_hc_pre_q4g32(
                        cublas,
                        d_x4,
                        hc.norm.as_ptr(),
                        hc.down.data.as_ptr(),
                        hc.down.scales_f16.as_ptr(),
                        hc.up.data.as_ptr(),
                        hc.up.scales_f16.as_ptr(),
                        t,
                        eps,
                        ptr::null_mut(),
                        d_xn_fp16,
                        d_lo_f32,
                        d_lo_fp16,
                        d_gate_f32,
                        d_w_fp16_tile,
                        d_mixed_out,
                        d_inject_out,
                        s,
                    )
                },
                op,
            ),
            (d, u) => Err(format!("{op}: unsupported prefill HC dtypes down={d:?} up={u:?}")),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn pf_shared_expert_dispatch(
        cublas: *mut c_void,
        sh_gate: &GpuQ4Mat,
        sh_up: &GpuQ4Mat,
        sh_down: &GpuQ4Mat,
        sh_gate_w: &CudaBuf<f32>,
        d_x_f32: *const f32,
        d_x_fp16: *const u16,
        t: i32,
        d_w_fp16_tile: *mut u16,
        d_hid_fp16_scr: *mut u16,
        d_out_f32: *mut f32,
        s: *mut c_void,
        op: &'static str,
    ) -> Result<(), String> {
        match (sh_gate.dtype, sh_up.dtype, sh_down.dtype) {
            (FqbbDtype::Q4Row, FqbbDtype::Q4Row, FqbbDtype::Q4Row) => check_cuda(
                unsafe {
                    qwen4_pf_shared_expert_q4(
                        cublas,
                        sh_gate.data.as_ptr(),
                        sh_gate.scales_f32.as_ptr(),
                        sh_up.data.as_ptr(),
                        sh_up.scales_f32.as_ptr(),
                        sh_down.data.as_ptr(),
                        sh_down.scales_f32.as_ptr(),
                        sh_gate_w.as_ptr(),
                        d_x_f32,
                        d_x_fp16,
                        t,
                        d_w_fp16_tile,
                        ptr::null_mut(),
                        ptr::null_mut(),
                        d_hid_fp16_scr,
                        d_out_f32,
                        s,
                    )
                },
                op,
            ),
            (FqbbDtype::Q8G32, FqbbDtype::Q8G32, FqbbDtype::Q8G32) => check_cuda(
                unsafe {
                    qwen4_pf_shared_expert_q8g32(
                        cublas,
                        sh_gate.data.as_ptr() as *const i8,
                        sh_gate.scales_f16.as_ptr(),
                        sh_up.data.as_ptr() as *const i8,
                        sh_up.scales_f16.as_ptr(),
                        sh_down.data.as_ptr() as *const i8,
                        sh_down.scales_f16.as_ptr(),
                        sh_gate_w.as_ptr(),
                        d_x_f32,
                        d_x_fp16,
                        t,
                        d_w_fp16_tile,
                        ptr::null_mut(),
                        ptr::null_mut(),
                        d_hid_fp16_scr,
                        d_out_f32,
                        s,
                    )
                },
                op,
            ),
            (g, u, d) => Err(format!(
                "{op}: unsupported prefill shared expert dtypes gate={g:?} up={u:?} down={d:?}"
            )),
        }
    }

    /// Temporary self-sizing Tensor Core + 4-slot PCIe double-buffered workspace allocated on demand
    /// during chunked prefill and freed immediately on exit so decode keeps full VRAM headroom.
    struct PrefillWorkspace {
        max_t: usize,
        cold_q2: bool,
        // Persistent per-chunk VRAM buffers
        x4: CudaBuf<f32>,
        h_in: CudaBuf<f32>,
        inject: CudaBuf<f32>,
        w_fp16_tile: CudaBuf<u16>,
        arena: CudaBuf<u8>,
        // 4-slot device & pinned host PCIe streaming buffers + sync events
        d_cold_b2: Vec<CudaBuf<u8>>,
        d_cold_l1: Vec<CudaBuf<u8>>,
        h_cold_b2: Vec<PinnedBuf<u8>>,
        h_cold_l1: Vec<PinnedBuf<u8>>,
        ev_h2d: Vec<CudaEvent>,
        ev_comp: Vec<CudaEvent>,
        // Extra VRAM prefetch slabs filled on `copy_stream` DURING each layer's 12ms `attn+hc` window!
        d_prefetch_b2: CudaBuf<u8>,
        d_prefetch_l1: CudaBuf<u8>,
        prefetch_cap: usize,
        ev_prefetch_free: CudaEvent,
        ev_prefetch_ready: CudaEvent,
        // Pinned host staging buffers for embeddings, PLE, router top-8, and flat CSR buckets
        h_tok_embd: PinnedBuf<f32>,
        ple_rows: Vec<usize>,
        h_ple_emb: PinnedBuf<f32>,
        h_top8_ids: PinnedBuf<i32>,
        h_top8_wts: PinnedBuf<f32>,
        h_tok_ids: PinnedBuf<i32>,
        h_tok_wts: PinnedBuf<f32>,
    }

    impl PrefillWorkspace {
        fn phase_a_bytes(sub_t: usize) -> usize {
            align256(sub_t * 2048 * 4)
                + align256(sub_t * 2048 * 2)
                + align256(sub_t * 8192 * 4)
                + align256(sub_t * 2048 * 4)
                + align256(sub_t * 8192 * 4)
                + align256(sub_t * 8192 * 4)
        }

        fn phase_c1_bytes(t: usize) -> usize {
            align256(t * 8192 * 4)
                + align256(t * 4096 * 4)
                + align256(t * 32 * 4)
                + align256(t * 32 * 4)
                + align256(t * 8192 * 4)
                + align256(t * 4096 * 4)
                + align256(t * 2048 * 2)
        }

        fn phase_e_bytes(t: usize) -> usize {
            let e1 = align256(t * 8192 * 4)
                + align256(t * 2048 * 4)
                + align256(t * 4 * 4096 * 2);
            let e2 = align256(t * 8192 * 4)
                + align256(t * 8192 * 2)
                + align256(t * 260 * 4)
                + align256(t * 256 * 2)
                + align256(t * 8192 * 4);
            e1.max(e2)
        }

        fn arena_bytes(max_t: usize) -> usize {
            let ple_sub = max_t.min(PF_PLE_SUB_CHUNK);
            Self::phase_c1_bytes(max_t)
                .max(Self::phase_a_bytes(ple_sub))
                .max(Self::phase_e_bytes(max_t))
        }

        fn estimate_vram_bytes(max_t: usize, cold_q2: bool) -> usize {
            let persistent = max_t * 8192 * 4
                + max_t * 2048 * 4
                + max_t * 4 * 4
                + PF_W_TILE_HALVES * 2
                + PF_COLD_SLOTS * FQE_B2_STRIDE
                + if cold_q2 { 0 } else { PF_COLD_SLOTS * FQE_L1_STRIDE };
            persistent + Self::arena_bytes(max_t)
        }

        fn pick_chunk_cap(new_len: usize, free_bytes: usize, cold_q2: bool) -> usize {
            let reserve = 64 * 1024 * 1024;
            let budget = free_bytes.saturating_sub(reserve);
            let target = new_len.min(2048);
            let candidates = [target, 1536, 1024, 768, 512, 384, 256, 128, 64, 32];
            for &c in &candidates {
                let cap = c.min(target);
                if cap >= 16 && Self::estimate_vram_bytes(cap, cold_q2) <= budget {
                    return cap;
                }
            }
            0
        }

        fn alloc(max_t: usize, cold_q2: bool, free_bytes: usize) -> Result<Self, String> {
            let mut d_cold_b2 = Vec::with_capacity(PF_COLD_SLOTS);
            let mut d_cold_l1 = Vec::with_capacity(PF_COLD_SLOTS);
            let mut h_cold_b2 = Vec::with_capacity(PF_COLD_SLOTS);
            let mut h_cold_l1 = Vec::with_capacity(PF_COLD_SLOTS);
            let mut ev_h2d = Vec::with_capacity(PF_COLD_SLOTS);
            let mut ev_comp = Vec::with_capacity(PF_COLD_SLOTS);
            for _ in 0..PF_COLD_SLOTS {
                d_cold_b2.push(CudaBuf::alloc(FQE_B2_STRIDE)?);
                h_cold_b2.push(PinnedBuf::alloc_zeroed(FQE_B2_STRIDE)?);
                if cold_q2 {
                    d_cold_l1.push(CudaBuf::alloc(0)?);
                    h_cold_l1.push(PinnedBuf::alloc_zeroed(0)?);
                } else {
                    d_cold_l1.push(CudaBuf::alloc(FQE_L1_STRIDE)?);
                    h_cold_l1.push(PinnedBuf::alloc_zeroed(FQE_L1_STRIDE)?);
                }
                ev_h2d.push(CudaEvent::new()?);
                ev_comp.push(CudaEvent::new()?);
            }
            let base_vram = Self::estimate_vram_bytes(max_t, cold_q2);
            let spare_bytes = free_bytes.saturating_sub(base_vram + 64 * 1024 * 1024);
            let exp_bytes = FQE_B2_STRIDE + if cold_q2 { 0 } else { FQE_L1_STRIDE };
            let prefetch_cap = if max_t >= 768 {
                (spare_bytes / exp_bytes).min(48)
            } else {
                0
            };
            let d_prefetch_b2 = CudaBuf::alloc(prefetch_cap * FQE_B2_STRIDE)?;
            let d_prefetch_l1 = CudaBuf::alloc(if cold_q2 {
                0
            } else {
                prefetch_cap * FQE_L1_STRIDE
            })?;
            Ok(Self {
                max_t,
                cold_q2,
                x4: CudaBuf::alloc(max_t * 8192)?,
                h_in: CudaBuf::alloc(max_t * QWEN4_HIDDEN)?,
                inject: CudaBuf::alloc(max_t * 4)?,
                w_fp16_tile: CudaBuf::alloc(PF_W_TILE_HALVES)?,
                arena: CudaBuf::alloc(Self::arena_bytes(max_t))?,
                d_cold_b2,
                d_cold_l1,
                h_cold_b2,
                h_cold_l1,
                ev_h2d,
                ev_comp,
                d_prefetch_b2,
                d_prefetch_l1,
                prefetch_cap,
                ev_prefetch_free: CudaEvent::new()?,
                ev_prefetch_ready: CudaEvent::new()?,
                h_tok_embd: PinnedBuf::alloc_zeroed(max_t * QWEN4_HIDDEN)?,
                ple_rows: vec![0usize; max_t * DEFAULT_PLE_N_HEADS],
                h_ple_emb: PinnedBuf::alloc_zeroed(max_t * QWEN4_HIDDEN)?,
                h_top8_ids: PinnedBuf::alloc_zeroed(max_t * 8)?,
                h_top8_wts: PinnedBuf::alloc_zeroed(max_t * 8)?,
                h_tok_ids: PinnedBuf::alloc_zeroed(max_t * 8)?,
                h_tok_wts: PinnedBuf::alloc_zeroed(max_t * 8)?,
            })
        }

        #[inline]
        fn arena_ptr<T>(&mut self, byte_off: usize) -> *mut T {
            debug_assert!(byte_off <= self.arena.len());
            unsafe { self.arena.as_mut_ptr().add(byte_off) as *mut T }
        }
    }

    /// Controls which batch tokens compute `output_hc + lm_head_full`.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum LogitsMode {
        None,
        LastOnly,
        All,
    }

    #[inline]
    fn f32_to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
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
        st.synchronize()?;
        Ok(b)
    }

    fn upload_bf16_from_f32_slice(s: &[f32], st: &CudaStream) -> Result<CudaBuf<u16>, String> {
        let bf: Vec<u16> = s.iter().map(|&v| f32_to_bf16(v)).collect();
        let mut b = CudaBuf::alloc(bf.len())?;
        b.copy_from_host_async(&bf, st)?;
        st.synchronize()?;
        Ok(b)
    }

    fn rank_experts_by_router_norm(router_w: &[f32]) -> Vec<usize> {
        let mut scored: Vec<(usize, f64)> = (0..QWEN4_NUM_EXPERTS)
            .map(|e| {
                let row = &router_w[e * QWEN4_HIDDEN..(e + 1) * QWEN4_HIDDEN];
                let n2: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
                (e, n2)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.into_iter().map(|(e, _)| e).collect()
    }

    struct GpuQ4Mat {
        dtype: FqbbDtype,
        data: CudaBuf<u8>,
        scales_f32: CudaBuf<f32>,
        scales_f16: CudaBuf<u16>,
        rows: i32,
        cols: i32,
    }

    impl GpuQ4Mat {
        #[inline]
        fn is_g32(&self) -> bool {
            matches!(self.dtype, FqbbDtype::Q4G32 | FqbbDtype::Q8G32)
        }

        fn upload_from_fqbb(bb: &FqbbFile, name: &str, st: &CudaStream) -> Result<Self, String> {
            let entry = bb
                .entry(name)
                .ok_or_else(|| format!("tensor not found in .fqbb: '{name}'"))?;
            match entry.dtype {
                FqbbDtype::Q4Row => {
                    let (packed, scales, rows, cols) = bb.get_q4(name)?;
                    let mut d_data = CudaBuf::alloc(packed.len())?;
                    let mut d_scales = CudaBuf::alloc(scales.len())?;
                    d_data.copy_from_host_async(packed, st)?;
                    d_scales.copy_from_host_async(scales, st)?;
                    Ok(Self {
                        dtype: FqbbDtype::Q4Row,
                        data: d_data,
                        scales_f32: d_scales,
                        scales_f16: CudaBuf::alloc(0)?,
                        rows: rows as i32,
                        cols: cols as i32,
                    })
                }
                FqbbDtype::Q4G32 => {
                    let (packed, scales, rows, cols) = bb.get_q4_g32(name)?;
                    let mut d_data = CudaBuf::alloc(packed.len())?;
                    let mut d_scales = CudaBuf::alloc(scales.len())?;
                    d_data.copy_from_host_async(packed, st)?;
                    d_scales.copy_from_host_async(scales, st)?;
                    Ok(Self {
                        dtype: FqbbDtype::Q4G32,
                        data: d_data,
                        scales_f32: CudaBuf::alloc(0)?,
                        scales_f16: d_scales,
                        rows: rows as i32,
                        cols: cols as i32,
                    })
                }
                FqbbDtype::Q8G32 => {
                    let (packed, scales, rows, cols) = bb.get_q8_g32(name)?;
                    let mut d_data = CudaBuf::alloc(packed.len())?;
                    let mut d_scales = CudaBuf::alloc(scales.len())?;
                    d_data.copy_from_host_async(packed, st)?;
                    d_scales.copy_from_host_async(scales, st)?;
                    Ok(Self {
                        dtype: FqbbDtype::Q8G32,
                        data: d_data,
                        scales_f32: CudaBuf::alloc(0)?,
                        scales_f16: d_scales,
                        rows: rows as i32,
                        cols: cols as i32,
                    })
                }
                other => Err(format!(
                    "tensor '{name}' in .fqbb has unsupported quantized dtype {other:?}"
                )),
            }
        }

        /// Gather an arbitrary sorted subset of rows (`row_ids`) from a quantized matrix in `.fqbb`
        /// (e.g., building a multilingual Cyrillic+English+Code MTP shortlist directly from `output.weight`!).
        fn upload_gathered_rows_from_fqbb(
            bb: &FqbbFile,
            name: &str,
            row_ids: &[u32],
            st: &CudaStream,
        ) -> Result<Self, String> {
            let entry = bb
                .entry(name)
                .ok_or_else(|| format!("tensor not found in .fqbb: '{name}'"))?;
            let k = row_ids.len();
            match entry.dtype {
                FqbbDtype::Q4Row => {
                    let (packed, scales, rows, cols) = bb.get_q4(name)?;
                    let row_bytes = cols / 2;
                    let mut sub_packed = vec![0u8; k * row_bytes];
                    let mut sub_scales = vec![0.0f32; k];
                    for (dst_r, &src_r_u32) in row_ids.iter().enumerate() {
                        let src_r = src_r_u32 as usize;
                        if src_r >= rows {
                            return Err(format!("shortlist row {src_r} >= {rows} for '{name}'"));
                        }
                        sub_packed[dst_r * row_bytes..(dst_r + 1) * row_bytes]
                            .copy_from_slice(&packed[src_r * row_bytes..(src_r + 1) * row_bytes]);
                        sub_scales[dst_r] = scales[src_r];
                    }
                    let mut d_data = CudaBuf::alloc(sub_packed.len())?;
                    let mut d_scales = CudaBuf::alloc(sub_scales.len())?;
                    d_data.copy_from_host_async(&sub_packed, st)?;
                    d_scales.copy_from_host_async(&sub_scales, st)?;
                    st.synchronize()?;
                    Ok(Self {
                        dtype: FqbbDtype::Q4Row,
                        data: d_data,
                        scales_f32: d_scales,
                        scales_f16: CudaBuf::alloc(0)?,
                        rows: k as i32,
                        cols: cols as i32,
                    })
                }
                FqbbDtype::Q4G32 | FqbbDtype::Q8G32 => {
                    let (packed, scales, rows, cols, row_bytes) = if entry.dtype == FqbbDtype::Q4G32
                    {
                        let (p, s, r, c) = bb.get_q4_g32(name)?;
                        (p, s, r, c, c / 2)
                    } else {
                        let (p, s, r, c) = bb.get_q8_g32(name)?;
                        (p, s, r, c, c)
                    };
                    let groups = cols / 32;
                    let mut sub_packed = vec![0u8; k * row_bytes];
                    let mut sub_scales = vec![0u16; k * groups];
                    for (dst_r, &src_r_u32) in row_ids.iter().enumerate() {
                        let src_r = src_r_u32 as usize;
                        if src_r >= rows {
                            return Err(format!("shortlist row {src_r} >= {rows} for '{name}'"));
                        }
                        sub_packed[dst_r * row_bytes..(dst_r + 1) * row_bytes]
                            .copy_from_slice(&packed[src_r * row_bytes..(src_r + 1) * row_bytes]);
                        sub_scales[dst_r * groups..(dst_r + 1) * groups]
                            .copy_from_slice(&scales[src_r * groups..(src_r + 1) * groups]);
                    }
                    let mut d_data = CudaBuf::alloc(sub_packed.len())?;
                    let mut d_scales = CudaBuf::alloc(sub_scales.len())?;
                    d_data.copy_from_host_async(&sub_packed, st)?;
                    d_scales.copy_from_host_async(&sub_scales, st)?;
                    st.synchronize()?;
                    Ok(Self {
                        dtype: entry.dtype,
                        data: d_data,
                        scales_f32: CudaBuf::alloc(0)?,
                        scales_f16: d_scales,
                        rows: k as i32,
                        cols: cols as i32,
                    })
                }
                other => Err(format!(
                    "shortlist gather unsupported for tensor '{name}' dtype {other:?}"
                )),
            }
        }
    }

    #[inline]
    fn quant_x_2k(
        d_x: *const f32,
        batch: i32,
        use_g32: bool,
        scr: &mut GpuLiveScratch,
        s: *mut c_void,
        op: &'static str,
    ) -> Result<(), String> {
        if use_g32 {
            check_cuda(
                unsafe {
                    qwen4_gpu_quant_x_g32(
                        d_x,
                        QWEN4_HIDDEN as i32,
                        batch,
                        scr.xi8_2k.as_mut_ptr(),
                        scr.xsc_2k_g32.as_mut_ptr(),
                        scr.xsum_2k_g32.as_mut_ptr(),
                        s,
                    )
                },
                op,
            )
        } else {
            check_cuda(
                unsafe {
                    qwen4_gpu_quant_x_i8(
                        d_x,
                        QWEN4_HIDDEN as i32,
                        batch,
                        scr.xi8_2k.as_mut_ptr(),
                        scr.xsc_2k.as_mut_ptr(),
                        s,
                    )
                },
                op,
            )
        }
    }

    #[inline]
    fn quant_x_4k(
        d_x: *const f32,
        batch: i32,
        use_g32: bool,
        scr: &mut GpuLiveScratch,
        s: *mut c_void,
        op: &'static str,
    ) -> Result<(), String> {
        if use_g32 {
            check_cuda(
                unsafe {
                    qwen4_gpu_quant_x_g32(
                        d_x,
                        4096,
                        batch,
                        scr.xi8_4k.as_mut_ptr(),
                        scr.xsc_4k_g32.as_mut_ptr(),
                        scr.xsum_4k_g32.as_mut_ptr(),
                        s,
                    )
                },
                op,
            )
        } else {
            check_cuda(
                unsafe {
                    qwen4_gpu_quant_x_i8(
                        d_x,
                        4096,
                        batch,
                        scr.xi8_4k.as_mut_ptr(),
                        scr.xsc_4k.as_mut_ptr(),
                        s,
                    )
                },
                op,
            )
        }
    }

    #[inline]
    fn gemv_mat_rows(
        mat: &GpuQ4Mat,
        row_off: usize,
        rows: i32,
        batch: i32,
        use_4k: bool,
        d_out: *mut f32,
        scr: &GpuLiveScratch,
        act_mode: i32,
        s: *mut c_void,
        op: &'static str,
    ) -> Result<(), String> {
        let cols = mat.cols as usize;
        let (x_i8, x_sc_row, x_sc_g32, x_sum_g32) = if use_4k {
            (
                scr.xi8_4k.as_ptr(),
                scr.xsc_4k.as_ptr(),
                scr.xsc_4k_g32.as_ptr(),
                scr.xsum_4k_g32.as_ptr(),
            )
        } else {
            (
                scr.xi8_2k.as_ptr(),
                scr.xsc_2k.as_ptr(),
                scr.xsc_2k_g32.as_ptr(),
                scr.xsum_2k_g32.as_ptr(),
            )
        };
        match mat.dtype {
            FqbbDtype::Q4Row => {
                let d_ptr = unsafe { mat.data.as_ptr().add(row_off * (cols / 2)) };
                let s_ptr = unsafe { mat.scales_f32.as_ptr().add(row_off) };
                check_cuda(
                    unsafe {
                        qwen4_gpu_q4_gemv_b(
                            d_ptr,
                            s_ptr,
                            rows,
                            mat.cols,
                            batch,
                            x_i8,
                            x_sc_row,
                            d_out,
                            act_mode,
                            s,
                        )
                    },
                    op,
                )
            }
            FqbbDtype::Q4G32 => {
                let d_ptr = unsafe { mat.data.as_ptr().add(row_off * (cols / 2)) };
                let s_ptr = unsafe { mat.scales_f16.as_ptr().add(row_off * (cols / 32)) };
                check_cuda(
                    unsafe {
                        qwen4_gpu_q4g32_gemv_b(
                            d_ptr,
                            s_ptr,
                            rows,
                            mat.cols,
                            batch,
                            x_i8,
                            x_sc_g32,
                            x_sum_g32,
                            d_out,
                            act_mode,
                            s,
                        )
                    },
                    op,
                )
            }
            FqbbDtype::Q8G32 => {
                let d_ptr = unsafe { mat.data.as_ptr().add(row_off * cols) };
                let s_ptr = unsafe { mat.scales_f16.as_ptr().add(row_off * (cols / 32)) };
                check_cuda(
                    unsafe {
                        qwen4_gpu_q8g32_gemv_b(
                            d_ptr,
                            s_ptr,
                            rows,
                            mat.cols,
                            batch,
                            x_i8,
                            x_sc_g32,
                            d_out,
                            act_mode,
                            s,
                        )
                    },
                    op,
                )
            }
            other => Err(format!("{op}: unsupported matrix dtype {other:?}")),
        }
    }

    #[inline]
    fn hc_pre_dispatch(
        hc: &GpuHcBlock,
        d_x: *const f32,
        batch: i32,
        eps: f32,
        d_scratch: *mut c_void,
        d_mixed_out: *mut f32,
        d_inject_out: *mut f32,
        s: *mut c_void,
        op: &'static str,
    ) -> Result<(), String> {
        match (hc.down.dtype, hc.up.dtype) {
            (FqbbDtype::Q4Row, FqbbDtype::Q4Row) => check_cuda(
                unsafe {
                    qwen4_gpu_hc_pre_q4(
                        d_x,
                        hc.norm.as_ptr(),
                        hc.down.data.as_ptr(),
                        hc.down.scales_f32.as_ptr(),
                        hc.up.data.as_ptr(),
                        hc.up.scales_f32.as_ptr(),
                        batch,
                        eps,
                        d_scratch,
                        d_mixed_out,
                        d_inject_out,
                        s,
                    )
                },
                op,
            ),
            (FqbbDtype::Q4G32, FqbbDtype::Q4G32) => check_cuda(
                unsafe {
                    qwen4_gpu_hc_pre_q4g32(
                        d_x,
                        hc.norm.as_ptr(),
                        hc.down.data.as_ptr(),
                        hc.down.scales_f16.as_ptr(),
                        hc.up.data.as_ptr(),
                        hc.up.scales_f16.as_ptr(),
                        batch,
                        eps,
                        d_scratch,
                        d_mixed_out,
                        d_inject_out,
                        s,
                    )
                },
                op,
            ),
            (d, u) => Err(format!("{op}: unsupported HC dtypes down={d:?} up={u:?}")),
        }
    }

    #[inline]
    fn shared_expert_dispatch(
        sh_gate: &GpuQ4Mat,
        sh_up: &GpuQ4Mat,
        sh_down: &GpuQ4Mat,
        sh_gate_w: &CudaBuf<f32>,
        batch: i32,
        scr: &mut GpuLiveScratch,
        add_to_out: i32,
        s: *mut c_void,
        op: &'static str,
    ) -> Result<(), String> {
        match (sh_gate.dtype, sh_up.dtype, sh_down.dtype) {
            (FqbbDtype::Q4Row, FqbbDtype::Q4Row, FqbbDtype::Q4Row) => check_cuda(
                unsafe {
                    qwen4_gpu_shared_expert_q4(
                        sh_gate.data.as_ptr(),
                        sh_gate.scales_f32.as_ptr(),
                        sh_up.data.as_ptr(),
                        sh_up.scales_f32.as_ptr(),
                        sh_down.data.as_ptr(),
                        sh_down.scales_f32.as_ptr(),
                        sh_gate_w.as_ptr(),
                        scr.h_in.as_ptr(),
                        scr.xi8_2k.as_ptr(),
                        scr.xsc_2k.as_ptr(),
                        batch,
                        scr.sh_hid.as_mut_ptr(),
                        scr.sh_out.as_mut_ptr(),
                        add_to_out,
                        s,
                    )
                },
                op,
            ),
            (FqbbDtype::Q8G32, FqbbDtype::Q8G32, FqbbDtype::Q8G32) => check_cuda(
                unsafe {
                    qwen4_gpu_shared_expert_q8g32(
                        sh_gate.data.as_ptr(),
                        sh_gate.scales_f16.as_ptr(),
                        sh_up.data.as_ptr(),
                        sh_up.scales_f16.as_ptr(),
                        sh_down.data.as_ptr(),
                        sh_down.scales_f16.as_ptr(),
                        sh_gate_w.as_ptr(),
                        scr.h_in.as_ptr(),
                        scr.xi8_2k.as_ptr(),
                        scr.xsc_2k_g32.as_ptr(),
                        batch,
                        scr.sh_hid.as_mut_ptr(),
                        scr.sh_out.as_mut_ptr(),
                        add_to_out,
                        s,
                    )
                },
                op,
            ),
            (g, u, d) => Err(format!(
                "{op}: unsupported shared expert dtypes gate={g:?} up={u:?} down={d:?}"
            )),
        }
    }

    struct GpuHcBlock {
        norm: CudaBuf<f32>,
        down: GpuQ4Mat,
        up: GpuQ4Mat,
    }

    impl GpuHcBlock {
        fn load_layer(bb: &FqbbFile, prefix: &str, st: &CudaStream) -> Result<Self, String> {
            Ok(Self {
                norm: upload_f32(bb, &format!("{prefix}_norm.weight"), st)?,
                down: GpuQ4Mat::upload_from_fqbb(bb, &format!("{prefix}_down_inject.weight"), st)?,
                up: GpuQ4Mat::upload_from_fqbb(bb, &format!("{prefix}_up.weight"), st)?,
            })
        }

        fn load_head(bb: &FqbbFile, prefix: &str, st: &CudaStream) -> Result<Self, String> {
            Ok(Self {
                norm: upload_f32(bb, &format!("{prefix}_norm.weight"), st)?,
                down: GpuQ4Mat::upload_from_fqbb(bb, &format!("{prefix}_down.weight"), st)?,
                up: GpuQ4Mat::upload_from_fqbb(bb, &format!("{prefix}_up.weight"), st)?,
            })
        }
    }

    struct GpuPleBlock {
        meta: PleMeta,
        ple_key_bf16: CudaBuf<u16>,
        ple_val_bf16: CudaBuf<u16>,
        norm_key: CudaBuf<f32>,
        norm_query: CudaBuf<f32>,
        norm_conv: CudaBuf<f32>,
        conv1d: CudaBuf<f32>,
        conv_hist: CudaBuf<f32>,
        norm_out: CudaBuf<f32>,
        scratch: CudaBuf<u8>,
    }

    enum GpuLayerAttn {
        DeltaNet {
            qkv_gate: GpuQ4Mat, // [12288, 2048]: rows 0..8192 = qkv, rows 8192..12288 = z
            beta_alpha: CudaBuf<f32>,
            conv1d: CudaBuf<f32>,
            ssm_a: CudaBuf<f32>,
            dt_bias: CudaBuf<f32>,
            ssm_norm: CudaBuf<f32>,
            ssm_out: GpuQ4Mat,
            s_state: CudaBuf<f32>,
            conv_hist: CudaBuf<f32>,
            // Per-layer WY deferred commit buffers so verify-only (`accept_count = -1`) across
            // all 30 DeltaNet layers commits exact per-layer states!
            wy_raw_qkv: CudaBuf<f32>,
            wy_k: CudaBuf<f32>,
            wy_cum_g: CudaBuf<f32>,
            wy_deltas: CudaBuf<f32>,
        },
        Qsa {
            q_proj: GpuQ4Mat,
            k_proj: GpuQ4Mat,
            v_proj: GpuQ4Mat,
            q_norm: CudaBuf<f32>,
            k_norm: CudaBuf<f32>,
            o_proj: GpuQ4Mat,
            k_cache: CudaBuf<u8>,
            v_cache: CudaBuf<u8>,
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
        _vram_q4_slab: CudaBuf<u8>,
        vram_b2_slab: CudaBuf<u8>,
        vram_l1_slab: CudaBuf<u8>,
        d_q4_ptrs: CudaBuf<usize>,
        d_b2_ptrs: CudaBuf<usize>,
        d_l1_ptrs: CudaBuf<usize>,
        // Dynamic online LRU Q3 VRAM cache metadata (swaps recurring cold experts on swap_stream!)
        vram_b2_base: usize,
        vram_l1_base: usize,
        h_q4_ptrs: Vec<usize>,
        h_b2_ptrs: Vec<usize>,
        h_l1_ptrs: Vec<usize>,
        q3_slot_expert: Vec<usize>,
        q3_slot_last_step: Vec<u64>,
        expert_q3_slot: [i16; QWEN4_NUM_EXPERTS],
        cold_miss_streak: [u16; QWEN4_NUM_EXPERTS],
        // Per-layer lazy CUDA Graphs:
        // - `pre_moe_graphs[0..4]`: verify-only (`accept_count = -1`), `B = 1..=4`
        // - `pre_moe_graphs[4..8]`: immediate-commit (`accept_count = B`), `B = 1..=4`
        // - `hot_moe_graphs[0..4]`: `quant_2k + shared_expert + moe_fast_b`, `B = 1..=4`
        pre_moe_graphs: [Option<CudaGraph>; 8],
        hot_moe_graphs: [Option<CudaGraph>; 4],
    }

    struct GpuMtpBlock {
        enorm: CudaBuf<f32>,
        hnorm: CudaBuf<f32>,
        eh_proj: GpuQ4Mat,
        layer: GpuQwen4Layer,
        hc_head: GpuHcBlock,
        eh_scr: CudaBuf<u8>,
        mtp_x4: CudaBuf<f32>,       // [4, 8192]
        mtp_h_in_buf: CudaBuf<f32>, // [4, 8192]
        mtp_tok_embd: CudaBuf<f32>, // [4, 2048]
        // Lazy CUDA Graphs indexed by `[h_src_idx * 4 + (batch - 1)][need_short_logits]`
        mtp_graphs: [[Option<CudaGraph>; 2]; 12],
    }

    struct GpuLiveScratch {
        tok_embd: CudaBuf<f32>,      // [4, 2048]
        ple_emb: CudaBuf<f32>,       // [4, 2048]
        x4: CudaBuf<f32>,            // [4, 8192]
        h_nextn_batch: CudaBuf<f32>, // [4, 8192]
        h_nextn_last: CudaBuf<f32>,  // [8192]
        h_in: CudaBuf<f32>,          // [4, 2048]
        h_out: CudaBuf<f32>,         // [4, 2048]
        inject: CudaBuf<f32>,        // [4, 4]
        hc_scr: CudaBuf<u8>,
        xi8_2k: CudaBuf<i32>,
        xsc_2k: CudaBuf<f32>,
        xsc_2k_g32: CudaBuf<f32>,
        xsum_2k_g32: CudaBuf<i32>,
        xi8_4k: CudaBuf<i32>,
        xsc_4k: CudaBuf<f32>,
        xsc_4k_g32: CudaBuf<f32>,
        xsum_4k_g32: CudaBuf<i32>,
        // DeltaNet shared scratch
        dn_z_gate: CudaBuf<f32>,  // [4, 4096]
        dn_beta: CudaBuf<f32>,    // [4, 32]
        dn_alpha: CudaBuf<f32>,   // [4, 32]
        dn_qkv_scr: CudaBuf<f32>, // [4, 8192]
        dn_y: CudaBuf<f32>,       // [4, 4096]
        // QSA scratch
        q_full: CudaBuf<f32>, // [4, 8192]
        k_new: CudaBuf<f32>,  // [4, 512]
        v_new: CudaBuf<f32>,  // [4, 512]
        qsa_o: CudaBuf<f32>,  // [4, 4096]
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
        cold_y_rot: CudaBuf<f32>,   // [4, 2048]
        moe_fast_scr: CudaBuf<u8>,  // L2-resident scratch for qwen4_gpu_moe_fast_b
        // Output heads + GPU argmax + CUDA Graph device pos/seq_len
        logits_full: CudaBuf<f32>,  // [4, vocab_size]
        logits_short: CudaBuf<f32>, // [4, shortlist_k]
        argmax_ids: CudaBuf<i32>,   // [4]
        argmax_probs: CudaBuf<f32>, // [4]
        topk_ids: CudaBuf<i32>,     // [4 * 64]
        topk_vals: CudaBuf<f32>,    // [4 * 64]
        d_pos: CudaBuf<i32>,        // [4]
        d_seq_len: CudaBuf<i32>,    // [1]
    }

    impl GpuLiveScratch {
        fn new(vocab_size: usize, shortlist_k: usize, st: &CudaStream) -> Result<Self, String> {
            Ok(Self {
                tok_embd: CudaBuf::alloc_zeroed(4 * QWEN4_HIDDEN, st)?,
                ple_emb: CudaBuf::alloc_zeroed(4 * QWEN4_HIDDEN, st)?,
                x4: CudaBuf::alloc_zeroed(4 * 8192, st)?,
                h_nextn_batch: CudaBuf::alloc_zeroed(4 * 8192, st)?,
                h_nextn_last: CudaBuf::alloc_zeroed(8192, st)?,
                h_in: CudaBuf::alloc_zeroed(4 * QWEN4_HIDDEN, st)?,
                h_out: CudaBuf::alloc_zeroed(4 * QWEN4_HIDDEN, st)?,
                inject: CudaBuf::alloc_zeroed(4 * 4, st)?,
                hc_scr: CudaBuf::alloc_zeroed(4 * QWEN4_HC_SCRATCH_BYTES_PER_TOK, st)?,
                xi8_2k: CudaBuf::alloc_zeroed(4 * 512, st)?,
                xsc_2k: CudaBuf::alloc_zeroed(4, st)?,
                xsc_2k_g32: CudaBuf::alloc_zeroed(4 * 64, st)?,
                xsum_2k_g32: CudaBuf::alloc_zeroed(4 * 64, st)?,
                xi8_4k: CudaBuf::alloc_zeroed(4 * 1024, st)?,
                xsc_4k: CudaBuf::alloc_zeroed(4, st)?,
                xsc_4k_g32: CudaBuf::alloc_zeroed(4 * 128, st)?,
                xsum_4k_g32: CudaBuf::alloc_zeroed(4 * 128, st)?,
                dn_z_gate: CudaBuf::alloc_zeroed(4 * 4096, st)?,
                dn_beta: CudaBuf::alloc_zeroed(4 * 32, st)?,
                dn_alpha: CudaBuf::alloc_zeroed(4 * 32, st)?,
                dn_qkv_scr: CudaBuf::alloc_zeroed(4 * 8192, st)?,
                dn_y: CudaBuf::alloc_zeroed(4 * 4096, st)?,
                q_full: CudaBuf::alloc_zeroed(4 * 8192, st)?,
                k_new: CudaBuf::alloc_zeroed(4 * 512, st)?,
                v_new: CudaBuf::alloc_zeroed(4 * 512, st)?,
                qsa_o: CudaBuf::alloc_zeroed(4 * 4096, st)?,
                sh_hid: CudaBuf::alloc_zeroed(4 * 512, st)?,
                sh_out: CudaBuf::alloc_zeroed(4 * QWEN4_HIDDEN, st)?,
                r_scr: CudaBuf::alloc_zeroed(4 * 256, st)?,
                top8_ids: CudaBuf::alloc_zeroed(4 * 8, st)?,
                top8_wts: CudaBuf::alloc_zeroed(4 * 8, st)?,
                cold_mask: CudaBuf::alloc_zeroed(4 * 8, st)?,
                moe_xi8: CudaBuf::alloc_zeroed(4 * 512, st)?,
                moe_xsc: CudaBuf::alloc_zeroed(4, st)?,
                moe_y_rot: CudaBuf::alloc_zeroed(4 * QWEN4_HIDDEN, st)?,
                cold_y_rot: CudaBuf::alloc_zeroed(4 * QWEN4_HIDDEN, st)?,
                moe_fast_scr: CudaBuf::alloc_zeroed(
                    unsafe { qwen4_gpu_moe_fast_scratch_bytes() },
                    st,
                )?,
                logits_full: CudaBuf::alloc_zeroed(4 * vocab_size, st)?,
                logits_short: CudaBuf::alloc_zeroed(4 * shortlist_k.max(1), st)?,
                argmax_ids: CudaBuf::alloc_zeroed(4, st)?,
                argmax_probs: CudaBuf::alloc_zeroed(4, st)?,
                topk_ids: CudaBuf::alloc_zeroed(4 * 64, st)?,
                topk_vals: CudaBuf::alloc_zeroed(4 * 64, st)?,
                d_pos: CudaBuf::alloc_zeroed(4, st)?,
                d_seq_len: CudaBuf::alloc_zeroed(1, st)?,
            })
        }
    }

    /// Reusable page-locked (`cudaHostAlloc`) host staging buffers for zero-staging PCIe DMA.
    struct HostScratch {
        tok_embd: PinnedBuf<f32>,     // [4 * 2048]
        ple_rows: Vec<usize>,         // [4 * 16]
        ple_emb: PinnedBuf<f32>,      // [4 * 2048]
        top8_ids: PinnedBuf<i32>,     // [4 * 8]
        top8_wts: PinnedBuf<f32>,     // [4 * 8]
        moe_xi8: PinnedBuf<i32>,      // [4 * 512]
        moe_xsc: PinnedBuf<f32>,      // [4]
        canon_i8: [[i8; Q4_HIDDEN]; Q4_MAX_BATCH],
        cold_y_rot: PinnedBuf<f32>,   // [4 * 2048]
        argmax_ids: PinnedBuf<i32>,   // [4]
        argmax_probs: PinnedBuf<f32>, // [4]
        topk_ids: PinnedBuf<i32>,     // [4 * 64]
        topk_vals: PinnedBuf<f32>,    // [4 * 64]
        h_pos: PinnedBuf<i32>,        // [4]
        h_seq_len: PinnedBuf<i32>,    // [1]
        swap_b2: PinnedBuf<u8>,       // [FQE_B2_STRIDE]
        swap_l1: PinnedBuf<u8>,       // [FQE_L1_STRIDE]
        swap_b2_ptrs: PinnedBuf<usize>, // [256]
        swap_l1_ptrs: PinnedBuf<usize>, // [256]
        cpu_xq: Qwen4QuantInputBatch,
        cpu_scratch: Qwen4CpuScratch,
        logits_full: PinnedBuf<f32>,  // [4 * vocab_size]
        logits_short: PinnedBuf<f32>, // [shortlist_k]
    }

    impl HostScratch {
        fn new(vocab_size: usize, shortlist_k: usize) -> Result<Self, String> {
            Ok(Self {
                tok_embd: PinnedBuf::alloc_zeroed(4 * QWEN4_HIDDEN)?,
                ple_rows: vec![0usize; 4 * DEFAULT_PLE_N_HEADS],
                ple_emb: PinnedBuf::alloc_zeroed(4 * QWEN4_HIDDEN)?,
                top8_ids: PinnedBuf::alloc_zeroed(32)?,
                top8_wts: PinnedBuf::alloc_zeroed(32)?,
                moe_xi8: PinnedBuf::alloc_zeroed(4 * 512)?,
                moe_xsc: PinnedBuf::alloc_zeroed(4)?,
                canon_i8: [[0i8; Q4_HIDDEN]; Q4_MAX_BATCH],
                cold_y_rot: PinnedBuf::alloc_zeroed(4 * QWEN4_HIDDEN)?,
                argmax_ids: PinnedBuf::alloc_zeroed(4)?,
                argmax_probs: PinnedBuf::alloc_zeroed(4)?,
                topk_ids: PinnedBuf::alloc_zeroed(4 * 64)?,
                topk_vals: PinnedBuf::alloc_zeroed(4 * 64)?,
                h_pos: PinnedBuf::alloc_zeroed(4)?,
                h_seq_len: PinnedBuf::alloc_zeroed(1)?,
                swap_b2: PinnedBuf::alloc_zeroed(FQE_B2_STRIDE)?,
                swap_l1: PinnedBuf::alloc_zeroed(FQE_L1_STRIDE)?,
                swap_b2_ptrs: PinnedBuf::alloc_zeroed(QWEN4_NUM_EXPERTS)?,
                swap_l1_ptrs: PinnedBuf::alloc_zeroed(QWEN4_NUM_EXPERTS)?,
                cpu_xq: Qwen4QuantInputBatch::default(),
                cpu_scratch: Qwen4CpuScratch::default(),
                logits_full: PinnedBuf::alloc_zeroed(4 * vocab_size)?,
                logits_short: PinnedBuf::alloc_zeroed(shortlist_k.max(1))?,
            })
        }
    }

    /// Complete live `Qwen4-35B-A3B` inference engine (RTX 4060 CUDA + DDR5 Cold-RAM AVX-VNNI).
    pub struct Qwen4LiveEngine {
        config: Qwen4LiveConfig,
        summary: EngineLoadSummary,
        gguf: SplitGguf,
        tokenizer: Qwen4Tokenizer,
        fqe_layers: Vec<FqeLayer>, // 40 mmap'd trunk `.fqe` files in RAM (Q3 cold experts, 0 SSD!)
        stream: CudaStream,
        copy_stream: CudaStream,
        swap_stream: CudaStream,
        cublas: Option<CublasHandle>,
        ev_moe_ready: CudaEvent,
        ev_cold_ready: CudaEvent,
        ev_swap_ready: CudaEvent,
        ev_swap_done: CudaEvent,
        swap_pending: bool,
        use_cuda_graphs: bool,
        qsa_splitk_warmed: [bool; 2],
        mtp_splitk_warmed: [bool; 2],
        commit_graphs: [Option<CudaGraph>; 4],
        cache_step: u64,
        total_dynamic_swaps: u64,
        // Optional micro-profiler (`FLACT_PROFILE=1`)
        prof_enabled: bool,
        prof_calls: u64,
        prof_embd_us: u64,
        prof_wait_d2h_us: u64,
        prof_cpu_cold_us: u64,
        prof_cold_unique: u64,
        prof_cold_layers: u64,
        prof_swap_us: u64,
        prof_swaps: u64,
        prof_lm_head_us: u64,
        layers: Vec<GpuQwen4Layer>, // 40 trunk layers
        in_vram: [[bool; QWEN4_NUM_EXPERTS]; TRUNK_LAYERS],
        ple: Option<GpuPleBlock>,
        mtp: Option<GpuMtpBlock>,
        out_hc: GpuHcBlock,
        lm_head_full: GpuQ4Mat,
        lm_head_short: Option<GpuQ4Mat>,
        d_shortlist_ids: Option<CudaBuf<u32>>,
        short16k_ids: Vec<u32>,
        vocab_size: usize,
        rms_eps: f32,
        rope_dim: i32,
        rope_theta: f32,
        routed_scaling_factor: f32,
        scr: GpuLiveScratch,
        host: HostScratch,
        cpu_pool: CpuSpinPool,
        // Live sequence state & online expert activation profile
        kv_cap: usize,
        mtp_kv_ring_cap: usize,
        pos: usize,
        mtp_kv_len: usize,
        mtp_kv_synced: bool,
        token_history: Vec<u32>,
        expert_counts: [[u64; QWEN4_NUM_EXPERTS]; TRUNK_LAYERS],
    }

    impl Qwen4LiveEngine {
        /// Load `.fqbb`, `qwen4_layer_0..40.fqe`, and split GGUF shards, upload backbone + PLE +
        /// Layer 40 MTP to VRAM, and auto-pack remaining VRAM with router-ranked hot experts.
        pub fn load(config: Qwen4LiveConfig) -> Result<Self, String> {
            flact_engine::tier_dispatcher::pin_calling_thread_to_pcores();
            let t0 = Instant::now();
            let stream = CudaStream::new()?;
            let copy_stream = CudaStream::new()?;
            let swap_stream = CudaStream::new()?;
            let ev_moe_ready = CudaEvent::new()?;
            let ev_cold_ready = CudaEvent::new()?;
            let ev_swap_ready = CudaEvent::new()?;
            let ev_swap_done = CudaEvent::new()?;
            let (_free0, tot0) = vram_mem_info()?;

            let shard_paths: Vec<PathBuf> = if config.gguf_paths.is_empty() {
                discover_gguf_shards(&config.gguf_path)
            } else {
                config.gguf_paths.clone()
            };
            let shard_refs: Vec<&Path> = shard_paths.iter().map(|p| p.as_path()).collect();
            let gguf = SplitGguf::open(&shard_refs)?;
            let tokenizer = Qwen4Tokenizer::from_gguf(&gguf)?;

            let rms_eps = gguf
                .kv("qwen4exp.attention.layer_norm_rms_epsilon")
                .and_then(|v| v.as_f32())
                .filter(|&x| x > 0.0)
                .unwrap_or(DEFAULT_RMS_EPS);
            let rope_theta = gguf
                .kv("qwen4exp.rope.freq_base")
                .and_then(|v| v.as_f32())
                .filter(|&x| x > 0.0)
                .unwrap_or(DEFAULT_ROPE_THETA);
            let rope_dim = gguf
                .kv("qwen4exp.rope.dimension_count")
                .and_then(|v| v.as_u32())
                .map(|x| x as i32)
                .filter(|&x| x > 0 && x <= QWEN4_QSA_HEAD_DIM && (x & 1) == 0)
                .unwrap_or(DEFAULT_ROPE_DIM);
            let routed_scaling_factor = gguf
                .kv("qwen4exp.expert_weights_scale")
                .and_then(|v| v.as_f32())
                .filter(|&x| x > 0.0)
                .unwrap_or(1.0);

            let bb = FqbbFile::open(&config.data_dir.join("qwen4_backbone.fqbb"))?;
            let mut fqe_layers = Vec::with_capacity(TRUNK_LAYERS);
            for l in 0..TRUNK_LAYERS {
                fqe_layers.push(FqeLayer::open(
                    &config.data_dir.join(format!("qwen4_layer_{l}.fqe")),
                )?);
            }

            // 1. Global output HC + Full 248k lm_head + Zero-VRAM Indexed MTP Shortlist (or Full Head)
            let out_hc = GpuHcBlock::load_head(&bb, "output_hc", &stream)?;
            let lm_head_full = GpuQ4Mat::upload_from_fqbb(&bb, "output.weight", &stream)?;
            let vocab_size = lm_head_full.rows as usize;
            let (lm_head_short, d_shortlist_ids, short16k_ids) = if config.mtp_shortlist_k == 0 {
                // Full 248k head for MTP (zero shortlist restriction)
                (None, None, Vec::new())
            } else {
                let ids = build_multilingual_shortlist_ids(
                    &tokenizer,
                    vocab_size,
                    config.mtp_shortlist_k,
                );
                if lm_head_full.dtype == FqbbDtype::Q4G32 && lm_head_full.cols == QWEN4_HIDDEN as i32
                {
                    // Zero-VRAM-duplication indexed kernel reads `ids` rows directly from `lm_head_full`!
                    let mut d_ids = CudaBuf::<u32>::alloc(ids.len())?;
                    d_ids.copy_from_host_async(&ids, &stream)?;
                    (None, Some(d_ids), ids)
                } else {
                    let mat = GpuQ4Mat::upload_gathered_rows_from_fqbb(
                        &bb,
                        "output.weight",
                        &ids,
                        &stream,
                    )?;
                    (Some(mat), None, ids)
                }
            };
            let shortlist_k = short16k_ids.len();

            // 2. Layer 1 PLE (BF16 ple_key + ple_value = 40 MiB VRAM + F32 norms/conv + hist/scratch)
            let ple = if let Some(ple_meta) = PleMeta::from_gguf(&gguf)? {
                let pl = ple_meta.layer_idx;
                let key_name = format!("blk.{pl}.ple_key.weight");
                if bb.has_tensor(&key_name) {
                    let ple_key_bf16 = upload_bf16_from_f32_slice(bb.get_f32(&key_name)?, &stream)?;
                    let ple_val_bf16 = upload_bf16_from_f32_slice(
                        bb.get_f32(&format!("blk.{pl}.ple_value.weight"))?,
                        &stream,
                    )?;
                    let norm_key = upload_f32(&bb, &format!("blk.{pl}.ple_norm_key.weight"), &stream)?;
                    let norm_query =
                        upload_f32(&bb, &format!("blk.{pl}.ple_norm_query.weight"), &stream)?;
                    let norm_conv =
                        upload_f32(&bb, &format!("blk.{pl}.ple_norm_conv.weight"), &stream)?;
                    let conv1d = upload_f32(&bb, &format!("blk.{pl}.ple_conv1d.weight"), &stream)?;
                    let hist_floats = ple_meta.conv_hist_frames().max(9) * 8192;
                    let conv_hist = CudaBuf::alloc_zeroed(hist_floats, &stream)?;
                    let norm_out = CudaBuf::alloc_zeroed(4 * 8192, &stream)?;
                    let scratch = CudaBuf::alloc_zeroed(
                        unsafe { qwen4_gpu_ple_scratch_bytes() },
                        &stream,
                    )?;
                    Some(GpuPleBlock {
                        meta: ple_meta,
                        ple_key_bf16,
                        ple_val_bf16,
                        norm_key,
                        norm_query,
                        norm_conv,
                        conv1d,
                        conv_hist,
                        norm_out,
                        scratch,
                    })
                } else {
                    None
                }
            } else {
                None
            };

            // 3. Allocate shared GPU scratch BEFORE measuring remaining VRAM for hot expert pool!
            //    Elastic KV: start with `kv_cap = min(max_ctx, 16384)` so `--max-ctx 131072` has
            //    ZERO VRAM penalty on <= 16K conversations, growing on demand up to `max_ctx`!
            let max_ctx = config.max_ctx.max(128);
            let kv_mode = config.kv_mode;
            let kv_cap = max_ctx.min(DEFAULT_INIT_KV_CAP).max(128);
            let mtp_kv_ring_cap = max_ctx.min(DEFAULT_MTP_KV_RING_CAP).max(128);
            let scr = GpuLiveScratch::new(vocab_size, shortlist_k, &stream)?;

            // 4. Upload all 40 trunk layers' always-active backbones + DeltaNet WY buffers + QSA BF16 KV
            let mut attn_and_bb = Vec::with_capacity(TRUNK_LAYERS);
            for l in 0..TRUNK_LAYERS {
                let hc_attn = GpuHcBlock::load_layer(&bb, &format!("blk.{l}.hc_attn"), &stream)?;
                let hc_ffn = GpuHcBlock::load_layer(&bb, &format!("blk.{l}.hc_ffn"), &stream)?;
                let attn = match qwen4_layer_kind(l).ok_or_else(|| format!("invalid layer {l}"))? {
                    Qwen4LayerKind::DeltaNet(_) => {
                        let qkv_gate = GpuQ4Mat::upload_from_fqbb(
                            &bb,
                            &format!("blk.{l}.attn_qkv_gate.weight"),
                            &stream,
                        )?;
                        if qkv_gate.rows != 12_288 || qkv_gate.cols != QWEN4_HIDDEN as i32 {
                            return Err(format!(
                                "blk.{l}.attn_qkv_gate.weight shape [{}, {}] != [12288, 2048]",
                                qkv_gate.rows, qkv_gate.cols
                            ));
                        }
                        GpuLayerAttn::DeltaNet {
                            qkv_gate,
                            beta_alpha: upload_f32(
                                &bb,
                                &format!("blk.{l}.ssm_beta_alpha.weight"),
                                &stream,
                            )?,
                            conv1d: upload_f32(&bb, &format!("blk.{l}.ssm_conv1d.weight"), &stream)?,
                            ssm_a: upload_f32(&bb, &format!("blk.{l}.ssm_a"), &stream)?,
                            dt_bias: upload_f32(&bb, &format!("blk.{l}.ssm_dt.bias"), &stream)?,
                            ssm_norm: upload_f32(&bb, &format!("blk.{l}.ssm_norm.weight"), &stream)?,
                            ssm_out: GpuQ4Mat::upload_from_fqbb(
                                &bb,
                                &format!("blk.{l}.ssm_out.weight"),
                                &stream,
                            )?,
                            s_state: CudaBuf::alloc_zeroed(32 * 128 * 128, &stream)?,
                            conv_hist: CudaBuf::alloc_zeroed(3 * 8192, &stream)?,
                            wy_raw_qkv: CudaBuf::alloc_zeroed(4 * 8192, &stream)?,
                            wy_k: CudaBuf::alloc_zeroed(4 * 2048, &stream)?,
                            wy_cum_g: CudaBuf::alloc_zeroed(4 * 32, &stream)?,
                            wy_deltas: CudaBuf::alloc_zeroed(4 * 4096, &stream)?,
                        }
                    }
                    Qwen4LayerKind::Qsa(_) | Qwen4LayerKind::MtpQsa => GpuLayerAttn::Qsa {
                        q_proj: GpuQ4Mat::upload_from_fqbb(
                            &bb,
                            &format!("blk.{l}.attn_q.weight"),
                            &stream,
                        )?,
                        k_proj: GpuQ4Mat::upload_from_fqbb(
                            &bb,
                            &format!("blk.{l}.attn_k.weight"),
                            &stream,
                        )?,
                        v_proj: GpuQ4Mat::upload_from_fqbb(
                            &bb,
                            &format!("blk.{l}.attn_v.weight"),
                            &stream,
                        )?,
                        q_norm: upload_f32(&bb, &format!("blk.{l}.attn_q_norm.weight"), &stream)?,
                        k_norm: upload_f32(&bb, &format!("blk.{l}.attn_k_norm.weight"), &stream)?,
                        o_proj: GpuQ4Mat::upload_from_fqbb(
                            &bb,
                            &format!("blk.{l}.attn_output.weight"),
                            &stream,
                        )?,
                        k_cache: CudaBuf::alloc_zeroed(kv_cap * kv_mode.k_tok_bytes(), &stream)?,
                        v_cache: CudaBuf::alloc_zeroed(kv_cap * kv_mode.v_tok_bytes(), &stream)?,
                    },
                };
                let sh_gate = GpuQ4Mat::upload_from_fqbb(
                    &bb,
                    &format!("blk.{l}.ffn_gate_shexp.weight"),
                    &stream,
                )?;
                let sh_up = GpuQ4Mat::upload_from_fqbb(
                    &bb,
                    &format!("blk.{l}.ffn_up_shexp.weight"),
                    &stream,
                )?;
                let sh_down = GpuQ4Mat::upload_from_fqbb(
                    &bb,
                    &format!("blk.{l}.ffn_down_shexp.weight"),
                    &stream,
                )?;
                let sh_gate_w =
                    upload_f32(&bb, &format!("blk.{l}.ffn_gate_inp_shexp.weight"), &stream)?;
                let router_w_bf16 = upload_bf16_from_f32_slice(fqe_layers[l].router_w(), &stream)?;
                let signs_in = upload_f32_slice(
                    &rademacher_signs(QWEN4_HIDDEN, fqe_layers[l].header.wht_seed_in),
                    &stream,
                )?;
                let signs_out = upload_f32_slice(
                    &rademacher_signs(QWEN4_HIDDEN, fqe_layers[l].header.wht_seed_out),
                    &stream,
                )?;
                attn_and_bb.push((
                    hc_attn,
                    hc_ffn,
                    attn,
                    sh_gate,
                    sh_up,
                    sh_down,
                    sh_gate_w,
                    router_w_bf16,
                    signs_in,
                    signs_out,
                ));
            }

            // 5. Upload Layer 40 Native MTP (QSA + HC + Shared + Router + ALL 256 experts in VRAM at Q3 or Q2!)
            let mtp_fqe_path = config.data_dir.join(format!("qwen4_layer_{MTP_LAYER_IDX}.fqe"));
            let mtp = if config.enable_mtp
                && mtp_fqe_path.exists()
                && bb.has_tensor(&format!("blk.{MTP_LAYER_IDX}.nextn.eh_proj.weight"))
            {
                let l = MTP_LAYER_IDX;
                let mtp_fqe = FqeLayer::open(&mtp_fqe_path)?;
                let enorm = upload_f32(&bb, &format!("blk.{l}.nextn.enorm.weight"), &stream)?;
                let hnorm = upload_f32(&bb, &format!("blk.{l}.nextn.hnorm.weight"), &stream)?;
                let eh_proj =
                    GpuQ4Mat::upload_from_fqbb(&bb, &format!("blk.{l}.nextn.eh_proj.weight"), &stream)?;
                let hc_head =
                    GpuHcBlock::load_head(&bb, &format!("blk.{l}.nextn.hc_head"), &stream)?;
                let hc_attn = GpuHcBlock::load_layer(&bb, &format!("blk.{l}.hc_attn"), &stream)?;
                let hc_ffn = GpuHcBlock::load_layer(&bb, &format!("blk.{l}.hc_ffn"), &stream)?;
                let attn = GpuLayerAttn::Qsa {
                    q_proj: GpuQ4Mat::upload_from_fqbb(
                        &bb,
                        &format!("blk.{l}.attn_q.weight"),
                        &stream,
                    )?,
                    k_proj: GpuQ4Mat::upload_from_fqbb(
                        &bb,
                        &format!("blk.{l}.attn_k.weight"),
                        &stream,
                    )?,
                    v_proj: GpuQ4Mat::upload_from_fqbb(
                        &bb,
                        &format!("blk.{l}.attn_v.weight"),
                        &stream,
                    )?,
                    q_norm: upload_f32(&bb, &format!("blk.{l}.attn_q_norm.weight"), &stream)?,
                    k_norm: upload_f32(&bb, &format!("blk.{l}.attn_k_norm.weight"), &stream)?,
                    o_proj: GpuQ4Mat::upload_from_fqbb(
                        &bb,
                        &format!("blk.{l}.attn_output.weight"),
                        &stream,
                    )?,
                    k_cache: CudaBuf::alloc_zeroed(
                        mtp_kv_ring_cap * KvCacheMode::Q8_0.k_tok_bytes(),
                        &stream,
                    )?,
                    v_cache: CudaBuf::alloc_zeroed(
                        mtp_kv_ring_cap * KvCacheMode::Q8_0.v_tok_bytes(),
                        &stream,
                    )?,
                };
                let sh_gate = GpuQ4Mat::upload_from_fqbb(
                    &bb,
                    &format!("blk.{l}.ffn_gate_shexp.weight"),
                    &stream,
                )?;
                let sh_up = GpuQ4Mat::upload_from_fqbb(
                    &bb,
                    &format!("blk.{l}.ffn_up_shexp.weight"),
                    &stream,
                )?;
                let sh_down = GpuQ4Mat::upload_from_fqbb(
                    &bb,
                    &format!("blk.{l}.ffn_down_shexp.weight"),
                    &stream,
                )?;
                let sh_gate_w =
                    upload_f32(&bb, &format!("blk.{l}.ffn_gate_inp_shexp.weight"), &stream)?;
                let router_w_bf16 = upload_bf16_from_f32_slice(mtp_fqe.router_w(), &stream)?;
                let signs_in = upload_f32_slice(
                    &rademacher_signs(QWEN4_HIDDEN, mtp_fqe.header.wht_seed_in),
                    &stream,
                )?;
                let signs_out = upload_f32_slice(
                    &rademacher_signs(QWEN4_HIDDEN, mtp_fqe.header.wht_seed_out),
                    &stream,
                )?;

                // Pin ALL 256 MTP experts in VRAM:
                // When `mtp_use_q3`: load ALL compiled Q4 experts (up to 48) in Q4 + remaining in Q3
                // (`48 Q4 + 208 Q3` = ~310 MiB, strictly boosts lossless MTP draft acceptance!).
                // When `!mtp_use_q3`: load all 256 in Q2 (194 MiB).
                let mtp_q4_ids = if config.mtp_use_q3 {
                    mtp_fqe.q4_expert_ids()
                } else {
                    &[]
                };
                let mut mtp_is_q4 = [false; QWEN4_NUM_EXPERTS];
                let mut mtp_q4_list = Vec::with_capacity(mtp_q4_ids.len());
                for &eid in mtp_q4_ids {
                    let e = eid as usize;
                    if e < QWEN4_NUM_EXPERTS && !mtp_is_q4[e] && mtp_fqe.expert_q4(e).is_some() {
                        mtp_is_q4[e] = true;
                        mtp_q4_list.push(e);
                    }
                }
                let mut h_mtp_q4_ptrs = vec![0usize; QWEN4_NUM_EXPERTS];
                let mut q4_slab = CudaBuf::<u8>::alloc(mtp_q4_list.len() * FQE_Q4_STRIDE)?;
                if !mtp_q4_list.is_empty() {
                    let mut q4_host = Vec::with_capacity(mtp_q4_list.len() * FQE_Q4_STRIDE);
                    let q4_base = q4_slab.as_ptr() as usize;
                    for (slot, &e) in mtp_q4_list.iter().enumerate() {
                        q4_host.extend_from_slice(mtp_fqe.expert_q4(e).unwrap());
                        h_mtp_q4_ptrs[e] = q4_base + slot * FQE_Q4_STRIDE;
                    }
                    q4_slab.copy_from_host_async(&q4_host, &stream)?;
                }
                let mut d_q4_ptrs = CudaBuf::alloc(QWEN4_NUM_EXPERTS)?;
                d_q4_ptrs.copy_from_host_async(&h_mtp_q4_ptrs, &stream)?;

                let rem_exps: Vec<usize> = (0..QWEN4_NUM_EXPERTS)
                    .filter(|&e| !mtp_is_q4[e])
                    .collect();
                let mut b2_slab = CudaBuf::<u8>::alloc(rem_exps.len() * FQE_B2_STRIDE)?;
                let mut b2_ptrs = vec![0usize; QWEN4_NUM_EXPERTS];
                if !rem_exps.is_empty() {
                    let mut b2_host = Vec::with_capacity(rem_exps.len() * FQE_B2_STRIDE);
                    let base_p = b2_slab.as_ptr() as usize;
                    for (slot, &e) in rem_exps.iter().enumerate() {
                        b2_host.extend_from_slice(mtp_fqe.expert_base2(e));
                        b2_ptrs[e] = base_p + slot * FQE_B2_STRIDE;
                    }
                    b2_slab.copy_from_host_async(&b2_host, &stream)?;
                }
                let mut d_b2_ptrs = CudaBuf::alloc(QWEN4_NUM_EXPERTS)?;
                d_b2_ptrs.copy_from_host_async(&b2_ptrs, &stream)?;

                let (l1_slab, d_l1_ptrs) = if config.mtp_use_q3 && !rem_exps.is_empty() {
                    let mut slab = CudaBuf::<u8>::alloc(rem_exps.len() * FQE_L1_STRIDE)?;
                    let mut l1_host = Vec::with_capacity(rem_exps.len() * FQE_L1_STRIDE);
                    let mut l1_ptrs = vec![0usize; QWEN4_NUM_EXPERTS];
                    let l1_base = slab.as_ptr() as usize;
                    for (slot, &e) in rem_exps.iter().enumerate() {
                        l1_host.extend_from_slice(mtp_fqe.expert_lsb1(e));
                        l1_ptrs[e] = l1_base + slot * FQE_L1_STRIDE;
                    }
                    slab.copy_from_host_async(&l1_host, &stream)?;
                    let mut d_ptrs = CudaBuf::alloc(QWEN4_NUM_EXPERTS)?;
                    d_ptrs.copy_from_host_async(&l1_ptrs, &stream)?;
                    (slab, d_ptrs)
                } else {
                    (
                        CudaBuf::alloc(0)?,
                        CudaBuf::alloc_zeroed(QWEN4_NUM_EXPERTS, &stream)?,
                    )
                };
                stream.synchronize()?;

                let layer = GpuQwen4Layer {
                    hc_attn,
                    hc_ffn,
                    attn,
                    sh_gate,
                    sh_up,
                    sh_down,
                    sh_gate_w,
                    router_w_bf16,
                    signs_in,
                    signs_out,
                    _vram_q4_slab: q4_slab,
                    vram_b2_slab: b2_slab,
                    vram_l1_slab: l1_slab,
                    d_q4_ptrs,
                    d_b2_ptrs,
                    d_l1_ptrs,
                    vram_b2_base: 0,
                    vram_l1_base: 0,
                    h_q4_ptrs: Vec::new(),
                    h_b2_ptrs: Vec::new(),
                    h_l1_ptrs: Vec::new(),
                    q3_slot_expert: Vec::new(),
                    q3_slot_last_step: Vec::new(),
                    expert_q3_slot: [-1; QWEN4_NUM_EXPERTS],
                    cold_miss_streak: [0; QWEN4_NUM_EXPERTS],
                    pre_moe_graphs: std::array::from_fn(|_| None),
                    hot_moe_graphs: std::array::from_fn(|_| None),
                };
                Some(GpuMtpBlock {
                    enorm,
                    hnorm,
                    eh_proj,
                    layer,
                    hc_head,
                    eh_scr: CudaBuf::alloc_zeroed(MTP_EH_SCRATCH_BYTES, &stream)?,
                    mtp_x4: CudaBuf::alloc_zeroed(4 * 8192, &stream)?,
                    mtp_h_in_buf: CudaBuf::alloc_zeroed(4 * 8192, &stream)?,
                    mtp_tok_embd: CudaBuf::alloc_zeroed(4 * QWEN4_HIDDEN, &stream)?,
                    mtp_graphs: std::array::from_fn(|_| [None, None]),
                })
            } else {
                None
            };

            stream.synchronize()?;

            // 6. Auto-pack remaining VRAM (preserving `vram_headroom_mib`) with hot experts!
            //    Default (`allow_q2 == false`): 100% Q4 + Q3 everywhere (zero 2-bit degradation!).
            let profile_opt: Option<[[u64; 256]; TRUNK_LAYERS]> =
                if let Some(ref p) = config.expert_profile_path {
                    Some(load_expert_profile(p)?)
                } else {
                    let auto_p = config.data_dir.join("expert_profile.flctep");
                    if auto_p.exists() {
                        load_expert_profile(&auto_p).ok()
                    } else {
                        None
                    }
                };
            let profile_loaded = profile_opt.is_some();

            let (free_after_bb, _) = vram_mem_info()?;
            let headroom_bytes = config.vram_headroom_mib.saturating_mul(1024 * 1024);
            let avail_for_exps = free_after_bb.saturating_sub(headroom_bytes);
            let per_layer_bytes = avail_for_exps / TRUNK_LAYERS;

            let exp_cap = config
                .max_vram_experts
                .unwrap_or(QWEN4_NUM_EXPERTS)
                .min(QWEN4_NUM_EXPERTS);
            let n_vq4 = config
                .max_vram_q4
                .min(exp_cap)
                .min(per_layer_bytes / FQE_Q4_STRIDE);
            let rem1 = per_layer_bytes.saturating_sub(n_vq4 * FQE_Q4_STRIDE);
            let (n_vq3, n_vq2) = if !config.allow_q2 {
                let q3 = (rem1 / (FQE_B2_STRIDE + FQE_L1_STRIDE))
                    .min(exp_cap.saturating_sub(n_vq4));
                (q3, 0usize)
            } else {
                let q3 = 32usize
                    .min(exp_cap.saturating_sub(n_vq4))
                    .min(rem1 / (FQE_B2_STRIDE + FQE_L1_STRIDE));
                let rem2 = rem1.saturating_sub(q3 * (FQE_B2_STRIDE + FQE_L1_STRIDE));
                let q2 = (rem2 / FQE_B2_STRIDE)
                    .min(exp_cap.saturating_sub(n_vq4 + q3));
                (q3, q2)
            };

            let mut layers: Vec<GpuQwen4Layer> = Vec::with_capacity(TRUNK_LAYERS);
            let mut in_vram = [[false; QWEN4_NUM_EXPERTS]; TRUNK_LAYERS];

            for (
                l,
                (
                    hc_attn,
                    hc_ffn,
                    attn,
                    sh_gate,
                    sh_up,
                    sh_down,
                    sh_gate_w,
                    router_w_bf16,
                    signs_in,
                    signs_out,
                ),
            ) in attn_and_bb.into_iter().enumerate()
            {
                let fqe = &fqe_layers[l];
                let q4_ids = fqe.q4_expert_ids();
                let norm_ranked = rank_experts_by_router_norm(fqe.router_w());
                let ranked: Vec<usize> = if let Some(ref prof) = profile_opt {
                    let mut norm_rank = [0usize; QWEN4_NUM_EXPERTS];
                    for (pos, &e) in norm_ranked.iter().enumerate() {
                        norm_rank[e] = pos;
                    }
                    let mut order: Vec<usize> = (0..QWEN4_NUM_EXPERTS).collect();
                    order.sort_by(|&a, &b| {
                        prof[l][b]
                            .cmp(&prof[l][a])
                            .then_with(|| norm_rank[a].cmp(&norm_rank[b]))
                    });
                    order
                } else {
                    norm_ranked
                };

                // Choose up to `n_vq4` Q4-available experts prioritizing highest ranked!
                let mut q4_chosen = Vec::with_capacity(n_vq4);
                let mut has_q4 = [false; QWEN4_NUM_EXPERTS];
                for &e in q4_ids {
                    if (e as usize) < QWEN4_NUM_EXPERTS {
                        has_q4[e as usize] = true;
                    }
                }
                for &e in &ranked {
                    if q4_chosen.len() >= n_vq4 {
                        break;
                    }
                    if has_q4[e] {
                        q4_chosen.push(e);
                    }
                }
                let take_q4 = q4_chosen.len();
                let mut used = [false; QWEN4_NUM_EXPERTS];
                let mut q4_host = Vec::with_capacity(take_q4 * FQE_Q4_STRIDE);
                let mut h_q4_ptrs = vec![0usize; QWEN4_NUM_EXPERTS];
                let mut h_b2_ptrs = vec![0usize; QWEN4_NUM_EXPERTS];
                let mut h_l1_ptrs = vec![0usize; QWEN4_NUM_EXPERTS];

                let mut vram_q4_slab = CudaBuf::<u8>::alloc(take_q4 * FQE_Q4_STRIDE)?;
                let q4_base = vram_q4_slab.as_ptr() as usize;
                for (slot, &eid) in q4_chosen.iter().enumerate() {
                    q4_host.extend_from_slice(fqe.expert_q4(eid).unwrap());
                    h_q4_ptrs[eid] = q4_base + slot * FQE_Q4_STRIDE;
                    used[eid] = true;
                    in_vram[l][eid] = true;
                }
                if !q4_host.is_empty() {
                    vram_q4_slab.copy_from_host_async(&q4_host, &stream)?;
                }

                let mut b2_ids = Vec::with_capacity(n_vq3 + n_vq2);
                for &e in &ranked {
                    if !used[e] && b2_ids.len() < n_vq3 + n_vq2 {
                        b2_ids.push(e);
                        used[e] = true;
                        in_vram[l][e] = true;
                    }
                }
                let actual_q3 = n_vq3.min(b2_ids.len());
                let mut b2_host = Vec::with_capacity(b2_ids.len() * FQE_B2_STRIDE);
                let mut l1_host = Vec::with_capacity(actual_q3 * FQE_L1_STRIDE);
                let mut vram_b2_slab = CudaBuf::<u8>::alloc(b2_ids.len() * FQE_B2_STRIDE)?;
                let mut vram_l1_slab = CudaBuf::<u8>::alloc(actual_q3 * FQE_L1_STRIDE)?;
                let b2_base = vram_b2_slab.as_ptr() as usize;
                let l1_base = vram_l1_slab.as_ptr() as usize;

                let mut q3_slot_expert = Vec::with_capacity(actual_q3);
                let mut expert_q3_slot = [-1i16; QWEN4_NUM_EXPERTS];
                for (slot, &eid) in b2_ids.iter().enumerate() {
                    b2_host.extend_from_slice(fqe.expert_base2(eid));
                    h_b2_ptrs[eid] = b2_base + slot * FQE_B2_STRIDE;
                    if slot < actual_q3 {
                        l1_host.extend_from_slice(fqe.expert_lsb1(eid));
                        h_l1_ptrs[eid] = l1_base + slot * FQE_L1_STRIDE;
                        q3_slot_expert.push(eid);
                        expert_q3_slot[eid] = slot as i16;
                    }
                }
                if !b2_host.is_empty() {
                    vram_b2_slab.copy_from_host_async(&b2_host, &stream)?;
                }
                if !l1_host.is_empty() {
                    vram_l1_slab.copy_from_host_async(&l1_host, &stream)?;
                }

                let mut d_q4_ptrs = CudaBuf::alloc(QWEN4_NUM_EXPERTS)?;
                d_q4_ptrs.copy_from_host_async(&h_q4_ptrs, &stream)?;
                let mut d_b2_ptrs = CudaBuf::alloc(QWEN4_NUM_EXPERTS)?;
                d_b2_ptrs.copy_from_host_async(&h_b2_ptrs, &stream)?;
                let mut d_l1_ptrs = CudaBuf::alloc(QWEN4_NUM_EXPERTS)?;
                d_l1_ptrs.copy_from_host_async(&h_l1_ptrs, &stream)?;
                stream.synchronize()?;

                layers.push(GpuQwen4Layer {
                    hc_attn,
                    hc_ffn,
                    attn,
                    sh_gate,
                    sh_up,
                    sh_down,
                    sh_gate_w,
                    router_w_bf16,
                    signs_in,
                    signs_out,
                    _vram_q4_slab: vram_q4_slab,
                    vram_b2_slab,
                    vram_l1_slab,
                    d_q4_ptrs,
                    d_b2_ptrs,
                    d_l1_ptrs,
                    vram_b2_base: b2_base,
                    vram_l1_base: l1_base,
                    h_q4_ptrs,
                    h_b2_ptrs,
                    h_l1_ptrs,
                    q3_slot_expert,
                    q3_slot_last_step: vec![0u64; actual_q3],
                    expert_q3_slot,
                    cold_miss_streak: [0u16; QWEN4_NUM_EXPERTS],
                    pre_moe_graphs: std::array::from_fn(|_| None),
                    hot_moe_graphs: std::array::from_fn(|_| None),
                });
            }

            // Release ~10 GB of dead page-cache pages (backbone + Q4 + VRAM-resident Q3) and
            // asynchronously prefault all cold Q3 RAM experts (`MADV_WILLNEED`) so cold MoE
            // hits 100% DDR5 RAM with zero major SSD page faults!
            bb.advise_dontneed();
            for l in 0..TRUNK_LAYERS {
                fqe_layers[l].advise_dontneed_q4_and_vram(&in_vram[l]);
                fqe_layers[l].advise_willneed_cold(&in_vram[l]);
            }

            let (free_final, _) = vram_mem_info()?;
            let load_secs = t0.elapsed().as_secs_f64();
            let cpu_threads = config.cpu_threads.max(1);
            let cpu_pool = CpuSpinPool::new(cpu_threads);
            let host = HostScratch::new(vocab_size, shortlist_k)?;

            let mut norm_cfg = config;
            norm_cfg.keep_k = norm_cfg.keep_k.clamp(1, QWEN4_MOE_INTER as usize);
            norm_cfg.max_ctx = max_ctx;
            norm_cfg.cpu_threads = cpu_threads;
            norm_cfg.mtp_draft_k = norm_cfg.mtp_draft_k.clamp(1, 3);

            let summary = EngineLoadSummary {
                load_secs,
                vram_used_gib: (tot0.saturating_sub(free_final)) as f64 / 1_073_741_824.0,
                vram_total_gib: tot0 as f64 / 1_073_741_824.0,
                vram_free_mib: free_final as f64 / 1_048_576.0,
                vram_q4_per_layer: n_vq4,
                vram_q3_per_layer: n_vq3,
                vram_q2_per_layer: n_vq2,
                vram_experts_per_layer: n_vq4 + n_vq3 + n_vq2,
                max_ctx,
                init_kv_cap: kv_cap,
                mtp_kv_ring_cap,
                kv_mode,
                keep_k: norm_cfg.keep_k,
                ple_enabled: ple.is_some(),
                mtp_enabled: mtp.is_some() && norm_cfg.enable_mtp,
                mtp_shortlist_k: shortlist_k,
                mtp_q3: norm_cfg.mtp_use_q3,
                profile_loaded,
                vocab_size,
                gguf_shards: shard_paths,
            };

            Ok(Self {
                config: norm_cfg,
                summary,
                gguf,
                tokenizer,
                fqe_layers,
                stream,
                copy_stream,
                swap_stream,
                cublas: None,
                ev_moe_ready,
                ev_cold_ready,
                ev_swap_ready,
                ev_swap_done,
                swap_pending: false,
                use_cuda_graphs: std::env::var("FLACT_NO_GRAPH").is_err(),
                qsa_splitk_warmed: [false; 2],
                mtp_splitk_warmed: [false; 2],
                commit_graphs: std::array::from_fn(|_| None),
                cache_step: 0,
                total_dynamic_swaps: 0,
                prof_enabled: std::env::var("FLACT_PROFILE").is_ok(),
                prof_calls: 0,
                prof_embd_us: 0,
                prof_wait_d2h_us: 0,
                prof_cpu_cold_us: 0,
                prof_cold_unique: 0,
                prof_cold_layers: 0,
                prof_swap_us: 0,
                prof_swaps: 0,
                prof_lm_head_us: 0,
                layers,
                in_vram,
                ple,
                mtp,
                out_hc,
                lm_head_full,
                lm_head_short,
                d_shortlist_ids,
                short16k_ids,
                vocab_size,
                rms_eps,
                rope_dim,
                rope_theta,
                routed_scaling_factor,
                scr,
                host,
                cpu_pool,
                kv_cap,
                mtp_kv_ring_cap,
                pos: 0,
                mtp_kv_len: 0,
                mtp_kv_synced: true,
                token_history: Vec::with_capacity(kv_cap.min(65536)),
                expert_counts: [[0u64; QWEN4_NUM_EXPERTS]; TRUNK_LAYERS],
            })
        }

        pub fn tokenizer(&self) -> &Qwen4Tokenizer {
            &self.tokenizer
        }

        pub fn load_summary(&self) -> &EngineLoadSummary {
            &self.summary
        }

        pub fn config(&self) -> &Qwen4LiveConfig {
            &self.config
        }

        pub fn pos(&self) -> usize {
            self.pos
        }

        pub fn cached_tokens(&self) -> &[u32] {
            &self.token_history
        }

        pub fn has_mtp(&self) -> bool {
            self.mtp.is_some()
        }

        pub fn expert_counts(&self) -> &[[u64; QWEN4_NUM_EXPERTS]; TRUNK_LAYERS] {
            &self.expert_counts
        }

        pub fn flush_expert_profile(&self) -> Result<(), String> {
            if let Some(ref p) = self.config.save_profile_path {
                save_expert_profile(p, &self.expert_counts)?;
            }
            Ok(())
        }

        /// Zero all DeltaNet recurrent states, conv histories, and PLE conv history; reset `pos = 0`.
        pub fn reset_state(&mut self) -> Result<(), String> {
            for layer in &mut self.layers {
                if let GpuLayerAttn::DeltaNet {
                    s_state, conv_hist, ..
                } = &mut layer.attn
                {
                    s_state.zero_async(&self.stream)?;
                    conv_hist.zero_async(&self.stream)?;
                }
            }
            if let Some(ref mut ple) = self.ple {
                ple.conv_hist.zero_async(&self.stream)?;
            }
            self.pos = 0;
            self.mtp_kv_len = 0;
            self.mtp_kv_synced = true;
            self.token_history.clear();
            if self.swap_pending {
                self.swap_stream.synchronize()?;
                self.swap_pending = false;
            }
            self.stream.synchronize()
        }

        /// Elastically grow trunk QSA KV caches when sequence length exceeds current `self.kv_cap`
        /// (up to `self.config.max_ctx`). If VRAM would drop below headroom, cleanly shrinks only
        /// the coldest tail of Q3 VRAM expert slots across trunk layers first.
        fn ensure_kv_capacity(&mut self, needed_pos: usize) -> Result<(), String> {
            if needed_pos <= self.kv_cap {
                return Ok(());
            }
            if needed_pos > self.config.max_ctx {
                return Err(format!(
                    "context length {needed_pos} exceeds max_ctx {}",
                    self.config.max_ctx
                ));
            }
            if self.swap_pending {
                self.swap_stream.synchronize()?;
                self.swap_pending = false;
            }
            self.stream.synchronize()?;

            let new_cap = (self.kv_cap * 2)
                .max(needed_pos.next_power_of_two())
                .min(self.config.max_ctx);
            let kv_mode = self.config.kv_mode;
            let k_tb = kv_mode.k_tok_bytes();
            let v_tb = kv_mode.v_tok_bytes();
            let qsa_layers = 10usize;
            let extra_kv_bytes = qsa_layers * (new_cap - self.kv_cap) * (k_tb + v_tb);
            let peak_temp = new_cap * k_tb.max(v_tb);
            let reserve = self
                .config
                .vram_headroom_mib
                .min(300)
                .saturating_mul(1024 * 1024);

            let (free_now, _) = vram_mem_info()?;
            let need_bytes = extra_kv_bytes + peak_temp + reserve;
            if free_now < need_bytes {
                let deficit = need_bytes - free_now;
                let exp_q3_bytes = FQE_B2_STRIDE + FQE_L1_STRIDE;
                let drop_per_layer = deficit.div_ceil(TRUNK_LAYERS * exp_q3_bytes);
                let mut new_q3_count = usize::MAX;
                for l in 0..TRUNK_LAYERS {
                    let layer = &mut self.layers[l];
                    let old_n = layer.q3_slot_expert.len();
                    let drop_n = drop_per_layer.min(old_n);
                    let keep_n = old_n - drop_n;
                    new_q3_count = new_q3_count.min(keep_n);
                    if drop_n == 0 {
                        continue;
                    }
                    // Keep the most recently / frequently used Q3 slots, evicting the coldest tail.
                    let mut order: Vec<usize> = (0..old_n).collect();
                    order.sort_by(|&a, &b| {
                        let ea = layer.q3_slot_expert[a];
                        let eb = layer.q3_slot_expert[b];
                        layer.q3_slot_last_step[b]
                            .cmp(&layer.q3_slot_last_step[a])
                            .then_with(|| self.expert_counts[l][eb].cmp(&self.expert_counts[l][ea]))
                            .then_with(|| a.cmp(&b))
                    });
                    let kept_experts: Vec<(usize, u64)> = order[..keep_n]
                        .iter()
                        .map(|&s| (layer.q3_slot_expert[s], layer.q3_slot_last_step[s]))
                        .collect();
                    for &s in &order[keep_n..] {
                        let ev_e = layer.q3_slot_expert[s];
                        self.in_vram[l][ev_e] = false;
                        layer.expert_q3_slot[ev_e] = -1;
                        layer.h_b2_ptrs[ev_e] = 0;
                        layer.h_l1_ptrs[ev_e] = 0;
                    }

                    // Drop old slabs FIRST to free contiguous VRAM, then allocate shrunk slabs.
                    layer.vram_b2_slab = CudaBuf::alloc(0)?;
                    layer.vram_l1_slab = CudaBuf::alloc(0)?;
                    let mut new_b2_slab = CudaBuf::<u8>::alloc(keep_n * FQE_B2_STRIDE)?;
                    let mut new_l1_slab = CudaBuf::<u8>::alloc(keep_n * FQE_L1_STRIDE)?;
                    let b2_base = new_b2_slab.as_ptr() as usize;
                    let l1_base = new_l1_slab.as_ptr() as usize;

                    let fqe = &self.fqe_layers[l];
                    let mut b2_host = Vec::with_capacity(keep_n * FQE_B2_STRIDE);
                    let mut l1_host = Vec::with_capacity(keep_n * FQE_L1_STRIDE);
                    let mut new_slot_expert = Vec::with_capacity(keep_n);
                    let mut new_slot_step = Vec::with_capacity(keep_n);
                    for (slot, &(eid, ls)) in kept_experts.iter().enumerate() {
                        b2_host.extend_from_slice(fqe.expert_base2(eid));
                        l1_host.extend_from_slice(fqe.expert_lsb1(eid));
                        layer.h_b2_ptrs[eid] = b2_base + slot * FQE_B2_STRIDE;
                        layer.h_l1_ptrs[eid] = l1_base + slot * FQE_L1_STRIDE;
                        layer.expert_q3_slot[eid] = slot as i16;
                        new_slot_expert.push(eid);
                        new_slot_step.push(ls);
                    }
                    if !b2_host.is_empty() {
                        new_b2_slab.copy_from_host_async(&b2_host, &self.stream)?;
                    }
                    if !l1_host.is_empty() {
                        new_l1_slab.copy_from_host_async(&l1_host, &self.stream)?;
                    }
                    layer.d_b2_ptrs.copy_from_host_async(&layer.h_b2_ptrs, &self.stream)?;
                    layer.d_l1_ptrs.copy_from_host_async(&layer.h_l1_ptrs, &self.stream)?;
                    layer.vram_b2_slab = new_b2_slab;
                    layer.vram_l1_slab = new_l1_slab;
                    layer.vram_b2_base = b2_base;
                    layer.vram_l1_base = l1_base;
                    layer.q3_slot_expert = new_slot_expert;
                    layer.q3_slot_last_step = new_slot_step;
                    fqe.advise_willneed_cold(&self.in_vram[l]);
                }
                self.stream.synchronize()?;
                if new_q3_count != usize::MAX {
                    self.summary.vram_q3_per_layer = new_q3_count;
                    self.summary.vram_experts_per_layer =
                        self.summary.vram_q4_per_layer + new_q3_count + self.summary.vram_q2_per_layer;
                }
            }

            // Grow each trunk QSA layer's K/V cache one buffer at a time (tiny peak temp VRAM!).
            let copy_k_bytes = self.pos * k_tb;
            let copy_v_bytes = self.pos * v_tb;
            for layer in &mut self.layers {
                if let GpuLayerAttn::Qsa {
                    k_cache, v_cache, ..
                } = &mut layer.attn
                {
                    let mut new_k = CudaBuf::<u8>::alloc_zeroed(new_cap * k_tb, &self.stream)?;
                    if copy_k_bytes > 0 {
                        check_cuda(
                            unsafe {
                                qwen4_gpu_memcpy_d2d_async(
                                    new_k.as_mut_ptr() as *mut c_void,
                                    k_cache.as_ptr() as *const c_void,
                                    copy_k_bytes,
                                    self.stream.as_ptr(),
                                )
                            },
                            "grow_k_cache_d2d",
                        )?;
                    }
                    self.stream.synchronize()?;
                    *k_cache = new_k;

                    let mut new_v = CudaBuf::<u8>::alloc_zeroed(new_cap * v_tb, &self.stream)?;
                    if copy_v_bytes > 0 {
                        check_cuda(
                            unsafe {
                                qwen4_gpu_memcpy_d2d_async(
                                    new_v.as_mut_ptr() as *mut c_void,
                                    v_cache.as_ptr() as *const c_void,
                                    copy_v_bytes,
                                    self.stream.as_ptr(),
                                )
                            },
                            "grow_v_cache_d2d",
                        )?;
                    }
                    self.stream.synchronize()?;
                    *v_cache = new_v;
                    // Invalidate cached QSA CUDA Graphs because `k_cache`/`v_cache` device pointers changed.
                    layer.pre_moe_graphs = std::array::from_fn(|_| None);
                }
            }

            self.kv_cap = new_cap;
            self.summary.init_kv_cap = new_cap;
            if let Ok((free_after, _)) = vram_mem_info() {
                self.summary.vram_free_mib = free_after as f64 / 1_048_576.0;
            }
            Ok(())
        }

        /// Prefill-warmed VRAM expert promotion: right after a prompt prefill (`>= 64` tokens),
        /// promotes up to 2 heavily-routed cold experts per layer into cold Q3 VRAM slots so
        /// decode token #1 already hits the exact domain experts of the active prompt!
        fn promote_prompt_hot_experts(
            &mut self,
            prompt_counts: &[[u32; QWEN4_NUM_EXPERTS]; TRUNK_LAYERS],
            new_len: usize,
        ) -> Result<(), String> {
            if new_len < 64 {
                return Ok(());
            }
            let min_hits = (new_len as u32 / 20).max(3);
            if self.swap_pending {
                self.swap_stream.synchronize()?;
                self.swap_pending = false;
            }
            let cur_step = self.cache_step.max(1);
            for l in 0..TRUNK_LAYERS {
                let layer = &mut self.layers[l];
                if layer.q3_slot_expert.is_empty() {
                    continue;
                }
                let pc = &prompt_counts[l];
                let mut candidates: Vec<(u32, usize)> = Vec::new();
                for e in 0..QWEN4_NUM_EXPERTS {
                    if !self.in_vram[l][e] && pc[e] >= min_hits {
                        candidates.push((pc[e], e));
                    }
                }
                if candidates.is_empty() {
                    continue;
                }
                candidates.sort_by(|a, b| b.0.cmp(&a.0));
                let mut promoted = 0usize;
                for (c_hits, new_e) in candidates {
                    if promoted >= 2 {
                        break;
                    }
                    // Pick a victim Q3 slot with strictly fewer prompt hits (preferring 0 hits & oldest LRU).
                    let mut best_slot: Option<usize> = None;
                    let mut best_key = (u32::MAX, u64::MAX);
                    for (slot, &old_e) in layer.q3_slot_expert.iter().enumerate() {
                        let old_hits = pc[old_e];
                        if old_hits * 2 < c_hits {
                            let key = (old_hits, layer.q3_slot_last_step[slot]);
                            if key < best_key {
                                best_key = key;
                                best_slot = Some(slot);
                            }
                        }
                    }
                    let Some(v_slot) = best_slot else { break };
                    let old_e = layer.q3_slot_expert[v_slot];
                    self.in_vram[l][old_e] = false;
                    self.in_vram[l][new_e] = true;
                    layer.expert_q3_slot[old_e] = -1;
                    layer.expert_q3_slot[new_e] = v_slot as i16;
                    layer.q3_slot_expert[v_slot] = new_e;
                    layer.q3_slot_last_step[v_slot] = cur_step;
                    layer.cold_miss_streak[new_e] = 0;
                    layer.h_b2_ptrs[old_e] = 0;
                    layer.h_l1_ptrs[old_e] = 0;
                    layer.h_b2_ptrs[new_e] = layer.vram_b2_base + v_slot * FQE_B2_STRIDE;
                    layer.h_l1_ptrs[new_e] = layer.vram_l1_base + v_slot * FQE_L1_STRIDE;

                    let fqe = &self.fqe_layers[l];
                    self.host.swap_b2.copy_from_slice(fqe.expert_base2(new_e));
                    self.host.swap_l1.copy_from_slice(fqe.expert_lsb1(new_e));
                    layer.vram_b2_slab.copy_from_host_at_offset_async(
                        v_slot * FQE_B2_STRIDE,
                        &self.host.swap_b2,
                        &self.swap_stream,
                    )?;
                    layer.vram_l1_slab.copy_from_host_at_offset_async(
                        v_slot * FQE_L1_STRIDE,
                        &self.host.swap_l1,
                        &self.swap_stream,
                    )?;
                    self.swap_stream.synchronize()?;
                    promoted += 1;
                    self.total_dynamic_swaps += 1;
                }
                if promoted > 0 {
                    self.host.swap_b2_ptrs.copy_from_slice(&layer.h_b2_ptrs);
                    self.host.swap_l1_ptrs.copy_from_slice(&layer.h_l1_ptrs);
                    layer
                        .d_b2_ptrs
                        .copy_from_host_async(&self.host.swap_b2_ptrs, &self.swap_stream)?;
                    layer
                        .d_l1_ptrs
                        .copy_from_host_async(&self.host.swap_l1_ptrs, &self.swap_stream)?;
                    self.swap_stream.synchronize()?;
                }
            }
            Ok(())
        }

        /// Forward `tokens` (`1..=4`) starting at `start_pos`.
        ///
        /// - `accept_count > 0`: immediately commits `accept_count` steps into DeltaNet & PLE states
        ///   (used by prefill and `B = 1` decode).
        /// - `accept_count == -1`: verify-only mode (leaves DeltaNet & PLE states untouched and saves
        ///   exact per-layer WY / PLE commit buffers for [`Self::commit_speculative`]).
        ///
        /// Note: caller is responsible for pushing committed tokens to `self.token_history` and
        /// advancing `self.pos`.
        pub fn forward_tokens(
            &mut self,
            tokens: &[u32],
            start_pos: usize,
            accept_count: i32,
            need_logits: bool,
        ) -> Result<(usize, usize), String> {
            let mode = if need_logits {
                LogitsMode::All
            } else {
                LogitsMode::None
            };
            self.forward_tokens_mode(tokens, start_pos, accept_count, mode)
        }

        fn forward_tokens_mode(
            &mut self,
            tokens: &[u32],
            start_pos: usize,
            accept_count: i32,
            logits_mode: LogitsMode,
        ) -> Result<(usize, usize), String> {
            let batch = tokens.len();
            if batch == 0 || batch > Q4_MAX_BATCH {
                return Err(format!("forward_tokens batch {batch} must be in 1..=4"));
            }
            if start_pos + batch > self.config.max_ctx {
                return Err(format!(
                    "context length {} exceeds max_ctx {}",
                    start_pos + batch,
                    self.config.max_ctx
                ));
            }
            self.ensure_kv_capacity(start_pos + batch)?;
            let batch_i32 = batch as i32;
            let s = self.stream.as_ptr();
            if self.use_cuda_graphs {
                for i in 0..batch {
                    self.host.h_pos[i] = (start_pos + i) as i32;
                }
                self.host.h_seq_len[0] = (start_pos + batch) as i32;
                self.scr
                    .d_pos
                    .copy_from_host_async(&self.host.h_pos[..batch], &self.stream)?;
                self.scr
                    .d_seq_len
                    .copy_from_host_async(&self.host.h_seq_len[..1], &self.stream)?;
            }

            let prof = self.prof_enabled;
            let t_emb0 = if prof { Some(Instant::now()) } else { None };
            // Step 0a: Dequant token_embd rows on CPU -> H2D -> replicate across 4 HC streams (`x4`)
            for (i, &tok) in tokens.iter().enumerate() {
                let dst = &mut self.host.tok_embd[i * QWEN4_HIDDEN..(i + 1) * QWEN4_HIDDEN];
                self.gguf
                    .load_tensor_row_f32("token_embd.weight", tok as usize, dst)?;
            }
            self.scr
                .tok_embd
                .copy_from_host_async(&self.host.tok_embd[..batch * QWEN4_HIDDEN], &self.stream)?;
            check_cuda(
                unsafe {
                    qwen4_gpu_embed_init_x4(
                        self.scr.tok_embd.as_ptr(),
                        batch_i32,
                        self.scr.x4.as_mut_ptr(),
                        s,
                    )
                },
                "embed_init_x4",
            )?;

            // Step 0b: Compute Layer 1 PLE row indices and submit non-blocking QD=64 NVMe prefetch
            //          hints BEFORE Layer 0 runs on GPU! Actual parallel gather + H2D happens right
            //          before Layer 1 so Layer 0 completely hides PLE page fetch latency!
            if let Some(ref ple) = self.ple {
                let ple_view = self.gguf.engram_ple_view()?;
                ple.meta.compute_rows(
                    &self.token_history,
                    tokens,
                    start_pos,
                    &mut self.host.ple_rows[..batch * ple.meta.n_heads],
                );
                ple_view.prefetch_rows(&self.host.ple_rows[..batch * ple.meta.n_heads]);
            }
            if let Some(t0) = t_emb0 {
                self.prof_calls += 1;
                self.prof_embd_us += t0.elapsed().as_micros() as u64;
            }

            let keep_k_i32 = self.config.keep_k as i32;
            let mut vram_hits = 0usize;
            let mut total_slots = 0usize;
            let mut cold_list: Vec<(usize, u8, [f32; Q4_MAX_BATCH])> = Vec::with_capacity(32);
            let mut swaps_this_step = 0usize;
            self.cache_step += 1;
            let cur_step = self.cache_step;
            let decay_streaks = (cur_step & 15) == 0;
            if self.swap_pending {
                // GPU-side wait ensures previous step's background Q3 promotions landed before reading VRAM pools.
                self.stream.wait_event(&self.ev_swap_done)?;
            }

            // Step 1: Execute all 40 Trunk Layers with real GPU Hot || CPU Cold-RAM MoE overlap!
            for l in 0..TRUNK_LAYERS {
                // Layer 1 PLE block (before Layer 1 HC Attn Pre, exact `qwen4exp.cpp` line 521!)
                if let Some(ref mut ple) = self.ple {
                    if l == ple.meta.layer_idx {
                        let t_ple0 = if prof { Some(Instant::now()) } else { None };
                        let ple_view = self.gguf.engram_ple_view()?;
                        let n_heads = ple.meta.n_heads;
                        let head_dim = ple.meta.head_dim;
                        let total_rows = batch * n_heads;
                        let rows_slice = &self.host.ple_rows[..total_rows];
                        let out_base = self.host.ple_emb.as_mut_slice().as_mut_ptr() as usize;
                        let apply_scale = (ple.meta.scale - 1.0).abs() > 1e-7;
                        let sc = ple.meta.scale;
                        let nt = self.config.cpu_threads.min(total_rows).max(1);
                        self.cpu_pool.run(nt, &|tid, _| {
                            let mut head_buf = [0.0f32; EngramPleView::ROW_ELEMS];
                            let mut idx = tid;
                            while idx < total_rows {
                                ple_view.lookup_row(rows_slice[idx], &mut head_buf);
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (out_base as *mut f32).add(idx * head_dim),
                                        head_dim,
                                    )
                                };
                                if apply_scale {
                                    for d in 0..EngramPleView::ROW_ELEMS {
                                        dst[d] = head_buf[d] * sc;
                                    }
                                } else {
                                    dst.copy_from_slice(&head_buf);
                                }
                                idx += nt;
                            }
                        });
                        self.scr.ple_emb.copy_from_host_async(
                            &self.host.ple_emb[..batch * QWEN4_HIDDEN],
                            &self.copy_stream,
                        )?;
                        self.ev_cold_ready.record(&self.copy_stream)?;
                        self.stream.wait_event(&self.ev_cold_ready)?;
                        if let Some(t0) = t_ple0 {
                            self.prof_embd_us += t0.elapsed().as_micros() as u64;
                        }
                        check_cuda(
                            unsafe {
                                qwen4_gpu_ple_block_b(
                                    self.scr.ple_emb.as_ptr(),
                                    ple.ple_key_bf16.as_ptr(),
                                    ple.ple_val_bf16.as_ptr(),
                                    ple.norm_key.as_ptr(),
                                    ple.norm_query.as_ptr(),
                                    ple.norm_conv.as_ptr(),
                                    ple.conv1d.as_ptr(),
                                    batch_i32,
                                    accept_count,
                                    self.rms_eps,
                                    ple.conv_hist.as_mut_ptr(),
                                    ple.scratch.as_mut_ptr() as *mut c_void,
                                    ple.norm_out.as_mut_ptr(),
                                    self.scr.x4.as_mut_ptr(),
                                    s,
                                )
                            },
                            "ple_block_b",
                        )?;
                    }
                }

                let use_graph = self.use_cuda_graphs;
                let pre_slot = if accept_count < 0 {
                    Some(batch - 1)
                } else if accept_count == batch_i32 {
                    Some(4 + batch - 1)
                } else {
                    None
                };
                let rms_eps = self.rms_eps;
                let rope_dim = self.rope_dim;
                let rope_theta = self.rope_theta;
                let routed_scale = self.routed_scaling_factor;
                let kv_k_fmt = self.config.kv_mode.k_fmt_id();
                let kv_v_fmt = self.config.kv_mode.v_fmt_id();
                let splitk_cls = usize::from(batch >= 3);

                let GpuQwen4Layer {
                    hc_attn,
                    hc_ffn,
                    attn,
                    sh_gate,
                    sh_up,
                    sh_down,
                    sh_gate_w,
                    router_w_bf16,
                    signs_in,
                    d_q4_ptrs,
                    d_b2_ptrs,
                    d_l1_ptrs,
                    pre_moe_graphs,
                    hot_moe_graphs,
                    ..
                } = &mut self.layers[l];
                let scr = &mut self.scr;
                let is_qsa = matches!(attn, GpuLayerAttn::Qsa { .. });

                // 1a-1c. Pre-MoE segment (`hc_attn_pre -> attn -> hc_attn_post -> hc_ffn_pre -> router -> wht_quant`)
                //        Captured lazily into 1 CUDA Graph per `(layer, accept_mode, batch)` -> ~15 kernels in 1 launch!
                let run_pre_moe = |st_ptr: *mut c_void,
                                   use_dev_pos: bool,
                                   attn: &mut GpuLayerAttn,
                                   scr: &mut GpuLiveScratch|
                 -> Result<(), String> {
                    hc_pre_dispatch(
                        hc_attn,
                        scr.x4.as_ptr(),
                        batch_i32,
                        rms_eps,
                        scr.hc_scr.as_mut_ptr() as *mut c_void,
                        scr.h_in.as_mut_ptr(),
                        scr.inject.as_mut_ptr(),
                        st_ptr,
                        "hc_attn_pre",
                    )?;
                    let attn_use_g32 = match &*attn {
                        GpuLayerAttn::DeltaNet { qkv_gate, .. } => qkv_gate.is_g32(),
                        GpuLayerAttn::Qsa { q_proj, .. } => q_proj.is_g32(),
                    };
                    quant_x_2k(
                        scr.h_in.as_ptr(),
                        batch_i32,
                        attn_use_g32,
                        scr,
                        st_ptr,
                        "quant_attn_in",
                    )?;
                    match attn {
                        GpuLayerAttn::DeltaNet {
                            qkv_gate,
                            beta_alpha,
                            conv1d,
                            ssm_a,
                            dt_bias,
                            ssm_norm,
                            ssm_out,
                            s_state,
                            conv_hist,
                            wy_raw_qkv,
                            wy_k,
                            wy_cum_g,
                            wy_deltas,
                        } => {
                            if qkv_gate.dtype == FqbbDtype::Q4G32 {
                                check_cuda(
                                    unsafe {
                                        qwen4_gpu_qkv_gate_split_q4g32_b(
                                            qkv_gate.data.as_ptr(),
                                            qkv_gate.scales_f16.as_ptr(),
                                            batch_i32,
                                            scr.xi8_2k.as_ptr(),
                                            scr.xsc_2k_g32.as_ptr(),
                                            scr.xsum_2k_g32.as_ptr(),
                                            wy_raw_qkv.as_mut_ptr(),
                                            scr.dn_z_gate.as_mut_ptr(),
                                            st_ptr,
                                        )
                                    },
                                    "dn_qkv_z_split",
                                )?;
                            } else {
                                gemv_mat_rows(
                                    qkv_gate,
                                    0,
                                    8192,
                                    batch_i32,
                                    false,
                                    wy_raw_qkv.as_mut_ptr(),
                                    scr,
                                    Q4_ACT_NONE,
                                    st_ptr,
                                    "dn_qkv_proj",
                                )?;
                                gemv_mat_rows(
                                    qkv_gate,
                                    8192,
                                    4096,
                                    batch_i32,
                                    false,
                                    scr.dn_z_gate.as_mut_ptr(),
                                    scr,
                                    Q4_ACT_NONE,
                                    st_ptr,
                                    "dn_z_proj",
                                )?;
                            }
                            check_cuda(
                                unsafe {
                                    qwen4_gpu_beta_alpha_f32_b(
                                        beta_alpha.as_ptr(),
                                        scr.h_in.as_ptr(),
                                        batch_i32,
                                        scr.dn_beta.as_mut_ptr(),
                                        scr.dn_alpha.as_mut_ptr(),
                                        st_ptr,
                                    )
                                },
                                "dn_beta_alpha",
                            )?;
                            check_cuda(
                                unsafe {
                                    qwen4_gpu_deltanet_wy_b4(
                                        wy_raw_qkv.as_ptr(),
                                        scr.dn_alpha.as_ptr(),
                                        scr.dn_beta.as_ptr(),
                                        scr.dn_z_gate.as_ptr(),
                                        conv1d.as_ptr(),
                                        ssm_a.as_ptr(),
                                        dt_bias.as_ptr(),
                                        ssm_norm.as_ptr(),
                                        rms_eps,
                                        batch_i32,
                                        accept_count,
                                        GDN_FLAGS,
                                        s_state.as_mut_ptr(),
                                        conv_hist.as_mut_ptr(),
                                        scr.dn_qkv_scr.as_mut_ptr(),
                                        wy_k.as_mut_ptr(),
                                        wy_cum_g.as_mut_ptr(),
                                        wy_deltas.as_mut_ptr(),
                                        scr.dn_y.as_mut_ptr(),
                                        st_ptr,
                                    )
                                },
                                "dn_wy_b4",
                            )?;
                            quant_x_4k(
                                scr.dn_y.as_ptr(),
                                batch_i32,
                                ssm_out.is_g32(),
                                scr,
                                st_ptr,
                                "dn_o_quant",
                            )?;
                            gemv_mat_rows(
                                ssm_out,
                                0,
                                ssm_out.rows,
                                batch_i32,
                                true,
                                scr.h_out.as_mut_ptr(),
                                scr,
                                Q4_ACT_NONE,
                                st_ptr,
                                "dn_out",
                            )?;
                        }
                        GpuLayerAttn::Qsa {
                            q_proj,
                            k_proj,
                            v_proj,
                            q_norm,
                            k_norm,
                            o_proj,
                            k_cache,
                            v_cache,
                        } => {
                            gemv_mat_rows(
                                q_proj,
                                0,
                                q_proj.rows,
                                batch_i32,
                                false,
                                scr.q_full.as_mut_ptr(),
                                scr,
                                Q4_ACT_NONE,
                                st_ptr,
                                "qsa_q",
                            )?;
                            gemv_mat_rows(
                                k_proj,
                                0,
                                k_proj.rows,
                                batch_i32,
                                false,
                                scr.k_new.as_mut_ptr(),
                                scr,
                                Q4_ACT_NONE,
                                st_ptr,
                                "qsa_k",
                            )?;
                            gemv_mat_rows(
                                v_proj,
                                0,
                                v_proj.rows,
                                batch_i32,
                                false,
                                scr.v_new.as_mut_ptr(),
                                scr,
                                Q4_ACT_NONE,
                                st_ptr,
                                "qsa_v",
                            )?;
                            let (dp, ds) = if use_dev_pos {
                                (scr.d_pos.as_ptr(), scr.d_seq_len.as_ptr())
                            } else {
                                (ptr::null(), ptr::null())
                            };
                            check_cuda(
                                unsafe {
                                    qwen4_gpu_qsa_decode_quant(
                                        scr.q_full.as_ptr(),
                                        ptr::null(),
                                        scr.k_new.as_ptr(),
                                        scr.v_new.as_ptr(),
                                        q_norm.as_ptr(),
                                        k_norm.as_ptr(),
                                        k_cache.as_mut_ptr() as *mut c_void,
                                        v_cache.as_mut_ptr() as *mut c_void,
                                        kv_k_fmt,
                                        kv_v_fmt,
                                        0,
                                        ptr::null(),
                                        dp,
                                        ds,
                                        start_pos as i32,
                                        (start_pos + batch) as i32,
                                        0,
                                        batch_i32,
                                        rope_dim,
                                        rope_theta,
                                        rms_eps,
                                        QSA_GATE_INTERLEAVED,
                                        scr.qsa_o.as_mut_ptr(),
                                        st_ptr,
                                    )
                                },
                                "qsa_decode_quant",
                            )?;
                            quant_x_4k(
                                scr.qsa_o.as_ptr(),
                                batch_i32,
                                o_proj.is_g32(),
                                scr,
                                st_ptr,
                                "qsa_o_quant",
                            )?;
                            gemv_mat_rows(
                                o_proj,
                                0,
                                o_proj.rows,
                                batch_i32,
                                true,
                                scr.h_out.as_mut_ptr(),
                                scr,
                                Q4_ACT_NONE,
                                st_ptr,
                                "qsa_o",
                            )?;
                        }
                    }
                    check_cuda(
                        unsafe {
                            qwen4_gpu_hc_post(
                                scr.x4.as_ptr(),
                                scr.h_out.as_ptr(),
                                scr.inject.as_ptr(),
                                batch_i32,
                                scr.x4.as_mut_ptr(),
                                st_ptr,
                            )
                        },
                        "hc_attn_post",
                    )?;
                    hc_pre_dispatch(
                        hc_ffn,
                        scr.x4.as_ptr(),
                        batch_i32,
                        rms_eps,
                        scr.hc_scr.as_mut_ptr() as *mut c_void,
                        scr.h_in.as_mut_ptr(),
                        scr.inject.as_mut_ptr(),
                        st_ptr,
                        "hc_ffn_pre",
                    )?;
                    check_cuda(
                        unsafe {
                            qwen4_gpu_router_top8_256_bf16(
                                router_w_bf16.as_ptr(),
                                ptr::null(),
                                scr.h_in.as_ptr(),
                                batch_i32,
                                ROUTER_MODE_SOFTMAX,
                                1,
                                routed_scale,
                                scr.r_scr.as_mut_ptr(),
                                scr.top8_ids.as_mut_ptr(),
                                scr.top8_wts.as_mut_ptr(),
                                st_ptr,
                            )
                        },
                        "router_top8_bf16",
                    )?;
                    check_cuda(
                        unsafe {
                            qwen4_gpu_wht_quant_2048(
                                scr.h_in.as_ptr(),
                                signs_in.as_ptr(),
                                batch_i32,
                                scr.moe_xi8.as_mut_ptr(),
                                scr.moe_xsc.as_mut_ptr(),
                                st_ptr,
                            )
                        },
                        "wht_quant",
                    )
                };

                if let (true, Some(slot)) = (use_graph, pre_slot) {
                    if is_qsa && !self.qsa_splitk_warmed[splitk_cls] {
                        // One-time eager launch outside capture sets Split-K shared-memory carveout cleanly!
                        run_pre_moe(s, true, attn, scr)?;
                        self.qsa_splitk_warmed[splitk_cls] = true;
                    } else {
                        if pre_moe_graphs[slot].is_none() {
                            let g = CudaGraph::capture(&self.stream, |st| {
                                run_pre_moe(st.as_ptr(), true, attn, scr)
                            })?;
                            pre_moe_graphs[slot] = Some(g);
                        }
                        pre_moe_graphs[slot].as_ref().unwrap().launch(&self.stream)?;
                    }
                } else {
                    run_pre_moe(s, false, attn, scr)?;
                }

                // Signal copy_stream immediately after router + wht_quant — NEVER stall compute stream!
                self.ev_moe_ready.record(&self.stream)?;

                // Immediately enqueue shared_expert + GPU hot-VRAM MoE on compute stream (0 idle bubble!)
                // Captured lazily into 1 CUDA Graph per `(layer, batch)` -> ~6 kernels in 1 launch!
                let run_hot_moe = |st_ptr: *mut c_void, scr: &mut GpuLiveScratch| -> Result<(), String> {
                    quant_x_2k(
                        scr.h_in.as_ptr(),
                        batch_i32,
                        sh_gate.is_g32(),
                        scr,
                        st_ptr,
                        "quant_ffn_in",
                    )?;
                    shared_expert_dispatch(
                        sh_gate,
                        sh_up,
                        sh_down,
                        sh_gate_w,
                        batch_i32,
                        scr,
                        0,
                        st_ptr,
                        "shared_expert",
                    )?;
                    check_cuda(
                        unsafe {
                            qwen4_gpu_moe_fast_b(
                                scr.top8_ids.as_ptr(),
                                scr.top8_wts.as_ptr(),
                                d_q4_ptrs.as_ptr() as *const *const u8,
                                d_b2_ptrs.as_ptr() as *const *const u8,
                                d_l1_ptrs.as_ptr() as *const *const u8,
                                scr.moe_xi8.as_ptr(),
                                scr.moe_xsc.as_ptr(),
                                keep_k_i32,
                                batch_i32,
                                scr.moe_fast_scr.as_mut_ptr() as *mut c_void,
                                scr.moe_y_rot.as_mut_ptr(),
                                scr.cold_mask.as_mut_ptr(),
                                st_ptr,
                            )
                        },
                        "moe_fast",
                    )
                };
                if use_graph {
                    let hslot = batch - 1;
                    if hot_moe_graphs[hslot].is_none() {
                        let g = CudaGraph::capture(&self.stream, |st| {
                            run_hot_moe(st.as_ptr(), scr)
                        })?;
                        hot_moe_graphs[hslot] = Some(g);
                    }
                    hot_moe_graphs[hslot].as_ref().unwrap().launch(&self.stream)?;
                } else {
                    run_hot_moe(s, scr)?;
                }
                let layer = &mut self.layers[l];

                // 1d. Pinned D2H on dedicated copy_stream (runs concurrently with shared_expert + moe_fast!)
                let t_d2h0 = if prof { Some(Instant::now()) } else { None };
                self.copy_stream.wait_event(&self.ev_moe_ready)?;
                self.scr
                    .top8_ids
                    .copy_to_host_async(&mut self.host.top8_ids[..batch * 8], &self.copy_stream)?;
                self.scr
                    .top8_wts
                    .copy_to_host_async(&mut self.host.top8_wts[..batch * 8], &self.copy_stream)?;
                self.scr
                    .moe_xi8
                    .copy_to_host_async(&mut self.host.moe_xi8[..batch * 512], &self.copy_stream)?;
                self.scr
                    .moe_xsc
                    .copy_to_host_async(&mut self.host.moe_xsc[..batch], &self.copy_stream)?;
                self.copy_stream.synchronize()?;
                if let Some(t0) = t_d2h0 {
                    self.prof_wait_d2h_us += t0.elapsed().as_micros() as u64;
                }

                // Concurrently on CPU: inspect `in_vram[l]`, update LRU timestamps, deduplicate cold experts!
                if decay_streaks {
                    for st in &mut layer.cold_miss_streak {
                        *st >>= 1;
                    }
                }
                cold_list.clear();
                let mut best_promote: Option<(usize, u16)> = None;
                let vram_flags = &self.in_vram[l];
                for t in 0..batch {
                    for k in 0..8 {
                        let eid = self.host.top8_ids[t * 8 + k];
                        if eid < 0 || eid >= QWEN4_NUM_EXPERTS as i32 {
                            continue;
                        }
                        let e = eid as usize;
                        self.expert_counts[l][e] += 1;
                        total_slots += 1;
                        if vram_flags[e] {
                            vram_hits += 1;
                            let q3s = layer.expert_q3_slot[e];
                            if q3s >= 0 {
                                layer.q3_slot_last_step[q3s as usize] = cur_step;
                            }
                        } else {
                            let streak = layer.cold_miss_streak[e].saturating_add(1);
                            layer.cold_miss_streak[e] = streak;
                            if streak >= 4 {
                                match best_promote {
                                    None => best_promote = Some((e, streak)),
                                    Some((_, best_s)) if streak > best_s => {
                                        best_promote = Some((e, streak));
                                    }
                                    _ => {}
                                }
                            }
                            let w = self.host.top8_wts[t * 8 + k];
                            if let Some(entry) = cold_list.iter_mut().find(|x| x.0 == e) {
                                entry.1 |= 1u8 << t;
                                entry.2[t] += w;
                            } else {
                                let mut wts = [0.0f32; Q4_MAX_BATCH];
                                wts[t] = w;
                                cold_list.push((e, 1u8 << t, wts));
                            }
                        }
                    }
                }

                if !cold_list.is_empty() {
                    let t_c0 = if prof { Some(Instant::now()) } else { None };
                    // Direct memcpy of little-endian i8x4 packed words into canonical i8 input buffer!
                    for t in 0..batch {
                        let src_ptr = self.host.moe_xi8[t * 512..].as_ptr() as *const i8;
                        let dst_ptr = self.host.canon_i8[t].as_mut_ptr();
                        unsafe {
                            ptr::copy_nonoverlapping(src_ptr, dst_ptr, Q4_HIDDEN);
                        }
                    }
                    self.host
                        .cpu_xq
                        .update_p23_only_from_canonical_i8(&self.host.canon_i8[..batch], &self.host.moe_xsc[..batch]);

                    let fqe = &self.fqe_layers[l];
                    let mut views_arr: [std::mem::MaybeUninit<(
                        Qwen4ColdExpertView<'_>,
                        u8,
                        [f32; Q4_MAX_BATCH],
                    )>; 32] = unsafe { std::mem::MaybeUninit::uninit().assume_init() };
                    let n_views = cold_list.len().min(32);
                    for (vi, &(e, mask, wts)) in cold_list[..n_views].iter().enumerate() {
                        views_arr[vi].write((
                            Qwen4ColdExpertView::Q3(fqe.expert_base2(e), fqe.expert_lsb1(e)),
                            mask,
                            wts,
                        ));
                    }
                    let views: &[(Qwen4ColdExpertView<'_>, u8, [f32; Q4_MAX_BATCH])] = unsafe {
                        std::slice::from_raw_parts(views_arr.as_ptr() as *const _, n_views)
                    };

                    let y_slice = &mut self.host.cold_y_rot[..batch * QWEN4_HIDDEN];
                    y_slice.fill(0.0);
                    run_qwen4_cold_experts_masked_add_with_scratch(
                        &self.cpu_pool,
                        &mut self.host.cpu_scratch,
                        views,
                        &self.host.cpu_xq,
                        self.config.keep_k,
                        self.config.cpu_threads,
                        None,
                        y_slice,
                    );

                    // Pinned H2D on copy_stream overlapped with GPU moe_fast tail -> GPU-side event wait!
                    self.scr
                        .cold_y_rot
                        .copy_from_host_async(y_slice, &self.copy_stream)?;
                    self.ev_cold_ready.record(&self.copy_stream)?;
                    self.stream.wait_event(&self.ev_cold_ready)?;
                    if let Some(t0) = t_c0 {
                        self.prof_cpu_cold_us += t0.elapsed().as_micros() as u64;
                        self.prof_cold_unique += cold_list.len() as u64;
                        self.prof_cold_layers += 1;
                    }
                    check_cuda(
                        unsafe {
                            qwen4_gpu_inv_wht_add_2048(
                                self.scr.moe_y_rot.as_ptr(),
                                layer.signs_out.as_ptr(),
                                self.scr.sh_out.as_ptr(),
                                self.scr.cold_y_rot.as_ptr(),
                                1, // cold_y_rot is in WHT-rotated space!
                                batch_i32,
                                self.scr.h_out.as_mut_ptr(),
                                s,
                            )
                        },
                        "inv_wht_add_cold",
                    )?;
                } else {
                    check_cuda(
                        unsafe {
                            qwen4_gpu_inv_wht_add_2048(
                                self.scr.moe_y_rot.as_ptr(),
                                layer.signs_out.as_ptr(),
                                self.scr.sh_out.as_ptr(),
                                ptr::null(),
                                0,
                                batch_i32,
                                self.scr.h_out.as_mut_ptr(),
                                s,
                            )
                        },
                        "inv_wht_add_hot",
                    )?;
                }

                // 1e. HC FFN Post-Combine
                check_cuda(
                    unsafe {
                        qwen4_gpu_hc_post(
                            self.scr.x4.as_ptr(),
                            self.scr.h_out.as_ptr(),
                            self.scr.inject.as_ptr(),
                            batch_i32,
                            self.scr.x4.as_mut_ptr(),
                            s,
                        )
                    },
                    "hc_ffn_post",
                )?;

                // 1f. Zero-Stall Online Dynamic Q3 VRAM Expert Promotion (max 1/step -> zero mid-step stall!)
                if let Some((new_e, _)) = best_promote {
                    if swaps_this_step < 1 && !layer.q3_slot_expert.is_empty() {
                        // Find LRU Q3 slot idle for >= 24 steps (prevents VRAM thrashing!)
                        let mut v_slot = 0usize;
                        let mut min_step = u64::MAX;
                        for (slot, &ls) in layer.q3_slot_last_step.iter().enumerate() {
                            if ls < min_step {
                                min_step = ls;
                                v_slot = slot;
                            }
                        }
                        if cur_step.saturating_sub(min_step) >= 24 {
                            let t_s0 = if prof { Some(Instant::now()) } else { None };
                            // Ensure layer l's moe_fast_b finishes before swap_stream overwrites v_slot!
                            self.ev_swap_ready.record(&self.stream)?;
                            if self.swap_pending {
                                self.ev_swap_done.synchronize()?;
                                self.swap_pending = false;
                            }
                            let old_e = layer.q3_slot_expert[v_slot];
                            self.in_vram[l][old_e] = false;
                            self.in_vram[l][new_e] = true;
                            layer.expert_q3_slot[old_e] = -1;
                            layer.expert_q3_slot[new_e] = v_slot as i16;
                            layer.q3_slot_expert[v_slot] = new_e;
                            layer.q3_slot_last_step[v_slot] = cur_step;
                            layer.cold_miss_streak[new_e] = 0;
                            layer.h_b2_ptrs[old_e] = 0;
                            layer.h_l1_ptrs[old_e] = 0;
                            layer.h_b2_ptrs[new_e] = layer.vram_b2_base + v_slot * FQE_B2_STRIDE;
                            layer.h_l1_ptrs[new_e] = layer.vram_l1_base + v_slot * FQE_L1_STRIDE;

                            let fqe = &self.fqe_layers[l];
                            self.host.swap_b2.copy_from_slice(fqe.expert_base2(new_e));
                            self.host.swap_l1.copy_from_slice(fqe.expert_lsb1(new_e));
                            self.host.swap_b2_ptrs.copy_from_slice(&layer.h_b2_ptrs);
                            self.host.swap_l1_ptrs.copy_from_slice(&layer.h_l1_ptrs);

                            self.swap_stream.wait_event(&self.ev_swap_ready)?;
                            layer.vram_b2_slab.copy_from_host_at_offset_async(
                                v_slot * FQE_B2_STRIDE,
                                &self.host.swap_b2,
                                &self.swap_stream,
                            )?;
                            layer.vram_l1_slab.copy_from_host_at_offset_async(
                                v_slot * FQE_L1_STRIDE,
                                &self.host.swap_l1,
                                &self.swap_stream,
                            )?;
                            layer
                                .d_b2_ptrs
                                .copy_from_host_async(&self.host.swap_b2_ptrs, &self.swap_stream)?;
                            layer
                                .d_l1_ptrs
                                .copy_from_host_async(&self.host.swap_l1_ptrs, &self.swap_stream)?;
                            self.ev_swap_done.record(&self.swap_stream)?;
                            self.swap_pending = true;
                            swaps_this_step += 1;
                            self.total_dynamic_swaps += 1;
                            if let Some(t0) = t_s0 {
                                self.prof_swap_us += t0.elapsed().as_micros() as u64;
                                self.prof_swaps += 1;
                            }
                        }
                    }
                }
            }

            // Step 2: Save trunk `h_nextn` RIGHT AFTER Layer 39, BEFORE `output_hc` (`qwen4exp.cpp` line 573!)
            self.scr
                .h_nextn_batch
                .copy_from_device_async(&self.scr.x4, batch * 8192, &self.stream)?;

            // Step 3: Optional final `output_hc` + `lm_head_full` (`248,320`)
            let t_lm0 = if prof && logits_mode != LogitsMode::None {
                Some(Instant::now())
            } else {
                None
            };
            match logits_mode {
                LogitsMode::None => {}
                LogitsMode::LastOnly => {
                    let last_x4 = unsafe { self.scr.x4.as_ptr().add((batch - 1) * 8192) };
                    hc_pre_dispatch(
                        &self.out_hc,
                        last_x4,
                        1,
                        self.rms_eps,
                        self.scr.hc_scr.as_mut_ptr() as *mut c_void,
                        self.scr.h_in.as_mut_ptr(),
                        ptr::null_mut(),
                        s,
                        "out_hc_last",
                    )?;
                    quant_x_2k(
                        self.scr.h_in.as_ptr(),
                        1,
                        self.lm_head_full.is_g32(),
                        &mut self.scr,
                        s,
                        "quant_lm_head_last",
                    )?;
                    gemv_mat_rows(
                        &self.lm_head_full,
                        0,
                        self.lm_head_full.rows,
                        1,
                        false,
                        self.scr.logits_full.as_mut_ptr(),
                        &self.scr,
                        Q4_ACT_NONE,
                        s,
                        "lm_head_248k_last",
                    )?;
                }
                LogitsMode::All => {
                    hc_pre_dispatch(
                        &self.out_hc,
                        self.scr.x4.as_ptr(),
                        batch_i32,
                        self.rms_eps,
                        self.scr.hc_scr.as_mut_ptr() as *mut c_void,
                        self.scr.h_in.as_mut_ptr(),
                        ptr::null_mut(),
                        s,
                        "out_hc_all",
                    )?;
                    quant_x_2k(
                        self.scr.h_in.as_ptr(),
                        batch_i32,
                        self.lm_head_full.is_g32(),
                        &mut self.scr,
                        s,
                        "quant_lm_head_all",
                    )?;
                    gemv_mat_rows(
                        &self.lm_head_full,
                        0,
                        self.lm_head_full.rows,
                        batch_i32,
                        false,
                        self.scr.logits_full.as_mut_ptr(),
                        &self.scr,
                        Q4_ACT_NONE,
                        s,
                        "lm_head_248k_all",
                    )?;
                }
            }

            if let Some(t0) = t_lm0 {
                self.stream.synchronize()?;
                self.prof_lm_head_us += t0.elapsed().as_micros() as u64;
            }

            Ok((vram_hits, total_slots))
        }

        /// Copy slot `slot_idx` (`0..batch`) of `h_nextn_batch` into `h_nextn_last`.
        fn save_h_nextn_slot(&mut self, slot_idx: usize) -> Result<(), String> {
            check_cuda(
                unsafe {
                    qwen4_gpu_memcpy_d2d_async(
                        self.scr.h_nextn_last.as_mut_ptr() as *mut c_void,
                        self.scr.h_nextn_batch.as_ptr().add(slot_idx * 8192) as *const c_void,
                        8192 * std::mem::size_of::<f32>(),
                        self.stream.as_ptr(),
                    )
                },
                "save_h_nextn_slot",
            )
        }

        /// Commit `commit_count` (`0..=4`) deferred steps across all 30 DeltaNet layers + Layer 1 PLE.
        /// Uses a lazily-captured CUDA Graph (`commit_graphs[0..4]`) to collapse all 31 kernels into 1 launch!
        fn commit_speculative(&mut self, commit_count: i32) -> Result<(), String> {
            if commit_count <= 0 {
                return Ok(());
            }
            let layers = &mut self.layers;
            let ple = &mut self.ple;
            let enqueue_commit = |st_ptr: *mut c_void,
                                  layers: &mut [GpuQwen4Layer],
                                  ple: &mut Option<GpuPleBlock>|
             -> Result<(), String> {
                for layer in layers.iter_mut() {
                    if let GpuLayerAttn::DeltaNet {
                        s_state,
                        conv_hist,
                        wy_raw_qkv,
                        wy_k,
                        wy_cum_g,
                        wy_deltas,
                        ..
                    } = &mut layer.attn
                    {
                        check_cuda(
                            unsafe {
                                qwen4_gpu_deltanet_wy_commit(
                                    wy_raw_qkv.as_ptr(),
                                    wy_k.as_ptr(),
                                    wy_cum_g.as_ptr(),
                                    wy_deltas.as_ptr(),
                                    commit_count,
                                    GDN_FLAGS,
                                    s_state.as_mut_ptr(),
                                    conv_hist.as_mut_ptr(),
                                    st_ptr,
                                )
                            },
                            "dn_wy_commit",
                        )?;
                    }
                }
                if let Some(ref mut p) = ple {
                    check_cuda(
                        unsafe {
                            qwen4_gpu_ple_commit_hist(
                                p.norm_out.as_ptr(),
                                commit_count,
                                p.conv_hist.as_mut_ptr(),
                                st_ptr,
                            )
                        },
                        "ple_commit_hist",
                    )?;
                }
                Ok(())
            };

            if self.use_cuda_graphs && (1..=4).contains(&commit_count) {
                let slot = (commit_count - 1) as usize;
                if self.commit_graphs[slot].is_none() {
                    let g = CudaGraph::capture(&self.stream, |st| {
                        enqueue_commit(st.as_ptr(), layers, ple)
                    })?;
                    self.commit_graphs[slot] = Some(g);
                }
                self.commit_graphs[slot].as_ref().unwrap().launch(&self.stream)
            } else {
                enqueue_commit(self.stream.as_ptr(), layers, ple)
            }
        }

        /// Execute Layer 40 Native MTP (`eh_proj -> QSA -> 100% GPU MoE -> optional nextn.hc_head + lm_head_short`)
        /// on `tokens[0..batch]` (`1..=4`) with device hidden states `d_h_x4` (`[batch, 8192]`) at `mtp_start_pos`.
        /// Leaves the updated MTP hidden states `[batch, 8192]` in `mtp.mtp_x4`.
        fn run_mtp_forward_raw(
            &mut self,
            tokens: &[u32],
            d_h_x4: *const f32,
            mtp_start_pos: usize,
            need_short_logits: bool,
        ) -> Result<(), String> {
            let batch = tokens.len();
            if batch == 0 || batch > Q4_MAX_BATCH {
                return Err(format!("MTP batch {batch} must be in 1..=4"));
            }
            if mtp_start_pos + batch > self.config.max_ctx {
                return Err(format!(
                    "MTP pos {} exceeds max_ctx {}",
                    mtp_start_pos + batch,
                    self.config.max_ctx
                ));
            }
            let batch_i32 = batch as i32;
            let s = self.stream.as_ptr();
            let use_graph = self.use_cuda_graphs;
            if use_graph {
                for i in 0..batch {
                    self.host.h_pos[i] = (mtp_start_pos + i) as i32;
                }
                self.host.h_seq_len[0] = (mtp_start_pos + batch) as i32;
                self.scr
                    .d_pos
                    .copy_from_host_async(&self.host.h_pos[..batch], &self.stream)?;
                self.scr
                    .d_seq_len
                    .copy_from_host_async(&self.host.h_seq_len[..1], &self.stream)?;
            }

            // Load token embeddings for MTP tokens
            for (i, &tok) in tokens.iter().enumerate() {
                let dst = &mut self.host.tok_embd[i * QWEN4_HIDDEN..(i + 1) * QWEN4_HIDDEN];
                self.gguf
                    .load_tensor_row_f32("token_embd.weight", tok as usize, dst)?;
            }

            let h_src_opt = if d_h_x4 == self.scr.h_nextn_last.as_ptr() {
                Some(0usize)
            } else if d_h_x4 == self.scr.h_nextn_batch.as_ptr() {
                Some(1usize)
            } else {
                None
            };
            let rms_eps = self.rms_eps;
            let rope_dim = self.rope_dim;
            let rope_theta = self.rope_theta;
            let routed_scale = self.routed_scaling_factor;
            let mtp_ring_cap = self.mtp_kv_ring_cap as i32;
            let splitk_cls = usize::from(batch >= 3);

            let mtp = self
                .mtp
                .as_mut()
                .ok_or_else(|| "Layer 40 MTP not loaded".to_string())?;
            let h_src_opt = h_src_opt.or_else(|| {
                if d_h_x4 == mtp.mtp_h_in_buf.as_ptr() {
                    Some(2usize)
                } else {
                    None
                }
            });
            mtp.mtp_tok_embd
                .copy_from_host_async(&self.host.tok_embd[..batch * QWEN4_HIDDEN], &self.stream)?;

            let GpuMtpBlock {
                enorm,
                hnorm,
                eh_proj,
                layer,
                hc_head,
                eh_scr,
                mtp_x4,
                mtp_tok_embd,
                mtp_graphs,
                ..
            } = mtp;
            let scr = &mut self.scr;
            let lm_head_short = &self.lm_head_short;
            let d_shortlist_ids = &self.d_shortlist_ids;
            let lm_head_full = &self.lm_head_full;

            let run_mtp_kernels = |st_ptr: *mut c_void,
                                   use_dev_pos: bool,
                                   layer: &mut GpuQwen4Layer,
                                   eh_scr: &mut CudaBuf<u8>,
                                   mtp_x4: &mut CudaBuf<f32>,
                                   scr: &mut GpuLiveScratch|
             -> Result<(), String> {
                // 1. MTP input fusion: concat(enorm(e), hnorm(h)) -> eh_proj -> mtp_x4
                match eh_proj.dtype {
                    FqbbDtype::Q4Row => check_cuda(
                        unsafe {
                            qwen4_gpu_mtp_eh_proj_b(
                                mtp_tok_embd.as_ptr(),
                                d_h_x4,
                                enorm.as_ptr(),
                                hnorm.as_ptr(),
                                eh_proj.data.as_ptr(),
                                eh_proj.scales_f32.as_ptr(),
                                batch_i32,
                                rms_eps,
                                eh_scr.as_mut_ptr() as *mut c_void,
                                mtp_x4.as_mut_ptr(),
                                st_ptr,
                            )
                        },
                        "mtp_eh_proj_b",
                    )?,
                    FqbbDtype::Q4G32 => check_cuda(
                        unsafe {
                            qwen4_gpu_mtp_eh_proj_q4g32_b(
                                mtp_tok_embd.as_ptr(),
                                d_h_x4,
                                enorm.as_ptr(),
                                hnorm.as_ptr(),
                                eh_proj.data.as_ptr(),
                                eh_proj.scales_f16.as_ptr(),
                                batch_i32,
                                rms_eps,
                                eh_scr.as_mut_ptr() as *mut c_void,
                                mtp_x4.as_mut_ptr(),
                                st_ptr,
                            )
                        },
                        "mtp_eh_proj_q4g32_b",
                    )?,
                    other => {
                        return Err(format!("mtp_eh_proj unsupported dtype {other:?}"));
                    }
                }

                // 2. Layer 40 HC Attn Pre + QSA Q8_0 Ring + HC Attn Post
                hc_pre_dispatch(
                    &layer.hc_attn,
                    mtp_x4.as_ptr(),
                    batch_i32,
                    rms_eps,
                    scr.hc_scr.as_mut_ptr() as *mut c_void,
                    scr.h_in.as_mut_ptr(),
                    scr.inject.as_mut_ptr(),
                    st_ptr,
                    "mtp_hc_attn_pre",
                )?;
                let mtp_attn_g32 = match &layer.attn {
                    GpuLayerAttn::Qsa { q_proj, .. } => q_proj.is_g32(),
                    GpuLayerAttn::DeltaNet { qkv_gate, .. } => qkv_gate.is_g32(),
                };
                quant_x_2k(
                    scr.h_in.as_ptr(),
                    batch_i32,
                    mtp_attn_g32,
                    scr,
                    st_ptr,
                    "mtp_quant_attn_in",
                )?;

                if let GpuLayerAttn::Qsa {
                    q_proj,
                    k_proj,
                    v_proj,
                    q_norm,
                    k_norm,
                    o_proj,
                    k_cache,
                    v_cache,
                } = &mut layer.attn
                {
                    gemv_mat_rows(
                        q_proj,
                        0,
                        q_proj.rows,
                        batch_i32,
                        false,
                        scr.q_full.as_mut_ptr(),
                        scr,
                        Q4_ACT_NONE,
                        st_ptr,
                        "mtp_qsa_q",
                    )?;
                    gemv_mat_rows(
                        k_proj,
                        0,
                        k_proj.rows,
                        batch_i32,
                        false,
                        scr.k_new.as_mut_ptr(),
                        scr,
                        Q4_ACT_NONE,
                        st_ptr,
                        "mtp_qsa_k",
                    )?;
                    gemv_mat_rows(
                        v_proj,
                        0,
                        v_proj.rows,
                        batch_i32,
                        false,
                        scr.v_new.as_mut_ptr(),
                        scr,
                        Q4_ACT_NONE,
                        st_ptr,
                        "mtp_qsa_v",
                    )?;
                    let (dp, ds) = if use_dev_pos {
                        (scr.d_pos.as_ptr(), scr.d_seq_len.as_ptr())
                    } else {
                        (ptr::null(), ptr::null())
                    };
                    check_cuda(
                        unsafe {
                            qwen4_gpu_qsa_decode_quant(
                                scr.q_full.as_ptr(),
                                ptr::null(),
                                scr.k_new.as_ptr(),
                                scr.v_new.as_ptr(),
                                q_norm.as_ptr(),
                                k_norm.as_ptr(),
                                k_cache.as_mut_ptr() as *mut c_void,
                                v_cache.as_mut_ptr() as *mut c_void,
                                QWEN4_KV_FMT_Q8_0,
                                QWEN4_KV_FMT_Q8_0,
                                mtp_ring_cap,
                                ptr::null(),
                                dp,
                                ds,
                                mtp_start_pos as i32,
                                (mtp_start_pos + batch) as i32,
                                0,
                                batch_i32,
                                rope_dim,
                                rope_theta,
                                rms_eps,
                                QSA_GATE_INTERLEAVED,
                                scr.qsa_o.as_mut_ptr(),
                                st_ptr,
                            )
                        },
                        "mtp_qsa_decode_quant",
                    )?;
                    quant_x_4k(
                        scr.qsa_o.as_ptr(),
                        batch_i32,
                        o_proj.is_g32(),
                        scr,
                        st_ptr,
                        "mtp_qsa_o_quant",
                    )?;
                    gemv_mat_rows(
                        o_proj,
                        0,
                        o_proj.rows,
                        batch_i32,
                        true,
                        scr.h_out.as_mut_ptr(),
                        scr,
                        Q4_ACT_NONE,
                        st_ptr,
                        "mtp_qsa_o",
                    )?;
                }

                check_cuda(
                    unsafe {
                        qwen4_gpu_hc_post(
                            mtp_x4.as_ptr(),
                            scr.h_out.as_ptr(),
                            scr.inject.as_ptr(),
                            batch_i32,
                            mtp_x4.as_mut_ptr(),
                            st_ptr,
                        )
                    },
                    "mtp_hc_attn_post",
                )?;

                // 3. Layer 40 HC FFN Pre + Shared Expert + Router + 100% GPU Dense MoE + HC FFN Post
                hc_pre_dispatch(
                    &layer.hc_ffn,
                    mtp_x4.as_ptr(),
                    batch_i32,
                    rms_eps,
                    scr.hc_scr.as_mut_ptr() as *mut c_void,
                    scr.h_in.as_mut_ptr(),
                    scr.inject.as_mut_ptr(),
                    st_ptr,
                    "mtp_hc_ffn_pre",
                )?;
                quant_x_2k(
                    scr.h_in.as_ptr(),
                    batch_i32,
                    layer.sh_gate.is_g32(),
                    scr,
                    st_ptr,
                    "mtp_quant_ffn_in",
                )?;
                shared_expert_dispatch(
                    &layer.sh_gate,
                    &layer.sh_up,
                    &layer.sh_down,
                    &layer.sh_gate_w,
                    batch_i32,
                    scr,
                    0,
                    st_ptr,
                    "mtp_shared",
                )?;
                check_cuda(
                    unsafe {
                        qwen4_gpu_router_top8_256_bf16(
                            layer.router_w_bf16.as_ptr(),
                            ptr::null(),
                            scr.h_in.as_ptr(),
                            batch_i32,
                            ROUTER_MODE_SOFTMAX,
                            1,
                            routed_scale,
                            scr.r_scr.as_mut_ptr(),
                            scr.top8_ids.as_mut_ptr(),
                            scr.top8_wts.as_mut_ptr(),
                            st_ptr,
                        )
                    },
                    "mtp_router_bf16",
                )?;
                check_cuda(
                    unsafe {
                        qwen4_gpu_wht_quant_2048(
                            scr.h_in.as_ptr(),
                            layer.signs_in.as_ptr(),
                            batch_i32,
                            scr.moe_xi8.as_mut_ptr(),
                            scr.moe_xsc.as_mut_ptr(),
                            st_ptr,
                        )
                    },
                    "mtp_wht_quant",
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
                            QWEN4_MOE_INTER as i32,
                            batch_i32,
                            scr.moe_fast_scr.as_mut_ptr() as *mut c_void,
                            scr.moe_y_rot.as_mut_ptr(),
                            ptr::null_mut(),
                            st_ptr,
                        )
                    },
                    "mtp_moe_fast",
                )?;
                check_cuda(
                    unsafe {
                        qwen4_gpu_inv_wht_add_2048(
                            scr.moe_y_rot.as_ptr(),
                            layer.signs_out.as_ptr(),
                            scr.sh_out.as_ptr(),
                            ptr::null(),
                            0,
                            batch_i32,
                            scr.h_out.as_mut_ptr(),
                            st_ptr,
                        )
                    },
                    "mtp_inv_wht_add",
                )?;
                check_cuda(
                    unsafe {
                        qwen4_gpu_hc_post(
                            mtp_x4.as_ptr(),
                            scr.h_out.as_ptr(),
                            scr.inject.as_ptr(),
                            batch_i32,
                            mtp_x4.as_mut_ptr(),
                            st_ptr,
                        )
                    },
                    "mtp_hc_ffn_post",
                )?;

                // 4. Optional `nextn.hc_head` + `lm_head_short` (or full 248k `lm_head_full`)
                if need_short_logits {
                    let last_x4_ptr = unsafe { mtp_x4.as_ptr().add((batch - 1) * 8192) };
                    hc_pre_dispatch(
                        hc_head,
                        last_x4_ptr,
                        1,
                        rms_eps,
                        scr.hc_scr.as_mut_ptr() as *mut c_void,
                        scr.h_in.as_mut_ptr(),
                        ptr::null_mut(),
                        st_ptr,
                        "mtp_hc_head",
                    )?;
                    let head_mat = lm_head_short.as_ref().unwrap_or(lm_head_full);
                    quant_x_2k(
                        scr.h_in.as_ptr(),
                        1,
                        head_mat.is_g32(),
                        scr,
                        st_ptr,
                        "mtp_quant_lm_short",
                    )?;
                    if let Some(ref d_ids) = d_shortlist_ids {
                        check_cuda(
                            unsafe {
                                qwen4_gpu_q4g32_gemv_indexed_b1(
                                    lm_head_full.data.as_ptr(),
                                    lm_head_full.scales_f16.as_ptr(),
                                    d_ids.as_ptr(),
                                    d_ids.len() as i32,
                                    scr.xi8_2k.as_ptr(),
                                    scr.xsc_2k_g32.as_ptr(),
                                    scr.xsum_2k_g32.as_ptr(),
                                    scr.logits_short.as_mut_ptr(),
                                    st_ptr,
                                )
                            },
                            "mtp_lm_short_indexed",
                        )?;
                    } else if let Some(ref lm_short) = lm_head_short {
                        gemv_mat_rows(
                            lm_short,
                            0,
                            lm_short.rows,
                            1,
                            false,
                            scr.logits_short.as_mut_ptr(),
                            scr,
                            Q4_ACT_NONE,
                            st_ptr,
                            "mtp_lm_short",
                        )?;
                    } else {
                        gemv_mat_rows(
                            lm_head_full,
                            0,
                            lm_head_full.rows,
                            1,
                            false,
                            scr.logits_full.as_mut_ptr(),
                            scr,
                            Q4_ACT_NONE,
                            st_ptr,
                            "mtp_lm_full",
                        )?;
                    }
                }
                Ok(())
            };

            if let (true, Some(h_idx)) = (use_graph, h_src_opt) {
                if !self.mtp_splitk_warmed[splitk_cls] {
                    run_mtp_kernels(s, true, layer, eh_scr, mtp_x4, scr)?;
                    self.mtp_splitk_warmed[splitk_cls] = true;
                } else {
                    let g_idx = h_idx * 4 + (batch - 1);
                    let l_idx = usize::from(need_short_logits);
                    if mtp_graphs[g_idx][l_idx].is_none() {
                        let g = CudaGraph::capture(&self.stream, |st| {
                            run_mtp_kernels(st.as_ptr(), true, layer, eh_scr, mtp_x4, scr)
                        })?;
                        mtp_graphs[g_idx][l_idx] = Some(g);
                    }
                    mtp_graphs[g_idx][l_idx]
                        .as_ref()
                        .unwrap()
                        .launch(&self.stream)?;
                }
            } else {
                run_mtp_kernels(s, false, layer, eh_scr, mtp_x4, scr)?;
            }

            Ok(())
        }

        /// Warm Layer 40 MTP KV cache in a single batched call for a just-prefilled trunk chunk
        /// `chunk` (`1..=4` tokens) at `chunk_start_pos`.
        /// Requires `self.scr.h_nextn_batch[0..chunk.len()]` to hold the trunk hidden states for `chunk`,
        /// and (when `chunk_start_pos > 0`) `self.scr.h_nextn_last` to hold `h_trunk[chunk_start_pos - 1]`.
        fn warm_mtp_for_prefill_chunk(
            &mut self,
            chunk: &[u32],
            chunk_start_pos: usize,
        ) -> Result<(), String> {
            let c = chunk.len();
            if self.mtp.is_none() || c == 0 {
                return Ok(());
            }
            if chunk_start_pos == 0 {
                if c > 1 {
                    let h_ptr = self.scr.h_nextn_batch.as_ptr();
                    self.run_mtp_forward_raw(&chunk[1..c], h_ptr, 0, false)?;
                    self.mtp_kv_len = c - 1;
                } else {
                    self.mtp_kv_len = 0;
                }
            } else {
                // Assemble `[h_prev_tail, h_chunk[0..c-1]]` inside `mtp.mtp_h_in_buf` via tiny D2D copies!
                let dst_base = self.mtp.as_mut().unwrap().mtp_h_in_buf.as_mut_ptr();
                let s = self.stream.as_ptr();
                check_cuda(
                    unsafe {
                        qwen4_gpu_memcpy_d2d_async(
                            dst_base as *mut c_void,
                            self.scr.h_nextn_last.as_ptr() as *const c_void,
                            8192 * std::mem::size_of::<f32>(),
                            s,
                        )
                    },
                    "mtp_warm_h0",
                )?;
                if c > 1 {
                    check_cuda(
                        unsafe {
                            qwen4_gpu_memcpy_d2d_async(
                                dst_base.add(8192) as *mut c_void,
                                self.scr.h_nextn_batch.as_ptr() as *const c_void,
                                (c - 1) * 8192 * std::mem::size_of::<f32>(),
                                s,
                            )
                        },
                        "mtp_warm_h_rest",
                    )?;
                }
                let h_ptr = self.mtp.as_ref().unwrap().mtp_h_in_buf.as_ptr();
                self.run_mtp_forward_raw(chunk, h_ptr, chunk_start_pos - 1, false)?;
                self.mtp_kv_len = chunk_start_pos - 1 + c;
            }
            Ok(())
        }

        /// GPU argmax helper (`batch = 1..=4`): runs `qwen4_gpu_argmax_f32` and copies only `batch * 4` bytes D2H!
        fn gpu_argmax_logits(&mut self, use_short: bool, batch: usize) -> Result<[u32; 4], String> {
            let (d_logits, vocab) = if use_short {
                (self.scr.logits_short.as_ptr(), self.short16k_ids.len() as i32)
            } else {
                (self.scr.logits_full.as_ptr(), self.vocab_size as i32)
            };
            check_cuda(
                unsafe {
                    qwen4_gpu_argmax_f32(
                        d_logits,
                        vocab,
                        batch as i32,
                        self.scr.argmax_ids.as_mut_ptr(),
                        self.stream.as_ptr(),
                    )
                },
                "gpu_argmax_f32",
            )?;
            self.scr
                .argmax_ids
                .copy_to_host_async(&mut self.host.argmax_ids[..batch], &self.stream)?;
            self.stream.synchronize()?;
            let mut out = [0u32; 4];
            for i in 0..batch {
                out[i] = self.host.argmax_ids[i].max(0) as u32;
            }
            Ok(out)
        }

        /// GPU argmax + exact softmax confidence `p(argmax)` helper (`batch = 1..=4`):
        /// single-pass kernel over `[batch, vocab]` returning `(ids, probs)` for adaptive MTP gating.
        fn gpu_argmax_conf_logits(
            &mut self,
            use_short: bool,
            batch: usize,
        ) -> Result<([u32; 4], [f32; 4]), String> {
            let (d_logits, vocab) = if use_short {
                (self.scr.logits_short.as_ptr(), self.short16k_ids.len() as i32)
            } else {
                (self.scr.logits_full.as_ptr(), self.vocab_size as i32)
            };
            check_cuda(
                unsafe {
                    qwen4_gpu_argmax_conf_f32(
                        d_logits,
                        vocab,
                        batch as i32,
                        self.scr.argmax_ids.as_mut_ptr(),
                        self.scr.argmax_probs.as_mut_ptr(),
                        self.stream.as_ptr(),
                    )
                },
                "gpu_argmax_conf_f32",
            )?;
            self.scr
                .argmax_ids
                .copy_to_host_async(&mut self.host.argmax_ids[..batch], &self.stream)?;
            self.scr
                .argmax_probs
                .copy_to_host_async(&mut self.host.argmax_probs[..batch], &self.stream)?;
            self.stream.synchronize()?;
            let mut ids = [0u32; 4];
            let mut probs = [0.0f32; 4];
            for i in 0..batch {
                ids[i] = self.host.argmax_ids[i].max(0) as u32;
                probs[i] = self.host.argmax_probs[i];
            }
            Ok((ids, probs))
        }

        /// Fast exact GPU Top-K (`1 <= k <= 64`) -> sparse sorted `(token_id, prob)` distributions
        /// for `batch = 1..=4`: copies only `batch * k * 8` bytes D2H (`640 B` vs `3.97 MB`!)
        /// and avoids scanning 1M logits on CPU in `--chat` / `--serve` (`temp > 0`)!
        fn gpu_topk_sparse_probs(
            &mut self,
            use_short: bool,
            batch: usize,
            temperature: f32,
            top_k: usize,
            top_p: f32,
        ) -> Result<Vec<Vec<(u32, f32)>>, String> {
            let (d_logits, vocab) = if use_short {
                (self.scr.logits_short.as_ptr(), self.short16k_ids.len())
            } else {
                (self.scr.logits_full.as_ptr(), self.vocab_size)
            };
            let k = top_k.clamp(1, 64).min(vocab);
            check_cuda(
                unsafe {
                    qwen4_gpu_topk_f32(
                        d_logits,
                        vocab as i32,
                        batch as i32,
                        k as i32,
                        self.scr.topk_ids.as_mut_ptr(),
                        self.scr.topk_vals.as_mut_ptr(),
                        self.stream.as_ptr(),
                    )
                },
                "gpu_topk_f32",
            )?;
            let total = batch * k;
            self.scr
                .topk_ids
                .copy_to_host_async(&mut self.host.topk_ids[..total], &self.stream)?;
            self.scr
                .topk_vals
                .copy_to_host_async(&mut self.host.topk_vals[..total], &self.stream)?;
            self.stream.synchronize()?;
            let id_map = if use_short {
                Some(self.short16k_ids.as_slice())
            } else {
                None
            };
            let mut out = Vec::with_capacity(batch);
            for i in 0..batch {
                let lo = i * k;
                let hi = lo + k;
                out.push(sparse_filtered_probs_from_topk(
                    &self.host.topk_ids[lo..hi],
                    &self.host.topk_vals[lo..hi],
                    id_map,
                    temperature,
                    top_p,
                ));
            }
            Ok(out)
        }

        /// Chunked Tensor Core + 4-Slot Double-Buffered PCIe-Streamed Prefill (`qwen4_prefill.cu`).
        /// Processes `tokens[reuse_len..]` in chunks up to `T = 2048`, achieving `1,900–2,340+ tok/s`
        /// on RTX 4060 Laptop while updating all 30 DeltaNet states, 10 quantized QSA KV caches,
        /// Layer 1 PLE conv history, optional Layer 40 MTP 8K ring KV cache (`~1.5 ms/chunk`),
        /// `self.scr.h_nextn_last`, and final token 248k logits!
        fn prefill_chunked(
            &mut self,
            tokens: &[u32],
            reuse_len: usize,
            need_mtp_sync: bool,
        ) -> Result<Option<(usize, usize)>, String> {
            let new_len = tokens.len() - reuse_len;
            if new_len < 16 {
                return Ok(None);
            }
            // Grow elastic QSA KV cache (and release cold Q3 tail if needed) BEFORE sizing PrefillWorkspace!
            self.ensure_kv_capacity(tokens.len())?;
            if self.cublas.is_none() {
                self.cublas = Some(CublasHandle::new()?);
            }
            let (free_bytes, _) = vram_mem_info()?;
            let cold_q2 = self.config.prefill_cold_q2;
            let chunk_cap = PrefillWorkspace::pick_chunk_cap(new_len, free_bytes, cold_q2);
            if chunk_cap < 16 {
                return Ok(None);
            }

            let mut pf = PrefillWorkspace::alloc(chunk_cap, cold_q2, free_bytes)?;
            let mut prompt_counts = [[0u32; QWEN4_NUM_EXPERTS]; TRUNK_LAYERS];
            let mtp_keep_from = tokens.len().saturating_sub(self.mtp_kv_ring_cap);
            if self.swap_pending {
                self.stream.wait_event(&self.ev_swap_done)?;
            }
            let mut prefetch_used_prev = false;
            let mut prefetch_slot_of = [-1i16; QWEN4_NUM_EXPERTS];
            let mut prefetch_ids: Vec<usize> = Vec::with_capacity(pf.prefetch_cap);

            let cublas_ptr = self.cublas.as_ref().unwrap().as_ptr();
            let s = self.stream.as_ptr();
            let cs = self.copy_stream.as_ptr();
            let rms_eps = self.rms_eps;
            let rope_dim = self.rope_dim;
            let rope_theta = self.rope_theta;
            let routed_scale = self.routed_scaling_factor;
            let apply_routed_scale = (routed_scale - 1.0).abs() > 1e-6;
            let cpu_threads = self.config.cpu_threads.max(1);

            let mut total_hits = 0usize;
            let mut total_slots = 0usize;
            let mut cold_seq = 0usize;
            let pf_prof = self.prof_enabled;
            let mut pf_emb_us = 0u64;
            let mut pf_ple_us = 0u64;
            let mut pf_attn_us = 0u64;
            let mut pf_moe_us = 0u64;
            let mut pf_mtp_us = 0u64;
            let mut pf_chunks = 0usize;

            let mut counts = [0usize; QWEN4_NUM_EXPERTS];
            let mut offsets = [0usize; QWEN4_NUM_EXPERTS];
            let mut write_pos = [0usize; QWEN4_NUM_EXPERTS];
            let mut vram_list: Vec<(usize, i32, *const u8, *const u8)> =
                Vec::with_capacity(QWEN4_NUM_EXPERTS);
            let mut cold_list: Vec<usize> = Vec::with_capacity(QWEN4_NUM_EXPERTS);

            let mut cursor = reuse_len;
            while cursor < tokens.len() {
                let end = (cursor + pf.max_t).min(tokens.len());
                let chunk = &tokens[cursor..end];
                let t_len = chunk.len();
                let t_i32 = t_len as i32;
                let is_last = end == tokens.len();
                pf_chunks += 1;
                let t_p0 = if pf_prof { Some(Instant::now()) } else { None };

                // Step 0a: Parallel CPU `token_embd` lookup -> H2D -> `embed_init_x4`
                {
                    let emb_base = pf.h_tok_embd.as_mut_slice().as_mut_ptr() as usize;
                    let nt = cpu_threads.min(t_len).max(1);
                    let gguf_ref = &self.gguf;
                    let err_flag = std::sync::atomic::AtomicBool::new(false);
                    self.cpu_pool.run(nt, &|tid, _| {
                        let mut i = tid;
                        while i < t_len {
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (emb_base as *mut f32).add(i * QWEN4_HIDDEN),
                                    QWEN4_HIDDEN,
                                )
                            };
                            if gguf_ref
                                .load_tensor_row_f32("token_embd.weight", chunk[i] as usize, dst)
                                .is_err()
                            {
                                err_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                return;
                            }
                            i += nt;
                        }
                    });
                    if err_flag.load(std::sync::atomic::Ordering::Relaxed) {
                        return Err("prefill_chunked: failed to load token_embd row".to_string());
                    }
                    let d_tok_embd: *mut f32 = pf.arena_ptr(0);
                    check_cuda(
                        unsafe {
                            qwen4_gpu_memcpy_h2d_async(
                                d_tok_embd as *mut c_void,
                                pf.h_tok_embd.as_ptr() as *const c_void,
                                t_len * QWEN4_HIDDEN * std::mem::size_of::<f32>(),
                                s,
                            )
                        },
                        "pf_tok_embd_h2d",
                    )?;
                    check_cuda(
                        unsafe {
                            qwen4_pf_embed_init_x4(
                                d_tok_embd,
                                t_i32,
                                pf.x4.as_mut_ptr(),
                                s,
                            )
                        },
                        "pf_embed_init_x4",
                    )?;
                }

                // Step 0b: Compute Layer 1 PLE row indices + parallel QD=64 NVMe prefetch BEFORE Layer 0!
                if let Some(ref ple) = self.ple {
                    let ple_view = self.gguf.engram_ple_view()?;
                    let total_rows = t_len * ple.meta.n_heads;
                    ple.meta.compute_rows(
                        &self.token_history,
                        chunk,
                        cursor,
                        &mut pf.ple_rows[..total_rows],
                    );
                    let rows_slice = &pf.ple_rows[..total_rows];
                    let nt = cpu_threads.min(total_rows.div_ceil(64)).max(1);
                    self.cpu_pool.run(nt, &|tid, n_act| {
                        let lo = (tid * total_rows) / n_act;
                        let hi = ((tid + 1) * total_rows) / n_act;
                        ple_view.prefetch_rows(&rows_slice[lo..hi]);
                    });
                }
                if let Some(t0) = t_p0 {
                    self.stream.synchronize()?;
                    pf_emb_us += t0.elapsed().as_micros() as u64;
                }

                // Step 1: Execute all 40 Trunk Layers with Tensor Core GEMMs + 4-slot PCIe MoE!
                for l in 0..TRUNK_LAYERS {
                    // Layer 1 PLE (sub-chunked `<= 512` to stay inside the union arena!)
                    if let Some(ref mut ple) = self.ple {
                        if l == ple.meta.layer_idx {
                            let t_pl0 = if pf_prof {
                                self.stream.synchronize()?;
                                Some(Instant::now())
                            } else {
                                None
                            };
                            let ple_view = self.gguf.engram_ple_view()?;
                            let n_heads = ple.meta.n_heads;
                            let head_dim = ple.meta.head_dim;
                            let total_rows = t_len * n_heads;
                            let rows_slice = &pf.ple_rows[..total_rows];
                            let out_base = pf.h_ple_emb.as_mut_slice().as_mut_ptr() as usize;
                            let apply_scale = (ple.meta.scale - 1.0).abs() > 1e-7;
                            let sc = ple.meta.scale;
                            let nt = cpu_threads.min(total_rows).max(1);
                            self.cpu_pool.run(nt, &|tid, _| {
                                let mut head_buf = [0.0f32; EngramPleView::ROW_ELEMS];
                                let mut idx = tid;
                                while idx < total_rows {
                                    ple_view.lookup_row(rows_slice[idx], &mut head_buf);
                                    let dst = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (out_base as *mut f32).add(idx * head_dim),
                                            head_dim,
                                        )
                                    };
                                    if apply_scale {
                                        for d in 0..EngramPleView::ROW_ELEMS {
                                            dst[d] = head_buf[d] * sc;
                                        }
                                    } else {
                                        dst.copy_from_slice(&head_buf);
                                    }
                                    idx += nt;
                                }
                            });

                            let mut ple_off = 0usize;
                            while ple_off < t_len {
                                let sub_t = (t_len - ple_off).min(PF_PLE_SUB_CHUNK);
                                let mut off = 0usize;
                                let d_ple_emb: *mut f32 = pf.arena_ptr(off);
                                off += align256(sub_t * QWEN4_HIDDEN * 4);
                                let d_emb_bf16: *mut u16 = pf.arena_ptr(off);
                                off += align256(sub_t * QWEN4_HIDDEN * 2);
                                let d_key: *mut f32 = pf.arena_ptr(off);
                                off += align256(sub_t * 8192 * 4);
                                let d_val: *mut f32 = pf.arena_ptr(off);
                                off += align256(sub_t * QWEN4_HIDDEN * 4);
                                let d_gated: *mut f32 = pf.arena_ptr(off);
                                off += align256(sub_t * 8192 * 4);
                                let d_norm: *mut f32 = pf.arena_ptr(off);

                                check_cuda(
                                    unsafe {
                                        qwen4_gpu_memcpy_h2d_async(
                                            d_ple_emb as *mut c_void,
                                            pf.h_ple_emb.as_ptr().add(ple_off * QWEN4_HIDDEN)
                                                as *const c_void,
                                            sub_t * QWEN4_HIDDEN * std::mem::size_of::<f32>(),
                                            s,
                                        )
                                    },
                                    "pf_ple_h2d",
                                )?;
                                check_cuda(
                                    unsafe {
                                        qwen4_pf_ple_block(
                                            cublas_ptr,
                                            d_ple_emb,
                                            ple.ple_key_bf16.as_ptr(),
                                            ple.ple_val_bf16.as_ptr(),
                                            ple.norm_key.as_ptr(),
                                            ple.norm_query.as_ptr(),
                                            ple.norm_conv.as_ptr(),
                                            ple.conv1d.as_ptr(),
                                            sub_t as i32,
                                            rms_eps,
                                            ple.conv_hist.as_mut_ptr(),
                                            d_emb_bf16,
                                            d_key,
                                            d_val,
                                            d_gated,
                                            d_norm,
                                            pf.x4.as_mut_ptr().add(ple_off * 8192),
                                            s,
                                        )
                                    },
                                    "pf_ple_block",
                                )?;
                                ple_off += sub_t;
                            }
                            if let Some(t0) = t_pl0 {
                                self.stream.synchronize()?;
                                pf_ple_us += t0.elapsed().as_micros() as u64;
                            }
                        }
                    }

                    let layer = &mut self.layers[l];
                    let fqe = &self.fqe_layers[l];
                    let t_at0 = if pf_prof { Some(Instant::now()) } else { None };

                    // 1a. HC Attn Pre-Mix (Phase B)
                    {
                        let mut off = 0usize;
                        let d_xn_fp16: *mut u16 = pf.arena_ptr(off);
                        off += align256(t_len * 8192 * 2);
                        let d_lo_f32: *mut f32 = pf.arena_ptr(off);
                        off += align256(t_len * 260 * 4);
                        let d_lo_fp16: *mut u16 = pf.arena_ptr(off);
                        off += align256(t_len * 256 * 2);
                        let d_gate_f32: *mut f32 = pf.arena_ptr(off);
                        pf_hc_pre_dispatch(
                            cublas_ptr,
                            &layer.hc_attn,
                            pf.x4.as_ptr(),
                            t_i32,
                            rms_eps,
                            d_xn_fp16,
                            d_lo_f32,
                            d_lo_fp16,
                            d_gate_f32,
                            pf.w_fp16_tile.as_mut_ptr(),
                            pf.h_in.as_mut_ptr(),
                            pf.inject.as_mut_ptr(),
                            s,
                            "pf_hc_attn_pre",
                        )?;
                    }

                    // 1b. Attention: Chunked Tensor Core DeltaNet OR Tensor Core FlashAttn-2 QSA
                    let d_attn_out: *mut f32 = match &mut layer.attn {
                        GpuLayerAttn::DeltaNet {
                            qkv_gate,
                            beta_alpha,
                            conv1d,
                            ssm_a,
                            dt_bias,
                            ssm_norm,
                            ssm_out,
                            s_state,
                            conv_hist,
                            ..
                        } => {
                            let mut off = 0usize;
                            let d_raw_qkv: *mut f32 = pf.arena_ptr(off);
                            off += align256(t_len * 8192 * 4);
                            let d_z_gate: *mut f32 = pf.arena_ptr(off);
                            off += align256(t_len * 4096 * 4);
                            let d_beta_raw: *mut f32 = pf.arena_ptr(off);
                            off += align256(t_len * 32 * 4);
                            let d_alpha_raw: *mut f32 = pf.arena_ptr(off);
                            off += align256(t_len * 32 * 4);
                            let d_qkv_conv_scr: *mut f32 = pf.arena_ptr(off);
                            off += align256(t_len * 8192 * 4);
                            let d_y_out: *mut f32 = pf.arena_ptr(off);
                            off += align256(t_len * 4096 * 4);
                            let d_x_fp16: *mut u16 = pf.arena_ptr(off);

                            check_cuda(
                                unsafe {
                                    qwen4_pf_f32_to_fp16(
                                        pf.h_in.as_ptr(),
                                        t_len * QWEN4_HIDDEN,
                                        d_x_fp16,
                                        s,
                                    )
                                },
                                "pf_dn_x_fp16",
                            )?;
                            pf_gemm_mat_rows(
                                cublas_ptr,
                                qkv_gate,
                                0,
                                8192,
                                t_i32,
                                d_x_fp16,
                                pf.w_fp16_tile.as_mut_ptr(),
                                d_raw_qkv,
                                8192,
                                s,
                                "pf_dn_qkv",
                            )?;
                            pf_gemm_mat_rows(
                                cublas_ptr,
                                qkv_gate,
                                8192,
                                4096,
                                t_i32,
                                d_x_fp16,
                                pf.w_fp16_tile.as_mut_ptr(),
                                d_z_gate,
                                4096,
                                s,
                                "pf_dn_z",
                            )?;
                            check_cuda(
                                unsafe {
                                    qwen4_pf_beta_alpha_f32(
                                        beta_alpha.as_ptr(),
                                        pf.h_in.as_ptr(),
                                        t_i32,
                                        d_beta_raw,
                                        d_alpha_raw,
                                        s,
                                    )
                                },
                                "pf_dn_beta_alpha",
                            )?;
                            check_cuda(
                                unsafe {
                                    qwen4_pf_deltanet_chunked(
                                        d_raw_qkv,
                                        d_alpha_raw,
                                        d_beta_raw,
                                        d_z_gate,
                                        conv1d.as_ptr(),
                                        ssm_a.as_ptr(),
                                        dt_bias.as_ptr(),
                                        ssm_norm.as_ptr(),
                                        t_i32,
                                        rms_eps,
                                        s_state.as_mut_ptr(),
                                        conv_hist.as_mut_ptr(),
                                        d_qkv_conv_scr,
                                        d_y_out,
                                        s,
                                    )
                                },
                                "pf_dn_chunked",
                            )?;
                            // `d_y_out` sits at >= 80T KB; reuse offset 0 (`d_y_fp16` 8T KB + `d_h_out` 8T KB) safely!
                            let d_y_fp16: *mut u16 = pf.arena_ptr(0);
                            let d_h_out: *mut f32 = pf.arena_ptr(align256(t_len * 4096 * 2));
                            check_cuda(
                                unsafe {
                                    qwen4_pf_f32_to_fp16(d_y_out, t_len * 4096, d_y_fp16, s)
                                },
                                "pf_dn_y_fp16",
                            )?;
                            pf_gemm_mat_rows(
                                cublas_ptr,
                                ssm_out,
                                0,
                                ssm_out.rows,
                                t_i32,
                                d_y_fp16,
                                pf.w_fp16_tile.as_mut_ptr(),
                                d_h_out,
                                QWEN4_HIDDEN as i32,
                                s,
                                "pf_dn_out",
                            )?;
                            d_h_out
                        }
                        GpuLayerAttn::Qsa {
                            q_proj,
                            k_proj,
                            v_proj,
                            q_norm,
                            k_norm,
                            o_proj,
                            k_cache,
                            v_cache,
                        } => {
                            let mut off = 0usize;
                            let d_q_full: *mut f32 = pf.arena_ptr(off);
                            off += align256(t_len * 8192 * 4);
                            let d_k_new: *mut f32 = pf.arena_ptr(off);
                            off += align256(t_len * 512 * 4);
                            let d_v_new: *mut f32 = pf.arena_ptr(off);
                            off += align256(t_len * 512 * 4);
                            let d_qsa_o: *mut f32 = pf.arena_ptr(off);
                            off += align256(t_len * 4096 * 4);
                            let d_x_fp16: *mut u16 = pf.arena_ptr(off);

                            check_cuda(
                                unsafe {
                                    qwen4_pf_f32_to_fp16(
                                        pf.h_in.as_ptr(),
                                        t_len * QWEN4_HIDDEN,
                                        d_x_fp16,
                                        s,
                                    )
                                },
                                "pf_qsa_x_fp16",
                            )?;
                            pf_gemm_mat_rows(
                                cublas_ptr,
                                q_proj,
                                0,
                                q_proj.rows,
                                t_i32,
                                d_x_fp16,
                                pf.w_fp16_tile.as_mut_ptr(),
                                d_q_full,
                                8192,
                                s,
                                "pf_qsa_q",
                            )?;
                            pf_gemm_mat_rows(
                                cublas_ptr,
                                k_proj,
                                0,
                                k_proj.rows,
                                t_i32,
                                d_x_fp16,
                                pf.w_fp16_tile.as_mut_ptr(),
                                d_k_new,
                                512,
                                s,
                                "pf_qsa_k",
                            )?;
                            pf_gemm_mat_rows(
                                cublas_ptr,
                                v_proj,
                                0,
                                v_proj.rows,
                                t_i32,
                                d_x_fp16,
                                pf.w_fp16_tile.as_mut_ptr(),
                                d_v_new,
                                512,
                                s,
                                "pf_qsa_v",
                            )?;
                            check_cuda(
                                unsafe {
                                    qwen4_pf_qsa_prefill_quant(
                                        d_q_full,
                                        d_k_new,
                                        d_v_new,
                                        q_norm.as_ptr(),
                                        k_norm.as_ptr(),
                                        k_cache.as_mut_ptr() as *mut c_void,
                                        v_cache.as_mut_ptr() as *mut c_void,
                                        self.config.kv_mode.k_fmt_id(),
                                        self.config.kv_mode.v_fmt_id(),
                                        cursor as i32,
                                        t_i32,
                                        rope_dim,
                                        rope_theta,
                                        rms_eps,
                                        d_qsa_o,
                                        s,
                                    )
                                },
                                "pf_qsa_prefill_quant",
                            )?;
                            // `d_qsa_o` sits at >= 36T KB; reuse offset 0 (`d_y_fp16` 8T KB + `d_h_out` 8T KB) safely!
                            let d_y_fp16: *mut u16 = pf.arena_ptr(0);
                            let d_h_out: *mut f32 = pf.arena_ptr(align256(t_len * 4096 * 2));
                            check_cuda(
                                unsafe {
                                    qwen4_pf_f32_to_fp16(d_qsa_o, t_len * 4096, d_y_fp16, s)
                                },
                                "pf_qsa_o_fp16",
                            )?;
                            pf_gemm_mat_rows(
                                cublas_ptr,
                                o_proj,
                                0,
                                o_proj.rows,
                                t_i32,
                                d_y_fp16,
                                pf.w_fp16_tile.as_mut_ptr(),
                                d_h_out,
                                QWEN4_HIDDEN as i32,
                                s,
                                "pf_qsa_o",
                            )?;
                            d_h_out
                        }
                    };

                    check_cuda(
                        unsafe {
                            qwen4_pf_hc_post(
                                pf.x4.as_mut_ptr(),
                                d_attn_out,
                                pf.inject.as_ptr(),
                                t_i32,
                                s,
                            )
                        },
                        "pf_hc_attn_post",
                    )?;
                    if let Some(t0) = t_at0 {
                        self.stream.synchronize()?;
                        pf_attn_us += t0.elapsed().as_micros() as u64;
                    }
                    let t_mo0 = if pf_prof { Some(Instant::now()) } else { None };

                    // 1c. HC FFN Pre-Mix (Phase B)
                    {
                        let mut off = 0usize;
                        let d_xn_fp16: *mut u16 = pf.arena_ptr(off);
                        off += align256(t_len * 8192 * 2);
                        let d_lo_f32: *mut f32 = pf.arena_ptr(off);
                        off += align256(t_len * 260 * 4);
                        let d_lo_fp16: *mut u16 = pf.arena_ptr(off);
                        off += align256(t_len * 256 * 2);
                        let d_gate_f32: *mut f32 = pf.arena_ptr(off);
                        pf_hc_pre_dispatch(
                            cublas_ptr,
                            &layer.hc_ffn,
                            pf.x4.as_ptr(),
                            t_i32,
                            rms_eps,
                            d_xn_fp16,
                            d_lo_f32,
                            d_lo_fp16,
                            d_gate_f32,
                            pf.w_fp16_tile.as_mut_ptr(),
                            pf.h_in.as_mut_ptr(),
                            pf.inject.as_mut_ptr(),
                            s,
                            "pf_hc_ffn_pre",
                        )?;
                    }

                    // 1d. FFN: Router (overlap D2H + CSR build with Shared Expert + WHT) + Interleaved VRAM/PCIe MoE
                    {
                        let mut off = 0usize;
                        let d_sh_out: *mut f32 = pf.arena_ptr(off);
                        off += align256(t_len * QWEN4_HIDDEN * 4);
                        let d_x_rot_fp16: *mut u16 = pf.arena_ptr(off);
                        off += align256(t_len * QWEN4_HIDDEN * 2);
                        let d_y_rot_f32: *mut f32 = pf.arena_ptr(off);
                        off += align256(t_len * QWEN4_HIDDEN * 4);
                        let d_top8_ids: *mut i32 = pf.arena_ptr(off);
                        off += align256(t_len * 8 * 4);
                        let d_top8_wts: *mut f32 = pf.arena_ptr(off);
                        off += align256(t_len * 8 * 4);
                        let d_tok_ids_all: *mut i32 = pf.arena_ptr(off);
                        off += align256(t_len * 8 * 4);
                        let d_tok_wts_all: *mut f32 = pf.arena_ptr(off);
                        off += align256(t_len * 8 * 4);
                        let d_moe_hid_fp16: *mut u16 = pf.arena_ptr(off);
                        off += align256(t_len * 512 * 2);
                        let d_x_fp16: *mut u16 = pf.arena_ptr(off);
                        off += align256(t_len * QWEN4_HIDDEN * 2);
                        let d_scores_scr: *mut f32 = pf.arena_ptr(off);
                        off += align256(t_len * QWEN4_NUM_EXPERTS * 4);
                        let d_h_out: *mut f32 = pf.arena_ptr(off);

                        // Launch router first and signal copy_stream immediately (zero GPU bubble!)
                        check_cuda(
                            unsafe {
                                qwen4_pf_router_top8_bf16(
                                    cublas_ptr,
                                    layer.router_w_bf16.as_ptr(),
                                    pf.h_in.as_ptr(),
                                    d_x_fp16,
                                    d_scores_scr,
                                    t_i32,
                                    d_top8_ids,
                                    d_top8_wts,
                                    s,
                                )
                            },
                            "pf_router_bf16",
                        )?;
                        self.ev_moe_ready.record(&self.stream)?;

                        // Concurrently enqueue shared_expert + WHT + memset(y_rot=0) on compute stream!
                        check_cuda(
                            unsafe {
                                qwen4_pf_f32_to_fp16(
                                    pf.h_in.as_ptr(),
                                    t_len * QWEN4_HIDDEN,
                                    d_x_fp16,
                                    s,
                                )
                            },
                            "pf_ffn_x_fp16",
                        )?;
                        pf_shared_expert_dispatch(
                            cublas_ptr,
                            &layer.sh_gate,
                            &layer.sh_up,
                            &layer.sh_down,
                            &layer.sh_gate_w,
                            pf.h_in.as_ptr(),
                            d_x_fp16,
                            t_i32,
                            pf.w_fp16_tile.as_mut_ptr(),
                            d_moe_hid_fp16,
                            d_sh_out,
                            s,
                            "pf_shared_expert",
                        )?;
                        check_cuda(
                            unsafe {
                                qwen4_pf_wht_2048_to_fp16(
                                    pf.h_in.as_ptr(),
                                    layer.signs_in.as_ptr(),
                                    t_i32,
                                    d_x_rot_fp16,
                                    s,
                                )
                            },
                            "pf_wht_2048",
                        )?;
                        check_cuda(
                            unsafe {
                                qwen4_gpu_memset_async(
                                    d_y_rot_f32 as *mut c_void,
                                    0,
                                    t_len * QWEN4_HIDDEN * std::mem::size_of::<f32>(),
                                    s,
                                )
                            },
                            "pf_zero_y_rot",
                        )?;

                        // Pinned D2H of top8 on copy_stream + attn+hc-overlapped cold-expert PCIe prefetch!
                        // While GPU executes the ~12ms of attn+hc + shared_expert + wht queued on `stream`,
                        // `copy_stream` streams up to `pf.prefetch_cap` cold experts into `d_prefetch` FOR FREE!
                        prefetch_slot_of.fill(-1);
                        prefetch_ids.clear();
                        let copy_nt = cpu_threads.min(4).max(1);
                        let layer_prefetch_target = if t_len >= 1536 {
                            pf.prefetch_cap.min(48)
                        } else if t_len >= 768 {
                            pf.prefetch_cap.min(24)
                        } else {
                            0
                        };
                        if layer_prefetch_target > 0 {
                            for e in 0..QWEN4_NUM_EXPERTS {
                                if layer.h_q4_ptrs[e] == 0 && layer.h_b2_ptrs[e] == 0 {
                                    prefetch_slot_of[e] = prefetch_ids.len() as i16;
                                    prefetch_ids.push(e);
                                    if prefetch_ids.len() >= layer_prefetch_target {
                                        break;
                                    }
                                }
                            }
                        }
                        if !prefetch_ids.is_empty() {
                            if prefetch_used_prev {
                                self.copy_stream.wait_event(&pf.ev_prefetch_free)?;
                            }
                            let p_b2_base = pf.d_prefetch_b2.as_mut_ptr();
                            let p_l1_base = pf.d_prefetch_l1.as_mut_ptr();
                            for (pslot, &pe) in prefetch_ids.iter().enumerate() {
                                let hslot = cold_seq & (PF_COLD_SLOTS - 1);
                                if cold_seq >= PF_COLD_SLOTS {
                                    pf.ev_h2d[hslot].synchronize()?;
                                }
                                let src_b2 = fqe.expert_base2(pe);
                                let dst_b2_addr = pf.h_cold_b2[hslot].as_mut_ptr() as usize;
                                let src_b2_addr = src_b2.as_ptr() as usize;
                                let b2_len = src_b2.len();
                                if pf.cold_q2 {
                                    self.cpu_pool.run(copy_nt, &|tid, n_act| {
                                        let lo = ((tid * b2_len) / n_act) & !63;
                                        let hi = if tid + 1 == n_act {
                                            b2_len
                                        } else {
                                            (((tid + 1) * b2_len) / n_act) & !63
                                        };
                                        if hi > lo {
                                            unsafe {
                                                ptr::copy_nonoverlapping(
                                                    (src_b2_addr as *const u8).add(lo),
                                                    (dst_b2_addr as *mut u8).add(lo),
                                                    hi - lo,
                                                );
                                            }
                                        }
                                    });
                                } else {
                                    let src_l1 = fqe.expert_lsb1(pe);
                                    let dst_l1_addr = pf.h_cold_l1[hslot].as_mut_ptr() as usize;
                                    let src_l1_addr = src_l1.as_ptr() as usize;
                                    let l1_len = src_l1.len();
                                    self.cpu_pool.run(copy_nt, &|tid, n_act| {
                                        let lo_b = ((tid * b2_len) / n_act) & !63;
                                        let hi_b = if tid + 1 == n_act {
                                            b2_len
                                        } else {
                                            (((tid + 1) * b2_len) / n_act) & !63
                                        };
                                        if hi_b > lo_b {
                                            unsafe {
                                                ptr::copy_nonoverlapping(
                                                    (src_b2_addr as *const u8).add(lo_b),
                                                    (dst_b2_addr as *mut u8).add(lo_b),
                                                    hi_b - lo_b,
                                                );
                                            }
                                        }
                                        let lo_l = ((tid * l1_len) / n_act) & !63;
                                        let hi_l = if tid + 1 == n_act {
                                            l1_len
                                        } else {
                                            (((tid + 1) * l1_len) / n_act) & !63
                                        };
                                        if hi_l > lo_l {
                                            unsafe {
                                                ptr::copy_nonoverlapping(
                                                    (src_l1_addr as *const u8).add(lo_l),
                                                    (dst_l1_addr as *mut u8).add(lo_l),
                                                    hi_l - lo_l,
                                                );
                                            }
                                        }
                                    });
                                }
                                check_cuda(
                                    unsafe {
                                        qwen4_gpu_memcpy_h2d_async(
                                            p_b2_base.add(pslot * FQE_B2_STRIDE) as *mut c_void,
                                            pf.h_cold_b2[hslot].as_ptr() as *const c_void,
                                            FQE_B2_STRIDE,
                                            cs,
                                        )
                                    },
                                    "pf_prefetch_b2_h2d",
                                )?;
                                if !pf.cold_q2 {
                                    check_cuda(
                                        unsafe {
                                            qwen4_gpu_memcpy_h2d_async(
                                                p_l1_base.add(pslot * FQE_L1_STRIDE) as *mut c_void,
                                                pf.h_cold_l1[hslot].as_ptr() as *const c_void,
                                                FQE_L1_STRIDE,
                                                cs,
                                            )
                                        },
                                        "pf_prefetch_l1_h2d",
                                    )?;
                                }
                                pf.ev_h2d[hslot].record(&self.copy_stream)?;
                                cold_seq += 1;
                            }
                            pf.ev_prefetch_ready.record(&self.copy_stream)?;
                        }

                        self.copy_stream.wait_event(&self.ev_moe_ready)?;
                        check_cuda(
                            unsafe {
                                qwen4_gpu_memcpy_d2h_async(
                                    pf.h_top8_ids.as_mut_ptr() as *mut c_void,
                                    d_top8_ids as *const c_void,
                                    t_len * 8 * std::mem::size_of::<i32>(),
                                    cs,
                                )
                            },
                            "pf_top8_ids_d2h",
                        )?;
                        check_cuda(
                            unsafe {
                                qwen4_gpu_memcpy_d2h_async(
                                    pf.h_top8_wts.as_mut_ptr() as *mut c_void,
                                    d_top8_wts as *const c_void,
                                    t_len * 8 * std::mem::size_of::<f32>(),
                                    cs,
                                )
                            },
                            "pf_top8_wts_d2h",
                        )?;
                        self.copy_stream.synchronize()?;

                        // Build 256-expert CSR token buckets on CPU (~30 us for T=2048!)
                        counts.fill(0);
                        let top8_ids_sl = &pf.h_top8_ids[..t_len * 8];
                        let top8_wts_sl = &pf.h_top8_wts[..t_len * 8];
                        for &eid in top8_ids_sl {
                            if eid >= 0 && (eid as usize) < QWEN4_NUM_EXPERTS {
                                counts[eid as usize] += 1;
                            }
                        }
                        let mut acc = 0usize;
                        for e in 0..QWEN4_NUM_EXPERTS {
                            offsets[e] = acc;
                            write_pos[e] = acc;
                            acc += counts[e];
                        }
                        for t in 0..t_len {
                            let base = t * 8;
                            for k in 0..8 {
                                let eid = top8_ids_sl[base + k];
                                if eid >= 0 && (eid as usize) < QWEN4_NUM_EXPERTS {
                                    let e = eid as usize;
                                    let dst = write_pos[e];
                                    write_pos[e] = dst + 1;
                                    pf.h_tok_ids[dst] = t as i32;
                                    let w = top8_wts_sl[base + k];
                                    pf.h_tok_wts[dst] =
                                        if apply_routed_scale { w * routed_scale } else { w };
                                }
                            }
                        }

                        // Upload entire flat CSR bucket table in ONE async H2D burst on copy_stream!
                        if acc > 0 {
                            check_cuda(
                                unsafe {
                                    qwen4_gpu_memcpy_h2d_async(
                                        d_tok_ids_all as *mut c_void,
                                        pf.h_tok_ids.as_ptr() as *const c_void,
                                        acc * std::mem::size_of::<i32>(),
                                        cs,
                                    )
                                },
                                "pf_csr_ids_h2d",
                            )?;
                            check_cuda(
                                unsafe {
                                    qwen4_gpu_memcpy_h2d_async(
                                        d_tok_wts_all as *mut c_void,
                                        pf.h_tok_wts.as_ptr() as *const c_void,
                                        acc * std::mem::size_of::<f32>(),
                                        cs,
                                    )
                                },
                                "pf_csr_wts_h2d",
                            )?;
                            self.ev_cold_ready.record(&self.copy_stream)?;
                            self.stream.wait_event(&self.ev_cold_ready)?;
                        }

                        // Partition active experts into VRAM-resident (+ already pre-staged!) vs remaining Cold PCIe
                        vram_list.clear();
                        cold_list.clear();
                        let cold_tier = if pf.cold_q2 { 1 } else { 2 };
                        let mut any_prefetched_active = false;
                        for e in 0..QWEN4_NUM_EXPERTS {
                            let c = counts[e];
                            if c == 0 {
                                continue;
                            }
                            self.expert_counts[l][e] += c as u64;
                            prompt_counts[l][e] = prompt_counts[l][e].saturating_add(c as u32);
                            total_slots += c;
                            if layer.h_q4_ptrs[e] != 0 {
                                total_hits += c;
                                vram_list.push((
                                    e,
                                    3,
                                    layer.h_q4_ptrs[e] as *const u8,
                                    ptr::null(),
                                ));
                            } else if layer.h_b2_ptrs[e] != 0 {
                                total_hits += c;
                                if layer.h_l1_ptrs[e] != 0 {
                                    vram_list.push((
                                        e,
                                        2,
                                        layer.h_b2_ptrs[e] as *const u8,
                                        layer.h_l1_ptrs[e] as *const u8,
                                    ));
                                } else {
                                    vram_list.push((
                                        e,
                                        1,
                                        layer.h_b2_ptrs[e] as *const u8,
                                        ptr::null(),
                                    ));
                                }
                            } else if prefetch_slot_of[e] >= 0 {
                                any_prefetched_active = true;
                                let pslot = prefetch_slot_of[e] as usize;
                                let p_b2 = unsafe { pf.d_prefetch_b2.as_ptr().add(pslot * FQE_B2_STRIDE) };
                                let p_l1 = if pf.cold_q2 {
                                    ptr::null()
                                } else {
                                    unsafe { pf.d_prefetch_l1.as_ptr().add(pslot * FQE_L1_STRIDE) }
                                };
                                vram_list.push((e, cold_tier, p_b2, p_l1));
                            } else {
                                cold_list.push(e);
                            }
                        }

                        // Interleaved 4-slot double-buffered VRAM + PCIe MoE execution (2-step lookahead):
                        // Pre-prime cold[0..2], launch GPU cold[ci] + vram[ci+1] IMMEDIATELY with 0 CPU delay,
                        // then stage cold[ci+2] via parallel DDR5 memcpy -> async PCIe DMA on copy_stream!
                        let mut vram_cursor = 0usize;

                        let stage_cold = |e: usize,
                                          seq: usize,
                                          pf: &mut PrefillWorkspace,
                                          copy_stream: &CudaStream,
                                          pool: &CpuSpinPool|
                         -> Result<usize, String> {
                            let slot = seq & (PF_COLD_SLOTS - 1);
                            if seq >= PF_COLD_SLOTS {
                                pf.ev_h2d[slot].synchronize()?;
                            }
                            let src_b2 = fqe.expert_base2(e);
                            let dst_b2_addr = pf.h_cold_b2[slot].as_mut_ptr() as usize;
                            let src_b2_addr = src_b2.as_ptr() as usize;
                            let b2_len = src_b2.len();
                            if pf.cold_q2 {
                                pool.run(copy_nt, &|tid, n_act| {
                                    let lo = ((tid * b2_len) / n_act) & !63;
                                    let hi = if tid + 1 == n_act {
                                        b2_len
                                    } else {
                                        (((tid + 1) * b2_len) / n_act) & !63
                                    };
                                    if hi > lo {
                                        unsafe {
                                            ptr::copy_nonoverlapping(
                                                (src_b2_addr as *const u8).add(lo),
                                                (dst_b2_addr as *mut u8).add(lo),
                                                hi - lo,
                                            );
                                        }
                                    }
                                });
                            } else {
                                let src_l1 = fqe.expert_lsb1(e);
                                let dst_l1_addr = pf.h_cold_l1[slot].as_mut_ptr() as usize;
                                let src_l1_addr = src_l1.as_ptr() as usize;
                                let l1_len = src_l1.len();
                                pool.run(copy_nt, &|tid, n_act| {
                                    let lo_b = ((tid * b2_len) / n_act) & !63;
                                    let hi_b = if tid + 1 == n_act {
                                        b2_len
                                    } else {
                                        (((tid + 1) * b2_len) / n_act) & !63
                                    };
                                    if hi_b > lo_b {
                                        unsafe {
                                            ptr::copy_nonoverlapping(
                                                (src_b2_addr as *const u8).add(lo_b),
                                                (dst_b2_addr as *mut u8).add(lo_b),
                                                hi_b - lo_b,
                                            );
                                        }
                                    }
                                    let lo_l = ((tid * l1_len) / n_act) & !63;
                                    let hi_l = if tid + 1 == n_act {
                                        l1_len
                                    } else {
                                        (((tid + 1) * l1_len) / n_act) & !63
                                    };
                                    if hi_l > lo_l {
                                        unsafe {
                                            ptr::copy_nonoverlapping(
                                                (src_l1_addr as *const u8).add(lo_l),
                                                (dst_l1_addr as *mut u8).add(lo_l),
                                                hi_l - lo_l,
                                            );
                                        }
                                    }
                                });
                            }
                            if seq >= PF_COLD_SLOTS {
                                copy_stream.wait_event(&pf.ev_comp[slot])?;
                            }
                            pf.d_cold_b2[slot]
                                .copy_from_host_async(&pf.h_cold_b2[slot], copy_stream)?;
                            if !pf.cold_q2 {
                                pf.d_cold_l1[slot]
                                    .copy_from_host_async(&pf.h_cold_l1[slot], copy_stream)?;
                            }
                            pf.ev_h2d[slot].record(copy_stream)?;
                            Ok(slot)
                        };

                        if !cold_list.is_empty() {
                            // Pre-prime 2 cold experts upfront so PCIe DMA is ALWAYS 2 experts ahead of GPU!
                            let mut slot_ring = [0usize; PF_COLD_SLOTS];
                            let prime_n = cold_list.len().min(2);
                            for pi in 0..prime_n {
                                slot_ring[pi] = stage_cold(
                                    cold_list[pi],
                                    cold_seq,
                                    &mut pf,
                                    &self.copy_stream,
                                    &self.cpu_pool,
                                )?;
                                cold_seq += 1;
                            }

                            // Run first VRAM expert while cold[0] & cold[1] are in flight over PCIe
                            if vram_cursor < vram_list.len() {
                                let (ve, vtier, vp0, vp1) = vram_list[vram_cursor];
                                vram_cursor += 1;
                                let voff = offsets[ve];
                                let vcnt = counts[ve] as i32;
                                check_cuda(
                                    unsafe {
                                        qwen4_pf_moe_run_expert(
                                            cublas_ptr,
                                            vtier,
                                            vp0,
                                            vp1,
                                            d_x_rot_fp16,
                                            d_tok_ids_all.add(voff),
                                            d_tok_wts_all.add(voff),
                                            vcnt,
                                            pf.w_fp16_tile.as_mut_ptr(),
                                            ptr::null_mut(),
                                            ptr::null_mut(),
                                            ptr::null_mut(),
                                            d_moe_hid_fp16,
                                            ptr::null_mut(),
                                            d_y_rot_f32,
                                            s,
                                        )
                                    },
                                    "pf_moe_vram_prime",
                                )?;
                            }

                            for ci in 0..cold_list.len() {
                                // Launch cold[ci] + vram[ci+1] on GPU FIRST (zero CPU copy latency before enqueue!)
                                let cur_slot = slot_ring[ci & (PF_COLD_SLOTS - 1)];
                                let ce = cold_list[ci];
                                let coff = offsets[ce];
                                let ccnt = counts[ce] as i32;
                                self.stream.wait_event(&pf.ev_h2d[cur_slot])?;
                                let l1_ptr = if pf.cold_q2 {
                                    ptr::null()
                                } else {
                                    pf.d_cold_l1[cur_slot].as_ptr()
                                };
                                check_cuda(
                                    unsafe {
                                        qwen4_pf_moe_run_expert(
                                            cublas_ptr,
                                            cold_tier,
                                            pf.d_cold_b2[cur_slot].as_ptr(),
                                            l1_ptr,
                                            d_x_rot_fp16,
                                            d_tok_ids_all.add(coff),
                                            d_tok_wts_all.add(coff),
                                            ccnt,
                                            pf.w_fp16_tile.as_mut_ptr(),
                                            ptr::null_mut(),
                                            ptr::null_mut(),
                                            ptr::null_mut(),
                                            d_moe_hid_fp16,
                                            ptr::null_mut(),
                                            d_y_rot_f32,
                                            s,
                                        )
                                    },
                                    "pf_moe_cold",
                                )?;
                                pf.ev_comp[cur_slot].record(&self.stream)?;

                                // Interleave 1 VRAM expert right behind cold[ci] to keep GPU 100% saturated
                                if vram_cursor < vram_list.len() {
                                    let (ve, vtier, vp0, vp1) = vram_list[vram_cursor];
                                    vram_cursor += 1;
                                    let voff = offsets[ve];
                                    let vcnt = counts[ve] as i32;
                                    check_cuda(
                                        unsafe {
                                            qwen4_pf_moe_run_expert(
                                                cublas_ptr,
                                                vtier,
                                                vp0,
                                                vp1,
                                                d_x_rot_fp16,
                                                d_tok_ids_all.add(voff),
                                                d_tok_wts_all.add(voff),
                                                vcnt,
                                                pf.w_fp16_tile.as_mut_ptr(),
                                                ptr::null_mut(),
                                                ptr::null_mut(),
                                                ptr::null_mut(),
                                                d_moe_hid_fp16,
                                                ptr::null_mut(),
                                                d_y_rot_f32,
                                                s,
                                            )
                                        },
                                        "pf_moe_vram_interleave",
                                    )?;
                                }

                                // Now stage cold[ci + 2] (2-step lookahead!) via parallel DDR5 memcpy + async PCIe DMA
                                if ci + 2 < cold_list.len() {
                                    slot_ring[(ci + 2) & (PF_COLD_SLOTS - 1)] = stage_cold(
                                        cold_list[ci + 2],
                                        cold_seq,
                                        &mut pf,
                                        &self.copy_stream,
                                        &self.cpu_pool,
                                    )?;
                                    cold_seq += 1;
                                }
                            }
                        }

                        // Flush any remaining VRAM experts
                        while vram_cursor < vram_list.len() {
                            let (ve, vtier, vp0, vp1) = vram_list[vram_cursor];
                            vram_cursor += 1;
                            let voff = offsets[ve];
                            let vcnt = counts[ve] as i32;
                            check_cuda(
                                unsafe {
                                    qwen4_pf_moe_run_expert(
                                        cublas_ptr,
                                        vtier,
                                        vp0,
                                        vp1,
                                        d_x_rot_fp16,
                                        d_tok_ids_all.add(voff),
                                        d_tok_wts_all.add(voff),
                                        vcnt,
                                        pf.w_fp16_tile.as_mut_ptr(),
                                        ptr::null_mut(),
                                        ptr::null_mut(),
                                        ptr::null_mut(),
                                        d_moe_hid_fp16,
                                        ptr::null_mut(),
                                        d_y_rot_f32,
                                        s,
                                    )
                                },
                                "pf_moe_vram_tail",
                            )?;
                        }

                        if any_prefetched_active {
                            pf.ev_prefetch_free.record(&self.stream)?;
                            prefetch_used_prev = true;
                        }

                        check_cuda(
                            unsafe {
                                qwen4_pf_inv_wht_add_2048(
                                    d_y_rot_f32,
                                    layer.signs_out.as_ptr(),
                                    d_sh_out,
                                    t_i32,
                                    d_h_out,
                                    s,
                                )
                            },
                            "pf_inv_wht_add",
                        )?;
                        check_cuda(
                            unsafe {
                                qwen4_pf_hc_post(
                                    pf.x4.as_mut_ptr(),
                                    d_h_out,
                                    pf.inject.as_ptr(),
                                    t_i32,
                                    s,
                                )
                            },
                            "pf_hc_ffn_post",
                        )?;
                    }
                    if let Some(t0) = t_mo0 {
                        self.stream.synchronize()?;
                        pf_moe_us += t0.elapsed().as_micros() as u64;
                    }
                }

                // Step 2: Ultra-Fast Layer 40 MTP KV-Only Warm (~1.5 ms for T=2048, skips Q/Attn/MoE!)
                let t_mt0 = if pf_prof { Some(Instant::now()) } else { None };
                if need_mtp_sync {
                    if let Some(ref mut mtp) = self.mtp {
                        let warm_slice = |pf: &mut PrefillWorkspace,
                                          mtp: &mut GpuMtpBlock,
                                          tok_off_base: usize,
                                          d_h_base: *const f32,
                                          total_count: usize,
                                          mtp_start_base: usize|
                         -> Result<(), String> {
                            // Sub-chunk `<= 512` (`T_gemm = 4 * count <= 2048`) so cuBLAS workspace stays tiny!
                            let mut done = 0usize;
                            while done < total_count {
                                let count = (total_count - done).min(512);
                                let tok_off = tok_off_base + done;
                                let d_h_src = unsafe { d_h_base.add(done * 8192) };
                                let mtp_start_pos = mtp_start_base + done;
                                let c_i32 = count as i32;
                                // Step E1: eh_norm -> eh_proj [2048, 4096] x [4*count, 4096]^T -> d_mtp_x4
                                let d_mtp_x4: *mut f32 = pf.arena_ptr(0);
                                let e1_off1 = align256(count * 8192 * 4);
                                let d_mtp_tok: *mut f32 = pf.arena_ptr(e1_off1);
                                let e1_off2 = e1_off1 + align256(count * QWEN4_HIDDEN * 4);
                                let d_eh_in_fp16: *mut u16 = pf.arena_ptr(e1_off2);

                                check_cuda(
                                    unsafe {
                                        qwen4_gpu_memcpy_h2d_async(
                                            d_mtp_tok as *mut c_void,
                                            pf.h_tok_embd.as_ptr().add(tok_off * QWEN4_HIDDEN)
                                                as *const c_void,
                                            count * QWEN4_HIDDEN * std::mem::size_of::<f32>(),
                                            s,
                                        )
                                    },
                                    "pf_mtp_tok_h2d",
                                )?;
                                check_cuda(
                                    unsafe {
                                        qwen4_pf_mtp_eh_norm_fp16(
                                            d_mtp_tok,
                                            d_h_src,
                                            mtp.enorm.as_ptr(),
                                            mtp.hnorm.as_ptr(),
                                            c_i32,
                                            rms_eps,
                                            d_eh_in_fp16,
                                            s,
                                        )
                                    },
                                    "pf_mtp_eh_norm",
                                )?;
                                pf_gemm_mat_rows(
                                    cublas_ptr,
                                    &mtp.eh_proj,
                                    0,
                                    mtp.eh_proj.rows,
                                    (count * 4) as i32,
                                    d_eh_in_fp16,
                                    pf.w_fp16_tile.as_mut_ptr(),
                                    d_mtp_x4,
                                    QWEN4_HIDDEN as i32,
                                    s,
                                    "pf_mtp_eh_proj",
                                )?;

                                // Step E2: Layer 40 HC Attn Pre-Mix (d_mtp_x4 stays at offset 0!)
                                let mut off = e1_off1;
                                let d_xn_fp16: *mut u16 = pf.arena_ptr(off);
                                off += align256(count * 8192 * 2);
                                let d_lo_f32: *mut f32 = pf.arena_ptr(off);
                                off += align256(count * 260 * 4);
                                let d_lo_fp16: *mut u16 = pf.arena_ptr(off);
                                off += align256(count * 256 * 2);
                                let d_gate_f32: *mut f32 = pf.arena_ptr(off);
                                pf_hc_pre_dispatch(
                                    cublas_ptr,
                                    &mtp.layer.hc_attn,
                                    d_mtp_x4,
                                    c_i32,
                                    rms_eps,
                                    d_xn_fp16,
                                    d_lo_f32,
                                    d_lo_fp16,
                                    d_gate_f32,
                                    pf.w_fp16_tile.as_mut_ptr(),
                                    pf.h_in.as_mut_ptr(),
                                    pf.inject.as_mut_ptr(),
                                    s,
                                    "pf_mtp_hc_attn_pre",
                                )?;

                                // Step E3: Layer 40 k_proj + v_proj + BF16 KV cache append ONLY!
                                if let GpuLayerAttn::Qsa {
                                    k_proj,
                                    v_proj,
                                    k_norm,
                                    k_cache,
                                    v_cache,
                                    ..
                                } = &mut mtp.layer.attn
                                {
                                    let mut off3 = 0usize;
                                    let d_x_fp16: *mut u16 = pf.arena_ptr(off3);
                                    off3 += align256(count * QWEN4_HIDDEN * 2);
                                    let d_k_new: *mut f32 = pf.arena_ptr(off3);
                                    off3 += align256(count * 512 * 4);
                                    let d_v_new: *mut f32 = pf.arena_ptr(off3);

                                    check_cuda(
                                        unsafe {
                                            qwen4_pf_f32_to_fp16(
                                                pf.h_in.as_ptr(),
                                                count * QWEN4_HIDDEN,
                                                d_x_fp16,
                                                s,
                                            )
                                        },
                                        "pf_mtp_x_fp16",
                                    )?;
                                    pf_gemm_mat_rows(
                                        cublas_ptr,
                                        k_proj,
                                        0,
                                        k_proj.rows,
                                        c_i32,
                                        d_x_fp16,
                                        pf.w_fp16_tile.as_mut_ptr(),
                                        d_k_new,
                                        512,
                                        s,
                                        "pf_mtp_k",
                                    )?;
                                    pf_gemm_mat_rows(
                                        cublas_ptr,
                                        v_proj,
                                        0,
                                        v_proj.rows,
                                        c_i32,
                                        d_x_fp16,
                                        pf.w_fp16_tile.as_mut_ptr(),
                                        d_v_new,
                                        512,
                                        s,
                                        "pf_mtp_v",
                                    )?;
                                    check_cuda(
                                        unsafe {
                                            qwen4_pf_qsa_kv_append_only_quant(
                                                d_k_new,
                                                d_v_new,
                                                k_norm.as_ptr(),
                                                mtp_start_pos as i32,
                                                c_i32,
                                                rope_dim,
                                                rope_theta,
                                                rms_eps,
                                                k_cache.as_mut_ptr() as *mut c_void,
                                                v_cache.as_mut_ptr() as *mut c_void,
                                                QWEN4_KV_FMT_Q8_0,
                                                QWEN4_KV_FMT_Q8_0,
                                                self.mtp_kv_ring_cap as i32,
                                                s,
                                            )
                                        },
                                        "pf_mtp_kv_append_quant",
                                    )?;
                                }
                                done += count;
                            }
                            Ok(())
                        };

                        let x4_ptr = pf.x4.as_ptr();
                        let chunk_mtp_end = end.saturating_sub(1);
                        if chunk_mtp_end <= mtp_keep_from {
                            // Completely outside the trailing `mtp_kv_ring_cap` (8K) ring window:
                            // skipping saves ~94% of MTP KV warm cost on 128K prompts!
                            self.mtp_kv_len = chunk_mtp_end;
                        } else if cursor == 0 {
                            if t_len > 1 {
                                warm_slice(&mut pf, mtp, 1, x4_ptr, t_len - 1, 0)?;
                                self.mtp_kv_len = t_len - 1;
                            } else {
                                self.mtp_kv_len = 0;
                            }
                        } else {
                            warm_slice(
                                &mut pf,
                                mtp,
                                0,
                                self.scr.h_nextn_last.as_ptr(),
                                1,
                                cursor - 1,
                            )?;
                            if t_len > 1 {
                                warm_slice(&mut pf, mtp, 1, x4_ptr, t_len - 1, cursor)?;
                            }
                            self.mtp_kv_len = cursor - 1 + t_len;
                        }
                    }
                }

                if let Some(t0) = t_mt0 {
                    self.stream.synchronize()?;
                    pf_mtp_us += t0.elapsed().as_micros() as u64;
                }
                // Step 3: Save final trunk `h_nextn_last` from `pf.x4[t_len - 1]`!
                check_cuda(
                    unsafe {
                        qwen4_gpu_memcpy_d2d_async(
                            self.scr.h_nextn_last.as_mut_ptr() as *mut c_void,
                            pf.x4.as_ptr().add((t_len - 1) * 8192) as *const c_void,
                            8192 * std::mem::size_of::<f32>(),
                            s,
                        )
                    },
                    "pf_save_h_nextn_last",
                )?;

                // Step 4: On final chunk, compute exact `output_hc + lm_head_full` for the last token (`B = 1`)!
                if is_last {
                    hc_pre_dispatch(
                        &self.out_hc,
                        self.scr.h_nextn_last.as_ptr(),
                        1,
                        rms_eps,
                        self.scr.hc_scr.as_mut_ptr() as *mut c_void,
                        self.scr.h_in.as_mut_ptr(),
                        ptr::null_mut(),
                        s,
                        "pf_out_hc_last",
                    )?;
                    quant_x_2k(
                        self.scr.h_in.as_ptr(),
                        1,
                        self.lm_head_full.is_g32(),
                        &mut self.scr,
                        s,
                        "pf_quant_lm_head_last",
                    )?;
                    gemv_mat_rows(
                        &self.lm_head_full,
                        0,
                        self.lm_head_full.rows,
                        1,
                        false,
                        self.scr.logits_full.as_mut_ptr(),
                        &self.scr,
                        Q4_ACT_NONE,
                        s,
                        "pf_lm_head_248k_last",
                    )?;
                }

                self.token_history.extend_from_slice(chunk);
                self.pos = end;
                cursor = end;
            }

            // Ensure all GPU compute and copy_stream DMAs complete before `pf` is dropped!
            self.copy_stream.synchronize()?;
            self.stream.synchronize()?;
            let pf_prefetch_cap = pf.prefetch_cap;
            drop(pf);
            // Warm VRAM hot pool with the top prompt-active cold experts before decode token #1!
            self.promote_prompt_hot_experts(&prompt_counts, new_len)?;
            if pf_prof {
                eprintln!(
                    "[PF-PROFILE] cap={} chunks={} cold_q2={} prefetch={} | emb={:.1}ms ple={:.1}ms attn+hc={:.1}ms ffn+moe={:.1}ms mtp_warm={:.1}ms",
                    chunk_cap,
                    pf_chunks,
                    cold_q2,
                    pf_prefetch_cap,
                    pf_emb_us as f64 / 1000.0,
                    pf_ple_us as f64 / 1000.0,
                    pf_attn_us as f64 / 1000.0,
                    pf_moe_us as f64 / 1000.0,
                    pf_mtp_us as f64 / 1000.0,
                );
            }
            Ok(Some((total_hits, total_slots)))
        }

        /// Prefill `tokens` using Tensor Core + double-buffered PCIe chunked prefill (`T <= 2048`)
        /// for prompts with `>= 16` new tokens, or `B = 4` for short prompts / `--prefill-b1` / `--prefill-b4`.
        /// Reuses committed KV/DeltaNet/PLE/MTP prefix when `reuse_prefix` is true and `tokens` strictly
        /// extends `self.token_history`.
        ///
        /// Leaves the last prompt token's `248,320`-vocab logits in `self.scr.logits_full[0..vocab_size]`,
        /// updates `self.pos == tokens.len()`, and saves `self.scr.h_nextn_last`.
        pub fn prefill_prompt(
            &mut self,
            tokens: &[u32],
            reuse_prefix: bool,
            warm_mtp: bool,
        ) -> Result<PrefillStats, String> {
            if tokens.is_empty() {
                return Err("cannot prefill empty token sequence".to_string());
            }
            if tokens.len() >= self.config.max_ctx {
                return Err(format!(
                    "prompt length {} >= max_ctx {}",
                    tokens.len(),
                    self.config.max_ctx
                ));
            }
            let t0 = Instant::now();
            let need_mtp_sync = warm_mtp && self.has_mtp();

            let reuse_len = if reuse_prefix
                && !self.token_history.is_empty()
                && tokens.len() > self.token_history.len()
                && tokens.starts_with(&self.token_history)
                && (!need_mtp_sync || (self.mtp_kv_synced && self.mtp_kv_len + 1 == self.pos))
            {
                self.token_history.len()
            } else {
                0
            };

            if reuse_len == 0 {
                self.reset_state()?;
            }
            if !need_mtp_sync {
                self.mtp_kv_synced = false;
            }

            let new_len = tokens.len() - reuse_len;
            if !self.config.prefill_b1 && !self.config.prefill_b4 && new_len >= 64 {
                if let Some((total_hits, total_slots)) =
                    self.prefill_chunked(tokens, reuse_len, need_mtp_sync)?
                {
                    return Ok(PrefillStats {
                        prompt_tokens: tokens.len(),
                        cached_prefix_tokens: reuse_len,
                        prefilled_tokens: new_len,
                        elapsed_secs: t0.elapsed().as_secs_f64(),
                        vram_hits: total_hits,
                        total_slots,
                    });
                }
            }

            let chunk_step = if self.config.prefill_b1 {
                1
            } else {
                Q4_MAX_BATCH
            };
            let mut total_hits = 0usize;
            let mut total_slots = 0usize;
            let mut cursor = reuse_len;
            while cursor < tokens.len() {
                let end = (cursor + chunk_step).min(tokens.len());
                let chunk = &tokens[cursor..end];
                let is_last = end == tokens.len();
                let mode = if is_last {
                    LogitsMode::LastOnly
                } else {
                    LogitsMode::None
                };
                let (h, s) =
                    self.forward_tokens_mode(chunk, cursor, chunk.len() as i32, mode)?;
                total_hits += h;
                total_slots += s;

                if need_mtp_sync {
                    self.warm_mtp_for_prefill_chunk(chunk, cursor)?;
                }
                self.save_h_nextn_slot(chunk.len() - 1)?;
                self.token_history.extend_from_slice(chunk);
                self.pos = end;
                cursor = end;
            }
            self.stream.synchronize()?;

            Ok(PrefillStats {
                prompt_tokens: tokens.len(),
                cached_prefix_tokens: reuse_len,
                prefilled_tokens: new_len,
                elapsed_secs: t0.elapsed().as_secs_f64(),
                vram_hits: total_hits,
                total_slots,
            })
        }

        /// Generate streaming tokens from `prompt_tokens`, invoking `on_piece` with each complete UTF-8 chunk.
        pub fn generate_tokens_streaming<F>(
            &mut self,
            prompt_tokens: &[u32],
            params: &SamplingParams,
            reuse_prefix: bool,
            on_piece: F,
        ) -> Result<(String, GenerationStats), String>
        where
            F: FnMut(&str),
        {
            let use_mtp = params.enable_mtp.unwrap_or(self.config.enable_mtp) && self.has_mtp();
            let draft_k_cfg = params
                .mtp_draft_k
                .unwrap_or(self.config.mtp_draft_k)
                .clamp(1, 3);
            let mut rng = Rng::new(params.seed);

            // 1. Batched B=4 Prefill (with prefix reuse + batched Layer 40 MTP KV warm!)
            let pf = self.prefill_prompt(prompt_tokens, reuse_prefix, use_mtp)?;
            let mut total_vram_hits = pf.vram_hits;
            let mut total_expert_slots = pf.total_slots;

            let mut first_token_top10 = Vec::new();
            let can_gpu_topk = params.top_k > 0 && params.top_k <= 64;
            let first_tok = if params.capture_first_top10 {
                let vocab = self.vocab_size;
                self.scr
                    .logits_full
                    .copy_to_host_async(&mut self.host.logits_full[..vocab], &self.stream)?;
                self.stream.synchronize()?;
                let first_logits = &self.host.logits_full[..vocab];
                for (id, logit) in top_k_logits_info(first_logits, 10) {
                    let text = self.tokenizer.decode(&[id], false);
                    first_token_top10.push((id, text, logit));
                }
                sample_from_logits(
                    first_logits,
                    params.temperature,
                    params.top_k,
                    params.top_p,
                    &mut rng,
                )
            } else if params.temperature <= 0.0 {
                self.gpu_argmax_logits(false, 1)?[0]
            } else if can_gpu_topk {
                let dists = self.gpu_topk_sparse_probs(
                    false,
                    1,
                    params.temperature,
                    params.top_k,
                    params.top_p,
                )?;
                sample_sparse_categorical(&dists[0], &mut rng)
            } else {
                let vocab = self.vocab_size;
                self.scr
                    .logits_full
                    .copy_to_host_async(&mut self.host.logits_full[..vocab], &self.stream)?;
                self.stream.synchronize()?;
                sample_from_logits(
                    &self.host.logits_full[..vocab],
                    params.temperature,
                    params.top_k,
                    params.top_p,
                    &mut rng,
                )
            };

            // 2. Streaming Decode Loop (`B = 1` OR Layer 40 MTP `B = 1 + K` lossless verification)
            let t_decode = Instant::now();
            if self.prof_enabled {
                self.prof_calls = 0;
                self.prof_embd_us = 0;
                self.prof_wait_d2h_us = 0;
                self.prof_cpu_cold_us = 0;
                self.prof_cold_unique = 0;
                self.prof_cold_layers = 0;
                self.prof_swap_us = 0;
                self.prof_swaps = 0;
                self.prof_lm_head_us = 0;
            }
            let mut prof_mtp_draft_us = 0u64;
            let mut prof_mtp_commit_us = 0u64;
            let mut decoder = StreamingUtf8Decoder::new();
            let mut out_stream = StopStringStream::new(&params.stop_strings, on_piece);
            let mut generated_ids: Vec<u32> = Vec::with_capacity(params.max_tokens.min(1024));
            let mut finish_reason = "length".to_string();
            let mut mtp_rounds = 0usize;
            let mut mtp_drafted = 0usize;
            let mut mtp_accepted_drafts = 0usize;

            let mut done = params.max_tokens == 0;
            if !done {
                if self.tokenizer.is_stop_token(first_tok) {
                    finish_reason = "stop".to_string();
                    done = true;
                } else {
                    generated_ids.push(first_tok);
                    let bytes = self
                        .tokenizer
                        .token_bytes(first_tok, params.skip_special_tokens);
                    let piece = decoder.push_bytes(bytes);
                    if out_stream.push(&piece) {
                        finish_reason = "stop".to_string();
                        done = true;
                    } else if generated_ids.len() >= params.max_tokens {
                        finish_reason = "length".to_string();
                        done = true;
                    }
                }
            }

            let mut t_last = first_tok;
            // Fused Layer 40 MTP KV-refresh state: defers `verify_tokens[1..commit_count]` refresh
            // into the next round's `j = 0` batched call (`B = commit_count`, saving 1 full Layer 40 pass/round!).
            let mut pending_mtp_tokens = [0u32; Q4_MAX_BATCH];
            let mut pending_mtp_len = 0usize;
            let mut pending_mtp_start = 0usize;

            'decode: while !done && generated_ids.len() < params.max_tokens {
                if self.pos >= self.config.max_ctx {
                    finish_reason = "length".to_string();
                    break;
                }
                let remaining = params.max_tokens - generated_ids.len();
                let ctx_room = self.config.max_ctx.saturating_sub(self.pos);

                if !use_mtp || remaining <= 1 || ctx_room < 2 || !self.mtp_kv_synced {
                    debug_assert_eq!(pending_mtp_len, 0);
                    // --------------------------------------------------------
                    // Pure B = 1 Decode Path (immediate commit)
                    // --------------------------------------------------------
                    let step_pos = self.pos;
                    let (h, s) =
                        self.forward_tokens_mode(&[t_last], step_pos, 1, LogitsMode::LastOnly)?;
                    total_vram_hits += h;
                    total_expert_slots += s;

                    if use_mtp && self.mtp_kv_synced && step_pos > 0 {
                        // Keep Layer 40 MTP KV cache synced on the final token so Turn 2 can reuse prefix!
                        let h_ptr = self.scr.h_nextn_last.as_ptr();
                        self.run_mtp_forward_raw(&[t_last], h_ptr, step_pos - 1, false)?;
                        self.mtp_kv_len = step_pos;
                    } else if !use_mtp {
                        self.mtp_kv_synced = false;
                    }

                    self.save_h_nextn_slot(0)?;
                    self.token_history.push(t_last);
                    self.pos += 1;

                    let next_tok = if params.temperature <= 0.0 {
                        self.gpu_argmax_logits(false, 1)?[0]
                    } else if can_gpu_topk {
                        let dists = self.gpu_topk_sparse_probs(
                            false,
                            1,
                            params.temperature,
                            params.top_k,
                            params.top_p,
                        )?;
                        sample_sparse_categorical(&dists[0], &mut rng)
                    } else {
                        let vocab = self.vocab_size;
                        self.scr
                            .logits_full
                            .copy_to_host_async(&mut self.host.logits_full[..vocab], &self.stream)?;
                        self.stream.synchronize()?;
                        sample_from_logits(
                            &self.host.logits_full[..vocab],
                            params.temperature,
                            params.top_k,
                            params.top_p,
                            &mut rng,
                        )
                    };

                    if self.tokenizer.is_stop_token(next_tok) {
                        finish_reason = "stop".to_string();
                        break 'decode;
                    }
                    generated_ids.push(next_tok);
                    let bytes = self
                        .tokenizer
                        .token_bytes(next_tok, params.skip_special_tokens);
                    let piece = decoder.push_bytes(bytes);
                    if out_stream.push(&piece) {
                        finish_reason = "stop".to_string();
                        break 'decode;
                    }
                    if generated_ids.len() >= params.max_tokens {
                        finish_reason = "length".to_string();
                        break 'decode;
                    }
                    t_last = next_tok;
                } else {
                    // --------------------------------------------------------
                    // Lossless Shortlist Layer 40 MTP Speculative Round
                    // (Fused KV-refresh + Draft-0 + Zero-Alloc Sparse Sampling)
                    // --------------------------------------------------------
                    let max_draft = draft_k_cfg.min(remaining - 1).min(ctx_room - 1).min(3);
                    let mtp_base = self.mtp_kv_len; // == self.pos - 1

                    let mut draft_tokens = Vec::with_capacity(max_draft);
                    let mut draft_sparse_probs: Vec<Vec<(u32, f32)>> = Vec::with_capacity(max_draft);
                    let mut cur_tok = t_last;
                    let mut prev_mtp_slot = 0usize;

                    let t_md0 = if self.prof_enabled { Some(Instant::now()) } else { None };
                    let suffix_hit = if self.config.enable_suffix_draft && params.temperature <= 0.0 {
                        lookup_ngram_suffix(&self.token_history, cur_tok, max_draft)
                    } else {
                        None
                    };
                    if let Some((suf_k, suf_toks)) = suffix_hit {
                        // Zero-cost N-gram suffix draft: still flush `[pending_mtp_tokens..., t_last]`
                        // into Layer 40 MTP KV (`need_short_logits = false`) so future MTP rounds stay
                        // 100% synced, while skipping `lm_head_short` and all `j = 1..max_draft` passes!
                        if pending_mtp_len > 0 {
                            let j0_batch = pending_mtp_len + 1;
                            let mut j0_toks = [0u32; Q4_MAX_BATCH];
                            j0_toks[..pending_mtp_len]
                                .copy_from_slice(&pending_mtp_tokens[..pending_mtp_len]);
                            j0_toks[pending_mtp_len] = cur_tok;
                            let h_ptr = self.scr.h_nextn_batch.as_ptr();
                            self.run_mtp_forward_raw(
                                &j0_toks[..j0_batch],
                                h_ptr,
                                pending_mtp_start,
                                false,
                            )?;
                            pending_mtp_len = 0;
                        } else {
                            let h_ptr = self.scr.h_nextn_last.as_ptr();
                            self.run_mtp_forward_raw(&[cur_tok], h_ptr, mtp_base, false)?;
                        }
                        for &d_tok in &suf_toks[..suf_k] {
                            draft_tokens.push(d_tok);
                            if self.tokenizer.is_stop_token(d_tok) {
                                break;
                            }
                        }
                    } else {
                        let mut cum_prob = 1.0f32;
                        for j in 0..max_draft {
                            if j == 0 && pending_mtp_len > 0 {
                                // Fused KV-refresh (`verify_tokens[1..commit_count]`) + Draft-0 (`t_last`)
                                // using contiguous `self.scr.h_nextn_batch[0..commit_count]` (ZERO copies!).
                                let j0_batch = pending_mtp_len + 1;
                                let mut j0_toks = [0u32; Q4_MAX_BATCH];
                                j0_toks[..pending_mtp_len]
                                    .copy_from_slice(&pending_mtp_tokens[..pending_mtp_len]);
                                j0_toks[pending_mtp_len] = cur_tok;
                                let h_ptr = self.scr.h_nextn_batch.as_ptr();
                                self.run_mtp_forward_raw(
                                    &j0_toks[..j0_batch],
                                    h_ptr,
                                    pending_mtp_start,
                                    true,
                                )?;
                                pending_mtp_len = 0;
                                prev_mtp_slot = j0_batch - 1;
                            } else {
                                let h_ptr = if j == 0 {
                                    self.scr.h_nextn_last.as_ptr()
                                } else {
                                    // Copy `prev_mtp_slot` of `mtp_x4` into disjoint `mtp_h_in_buf` so
                                    // `d_h_x4` and `d_x4_out` (`mtp_x4`) never alias inside `eh_proj`.
                                    let mtp = self.mtp.as_mut().unwrap();
                                    let src_ptr = unsafe {
                                        mtp.mtp_x4.as_ptr().add(prev_mtp_slot * 8192)
                                    };
                                    check_cuda(
                                        unsafe {
                                            qwen4_gpu_memcpy_d2d_async(
                                                mtp.mtp_h_in_buf.as_mut_ptr() as *mut c_void,
                                                src_ptr as *const c_void,
                                                8192 * std::mem::size_of::<f32>(),
                                                self.stream.as_ptr(),
                                            )
                                        },
                                        "mtp_chain_h_in",
                                    )?;
                                    mtp.mtp_h_in_buf.as_ptr()
                                };
                                self.run_mtp_forward_raw(&[cur_tok], h_ptr, mtp_base + j, true)?;
                                prev_mtp_slot = 0;
                            }

                            let use_short_head = !self.short16k_ids.is_empty();
                            let need_conf = self.config.adaptive_mtp && (j + 1 < max_draft);
                            let (d_tok, draft_prob) = if params.temperature <= 0.0 {
                                if need_conf {
                                    let (ids, probs) =
                                        self.gpu_argmax_conf_logits(use_short_head, 1)?;
                                    let tok = if use_short_head {
                                        self.short16k_ids[ids[0] as usize]
                                    } else {
                                        ids[0]
                                    };
                                    (tok, probs[0])
                                } else if use_short_head {
                                    let idx = self.gpu_argmax_logits(true, 1)?[0] as usize;
                                    (self.short16k_ids[idx], 1.0)
                                } else {
                                    (self.gpu_argmax_logits(false, 1)?[0], 1.0)
                                }
                            } else if can_gpu_topk {
                                let q_sparse = self
                                    .gpu_topk_sparse_probs(
                                        use_short_head,
                                        1,
                                        params.temperature,
                                        params.top_k,
                                        params.top_p,
                                    )?
                                    .pop()
                                    .unwrap();
                                let tok = sample_sparse_categorical(&q_sparse, &mut rng);
                                let prob = q_sparse
                                    .iter()
                                    .find(|&&(id, _)| id == tok)
                                    .map(|&(_, p)| p)
                                    .unwrap_or(0.0);
                                draft_sparse_probs.push(q_sparse);
                                (tok, prob)
                            } else if use_short_head {
                                let sk = self.short16k_ids.len();
                                self.scr.logits_short.copy_to_host_async(
                                    &mut self.host.logits_short[..sk],
                                    &self.stream,
                                )?;
                                self.stream.synchronize()?;
                                let q_sparse = sparse_filtered_probs_sorted_ids(
                                    &self.host.logits_short[..sk],
                                    Some(&self.short16k_ids),
                                    params.temperature,
                                    params.top_k,
                                    params.top_p,
                                );
                                let tok = sample_sparse_categorical(&q_sparse, &mut rng);
                                let prob = q_sparse
                                    .iter()
                                    .find(|&&(id, _)| id == tok)
                                    .map(|&(_, p)| p)
                                    .unwrap_or(0.0);
                                draft_sparse_probs.push(q_sparse);
                                (tok, prob)
                            } else {
                                let vocab = self.vocab_size;
                                self.scr.logits_full.copy_to_host_async(
                                    &mut self.host.logits_full[..vocab],
                                    &self.stream,
                                )?;
                                self.stream.synchronize()?;
                                let q_sparse = sparse_filtered_probs_sorted_ids(
                                    &self.host.logits_full[..vocab],
                                    None,
                                    params.temperature,
                                    params.top_k,
                                    params.top_p,
                                );
                                let tok = sample_sparse_categorical(&q_sparse, &mut rng);
                                let prob = q_sparse
                                    .iter()
                                    .find(|&&(id, _)| id == tok)
                                    .map(|&(_, p)| p)
                                    .unwrap_or(0.0);
                                draft_sparse_probs.push(q_sparse);
                                (tok, prob)
                            };

                            draft_tokens.push(d_tok);
                            cur_tok = d_tok;
                            if self.tokenizer.is_stop_token(d_tok) {
                                break;
                            }
                            if need_conf {
                                cum_prob *= draft_prob;
                                // Confidence-gated adaptive burst length:
                                // - Only draft `j = 1` (`K = 2`) when `p_0 >= 0.45`
                                // - Only draft `j = 2` (`K = 3`) when `p_0 * p_1 >= 0.55`
                                // Keeps full `K = 3` (`3.0-3.2 tok/step`) on code/math while avoiding
                                // wasted cold CPU experts on high-entropy creative prose!
                                if (j == 0 && cum_prob < 0.45) || (j == 1 && cum_prob < 0.55) {
                                    break;
                                }
                            }
                        }
                    }

                    if let Some(t0) = t_md0 {
                        prof_mtp_draft_us += t0.elapsed().as_micros() as u64;
                    }
                    let k_draft = draft_tokens.len();
                    let verify_b = 1 + k_draft;
                    let mut verify_tokens = [0u32; Q4_MAX_BATCH];
                    verify_tokens[0] = t_last;
                    for j in 0..k_draft {
                        verify_tokens[1 + j] = draft_tokens[j];
                    }

                    // Target B = 1 + k_draft verification pass (verify-only: accept_count = -1!)
                    let (h, s) = self.forward_tokens_mode(
                        &verify_tokens[..verify_b],
                        self.pos,
                        -1,
                        LogitsMode::All,
                    )?;
                    total_vram_hits += h;
                    total_expert_slots += s;

                    // Exact lossless verification (greedy GPU argmax OR zero-alloc sparse rejection sampling)
                    let (acc, emitted_tokens): (usize, Vec<u32>) = if params.temperature <= 0.0 {
                        let target_ids = self.gpu_argmax_logits(false, verify_b)?;
                        let mut acc = 0usize;
                        let mut emitted = Vec::with_capacity(verify_b);
                        let mut matched_all = true;
                        for j in 0..k_draft {
                            if target_ids[j] == draft_tokens[j] {
                                emitted.push(draft_tokens[j]);
                                acc += 1;
                            } else {
                                emitted.push(target_ids[j]);
                                matched_all = false;
                                break;
                            }
                        }
                        if matched_all {
                            emitted.push(target_ids[k_draft]);
                        }
                        (acc, emitted)
                    } else if can_gpu_topk {
                        let target_sparse = self.gpu_topk_sparse_probs(
                            false,
                            verify_b,
                            params.temperature,
                            params.top_k,
                            params.top_p,
                        )?;
                        verify_sparse_draft_lossless(
                            &draft_tokens,
                            &draft_sparse_probs,
                            &target_sparse,
                            &mut rng,
                        )
                    } else {
                        let vocab = self.vocab_size;
                        self.scr.logits_full.copy_to_host_async(
                            &mut self.host.logits_full[..verify_b * vocab],
                            &self.stream,
                        )?;
                        self.stream.synchronize()?;
                        let mut target_sparse = Vec::with_capacity(verify_b);
                        for i in 0..verify_b {
                            let row = &self.host.logits_full[i * vocab..(i + 1) * vocab];
                            target_sparse.push(sparse_filtered_probs_sorted_ids(
                                row,
                                None,
                                params.temperature,
                                params.top_k,
                                params.top_p,
                            ));
                        }
                        verify_sparse_draft_lossless(
                            &draft_tokens,
                            &draft_sparse_probs,
                            &target_sparse,
                            &mut rng,
                        )
                    };

                    mtp_rounds += 1;
                    mtp_drafted += k_draft;
                    mtp_accepted_drafts += acc;

                    // Emit accepted tokens + final/bonus token, stopping cleanly on stop token / max_tokens
                    let mut commit_count = acc + 1;
                    for (idx, &tok) in emitted_tokens.iter().enumerate() {
                        if self.tokenizer.is_stop_token(tok) {
                            finish_reason = "stop".to_string();
                            commit_count = idx + 1;
                            done = true;
                            break;
                        }
                        generated_ids.push(tok);
                        let bytes = self
                            .tokenizer
                            .token_bytes(tok, params.skip_special_tokens);
                        let piece = decoder.push_bytes(bytes);
                        if out_stream.push(&piece) {
                            finish_reason = "stop".to_string();
                            commit_count = idx + 1;
                            done = true;
                            break;
                        }
                        if generated_ids.len() >= params.max_tokens {
                            finish_reason = "length".to_string();
                            commit_count = idx + 1;
                            done = true;
                            break;
                        }
                    }

                    let t_mc0 = if self.prof_enabled { Some(Instant::now()) } else { None };
                    // Atomic commit of exact `commit_count` (1..=4) slots across 30 DeltaNet + Layer 1 PLE!
                    self.commit_speculative(commit_count as i32)?;
                    self.token_history
                        .extend_from_slice(&verify_tokens[..commit_count]);
                    self.pos += commit_count;
                    self.save_h_nextn_slot(commit_count - 1)?;
                    self.mtp_kv_len = mtp_base + commit_count;

                    // Keep Layer 40 MTP KV cache 1-to-1 aligned (`mtp_kv_len == self.pos - 1`):
                    //   - Slot `mtp_base + 0` already holds exact `(t_last, old_h_nextn_last)` from draft step 0!
                    //   - When another MTP round follows immediately, defer slots `1..commit_count` so they
                    //     fuse with next round's `j = 0` draft into ONE single `B = commit_count` Layer 40 call!
                    let next_remaining = params.max_tokens.saturating_sub(generated_ids.len());
                    let next_ctx_room = self.config.max_ctx.saturating_sub(self.pos);
                    let will_run_next_mtp = !done && next_remaining > 1 && next_ctx_room >= 2;
                    if commit_count > 1 {
                        if will_run_next_mtp {
                            pending_mtp_len = commit_count - 1;
                            pending_mtp_tokens[..pending_mtp_len]
                                .copy_from_slice(&verify_tokens[1..commit_count]);
                            pending_mtp_start = mtp_base + 1;
                        } else {
                            let h_ptr = self.scr.h_nextn_batch.as_ptr();
                            self.run_mtp_forward_raw(
                                &verify_tokens[1..commit_count],
                                h_ptr,
                                mtp_base + 1,
                                false,
                            )?;
                        }
                    }
                    if let Some(t0) = t_mc0 {
                        if self.prof_enabled {
                            self.stream.synchronize()?;
                        }
                        prof_mtp_commit_us += t0.elapsed().as_micros() as u64;
                    }

                    if done {
                        break 'decode;
                    }
                    t_last = emitted_tokens[commit_count - 1];
                }
            }
            debug_assert_eq!(pending_mtp_len, 0);

            let tail = decoder.flush();
            if !tail.is_empty() {
                let _ = out_stream.push(&tail);
            }
            out_stream.flush();
            self.stream.synchronize()?;

            let decode_secs = t_decode.elapsed().as_secs_f64();
            if self.prof_enabled && self.prof_calls > 0 {
                let n = self.prof_calls as f64;
                eprintln!(
                    "[PROFILE] calls={} | total={:.2}ms/step | embd={:.2}ms | gpu_wait_d2h={:.2}ms | cpu_cold={:.2}ms ({:.1} uniq/{:.1} coldL) | swap={:.2}ms ({} sw) | lm_head={:.2}ms | mtp_draft={:.2}ms | mtp_commit={:.2}ms",
                    self.prof_calls,
                    (decode_secs * 1000.0) / n,
                    (self.prof_embd_us as f64 / 1000.0) / n,
                    (self.prof_wait_d2h_us as f64 / 1000.0) / n,
                    (self.prof_cpu_cold_us as f64 / 1000.0) / n,
                    self.prof_cold_unique as f64 / n,
                    self.prof_cold_layers as f64 / n,
                    (self.prof_swap_us as f64 / 1000.0) / n,
                    self.prof_swaps,
                    (self.prof_lm_head_us as f64 / 1000.0) / n,
                    (prof_mtp_draft_us as f64 / 1000.0) / n,
                    (prof_mtp_commit_us as f64 / 1000.0) / n,
                );
            }
            let prefill_tps = if pf.elapsed_secs > 0.0 && pf.prefilled_tokens > 0 {
                pf.prefilled_tokens as f64 / pf.elapsed_secs
            } else {
                0.0
            };
            let decode_tokens = generated_ids.len().saturating_sub(1);
            let decode_tps = if decode_secs > 0.0 && decode_tokens > 0 {
                decode_tokens as f64 / decode_secs
            } else {
                0.0
            };
            let vram_hit_pct = if total_expert_slots > 0 {
                100.0 * (total_vram_hits as f64) / (total_expert_slots as f64)
            } else {
                100.0
            };
            let mtp_avg_emitted_per_round = if mtp_rounds > 0 {
                (mtp_rounds + mtp_accepted_drafts) as f64 / mtp_rounds as f64
            } else {
                1.0
            };

            let stats = GenerationStats {
                prompt_tokens: pf.prompt_tokens,
                cached_prefix_tokens: pf.cached_prefix_tokens,
                prefilled_tokens: pf.prefilled_tokens,
                prefill_secs: pf.elapsed_secs,
                prefill_tps,
                generated_tokens: generated_ids.len(),
                decode_secs,
                decode_tps,
                total_vram_expert_hits: total_vram_hits,
                total_expert_slots,
                vram_hit_pct,
                mtp_rounds,
                mtp_drafted,
                mtp_accepted_drafts,
                mtp_avg_emitted_per_round,
                finish_reason,
                generated_token_ids: generated_ids,
                first_token_top10,
            };

            Ok((out_stream.into_output(), stats))
        }

        /// Format `messages` with the Qwen4 chat template, tokenize, and stream the reply.
        pub fn generate_chat_streaming<F>(
            &mut self,
            messages: &[ChatMessage],
            enable_thinking: bool,
            params: &SamplingParams,
            reuse_prefix: bool,
            on_piece: F,
        ) -> Result<(String, GenerationStats), String>
        where
            F: FnMut(&str),
        {
            let formatted = self.tokenizer.format_chat(messages, enable_thinking);
            let prompt_tokens = self.tokenizer.encode(&formatted);
            self.generate_tokens_streaming(&prompt_tokens, params, reuse_prefix, on_piece)
        }

        /// Diagnostic: (1) Exact sub-step `B=1` vs `B=4` parity trace on 4 tokens across Layers 0..39,
        /// and (2) Real activation crest-factor (`max/rms`) + Q4 vs exact GGUF F32 matmul Cosine audit!
        pub fn run_diagnostic(&mut self, tokens: &[u32]) -> Result<(), String> {
            let n = tokens.len().min(4);
            if n < 2 {
                return Err("diagnostic needs at least 2 tokens".to_string());
            }
            let toks = &tokens[..n];
            eprintln!("\n=== [DIAG 1] Sub-Step Parity Audit: {n}x B=1 vs 1x B={n} (tokens={toks:?}) ===");

            let d2h_vec = |buf: &CudaBuf<f32>, off: usize, len: usize, st: &CudaStream| -> Result<Vec<f32>, String> {
                let mut full = vec![0.0f32; off + len];
                buf.copy_to_host_async(&mut full, st)?;
                st.synchronize()?;
                Ok(full[off..off + len].to_vec())
            };
            let diff_stats = |a: &[f32], b: &[f32]| -> (f32, f64) {
                let mut max_d = 0.0f32;
                let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
                for (&x, &y) in a.iter().zip(b.iter()) {
                    max_d = max_d.max((x - y).abs());
                    dot += (x as f64) * (y as f64);
                    na += (x as f64) * (x as f64);
                    nb += (y as f64) * (y as f64);
                }
                let cos = if na > 0.0 && nb > 0.0 {
                    dot / (na.sqrt() * nb.sqrt())
                } else {
                    1.0
                };
                (max_d, cos)
            };
            let crest = |v: &[f32]| -> (f32, f32, f32) {
                let mut mx = 0.0f32;
                let mut s2 = 0.0f64;
                for &x in v {
                    mx = mx.max(x.abs());
                    s2 += (x as f64) * (x as f64);
                }
                let rms = (s2 / (v.len().max(1) as f64)).sqrt() as f32;
                (mx, rms, if rms > 1e-12 { mx / rms } else { 0.0 })
            };

            // Trace helper: runs `forward_tokens_mode` up to all layers while recording probes for last token `tok_slot`
            let run_and_probe = |eng: &mut Self,
                                 seq: &[u32],
                                 step_b: usize|
             -> Result<Vec<(String, Vec<f32>)>, String> {
                eng.reset_state()?;
                let mut probes: Vec<(String, Vec<f32>)> = Vec::new();
                let mut cur = 0usize;
                while cur < seq.len() {
                    let end = (cur + step_b).min(seq.len());
                    let chunk = &seq[cur..end];
                    let is_last_chunk = end == seq.len();
                    let batch = chunk.len();
                    let last_slot = batch - 1;
                    let batch_i32 = batch as i32;
                    let s = eng.stream.as_ptr();

                    for (i, &tok) in chunk.iter().enumerate() {
                        let dst = &mut eng.host.tok_embd[i * QWEN4_HIDDEN..(i + 1) * QWEN4_HIDDEN];
                        eng.gguf
                            .load_tensor_row_f32("token_embd.weight", tok as usize, dst)?;
                    }
                    eng.scr.tok_embd.copy_from_host_async(
                        &eng.host.tok_embd[..batch * QWEN4_HIDDEN],
                        &eng.stream,
                    )?;
                    check_cuda(
                        unsafe {
                            qwen4_gpu_embed_init_x4(
                                eng.scr.tok_embd.as_ptr(),
                                batch_i32,
                                eng.scr.x4.as_mut_ptr(),
                                s,
                            )
                        },
                        "diag_embed",
                    )?;
                    if let Some(ref ple) = eng.ple {
                        let ple_view = eng.gguf.engram_ple_view()?;
                        ple.meta.compute_rows(
                            &eng.token_history,
                            chunk,
                            cur,
                            &mut eng.host.ple_rows[..batch * ple.meta.n_heads],
                        );
                        ple.meta.gather_embeddings(
                            &ple_view,
                            &eng.host.ple_rows[..batch * ple.meta.n_heads],
                            batch,
                            &mut eng.host.ple_emb[..batch * QWEN4_HIDDEN],
                        );
                        eng.scr.ple_emb.copy_from_host_async(
                            &eng.host.ple_emb[..batch * QWEN4_HIDDEN],
                            &eng.stream,
                        )?;
                    }
                    let keep_k_i32 = eng.config.keep_k as i32;
                    let mut cold_list: Vec<(usize, u8, [f32; Q4_MAX_BATCH])> = Vec::with_capacity(32);

                    for l in 0..TRUNK_LAYERS {
                        let capture_sub = is_last_chunk && l <= 4;
                        if let Some(ref mut ple) = eng.ple {
                            if l == ple.meta.layer_idx {
                                check_cuda(
                                    unsafe {
                                        qwen4_gpu_ple_block_b(
                                            eng.scr.ple_emb.as_ptr(),
                                            ple.ple_key_bf16.as_ptr(),
                                            ple.ple_val_bf16.as_ptr(),
                                            ple.norm_key.as_ptr(),
                                            ple.norm_query.as_ptr(),
                                            ple.norm_conv.as_ptr(),
                                            ple.conv1d.as_ptr(),
                                            batch_i32,
                                            batch_i32,
                                            eng.rms_eps,
                                            ple.conv_hist.as_mut_ptr(),
                                            ple.scratch.as_mut_ptr() as *mut c_void,
                                            ple.norm_out.as_mut_ptr(),
                                            eng.scr.x4.as_mut_ptr(),
                                            s,
                                        )
                                    },
                                    "diag_ple",
                                )?;
                                if capture_sub {
                                    probes.push((
                                        format!("L{l}.ple_x4"),
                                        d2h_vec(&eng.scr.x4, last_slot * 8192, 8192, &eng.stream)?,
                                    ));
                                }
                            }
                        }

                        let layer = &mut eng.layers[l];
                        hc_pre_dispatch(
                            &layer.hc_attn,
                            eng.scr.x4.as_ptr(),
                            batch_i32,
                            eng.rms_eps,
                            eng.scr.hc_scr.as_mut_ptr() as *mut c_void,
                            eng.scr.h_in.as_mut_ptr(),
                            eng.scr.inject.as_mut_ptr(),
                            s,
                            "diag_hc_attn_pre",
                        )?;
                        if capture_sub {
                            probes.push((
                                format!("L{l}.hc_attn_h_in"),
                                d2h_vec(&eng.scr.h_in, last_slot * 2048, 2048, &eng.stream)?,
                            ));
                        }
                        let diag_attn_g32 = match &layer.attn {
                            GpuLayerAttn::DeltaNet { qkv_gate, .. } => qkv_gate.is_g32(),
                            GpuLayerAttn::Qsa { q_proj, .. } => q_proj.is_g32(),
                        };
                        quant_x_2k(
                            eng.scr.h_in.as_ptr(),
                            batch_i32,
                            diag_attn_g32,
                            &mut eng.scr,
                            s,
                            "diag_q_attn",
                        )?;
                        match &mut layer.attn {
                            GpuLayerAttn::DeltaNet {
                                qkv_gate,
                                beta_alpha,
                                conv1d,
                                ssm_a,
                                dt_bias,
                                ssm_norm,
                                ssm_out,
                                s_state,
                                conv_hist,
                                wy_raw_qkv,
                                wy_k,
                                wy_cum_g,
                                wy_deltas,
                            } => {
                                gemv_mat_rows(
                                    qkv_gate,
                                    0,
                                    8192,
                                    batch_i32,
                                    false,
                                    wy_raw_qkv.as_mut_ptr(),
                                    &eng.scr,
                                    Q4_ACT_NONE,
                                    s,
                                    "diag_dn_qkv",
                                )?;
                                gemv_mat_rows(
                                    qkv_gate,
                                    8192,
                                    4096,
                                    batch_i32,
                                    false,
                                    eng.scr.dn_z_gate.as_mut_ptr(),
                                    &eng.scr,
                                    Q4_ACT_NONE,
                                    s,
                                    "diag_dn_z",
                                )?;
                                check_cuda(
                                    unsafe {
                                        qwen4_gpu_beta_alpha_f32_b(
                                            beta_alpha.as_ptr(),
                                            eng.scr.h_in.as_ptr(),
                                            batch_i32,
                                            eng.scr.dn_beta.as_mut_ptr(),
                                            eng.scr.dn_alpha.as_mut_ptr(),
                                            s,
                                        )
                                    },
                                    "diag_dn_ba",
                                )?;
                                if capture_sub {
                                    probes.push((
                                        format!("L{l}.dn_raw_qkv"),
                                        d2h_vec(wy_raw_qkv, last_slot * 8192, 8192, &eng.stream)?,
                                    ));
                                    probes.push((
                                        format!("L{l}.dn_beta"),
                                        d2h_vec(&eng.scr.dn_beta, last_slot * 32, 32, &eng.stream)?,
                                    ));
                                }
                                check_cuda(
                                    unsafe {
                                        qwen4_gpu_deltanet_wy_b4(
                                            wy_raw_qkv.as_ptr(),
                                            eng.scr.dn_alpha.as_ptr(),
                                            eng.scr.dn_beta.as_ptr(),
                                            eng.scr.dn_z_gate.as_ptr(),
                                            conv1d.as_ptr(),
                                            ssm_a.as_ptr(),
                                            dt_bias.as_ptr(),
                                            ssm_norm.as_ptr(),
                                            eng.rms_eps,
                                            batch_i32,
                                            batch_i32,
                                            GDN_FLAGS,
                                            s_state.as_mut_ptr(),
                                            conv_hist.as_mut_ptr(),
                                            eng.scr.dn_qkv_scr.as_mut_ptr(),
                                            wy_k.as_mut_ptr(),
                                            wy_cum_g.as_mut_ptr(),
                                            wy_deltas.as_mut_ptr(),
                                            eng.scr.dn_y.as_mut_ptr(),
                                            s,
                                        )
                                    },
                                    "diag_dn_wy",
                                )?;
                                if capture_sub {
                                    probes.push((
                                        format!("L{l}.dn_y"),
                                        d2h_vec(&eng.scr.dn_y, last_slot * 4096, 4096, &eng.stream)?,
                                    ));
                                }
                                quant_x_4k(
                                    eng.scr.dn_y.as_ptr(),
                                    batch_i32,
                                    ssm_out.is_g32(),
                                    &mut eng.scr,
                                    s,
                                    "diag_dn_oq",
                                )?;
                                gemv_mat_rows(
                                    ssm_out,
                                    0,
                                    ssm_out.rows,
                                    batch_i32,
                                    true,
                                    eng.scr.h_out.as_mut_ptr(),
                                    &eng.scr,
                                    Q4_ACT_NONE,
                                    s,
                                    "diag_dn_out",
                                )?;
                            }
                            GpuLayerAttn::Qsa {
                                q_proj,
                                k_proj,
                                v_proj,
                                q_norm,
                                k_norm,
                                o_proj,
                                k_cache,
                                v_cache,
                            } => {
                                gemv_mat_rows(
                                    q_proj,
                                    0,
                                    q_proj.rows,
                                    batch_i32,
                                    false,
                                    eng.scr.q_full.as_mut_ptr(),
                                    &eng.scr,
                                    Q4_ACT_NONE,
                                    s,
                                    "diag_qsa_q",
                                )?;
                                gemv_mat_rows(
                                    k_proj,
                                    0,
                                    k_proj.rows,
                                    batch_i32,
                                    false,
                                    eng.scr.k_new.as_mut_ptr(),
                                    &eng.scr,
                                    Q4_ACT_NONE,
                                    s,
                                    "diag_qsa_k",
                                )?;
                                gemv_mat_rows(
                                    v_proj,
                                    0,
                                    v_proj.rows,
                                    batch_i32,
                                    false,
                                    eng.scr.v_new.as_mut_ptr(),
                                    &eng.scr,
                                    Q4_ACT_NONE,
                                    s,
                                    "diag_qsa_v",
                                )?;
                                check_cuda(
                                    unsafe {
                                        qwen4_gpu_qsa_decode_quant(
                                            eng.scr.q_full.as_ptr(),
                                            ptr::null(),
                                            eng.scr.k_new.as_ptr(),
                                            eng.scr.v_new.as_ptr(),
                                            q_norm.as_ptr(),
                                            k_norm.as_ptr(),
                                            k_cache.as_mut_ptr() as *mut c_void,
                                            v_cache.as_mut_ptr() as *mut c_void,
                                            eng.config.kv_mode.k_fmt_id(),
                                            eng.config.kv_mode.v_fmt_id(),
                                            0,
                                            ptr::null(),
                                            ptr::null(),
                                            ptr::null(),
                                            cur as i32,
                                            (cur + batch) as i32,
                                            0,
                                            batch_i32,
                                            eng.rope_dim,
                                            eng.rope_theta,
                                            eng.rms_eps,
                                            QSA_GATE_INTERLEAVED,
                                            eng.scr.qsa_o.as_mut_ptr(),
                                            s,
                                        )
                                    },
                                    "diag_qsa_dec_quant",
                                )?;
                                if capture_sub {
                                    probes.push((
                                        format!("L{l}.qsa_o"),
                                        d2h_vec(&eng.scr.qsa_o, last_slot * 4096, 4096, &eng.stream)?,
                                    ));
                                }
                                quant_x_4k(
                                    eng.scr.qsa_o.as_ptr(),
                                    batch_i32,
                                    o_proj.is_g32(),
                                    &mut eng.scr,
                                    s,
                                    "diag_qsa_oq",
                                )?;
                                gemv_mat_rows(
                                    o_proj,
                                    0,
                                    o_proj.rows,
                                    batch_i32,
                                    true,
                                    eng.scr.h_out.as_mut_ptr(),
                                    &eng.scr,
                                    Q4_ACT_NONE,
                                    s,
                                    "diag_qsa_o",
                                )?;
                            }
                        }
                        if capture_sub {
                            probes.push((
                                format!("L{l}.attn_h_out"),
                                d2h_vec(&eng.scr.h_out, last_slot * 2048, 2048, &eng.stream)?,
                            ));
                        }
                        check_cuda(
                            unsafe {
                                qwen4_gpu_hc_post(
                                    eng.scr.x4.as_ptr(),
                                    eng.scr.h_out.as_ptr(),
                                    eng.scr.inject.as_ptr(),
                                    batch_i32,
                                    eng.scr.x4.as_mut_ptr(),
                                    s,
                                )
                            },
                            "diag_hc_ap",
                        )?;
                        hc_pre_dispatch(
                            &layer.hc_ffn,
                            eng.scr.x4.as_ptr(),
                            batch_i32,
                            eng.rms_eps,
                            eng.scr.hc_scr.as_mut_ptr() as *mut c_void,
                            eng.scr.h_in.as_mut_ptr(),
                            eng.scr.inject.as_mut_ptr(),
                            s,
                            "diag_hc_fp",
                        )?;
                        if capture_sub {
                            probes.push((
                                format!("L{l}.hc_ffn_h_in"),
                                d2h_vec(&eng.scr.h_in, last_slot * 2048, 2048, &eng.stream)?,
                            ));
                        }
                        quant_x_2k(
                            eng.scr.h_in.as_ptr(),
                            batch_i32,
                            layer.sh_gate.is_g32(),
                            &mut eng.scr,
                            s,
                            "diag_qf",
                        )?;
                        shared_expert_dispatch(
                            &layer.sh_gate,
                            &layer.sh_up,
                            &layer.sh_down,
                            &layer.sh_gate_w,
                            batch_i32,
                            &mut eng.scr,
                            0,
                            s,
                            "diag_sh",
                        )?;
                        if capture_sub {
                            probes.push((
                                format!("L{l}.sh_out"),
                                d2h_vec(&eng.scr.sh_out, last_slot * 2048, 2048, &eng.stream)?,
                            ));
                        }
                        check_cuda(
                            unsafe {
                                qwen4_gpu_router_top8_256_bf16(
                                    layer.router_w_bf16.as_ptr(),
                                    ptr::null(),
                                    eng.scr.h_in.as_ptr(),
                                    batch_i32,
                                    ROUTER_MODE_SOFTMAX,
                                    1,
                                    eng.routed_scaling_factor,
                                    eng.scr.r_scr.as_mut_ptr(),
                                    eng.scr.top8_ids.as_mut_ptr(),
                                    eng.scr.top8_wts.as_mut_ptr(),
                                    s,
                                )
                            },
                            "diag_rtr",
                        )?;
                        check_cuda(
                            unsafe {
                                qwen4_gpu_wht_quant_2048(
                                    eng.scr.h_in.as_ptr(),
                                    layer.signs_in.as_ptr(),
                                    batch_i32,
                                    eng.scr.moe_xi8.as_mut_ptr(),
                                    eng.scr.moe_xsc.as_mut_ptr(),
                                    s,
                                )
                            },
                            "diag_wht",
                        )?;
                        eng.scr.top8_ids.copy_to_host_async(&mut eng.host.top8_ids[..batch * 8], &eng.stream)?;
                        eng.scr.top8_wts.copy_to_host_async(&mut eng.host.top8_wts[..batch * 8], &eng.stream)?;
                        eng.scr.moe_xi8.copy_to_host_async(&mut eng.host.moe_xi8[..batch * 512], &eng.stream)?;
                        eng.scr.moe_xsc.copy_to_host_async(&mut eng.host.moe_xsc[..batch], &eng.stream)?;
                        eng.stream.synchronize()?;

                        check_cuda(
                            unsafe {
                                qwen4_gpu_moe_fast_b(
                                    eng.scr.top8_ids.as_ptr(),
                                    eng.scr.top8_wts.as_ptr(),
                                    layer.d_q4_ptrs.as_ptr() as *const *const u8,
                                    layer.d_b2_ptrs.as_ptr() as *const *const u8,
                                    layer.d_l1_ptrs.as_ptr() as *const *const u8,
                                    eng.scr.moe_xi8.as_ptr(),
                                    eng.scr.moe_xsc.as_ptr(),
                                    keep_k_i32,
                                    batch_i32,
                                    eng.scr.moe_fast_scr.as_mut_ptr() as *mut c_void,
                                    eng.scr.moe_y_rot.as_mut_ptr(),
                                    eng.scr.cold_mask.as_mut_ptr(),
                                    s,
                                )
                            },
                            "diag_moe",
                        )?;
                        cold_list.clear();
                        let vram_flags = &eng.in_vram[l];
                        for t in 0..batch {
                            for k in 0..8 {
                                let eid = eng.host.top8_ids[t * 8 + k];
                                if eid < 0 || eid >= QWEN4_NUM_EXPERTS as i32 {
                                    continue;
                                }
                                let e = eid as usize;
                                if !vram_flags[e] {
                                    let w = eng.host.top8_wts[t * 8 + k];
                                    if let Some(entry) = cold_list.iter_mut().find(|x| x.0 == e) {
                                        entry.1 |= 1u8 << t;
                                        entry.2[t] += w;
                                    } else {
                                        let mut wts = [0.0f32; Q4_MAX_BATCH];
                                        wts[t] = w;
                                        cold_list.push((e, 1u8 << t, wts));
                                    }
                                }
                            }
                        }
                        if !cold_list.is_empty() {
                            for t in 0..batch {
                                let src_words = &eng.host.moe_xi8[t * 512..(t + 1) * 512];
                                let dst_i8 = &mut eng.host.canon_i8[t];
                                for (wi, &word) in src_words.iter().enumerate() {
                                    let b = word.to_le_bytes();
                                    let base = wi * 4;
                                    dst_i8[base] = b[0] as i8;
                                    dst_i8[base + 1] = b[1] as i8;
                                    dst_i8[base + 2] = b[2] as i8;
                                    dst_i8[base + 3] = b[3] as i8;
                                }
                            }
                            eng.host.cpu_xq.update_from_canonical_i8(
                                &eng.host.canon_i8[..batch],
                                &eng.host.moe_xsc[..batch],
                            );
                            let fqe = &eng.fqe_layers[l];
                            let views: Vec<(Qwen4ColdExpertView<'_>, u8, [f32; Q4_MAX_BATCH])> =
                                cold_list
                                    .iter()
                                    .map(|&(e, mask, wts)| {
                                        (
                                            Qwen4ColdExpertView::Q3(
                                                fqe.expert_base2(e),
                                                fqe.expert_lsb1(e),
                                            ),
                                            mask,
                                            wts,
                                        )
                                    })
                                    .collect();
                            let y_slice = &mut eng.host.cold_y_rot[..batch * QWEN4_HIDDEN];
                            y_slice.fill(0.0);
                            run_qwen4_cold_experts_masked_add_with_scratch(
                                &eng.cpu_pool,
                                &mut eng.host.cpu_scratch,
                                &views,
                                &eng.host.cpu_xq,
                                eng.config.keep_k,
                                eng.config.cpu_threads,
                                None,
                                y_slice,
                            );
                            eng.scr.cold_y_rot.copy_from_host_async(y_slice, &eng.stream)?;
                            check_cuda(
                                unsafe {
                                    qwen4_gpu_inv_wht_add_2048(
                                        eng.scr.moe_y_rot.as_ptr(),
                                        layer.signs_out.as_ptr(),
                                        eng.scr.sh_out.as_ptr(),
                                        eng.scr.cold_y_rot.as_ptr(),
                                        1,
                                        batch_i32,
                                        eng.scr.h_out.as_mut_ptr(),
                                        s,
                                    )
                                },
                                "diag_iw_c",
                            )?;
                        } else {
                            check_cuda(
                                unsafe {
                                    qwen4_gpu_inv_wht_add_2048(
                                        eng.scr.moe_y_rot.as_ptr(),
                                        layer.signs_out.as_ptr(),
                                        eng.scr.sh_out.as_ptr(),
                                        ptr::null(),
                                        0,
                                        batch_i32,
                                        eng.scr.h_out.as_mut_ptr(),
                                        s,
                                    )
                                },
                                "diag_iw_h",
                            )?;
                        }
                        if capture_sub {
                            probes.push((
                                format!("L{l}.ffn_h_out"),
                                d2h_vec(&eng.scr.h_out, last_slot * 2048, 2048, &eng.stream)?,
                            ));
                        }
                        check_cuda(
                            unsafe {
                                qwen4_gpu_hc_post(
                                    eng.scr.x4.as_ptr(),
                                    eng.scr.h_out.as_ptr(),
                                    eng.scr.inject.as_ptr(),
                                    batch_i32,
                                    eng.scr.x4.as_mut_ptr(),
                                    s,
                                )
                            },
                            "diag_hc_fp2",
                        )?;
                        if is_last_chunk {
                            probes.push((
                                format!("L{l}.end_x4"),
                                d2h_vec(&eng.scr.x4, last_slot * 8192, 8192, &eng.stream)?,
                            ));
                        }
                    }

                    eng.token_history.extend_from_slice(chunk);
                    eng.pos = end;
                    cur = end;
                }
                Ok(probes)
            };

            let p_b1 = run_and_probe(self, toks, 1)?;
            let p_bn = run_and_probe(self, toks, n)?;

            for ((name, v1), (_, vn)) in p_b1.iter().zip(p_bn.iter()) {
                let (md, cos) = diff_stats(v1, vn);
                let (mx, rms, cr) = crest(v1);
                if md > 1e-4 || name.starts_with("L0.") || name.starts_with("L1.") || name.starts_with("L3.") || name.ends_with(".end_x4") {
                    eprintln!(
                        "  {name:18} | max_diff={md:10.6} | cos={cos:.7} | max={mx:8.3} rms={rms:7.4} crest={cr:5.1}x"
                    );
                }
            }

            // [DIAG 2] Exact .fqbb vs GGUF-F32 single-matmul cosine on Layer 0 + Layer 1 + Layer 3!
            eprintln!("\n=== [DIAG 2] .fqbb Quantized-GEMV vs Exact GGUF-F32 Cosine on Real Activations ===");
            let bb = FqbbFile::open(&self.config.data_dir.join("qwen4_backbone.fqbb"))?;
            let test_q4_vs_gguf = |gguf_name: &str, x_in: &[f32]| -> Result<(), String> {
                let (_, w_f32) = self.gguf.load_tensor_f32(gguf_name)?;
                let entry = bb
                    .entry(gguf_name)
                    .ok_or_else(|| format!("missing {gguf_name}"))?;
                let dtype = entry.dtype;
                let (shape, w_bb) = bb.decode_to_f32(gguf_name)?;
                let (rows, cols) = (shape[0], shape[1]);
                assert_eq!(x_in.len(), cols);
                let check_rows = rows.min(1024);
                let mut y_f32 = vec![0.0f32; check_rows];
                let mut y_bb_f32x = vec![0.0f32; check_rows];
                let mut y_bb_g32x = vec![0.0f32; check_rows];
                let mut x_g32 = vec![0.0f32; cols];
                for g in 0..(cols / 32) {
                    let base = g * 32;
                    let mut mx_xg = 0.0f32;
                    for k in 0..32 {
                        mx_xg = mx_xg.max(x_in[base + k].abs());
                    }
                    let scx = if mx_xg > 1e-12 { mx_xg / 127.0 } else { 0.0 };
                    let iscx = if scx > 0.0 { 1.0 / scx } else { 0.0 };
                    for k in 0..32 {
                        x_g32[base + k] = (x_in[base + k] * iscx).round().clamp(-127.0, 127.0) * scx;
                    }
                }
                for r in 0..check_rows {
                    let wr = &w_f32[r * cols..(r + 1) * cols];
                    let wb = &w_bb[r * cols..(r + 1) * cols];
                    let (mut a, mut b, mut c) = (0.0f64, 0.0f64, 0.0f64);
                    for j in 0..cols {
                        a += (wr[j] as f64) * (x_in[j] as f64);
                        b += (wb[j] as f64) * (x_in[j] as f64);
                        c += (wb[j] as f64) * (x_g32[j] as f64);
                    }
                    y_f32[r] = a as f32;
                    y_bb_f32x[r] = b as f32;
                    y_bb_g32x[r] = c as f32;
                }
                let (_, c_f32x) = diff_stats(&y_f32, &y_bb_f32x);
                let (_, c_g32x) = diff_stats(&y_f32, &y_bb_g32x);
                let (_mx, _rms, cr) = crest(x_in);
                eprintln!(
                    "  {gguf_name:34} | {dtype:?} | cr={cr:4.1}x | fqbb+g32x={c_g32x:.6} | fqbb+f32x={c_f32x:.6}"
                );
                Ok(())
            };
            if let Some((_, x_h0)) = p_b1.iter().find(|(k, _)| k == "L0.hc_attn_h_in") {
                test_q4_vs_gguf("blk.0.attn_qkv_gate.weight", x_h0)?;
            }
            if let Some((_, x_dny)) = p_b1.iter().find(|(k, _)| k == "L0.dn_y") {
                test_q4_vs_gguf("blk.0.ssm_out.weight", x_dny)?;
            }
            if let Some((_, x_f0)) = p_b1.iter().find(|(k, _)| k == "L0.hc_ffn_h_in") {
                test_q4_vs_gguf("blk.0.ffn_gate_shexp.weight", x_f0)?;
            }
            if let Some((_, x_h3)) = p_b1.iter().find(|(k, _)| k == "L3.hc_attn_h_in") {
                test_q4_vs_gguf("blk.3.attn_q.weight", x_h3)?;
            }
            if let Some((_, x_qo3)) = p_b1.iter().find(|(k, _)| k == "L3.qsa_o") {
                test_q4_vs_gguf("blk.3.attn_output.weight", x_qo3)?;
            }
            // Also check L0 hc_attn_down_inject on RMS-normed x4!
            if let Some((_, x_end0)) = p_b1.iter().find(|(k, _)| k == "L0.end_x4") {
                let norm1 = bb.get_f32("blk.1.hc_attn_norm.weight")?;
                let mut xn = vec![0.0f32; 8192];
                for s_idx in 0..4 {
                    let sl = &x_end0[s_idx * 2048..(s_idx + 1) * 2048];
                    let ss: f64 = sl.iter().map(|&v| (v as f64) * (v as f64)).sum();
                    let inv = ((ss / 2048.0) as f32 + self.rms_eps).sqrt().recip();
                    for d in 0..2048 {
                        xn[s_idx * 2048 + d] = sl[d] * inv * norm1[s_idx * 2048 + d];
                    }
                }
                test_q4_vs_gguf("blk.1.hc_attn_down_inject.weight", &xn)?;
            }
            Ok(())
        }
    }
}

#[cfg(flact_cuda)]
pub use cuda_engine::Qwen4LiveEngine;

// ============================================================================
// Non-CUDA Stub (`#[cfg(not(flact_cuda))]` — compiles with 0 warnings on macOS!)
// ============================================================================

#[cfg(not(flact_cuda))]
mod stub_engine {
    use super::*;

    /// Stub engine on non-CUDA builds (returns a clear diagnostic on [`Self::load`]).
    pub struct Qwen4LiveEngine {
        _private: (),
    }

    impl Qwen4LiveEngine {
        pub fn load(_config: Qwen4LiveConfig) -> Result<Self, String> {
            Err(
                "Qwen4LiveEngine requires CUDA SM 8.9 (compile and run on Linux with nvcc)"
                    .to_string(),
            )
        }

        pub fn tokenizer(&self) -> &Qwen4Tokenizer {
            unreachable!("Qwen4LiveEngine cannot be constructed without CUDA")
        }

        pub fn load_summary(&self) -> &EngineLoadSummary {
            unreachable!("Qwen4LiveEngine cannot be constructed without CUDA")
        }

        pub fn config(&self) -> &Qwen4LiveConfig {
            unreachable!("Qwen4LiveEngine cannot be constructed without CUDA")
        }

        pub fn pos(&self) -> usize {
            0
        }

        pub fn cached_tokens(&self) -> &[u32] {
            &[]
        }

        pub fn has_mtp(&self) -> bool {
            false
        }

        pub fn flush_expert_profile(&self) -> Result<(), String> {
            Ok(())
        }

        pub fn run_diagnostic(&mut self, _tokens: &[u32]) -> Result<(), String> {
            Err("Qwen4LiveEngine requires CUDA".to_string())
        }

        pub fn reset_state(&mut self) -> Result<(), String> {
            Err("Qwen4LiveEngine requires CUDA".to_string())
        }

        pub fn forward_tokens(
            &mut self,
            _tokens: &[u32],
            _start_pos: usize,
            _accept_count: i32,
            _need_logits: bool,
        ) -> Result<(usize, usize), String> {
            Err("Qwen4LiveEngine requires CUDA".to_string())
        }

        pub fn prefill_prompt(
            &mut self,
            _tokens: &[u32],
            _reuse_prefix: bool,
            _warm_mtp: bool,
        ) -> Result<PrefillStats, String> {
            Err("Qwen4LiveEngine requires CUDA".to_string())
        }

        pub fn generate_tokens_streaming<F>(
            &mut self,
            _prompt_tokens: &[u32],
            _params: &SamplingParams,
            _reuse_prefix: bool,
            _on_piece: F,
        ) -> Result<(String, GenerationStats), String>
        where
            F: FnMut(&str),
        {
            Err("Qwen4LiveEngine requires CUDA".to_string())
        }

        pub fn generate_chat_streaming<F>(
            &mut self,
            _messages: &[ChatMessage],
            _enable_thinking: bool,
            _params: &SamplingParams,
            _reuse_prefix: bool,
            _on_piece: F,
        ) -> Result<(String, GenerationStats), String>
        where
            F: FnMut(&str),
        {
            Err("Qwen4LiveEngine requires CUDA".to_string())
        }
    }
}

#[cfg(not(flact_cuda))]
pub use stub_engine::Qwen4LiveEngine;

// ============================================================================
// Unit Tests (Run on Both macOS and Linux!)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ple_hash_eos_cut_matches_qwen4exp() {
        let meta = PleMeta {
            layer_idx: 1,
            ngram_size: 3,
            heads_per_ngram: 2,
            n_heads: 4,
            head_dim: 128,
            conv_kernel: 4,
            eos_token_id: 248_044,
            layer_multipliers: vec![131, 257, 521],
            head_offsets: vec![0, 100, 200, 300],
            head_vocab_sizes: vec![97, 89, 83, 79],
            scale: 1.0,
        };

        // Sequence: [10, 20, EOS, 30] in a single batch from start_pos = 0
        let batch = [10u32, 20, 248_044, 30];
        let mut rows = vec![0usize; 4 * 4];
        meta.compute_rows(&[], &batch, 0, &mut rows);

        // Token 0 (10): ctx = [10, EOS, EOS]
        let m2_0 = 10u64.wrapping_mul(131) ^ 248_044u64.wrapping_mul(257);
        let m3_0 = m2_0 ^ 248_044u64.wrapping_mul(521);
        assert_eq!(rows[0], (m2_0 % 97) as usize);
        assert_eq!(rows[1], (m2_0 % 89 + 100) as usize);
        assert_eq!(rows[2], (m3_0 % 83 + 200) as usize);
        assert_eq!(rows[3], (m3_0 % 79 + 300) as usize);

        // Token 2 (EOS itself!): does NOT cut its own predecessors -> ctx = [EOS, 20, 10]
        let m2_2 = 248_044u64.wrapping_mul(131) ^ 20u64.wrapping_mul(257);
        let m3_2 = m2_2 ^ 10u64.wrapping_mul(521);
        assert_eq!(rows[8], (m2_2 % 97) as usize);
        assert_eq!(rows[10], (m3_2 % 83 + 200) as usize);

        // Token 3 (30, right after EOS): EOS cuts window -> ctx = [30, EOS, EOS]
        let m2_3 = 30u64.wrapping_mul(131) ^ 248_044u64.wrapping_mul(257);
        let m3_3 = m2_3 ^ 248_044u64.wrapping_mul(521);
        assert_eq!(rows[12], (m2_3 % 97) as usize);
        assert_eq!(rows[14], (m3_3 % 83 + 200) as usize);

        // Split across chunk boundary (history=[10, 20], batch=[EOS, 30], start_pos=2) MUST match bit-for-bit!
        let mut split_rows = vec![0usize; 2 * 4];
        meta.compute_rows(&[10, 20], &[248_044, 30], 2, &mut split_rows);
        assert_eq!(&split_rows[..], &rows[8..16]);
    }

    #[test]
    fn test_fast_sampling_and_top_k() {
        let logits = vec![-2.0, 0.5, 4.2, 1.1, 3.8, -5.0, 2.9];
        let top3 = top_k_logits_info(&logits, 3);
        assert_eq!(top3[0].0, 2);
        assert_eq!(top3[1].0, 4);
        assert_eq!(top3[2].0, 6);

        let probs = fast_logits_to_probs(&logits, 0.8, 3, 0.95);
        assert_eq!(probs.len(), logits.len());
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert_eq!(probs[0], 0.0);
        assert_eq!(probs[5], 0.0);

        let mut rng = Rng::new(12345);
        assert_eq!(sample_from_logits(&logits, 0.0, 20, 0.95, &mut rng), 2);
    }

    #[test]
    fn test_stop_string_stream_multibyte_safe() {
        let mut emitted = String::new();
        let stops = vec!["END".to_string()];
        let mut s = StopStringStream::new(&stops, |p| emitted.push_str(p));
        assert!(!s.push("Привет "));
        assert!(!s.push("мир EN"));
        assert!(s.push("D trailing"));
        s.flush();
        let full = s.into_output();
        assert_eq!(emitted, "Привет мир ");
        assert_eq!(full, "Привет мир ");

        // Also test normal flush without hitting a stop string
        let mut emitted2 = String::new();
        let mut s2 = StopStringStream::new(&stops, |p| emitted2.push_str(p));
        assert!(!s2.push("hello EN"));
        s2.flush();
        let full2 = s2.into_output();
        assert_eq!(emitted2, "hello EN");
        assert_eq!(full2, "hello EN");
    }

    #[test]
    fn test_discover_gguf_shards_single_fallback() {
        let p = Path::new("/nonexistent/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
        assert_eq!(discover_gguf_shards(p), vec![p.to_path_buf()]);
    }

    #[test]
    fn test_verify_sparse_draft_lossless_matches_dense_bit_for_bit() {
        use crate::runtime::{
            verify_shortlist_draft_lossless_sparse, ShortlistMtpDraft, ShortlistVerifyScratch,
        };
        use flact_engine::mtp::sample_categorical;

        let vocab = 128usize;
        let shortlist_ids: Vec<u32> = (0..32u32).map(|i| i * 3 + 1).collect();
        let mut scratch = ShortlistVerifyScratch::new(vocab);

        for seed in 1..=64u64 {
            let mut gen = Rng::new(seed * 7919);
            let mut draft_short_logits = Vec::with_capacity(3);
            let mut target_logits = Vec::with_capacity(4);
            for _ in 0..3 {
                let mut l = vec![0.0f32; shortlist_ids.len()];
                for x in &mut l {
                    *x = ((gen.next_u64() % 1000) as f32) * 0.01 - 5.0;
                }
                draft_short_logits.push(l);
            }
            for _ in 0..4 {
                let mut l = vec![0.0f32; vocab];
                for x in &mut l {
                    *x = ((gen.next_u64() % 1000) as f32) * 0.01 - 5.0;
                }
                target_logits.push(l);
            }

            let mut rng_dense = Rng::new(seed * 101 + 7);
            let mut rng_sparse = Rng::new(seed * 101 + 7);

            let mut dense_draft_toks = Vec::new();
            let mut dense_draft_sidx = Vec::new();
            let mut dense_draft_probs = Vec::new();
            let mut sparse_draft_toks = Vec::new();
            let mut sparse_draft_probs = Vec::new();

            for i in 0..3 {
                let q_d = fast_logits_to_probs(&draft_short_logits[i], 0.7, 10, 0.92);
                let sidx = sample_categorical(&q_d, &mut rng_dense) as usize;
                dense_draft_sidx.push(sidx);
                dense_draft_toks.push(shortlist_ids[sidx]);
                dense_draft_probs.push(q_d);

                let q_s = sparse_filtered_probs_sorted_ids(
                    &draft_short_logits[i],
                    Some(&shortlist_ids),
                    0.7,
                    10,
                    0.92,
                );
                let stok = sample_sparse_categorical(&q_s, &mut rng_sparse);
                sparse_draft_toks.push(stok);
                sparse_draft_probs.push(q_s);
            }
            assert_eq!(dense_draft_toks, sparse_draft_toks, "seed={seed} draft mismatch");

            let target_dense: Vec<Vec<f32>> = target_logits
                .iter()
                .map(|l| fast_logits_to_probs(l, 0.7, 10, 0.92))
                .collect();
            let target_sparse: Vec<Vec<(u32, f32)>> = target_logits
                .iter()
                .map(|l| sparse_filtered_probs_sorted_ids(l, None, 0.7, 10, 0.92))
                .collect();

            let draft = ShortlistMtpDraft {
                shortlist_ids: shortlist_ids.clone(),
                draft_tokens: dense_draft_toks,
                draft_shortlist_indices: dense_draft_sidx,
                shortlist_probs: dense_draft_probs,
                vocab_size: vocab,
                mtp_base_kv_len: 0,
            };
            let res_d = verify_shortlist_draft_lossless_sparse(
                &draft,
                &target_dense,
                &mut scratch,
                &mut rng_dense,
            );
            let (acc_s, emitted_s) = verify_sparse_draft_lossless(
                &sparse_draft_toks,
                &sparse_draft_probs,
                &target_sparse,
                &mut rng_sparse,
            );
            assert_eq!(res_d.accept_count, acc_s, "seed={seed} accept_count mismatch");
            assert_eq!(res_d.emitted_tokens, emitted_s, "seed={seed} emitted mismatch");
            assert_eq!(rng_dense.next_u64(), rng_sparse.next_u64(), "seed={seed} RNG drift");
        }
    }

    #[test]
    fn test_kv_cache_mode_and_ngram_suffix_lookup() {
        assert_eq!(KvCacheMode::parse("k8v4").unwrap(), KvCacheMode::K8V4);
        assert_eq!(KvCacheMode::parse("Q8_0").unwrap(), KvCacheMode::Q8_0);
        assert_eq!(KvCacheMode::parse("q4").unwrap(), KvCacheMode::Q4_0);
        assert_eq!(KvCacheMode::parse("bf16").unwrap(), KvCacheMode::Bf16);
        assert!(KvCacheMode::parse("invalid").is_err());

        assert_eq!(KvCacheMode::K8V4.bytes_per_tok_layer(), 832);
        assert_eq!(KvCacheMode::Q8_0.bytes_per_tok_layer(), 1088);
        assert_eq!(KvCacheMode::Q4_0.bytes_per_tok_layer(), 576);
        assert_eq!(KvCacheMode::Bf16.bytes_per_tok_layer(), 2048);

        // 4-gram suffix match: history ends with [10, 20, 30], last_tok = 40
        // Earlier occurrence [10, 20, 30, 40] is followed by [50, 60, 70]
        let hist = vec![1, 2, 10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30];
        let (k, toks) = lookup_ngram_suffix(&hist, 40, 3).expect("expected 4-gram hit");
        assert_eq!(k, 3);
        assert_eq!(&toks[..k], &[50, 60, 70]);

        // 3-gram fallback when 4-gram differs
        let hist2 = vec![1, 9, 20, 30, 40, 81, 82, 99, 10, 20, 30];
        let (k2, toks2) = lookup_ngram_suffix(&hist2, 40, 3).expect("expected 3-gram hit");
        assert_eq!(k2, 3);
        assert_eq!(&toks2[..k2], &[81, 82, 99]);

        // No match
        assert!(lookup_ngram_suffix(&hist2, 777, 3).is_none());

        // Exact parity: `sparse_filtered_probs_from_topk` == `sparse_filtered_probs_sorted_ids`
        let mut rng = Rng::new(987654);
        let vocab = 512usize;
        let id_map: Vec<u32> = (0..vocab as u32).map(|i| i * 5 + 3).collect();
        for trial in 0..16 {
            let mut logits = vec![0.0f32; vocab];
            for x in &mut logits {
                *x = ((rng.next_u64() % 2000) as f32) * 0.01 - 10.0;
            }
            // Add ties to test smallest-ID tie-breaking!
            logits[7] = 12.5;
            logits[3] = 12.5;
            logits[42] = 12.5;
            let k = 20usize;
            let mut sorted: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
            sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top_ids: Vec<i32> = sorted[..k].iter().map(|&(i, _)| i as i32).collect();
            let top_vals: Vec<f32> = sorted[..k].iter().map(|&(_, v)| v).collect();
            let map_opt = if trial % 2 == 0 { None } else { Some(id_map.as_slice()) };
            let ref_dist = sparse_filtered_probs_sorted_ids(&logits, map_opt, 0.6, k, 0.95);
            let gpu_dist = sparse_filtered_probs_from_topk(&top_ids, &top_vals, map_opt, 0.6, 0.95);
            assert_eq!(ref_dist, gpu_dist, "trial={trial} top-k parity mismatch");
        }
    }
}
