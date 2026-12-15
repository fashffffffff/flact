//! Zero-external-dependency pure Rust Byte-Level BPE Tokenizer for `GLM-5.3-Flash` (`Glm5Next`).
//!
//! Verified directly against `/mnt/flact/models/GLM-5.3-Flash/{tokenizer.json, tokenizer_config.json, generation_config.json}`:
//!   - Base BPE vocab: `154,820` tokens (IDs `0..=154_819`, 256 GPT-2 byte-level base tokens + merged pieces)
//!   - Added / control tokens: `36` tokens (IDs `154_820..=154_855`), padded to `vocab_size = 154_880`
//!   - Merges: `321,649` rank-ordered pairs (`[["a", "b"], ...]` modern HF format; legacy `"a b"` also supported)
//!   - `ignore_merges = true` (O(1) whole-piece vocab fast path before BPE merging)
//!   - Pre-tokenizer: exact `cl100k_base` / GLM-5 Unicode regex splitter + GPT-2 ByteLevel mapping
//!   - `eos_token_id = [154820, 154827, 154829]` (`<|endoftext|>`, `<|user|>`, `<|observation|>`)
//!   - `pad_token_id = 154820` (`<|endoftext|>`)
//!   - Official `GLM-5.3-Flash` chat/coding template (`chat_template.jinja`):
//!     `[gMASK]<sop><|system|>Reasoning Effort: Max<|system|>{system}<|user|>{user}<|assistant|><think>`

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::path::Path;

/// Model embedding / `lm_head` vocabulary size (padded multiple of 64).
pub const VOCAB_SIZE: usize = 154_880;
/// Number of base Byte-Level BPE entries (`0..154_820`).
pub const BASE_VOCAB_SIZE: usize = 154_820;

/// Verified `GLM-5.3-Flash` stop/EOS token IDs (`generation_config.json` & `config.json`).
pub const EOS_TOKEN_IDS: [u32; 3] = [154_820, 154_827, 154_829];
pub const PAD_TOKEN_ID: u32 = 154_820;

// Verified `GLM-5.3-Flash` special & control token IDs (`tokenizer.json` `added_tokens`).
pub const TOKEN_ENDOFTEXT: u32 = 154_820;
pub const TOKEN_MASK: u32 = 154_821;
pub const TOKEN_GMASK: u32 = 154_822;
pub const TOKEN_SMASK: u32 = 154_823;
pub const TOKEN_SOP: u32 = 154_824;
pub const TOKEN_EOP: u32 = 154_825;
pub const TOKEN_SYSTEM: u32 = 154_826;
pub const TOKEN_USER: u32 = 154_827;
pub const TOKEN_ASSISTANT: u32 = 154_828;
pub const TOKEN_OBSERVATION: u32 = 154_829;
pub const TOKEN_BEGIN_OF_IMAGE: u32 = 154_830;
pub const TOKEN_END_OF_IMAGE: u32 = 154_831;
pub const TOKEN_BEGIN_OF_VIDEO: u32 = 154_832;
pub const TOKEN_END_OF_VIDEO: u32 = 154_833;
pub const TOKEN_BEGIN_OF_AUDIO: u32 = 154_834;
pub const TOKEN_END_OF_AUDIO: u32 = 154_835;
pub const TOKEN_BEGIN_OF_TRANSCRIPTION: u32 = 154_836;
pub const TOKEN_END_OF_TRANSCRIPTION: u32 = 154_837;
pub const TOKEN_CODE_PREFIX: u32 = 154_838;
pub const TOKEN_CODE_MIDDLE: u32 = 154_839;
pub const TOKEN_CODE_SUFFIX: u32 = 154_840;
pub const TOKEN_THINK_START: u32 = 154_841;
pub const TOKEN_THINK_END: u32 = 154_842;
pub const TOKEN_TOOL_CALL_START: u32 = 154_843;
pub const TOKEN_TOOL_CALL_END: u32 = 154_844;
pub const TOKEN_TOOL_RESPONSE_START: u32 = 154_845;
pub const TOKEN_TOOL_RESPONSE_END: u32 = 154_846;
pub const TOKEN_ARG_KEY_START: u32 = 154_847;
pub const TOKEN_ARG_KEY_END: u32 = 154_848;
pub const TOKEN_ARG_VALUE_START: u32 = 154_849;
pub const TOKEN_ARG_VALUE_END: u32 = 154_850;
pub const TOKEN_NOTHINK: u32 = 154_851;

/// Reasoning effort setting matching `GLM-5.3-Flash`'s official `chat_template.jinja`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    /// Instant-answer mode (`enable_thinking=False`): keeps the official
    /// `<|system|>Reasoning Effort: Low` header and pre-closes `<|assistant|><think></think>`
    /// (identical token-for-token to `--effort low` emitting `</think>` on Token #0).
    None,
    Low,
    High,
    Max,
    /// Omit the `Reasoning Effort: ...` system header (bare chat template).
    Omit,
}

impl ReasoningEffort {
    fn header_str(self) -> Option<&'static str> {
        match self {
            ReasoningEffort::None => Some("Reasoning Effort: Low"),
            ReasoningEffort::Low => Some("Reasoning Effort: Low"),
            ReasoningEffort::High => Some("Reasoning Effort: High"),
            ReasoningEffort::Max => Some("Reasoning Effort: Max"),
            ReasoningEffort::Omit => None,
        }
    }
}

/// Metadata for an added/special token parsed from `tokenizer.json`.
#[derive(Clone, Debug)]
pub struct AddedToken {
    pub id: u32,
    pub content: String,
    pub special: bool,
}

/// Pure-Rust zero-dependency Byte-Level BPE tokenizer for `GLM-5.3-Flash`.
pub struct Glm5Tokenizer {
    /// Raw byte sequence for every token ID (`id -> bytes`), indexed by token ID.
    id_to_bytes: Vec<Option<Vec<u8>>>,
    /// Marks whether token ID is a `special = true` added token (skipped in `decode_skip_special`).
    is_special_id: Vec<bool>,
    /// Direct O(1) lookup from single byte `0..=255` -> base BPE token ID.
    byte_to_id: [u32; 256],
    /// Exact raw-byte piece -> BPE token ID (used for `ignore_merges = true` fast path).
    piece_to_id: HashMap<Vec<u8>, u32>,
    /// Packed merge table: `((id_a as u64) << 32) | (id_b as u64) -> (rank, merged_id)`.
    merges: HashMap<u64, (u32, u32)>,
    /// Whether to short-circuit BPE merging when the whole pre-tokenized piece exists in `vocab`.
    ignore_merges: bool,
    /// Added/special tokens sorted by descending byte length for longest-match scanning.
    added_tokens: Vec<AddedToken>,
    /// Fast first-byte filter (`added_first_byte[b]` is true iff some added token starts with `b`).
    added_first_byte: [bool; 256],
    /// Added token string -> ID lookup.
    added_by_content: HashMap<String, u32>,
    /// Stop / EOS token IDs (defaults to `[154820, 154827, 154829]`).
    eos_token_ids: Vec<u32>,
    /// Pad token ID (defaults to `154820`).
    pad_token_id: u32,
    /// Maximum context length reported by `tokenizer_config.json` (`1_048_576`).
    model_max_length: usize,
}

impl Glm5Tokenizer {
    /// Load `Glm5Tokenizer` from a model directory containing `tokenizer.json`
    /// (and optionally `tokenizer_config.json` and `generation_config.json`).
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<Self, String> {
        let dir = model_dir.as_ref();
        let tok_path = dir.join("tokenizer.json");
        let tok_bytes = fs::read(&tok_path)
            .map_err(|e| format!("failed to read {}: {e}", tok_path.display()))?;
        let tok_str = std::str::from_utf8(&tok_bytes)
            .map_err(|e| format!("tokenizer.json invalid utf-8: {e}"))?;

        let cfg_path = dir.join("tokenizer_config.json");
        let cfg_opt = fs::read_to_string(&cfg_path).ok();

        let gen_path = dir.join("generation_config.json");
        let gen_opt = fs::read_to_string(&gen_path).ok();

        Self::from_json_strs(tok_str, cfg_opt.as_deref(), gen_opt.as_deref())
    }

    /// Construct a `Glm5Tokenizer` directly from in-memory JSON strings.
    pub fn from_json_strs(
        tokenizer_json: &str,
        tokenizer_config_json: Option<&str>,
        generation_config_json: Option<&str>,
    ) -> Result<Self, String> {
        let u2b = build_gpt2_unicode_to_byte();
        let parsed = parse_tokenizer_json(tokenizer_json, &u2b)?;

        let mut max_id = parsed.max_id;
        for at in &parsed.added_tokens {
            max_id = max_id.max(at.id);
        }
        let table_len = (max_id as usize) + 1;

        let mut id_to_bytes: Vec<Option<Vec<u8>>> = vec![None; table_len];
        let mut is_special_id = vec![false; table_len];
        let mut byte_to_id = [u32::MAX; 256];

        for (bytes, id) in &parsed.piece_to_id {
            let idx = *id as usize;
            if idx < table_len {
                id_to_bytes[idx] = Some(bytes.clone());
            }
            if bytes.len() == 1 {
                byte_to_id[bytes[0] as usize] = *id;
            }
        }

        // Verify all 256 single-byte base tokens exist.
        for (b, &id) in byte_to_id.iter().enumerate() {
            if id == u32::MAX {
                return Err(format!("tokenizer vocab missing single-byte token for 0x{b:02X}"));
            }
        }

        let mut added_tokens = parsed.added_tokens;
        let mut added_by_content = HashMap::with_capacity(added_tokens.len());
        let mut added_first_byte = [false; 256];
        for at in &added_tokens {
            let idx = at.id as usize;
            if idx < table_len {
                id_to_bytes[idx] = Some(at.content.as_bytes().to_vec());
                is_special_id[idx] = at.special;
            }
            added_by_content.insert(at.content.clone(), at.id);
            if let Some(&b0) = at.content.as_bytes().first() {
                added_first_byte[b0 as usize] = true;
            }
        }
        // Sort longest-first so overlapping added tokens match greedily.
        added_tokens.sort_by(|a, b| {
            b.content
                .len()
                .cmp(&a.content.len())
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut eos_token_ids: Vec<u32> = EOS_TOKEN_IDS.to_vec();
        let mut pad_token_id: u32 = PAD_TOKEN_ID;
        let mut model_max_length: usize = 1_048_576;

        if let Some(cfg_str) = tokenizer_config_json {
            let cfg = parse_tokenizer_config_json(cfg_str)?;
            if let Some(max_len) = cfg.model_max_length {
                model_max_length = max_len;
            }
            if let Some(ref pad_tok) = cfg.pad_token {
                if let Some(&id) = added_by_content.get(pad_tok) {
                    pad_token_id = id;
                }
            }
            if let Some(ref eos_tok) = cfg.eos_token {
                if let Some(&id) = added_by_content.get(eos_tok) {
                    if !eos_token_ids.contains(&id) {
                        eos_token_ids.insert(0, id);
                    }
                }
            }
        }

        if let Some(gen_str) = generation_config_json {
            let gen = parse_generation_config_json(gen_str)?;
            if !gen.eos_token_ids.is_empty() {
                eos_token_ids = gen.eos_token_ids;
            }
            if let Some(pad) = gen.pad_token_id {
                pad_token_id = pad;
            }
        }

        Ok(Self {
            id_to_bytes,
            is_special_id,
            byte_to_id,
            piece_to_id: parsed.piece_to_id,
            merges: parsed.merges,
            ignore_merges: parsed.ignore_merges,
            added_tokens,
            added_first_byte,
            added_by_content,
            eos_token_ids,
            pad_token_id,
            model_max_length,
        })
    }

    /// Number of loaded token IDs (`vocab + added_tokens`).
    pub fn vocab_size(&self) -> usize {
        self.id_to_bytes.len()
    }

    /// Number of loaded BPE merge rules.
    pub fn num_merges(&self) -> usize {
        self.merges.len()
    }

    /// Stop / EOS token IDs (e.g., `[154820, 154827, 154829]`).
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Returns `true` if `token_id` is one of the model's stop/EOS tokens.
    #[inline]
    pub fn is_eos(&self, token_id: u32) -> bool {
        self.eos_token_ids.contains(&token_id)
    }

    /// Pad token ID (`154820`).
    pub fn pad_token_id(&self) -> u32 {
        self.pad_token_id
    }

    /// Maximum supported sequence length (`1_048_576`).
    pub fn model_max_length(&self) -> usize {
        self.model_max_length
    }

    /// Look up an added/special token ID by its literal string (e.g., `"[gMASK]"`, `"<think>"`).
    pub fn special_token_id(&self, content: &str) -> Option<u32> {
        self.added_by_content.get(content).copied()
    }

    /// Encode text into token IDs, recognizing all added/special tokens verbatim
    /// (`[gMASK]`, `<sop>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<think>`, etc.).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        let bytes = text.as_bytes();
        let mut seg_start = 0usize;
        let mut pos = 0usize;

        while pos < bytes.len() {
            let b = bytes[pos];
            if self.added_first_byte[b as usize] {
                if let Some((tok_id, tok_len)) = self.match_added_at(text, pos) {
                    if seg_start < pos {
                        self.encode_ordinary_into(&text[seg_start..pos], &mut out);
                    }
                    out.push(tok_id);
                    pos += tok_len;
                    seg_start = pos;
                    continue;
                }
            }
            // Advance by one UTF-8 character so we only check added tokens at char boundaries.
            let ch_len = utf8_char_width(b);
            pos = (pos + ch_len).min(bytes.len());
        }

        if seg_start < bytes.len() {
            self.encode_ordinary_into(&text[seg_start..], &mut out);
        }
        out
    }

    /// Encode text strictly as ordinary text without matching special/added tokens.
    /// Prevents prompt-injection when encoding raw user text or source code.
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        self.encode_ordinary_into(text, &mut out);
        out
    }

    fn encode_ordinary_into(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let mut buf = Vec::with_capacity(32);
        for piece in PreTokenIter::new(text) {
            self.encode_piece(piece.as_bytes(), &mut buf, out);
        }
    }

    /// Decode a sequence of token IDs back to UTF-8 text (including special/control tokens).
    /// Accumulates raw bytes across tokens before UTF-8 conversion so split multi-byte
    /// Cyrillic / CJK / emoji sequences round-trip losslessly.
    pub fn decode(&self, ids: &[u32]) -> String {
        self.decode_inner(ids, false)
    }

    /// Decode token IDs while omitting `special = true` control tokens (`154820..=154837`).
    pub fn decode_skip_special(&self, ids: &[u32]) -> String {
        self.decode_inner(ids, true)
    }

    fn decode_inner(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let idx = id as usize;
            if idx >= self.id_to_bytes.len() {
                continue;
            }
            if skip_special && self.is_special_id[idx] {
                continue;
            }
            if let Some(ref b) = self.id_to_bytes[idx] {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8(bytes).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
    }

    /// Format a `GLM-5.3-Flash` coding prompt matching the official `chat_template.jinja`:
    /// `[gMASK]<sop><|system|>Reasoning Effort: Max[<|system|>{system}]<|user|>{user}<|assistant|><think>`
    ///
    /// User and system payloads are encoded via `encode_ordinary` so literal control markers
    /// inside source code cannot hijack role boundaries.
    pub fn format_coding_prompt(&self, system: &str, user: &str) -> Vec<u32> {
        self.format_coding_prompt_with_effort(system, user, ReasoningEffort::Max)
    }

    /// Format a `GLM-5.3-Flash` coding prompt with an explicit `ReasoningEffort` setting.
    pub fn format_coding_prompt_with_effort(
        &self,
        system: &str,
        user: &str,
        effort: ReasoningEffort,
    ) -> Vec<u32> {
        let id_gmask = self.resolve_control("[gMASK]", TOKEN_GMASK);
        let id_sop = self.resolve_control("<sop>", TOKEN_SOP);
        let id_sys = self.resolve_control("<|system|>", TOKEN_SYSTEM);
        let id_usr = self.resolve_control("<|user|>", TOKEN_USER);
        let id_ast = self.resolve_control("<|assistant|>", TOKEN_ASSISTANT);
        let id_think = self.resolve_control("<think>", TOKEN_THINK_START);

        let mut ids = Vec::with_capacity((system.len() + user.len()) / 3 + 16);
        ids.push(id_gmask);
        ids.push(id_sop);

        if let Some(hdr) = effort.header_str() {
            ids.push(id_sys);
            self.encode_ordinary_into(hdr, &mut ids);
        }

        if !system.is_empty() {
            ids.push(id_sys);
            self.encode_ordinary_into(system, &mut ids);
        }

        ids.push(id_usr);
        self.encode_ordinary_into(user, &mut ids);

        ids.push(id_ast);
        ids.push(id_think);
        if effort == ReasoningEffort::None {
            let id_think_end = self.resolve_control("</think>", TOKEN_THINK_END);
            ids.push(id_think_end);
        }
        ids
    }

    /// Format a GLM-5 Fill-in-the-Middle (FIM) code completion prompt:
    /// `[gMASK]<sop><|code_prefix|>{prefix}<|code_suffix|>{suffix}<|code_middle|>`
    pub fn format_fim_prompt(&self, prefix: &str, suffix: &str) -> Vec<u32> {
        let id_gmask = self.resolve_control("[gMASK]", TOKEN_GMASK);
        let id_sop = self.resolve_control("<sop>", TOKEN_SOP);
        let id_pre = self.resolve_control("<|code_prefix|>", TOKEN_CODE_PREFIX);
        let id_suf = self.resolve_control("<|code_suffix|>", TOKEN_CODE_SUFFIX);
        let id_mid = self.resolve_control("<|code_middle|>", TOKEN_CODE_MIDDLE);

        let mut ids = Vec::with_capacity((prefix.len() + suffix.len()) / 3 + 8);
        ids.push(id_gmask);
        ids.push(id_sop);
        ids.push(id_pre);
        self.encode_ordinary_into(prefix, &mut ids);
        ids.push(id_suf);
        self.encode_ordinary_into(suffix, &mut ids);
        ids.push(id_mid);
        ids
    }

    #[inline]
    fn resolve_control(&self, name: &str, default_id: u32) -> u32 {
        self.added_by_content.get(name).copied().unwrap_or(default_id)
    }

    #[inline]
    fn match_added_at(&self, text: &str, pos: usize) -> Option<(u32, usize)> {
        let rest = &text[pos..];
        for at in &self.added_tokens {
            if rest.starts_with(&at.content) {
                return Some((at.id, at.content.len()));
            }
        }
        None
    }

    fn encode_piece(&self, bytes: &[u8], ids: &mut Vec<u32>, out: &mut Vec<u32>) {
        if bytes.is_empty() {
            return;
        }
        if bytes.len() == 1 {
            out.push(self.byte_to_id[bytes[0] as usize]);
            return;
        }
        // HuggingFace `ignore_merges = true` O(1) whole-piece fast path!
        if self.ignore_merges {
            if let Some(&id) = self.piece_to_id.get(bytes) {
                out.push(id);
                return;
            }
        }

        ids.clear();
        ids.extend(bytes.iter().map(|&b| self.byte_to_id[b as usize]));

        if ids.len() <= 64 {
            self.bpe_merge_small(ids);
            out.extend_from_slice(ids);
        } else {
            self.bpe_merge_heap(ids, out);
        }
    }

    /// Zero-allocation rank-priority BPE merge loop for typical short pieces (`len <= 64`).
    fn bpe_merge_small(&self, ids: &mut Vec<u32>) {
        while ids.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pair = (0u32, 0u32);
            let mut best_merged = 0u32;

            for i in 0..ids.len() - 1 {
                let a = ids[i];
                let b = ids[i + 1];
                let key = ((a as u64) << 32) | (b as u64);
                if let Some(&(rank, merged)) = self.merges.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = (a, b);
                        best_merged = merged;
                    }
                }
            }

            if best_rank == u32::MAX {
                break;
            }

            let mut w = 0usize;
            let mut i = 0usize;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == best_pair.0 && ids[i + 1] == best_pair.1 {
                    ids[w] = best_merged;
                    w += 1;
                    i += 2;
                } else {
                    ids[w] = ids[i];
                    w += 1;
                    i += 1;
                }
            }
            ids.truncate(w);
        }
    }

    /// O(L log L) doubly-linked-list + min-heap BPE merger for unusually long pieces (`len > 64`),
    /// preserving exact rank priority and left-to-right tie-breaking.
    fn bpe_merge_heap(&self, ids: &[u32], out: &mut Vec<u32>) {
        let n = ids.len();
        let mut sym = ids.to_vec();
        let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { usize::MAX } else { i - 1 }).collect();
        let mut next: Vec<usize> = (0..n).map(|i| if i + 1 == n { usize::MAX } else { i + 1 }).collect();
        let mut alive = vec![true; n];

        // Heap elements: Reverse((rank, left_pos, expected_a, expected_b, merged_id))
        let mut heap: BinaryHeap<Reverse<(u32, usize, u32, u32, u32)>> =
            BinaryHeap::with_capacity(n);

        for i in 0..n - 1 {
            let key = ((sym[i] as u64) << 32) | (sym[i + 1] as u64);
            if let Some(&(rank, merged)) = self.merges.get(&key) {
                heap.push(Reverse((rank, i, sym[i], sym[i + 1], merged)));
            }
        }

        while let Some(Reverse((_, left, exp_a, exp_b, merged))) = heap.pop() {
            if !alive[left] {
                continue;
            }
            let right = next[left];
            if right == usize::MAX || !alive[right] {
                continue;
            }
            if sym[left] != exp_a || sym[right] != exp_b {
                continue;
            }
            sym[left] = merged;
            alive[right] = false;
            let after = next[right];
            next[left] = after;
            if after != usize::MAX {
                prev[after] = left;
                let key = ((sym[left] as u64) << 32) | (sym[after] as u64);
                if let Some(&(rank, m)) = self.merges.get(&key) {
                    heap.push(Reverse((rank, left, sym[left], sym[after], m)));
                }
            }
            let before = prev[left];
            if before != usize::MAX && alive[before] {
                let key = ((sym[before] as u64) << 32) | (sym[left] as u64);
                if let Some(&(rank, m)) = self.merges.get(&key) {
                    heap.push(Reverse((rank, before, sym[before], sym[left], m)));
                }
            }
        }

        let mut cur = 0usize;
        while cur != usize::MAX {
            if alive[cur] {
                out.push(sym[cur]);
            }
            cur = next[cur];
        }
    }
}

#[inline]
fn utf8_char_width(first_byte: u8) -> usize {
    if first_byte < 0x80 {
        1
    } else if first_byte < 0xE0 {
        2
    } else if first_byte < 0xF0 {
        3
    } else {
        4
    }
}

// ============================================================================
// Exact Pure-Rust Pre-Tokenizer for GLM-5.3-Flash (`cl100k_base` Regex)
//
// Regex in `/mnt/flact/models/GLM-5.3-Flash/tokenizer.json`:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)
//   | [^\r\n\p{L}\p{N}]?\p{L}+
//   | \p{N}{1,3}
//   |  ?[^\s\p{L}\p{N}]+[\r\n]*
//   | \s*[\r\n]+
//   | \s+(?!\S)
//   | \s+
// ============================================================================

#[inline]
fn is_unicode_letter(c: char) -> bool {
    // Disjoint from \p{N} (General Category Lu|Ll|Lt|Lm|Lo).
    c.is_alphabetic() && !c.is_numeric()
}

#[inline]
fn is_unicode_number(c: char) -> bool {
    c.is_numeric()
}

/// Zero-allocation iterator over pre-tokenized string slices matching the exact GLM-5.3-Flash regex.
pub struct PreTokenIter<'a> {
    s: &'a str,
    pos: usize,
}

impl<'a> PreTokenIter<'a> {
    pub fn new(s: &'a str) -> Self {
        Self { s, pos: 0 }
    }
}

impl<'a> Iterator for PreTokenIter<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        if self.pos >= self.s.len() {
            return None;
        }
        let start = self.pos;
        let rest = &self.s[start..];
        let mut iter = rest.char_indices();
        let (_, c0) = iter.next()?;

        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c0 == '\'' {
            let b = rest.as_bytes();
            if b.len() >= 2 {
                let b1 = b[1].to_ascii_lowercase();
                if matches!(b1, b's' | b't' | b'm' | b'd') {
                    self.pos = start + 2;
                    return Some(&self.s[start..self.pos]);
                }
                if b.len() >= 3 {
                    let b2 = b[2].to_ascii_lowercase();
                    if (b1 == b'r' && b2 == b'e')
                        || (b1 == b'v' && b2 == b'e')
                        || (b1 == b'l' && b2 == b'l')
                    {
                        self.pos = start + 3;
                        return Some(&self.s[start..self.pos]);
                    }
                }
            }
        }

        // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
        if is_unicode_letter(c0) {
            let mut end = c0.len_utf8();
            for (idx, ch) in iter {
                if is_unicode_letter(ch) {
                    end = idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            self.pos = start + end;
            return Some(&self.s[start..self.pos]);
        }
        if c0 != '\r' && c0 != '\n' && !is_unicode_number(c0) {
            let mut look = rest[c0.len_utf8()..].char_indices();
            if let Some((_, c1)) = look.next() {
                if is_unicode_letter(c1) {
                    let mut end = c0.len_utf8() + c1.len_utf8();
                    for (idx, ch) in look {
                        if is_unicode_letter(ch) {
                            end = c0.len_utf8() + idx + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    self.pos = start + end;
                    return Some(&self.s[start..self.pos]);
                }
            }
        }

        // Branch 3: \p{N}{1,3}
        if is_unicode_number(c0) {
            let mut end = c0.len_utf8();
            let mut count = 1usize;
            for (idx, ch) in rest[c0.len_utf8()..].char_indices() {
                if count < 3 && is_unicode_number(ch) {
                    end = c0.len_utf8() + idx + ch.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            self.pos = start + end;
            return Some(&self.s[start..self.pos]);
        }

        // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        {
            let offset_after_opt_space = if c0 == ' ' { 1usize } else { 0usize };
            let sub = &rest[offset_after_opt_space..];
            let mut sub_iter = sub.char_indices();
            if let Some((_, first_sym)) = sub_iter.next() {
                if !first_sym.is_whitespace()
                    && !is_unicode_letter(first_sym)
                    && !is_unicode_number(first_sym)
                {
                    let mut end = offset_after_opt_space + first_sym.len_utf8();
                    for (idx, ch) in sub_iter {
                        if !ch.is_whitespace()
                            && !is_unicode_letter(ch)
                            && !is_unicode_number(ch)
                        {
                            end = offset_after_opt_space + idx + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    // Consume trailing [\r\n]*
                    let tail = &rest[end..];
                    for ch in tail.chars() {
                        if ch == '\r' || ch == '\n' {
                            end += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    self.pos = start + end;
                    return Some(&self.s[start..self.pos]);
                }
            }
        }

        // Branches 5, 6, 7: whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+)
        if c0.is_whitespace() {
            let mut ws_end = 0usize;
            let mut last_ws_start = 0usize;
            let mut ws_chars = 0usize;
            let mut last_nl_end = 0usize;

            for (idx, ch) in rest.char_indices() {
                if ch.is_whitespace() {
                    last_ws_start = idx;
                    ws_end = idx + ch.len_utf8();
                    ws_chars += 1;
                    if ch == '\r' || ch == '\n' {
                        last_nl_end = ws_end;
                    }
                } else {
                    break;
                }
            }

            // Branch 5: \s*[\r\n]+
            if last_nl_end > 0 {
                self.pos = start + last_nl_end;
                return Some(&self.s[start..self.pos]);
            }

            // Branch 6: \s+(?!\S)
            if ws_end == rest.len() {
                // End of string: no \S follows.
                self.pos = start + ws_end;
                return Some(&self.s[start..self.pos]);
            }
            if ws_chars >= 2 {
                // Followed by \S: backtrack 1 whitespace char so next char is whitespace (not \S).
                self.pos = start + last_ws_start;
                return Some(&self.s[start..self.pos]);
            }

            // Branch 7: \s+
            self.pos = start + ws_end;
            return Some(&self.s[start..self.pos]);
        }

        // Defensive fallback (unreachable: branches 2-7 partition all Unicode scalar values).
        self.pos = start + c0.len_utf8();
        Some(&self.s[start..self.pos])
    }
}

// ============================================================================
// Exact GPT-2 ByteLevel Unicode <-> Byte Bijection
// ============================================================================

/// Build the exact GPT-2 byte-to-unicode table mapping `0..=255` -> printable Unicode `char`.
pub fn build_gpt2_byte_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
        table[b as usize] = b as char;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[b as usize] = true;
        table[b as usize] = b as char;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[b as usize] = true;
        table[b as usize] = b as char;
    }
    let mut next_cp = 256u32;
    for b in 0..256usize {
        if !is_direct[b] {
            table[b] = char::from_u32(next_cp).unwrap();
            next_cp += 1;
        }
    }
    table
}

/// Inverse GPT-2 table: Unicode `char` (codepoint < 512) -> original byte `0..=255`.
fn build_gpt2_unicode_to_byte() -> [Option<u8>; 512] {
    let b2u = build_gpt2_byte_to_unicode();
    let mut u2b = [None; 512];
    for (b, &ch) in b2u.iter().enumerate() {
        u2b[ch as usize] = Some(b as u8);
    }
    u2b
}

/// Decode a GPT-2 ByteLevel vocab token string into its exact raw byte sequence.
fn decode_byte_level_token(tok: &str, u2b: &[Option<u8>; 512]) -> Vec<u8> {
    let mut out = Vec::with_capacity(tok.len());
    for ch in tok.chars() {
        let cp = ch as usize;
        if cp < u2b.len() {
            if let Some(b) = u2b[cp] {
                out.push(b);
                continue;
            }
        }
        let mut tmp = [0u8; 4];
        out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
    }
    out
}

// ============================================================================
// Streaming Zero-Dependency RFC-8259 JSON Parsers for tokenizer.json & configs
// ============================================================================

struct JsonCursor<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(s: &'a str) -> Self {
        Self { b: s.as_bytes(), pos: 0 }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.b.len()
            && matches!(self.b[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }

    #[inline]
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        self.skip_ws();
        match self.b.get(self.pos) {
            Some(&c) if c == expected => {
                self.pos += 1;
                Ok(())
            }
            other => Err(format!(
                "json: expected '{}' at byte {}, found {:?}",
                expected as char, self.pos, other.map(|&x| x as char)
            )),
        }
    }

    /// Parse a JSON string with full RFC-8259 escape support (`\"`, `\\`, `\n`, `\uXXXX` + surrogate pairs).
    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let start = self.pos;
        let mut has_escape = false;
        while self.pos < self.b.len() {
            let c = self.b[self.pos];
            if c == b'\\' {
                has_escape = true;
                self.pos += 2;
                continue;
            }
            if c == b'"' {
                let raw = &self.b[start..self.pos];
                self.pos += 1;
                if !has_escape {
                    return std::str::from_utf8(raw)
                        .map(|s| s.to_owned())
                        .map_err(|e| format!("json utf-8 error: {e}"));
                }
                return unescape_json_str(raw);
            }
            self.pos += 1;
        }
        Err("json: unterminated string".to_string())
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(format!("json: expected integer at byte {}", self.pos));
        }
        let s = std::str::from_utf8(&self.b[start..self.pos]).map_err(|e| e.to_string())?;
        s.parse::<u64>().map_err(|e| format!("json bad integer '{s}': {e}"))
    }

    fn parse_bool(&mut self) -> Result<bool, String> {
        self.skip_ws();
        if self.b[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(true)
        } else if self.b[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(format!("json: expected bool at byte {}", self.pos))
        }
    }

    /// Skip any arbitrary JSON value without allocating.
    fn skip_value(&mut self) -> Result<(), String> {
        self.skip_ws();
        let Some(&c) = self.b.get(self.pos) else {
            return Err("json: unexpected EOF".to_string());
        };
        match c {
            b'"' => {
                self.pos += 1;
                while self.pos < self.b.len() {
                    let ch = self.b[self.pos];
                    if ch == b'\\' {
                        self.pos += 2;
                    } else if ch == b'"' {
                        self.pos += 1;
                        return Ok(());
                    } else {
                        self.pos += 1;
                    }
                }
                Err("json: unterminated string during skip".to_string())
            }
            b'{' => {
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?; // key
                    self.expect_byte(b':')?;
                    self.skip_value()?; // value
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(format!("json: expected ',' or '}}' at {}", self.pos)),
                    }
                }
            }
            b'[' => {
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
                            return Ok(());
                        }
                        _ => return Err(format!("json: expected ',' or ']' at {}", self.pos)),
                    }
                }
            }
            b't' => {
                self.pos += 4;
                Ok(())
            }
            b'f' => {
                self.pos += 5;
                Ok(())
            }
            b'n' => {
                self.pos += 4;
                Ok(())
            }
            b'-' | b'0'..=b'9' => {
                while self.pos < self.b.len()
                    && matches!(self.b[self.pos], b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E')
                {
                    self.pos += 1;
                }
                Ok(())
            }
            _ => Err(format!("json: unexpected byte '{}' at {}", c as char, self.pos)),
        }
    }
}

fn unescape_json_str(raw: &[u8]) -> Result<String, String> {
    let mut out = String::with_capacity(raw.len());
    let mut i = 0usize;
    while i < raw.len() {
        if raw[i] == b'\\' {
            i += 1;
            if i >= raw.len() {
                return Err("json: trailing backslash".to_string());
            }
            match raw[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000C}'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    if i + 4 >= raw.len() {
                        return Err("json: truncated \\u escape".to_string());
                    }
                    let u1 = parse_hex4(&raw[i + 1..i + 5])?;
                    i += 4;
                    if (0xD800..=0xDBFF).contains(&u1) {
                        // UTF-16 surrogate pair
                        if i + 6 < raw.len() && raw[i + 1] == b'\\' && raw[i + 2] == b'u' {
                            let u2 = parse_hex4(&raw[i + 3..i + 7])?;
                            if (0xDC00..=0xDFFF).contains(&u2) {
                                let cp = 0x10000
                                    + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                                i += 6;
                            } else {
                                out.push('\u{FFFD}');
                            }
                        } else {
                            out.push('\u{FFFD}');
                        }
                    } else {
                        out.push(char::from_u32(u1 as u32).unwrap_or('\u{FFFD}'));
                    }
                }
                other => return Err(format!("json: unknown escape '\\{}'", other as char)),
            }
            i += 1;
        } else {
            let w = utf8_char_width(raw[i]);
            if i + w > raw.len() {
                return Err("json: truncated utf-8 sequence".to_string());
            }
            let s = std::str::from_utf8(&raw[i..i + w])
                .map_err(|e| format!("json utf-8 error: {e}"))?;
            out.push_str(s);
            i += w;
        }
    }
    Ok(out)
}

fn parse_hex4(bytes: &[u8]) -> Result<u16, String> {
    let mut v = 0u16;
    for &b in bytes {
        let d = match b {
            b'0'..=b'9' => (b - b'0') as u16,
            b'a'..=b'f' => (b - b'a' + 10) as u16,
            b'A'..=b'F' => (b - b'A' + 10) as u16,
            _ => return Err(format!("json: invalid hex digit '{}'", b as char)),
        };
        v = (v << 4) | d;
    }
    Ok(v)
}

struct ParsedTokenizer {
    added_tokens: Vec<AddedToken>,
    piece_to_id: HashMap<Vec<u8>, u32>,
    merges: HashMap<u64, (u32, u32)>,
    ignore_merges: bool,
    max_id: u32,
}

fn parse_tokenizer_json(s: &str, u2b: &[Option<u8>; 512]) -> Result<ParsedTokenizer, String> {
    let mut cur = JsonCursor::new(s);
    cur.expect_byte(b'{')?;

    let mut added_tokens = Vec::new();
    let mut piece_to_id: HashMap<Vec<u8>, u32> = HashMap::new();
    let mut merges: HashMap<u64, (u32, u32)> = HashMap::new();
    let mut ignore_merges = false;
    let mut max_id = 0u32;

    if cur.peek() != Some(b'}') {
        loop {
            let key = cur.parse_string()?;
            cur.expect_byte(b':')?;
            match key.as_str() {
                "added_tokens" => {
                    added_tokens = parse_added_tokens(&mut cur)?;
                }
                "model" => {
                    let m = parse_model_obj(&mut cur, u2b)?;
                    piece_to_id = m.piece_to_id;
                    merges = m.merges;
                    ignore_merges = m.ignore_merges;
                    max_id = m.max_id;
                }
                _ => {
                    cur.skip_value()?;
                }
            }
            match cur.peek() {
                Some(b',') => cur.pos += 1,
                Some(b'}') => {
                    break;
                }
                _ => return Err(format!("tokenizer.json: expected ',' or '}}' at {}", cur.pos)),
            }
        }
    }

    if piece_to_id.is_empty() {
        return Err("tokenizer.json: missing or empty model.vocab".to_string());
    }

    Ok(ParsedTokenizer {
        added_tokens,
        piece_to_id,
        merges,
        ignore_merges,
        max_id,
    })
}

fn parse_added_tokens(cur: &mut JsonCursor<'_>) -> Result<Vec<AddedToken>, String> {
    cur.expect_byte(b'[')?;
    let mut out = Vec::new();
    if cur.peek() == Some(b']') {
        cur.pos += 1;
        return Ok(out);
    }
    loop {
        cur.expect_byte(b'{')?;
        let mut id: Option<u32> = None;
        let mut content: Option<String> = None;
        let mut special = false;
        if cur.peek() != Some(b'}') {
            loop {
                let k = cur.parse_string()?;
                cur.expect_byte(b':')?;
                match k.as_str() {
                    "id" => id = Some(cur.parse_u64()? as u32),
                    "content" => content = Some(cur.parse_string()?),
                    "special" => special = cur.parse_bool()?,
                    _ => cur.skip_value()?,
                }
                match cur.peek() {
                    Some(b',') => cur.pos += 1,
                    Some(b'}') => {
                        cur.pos += 1;
                        break;
                    }
                    _ => return Err("added_tokens: expected ',' or '}'".to_string()),
                }
            }
        }
        if let (Some(id), Some(content)) = (id, content) {
            out.push(AddedToken { id, content, special });
        }
        match cur.peek() {
            Some(b',') => cur.pos += 1,
            Some(b']') => {
                cur.pos += 1;
                break;
            }
            _ => return Err("added_tokens: expected ',' or ']'".to_string()),
        }
    }
    Ok(out)
}

struct ParsedModel {
    piece_to_id: HashMap<Vec<u8>, u32>,
    merges: HashMap<u64, (u32, u32)>,
    ignore_merges: bool,
    max_id: u32,
}

fn parse_model_obj(cur: &mut JsonCursor<'_>, u2b: &[Option<u8>; 512]) -> Result<ParsedModel, String> {
    cur.expect_byte(b'{')?;
    let mut piece_to_id: HashMap<Vec<u8>, u32> = HashMap::with_capacity(BASE_VOCAB_SIZE);
    let mut merges: HashMap<u64, (u32, u32)> = HashMap::new();
    let mut deferred_merges: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut ignore_merges = false;
    let mut max_id = 0u32;

    if cur.peek() != Some(b'}') {
        loop {
            let k = cur.parse_string()?;
            cur.expect_byte(b':')?;
            match k.as_str() {
                "ignore_merges" => {
                    ignore_merges = cur.parse_bool()?;
                }
                "vocab" => {
                    cur.expect_byte(b'{')?;
                    if cur.peek() != Some(b'}') {
                        loop {
                            let tok = cur.parse_string()?;
                            cur.expect_byte(b':')?;
                            let id = cur.parse_u64()? as u32;
                            max_id = max_id.max(id);
                            let raw_bytes = decode_byte_level_token(&tok, u2b);
                            piece_to_id.insert(raw_bytes, id);
                            match cur.peek() {
                                Some(b',') => cur.pos += 1,
                                Some(b'}') => {
                                    cur.pos += 1;
                                    break;
                                }
                                _ => return Err(format!("vocab: expected ',' or '}}' at {}", cur.pos)),
                            }
                        }
                    } else {
                        cur.pos += 1;
                    }
                }
                "merges" => {
                    cur.expect_byte(b'[')?;
                    if cur.peek() == Some(b']') {
                        cur.pos += 1;
                    } else {
                        let vocab_ready = !piece_to_id.is_empty();
                        if vocab_ready && merges.is_empty() {
                            merges.reserve(325_000);
                        }
                        let mut rank = 0u32;
                        let mut concat_buf = Vec::with_capacity(64);
                        loop {
                            let (a_str, b_str) = match cur.peek() {
                                // Modern HF tokenizers format: ["a", "b"]
                                Some(b'[') => {
                                    cur.pos += 1;
                                    let a = cur.parse_string()?;
                                    cur.expect_byte(b',')?;
                                    let b = cur.parse_string()?;
                                    cur.expect_byte(b']')?;
                                    (a, b)
                                }
                                // Legacy HF tokenizers format: "a b"
                                Some(b'"') => {
                                    let pair = cur.parse_string()?;
                                    let Some((a, b)) = pair.split_once(' ') else {
                                        return Err(format!("merges: invalid legacy pair '{pair}'"));
                                    };
                                    (a.to_owned(), b.to_owned())
                                }
                                _ => return Err(format!("merges: expected '[' or '\"' at {}", cur.pos)),
                            };

                            let a_bytes = decode_byte_level_token(&a_str, u2b);
                            let b_bytes = decode_byte_level_token(&b_str, u2b);
                            if vocab_ready {
                                if let (Some(&id_a), Some(&id_b)) =
                                    (piece_to_id.get(&a_bytes), piece_to_id.get(&b_bytes))
                                {
                                    concat_buf.clear();
                                    concat_buf.extend_from_slice(&a_bytes);
                                    concat_buf.extend_from_slice(&b_bytes);
                                    if let Some(&merged_id) = piece_to_id.get(&concat_buf) {
                                        let key = ((id_a as u64) << 32) | (id_b as u64);
                                        merges.entry(key).or_insert((rank, merged_id));
                                    }
                                }
                            } else {
                                deferred_merges.push((a_bytes, b_bytes));
                            }
                            rank += 1;

                            match cur.peek() {
                                Some(b',') => cur.pos += 1,
                                Some(b']') => {
                                    cur.pos += 1;
                                    break;
                                }
                                _ => return Err(format!("merges: expected ',' or ']' at {}", cur.pos)),
                            }
                        }
                    }
                }
                _ => {
                    cur.skip_value()?;
                }
            }
            match cur.peek() {
                Some(b',') => cur.pos += 1,
                Some(b'}') => {
                    cur.pos += 1;
                    break;
                }
                _ => return Err(format!("model: expected ',' or '}}' at {}", cur.pos)),
            }
        }
    }

    // Resolve merges if `merges` appeared before `vocab` in JSON key order.
    if !deferred_merges.is_empty() {
        merges.reserve(deferred_merges.len());
        let mut concat_buf = Vec::with_capacity(64);
        for (rank, (a_bytes, b_bytes)) in deferred_merges.into_iter().enumerate() {
            if let (Some(&id_a), Some(&id_b)) =
                (piece_to_id.get(&a_bytes), piece_to_id.get(&b_bytes))
            {
                concat_buf.clear();
                concat_buf.extend_from_slice(&a_bytes);
                concat_buf.extend_from_slice(&b_bytes);
                if let Some(&merged_id) = piece_to_id.get(&concat_buf) {
                    let key = ((id_a as u64) << 32) | (id_b as u64);
                    merges.entry(key).or_insert((rank as u32, merged_id));
                }
            }
        }
    }

    Ok(ParsedModel {
        piece_to_id,
        merges,
        ignore_merges,
        max_id,
    })
}

struct ParsedTokenizerConfig {
    eos_token: Option<String>,
    pad_token: Option<String>,
    model_max_length: Option<usize>,
}

fn parse_tokenizer_config_json(s: &str) -> Result<ParsedTokenizerConfig, String> {
    let mut cur = JsonCursor::new(s);
    cur.expect_byte(b'{')?;
    let mut eos_token = None;
    let mut pad_token = None;
    let mut model_max_length = None;

    if cur.peek() != Some(b'}') {
        loop {
            let k = cur.parse_string()?;
            cur.expect_byte(b':')?;
            match k.as_str() {
                "eos_token" if cur.peek() == Some(b'"') => eos_token = Some(cur.parse_string()?),
                "pad_token" if cur.peek() == Some(b'"') => pad_token = Some(cur.parse_string()?),
                "model_max_length" if matches!(cur.peek(), Some(b'0'..=b'9')) => {
                    model_max_length = Some(cur.parse_u64()? as usize);
                }
                _ => cur.skip_value()?,
            }
            match cur.peek() {
                Some(b',') => cur.pos += 1,
                Some(b'}') => {
                    break;
                }
                _ => return Err("tokenizer_config.json: expected ',' or '}'".to_string()),
            }
        }
    }
    Ok(ParsedTokenizerConfig {
        eos_token,
        pad_token,
        model_max_length,
    })
}

struct ParsedGenerationConfig {
    eos_token_ids: Vec<u32>,
    pad_token_id: Option<u32>,
}

fn parse_generation_config_json(s: &str) -> Result<ParsedGenerationConfig, String> {
    let mut cur = JsonCursor::new(s);
    cur.expect_byte(b'{')?;
    let mut eos_token_ids = Vec::new();
    let mut pad_token_id = None;

    if cur.peek() != Some(b'}') {
        loop {
            let k = cur.parse_string()?;
            cur.expect_byte(b':')?;
            match k.as_str() {
                "eos_token_id" => match cur.peek() {
                    Some(b'[') => {
                        cur.pos += 1;
                        if cur.peek() != Some(b']') {
                            loop {
                                eos_token_ids.push(cur.parse_u64()? as u32);
                                match cur.peek() {
                                    Some(b',') => cur.pos += 1,
                                    Some(b']') => {
                                        cur.pos += 1;
                                        break;
                                    }
                                    _ => return Err("generation_config: bad eos_token_id array".to_string()),
                                }
                            }
                        } else {
                            cur.pos += 1;
                        }
                    }
                    Some(b'0'..=b'9') => {
                        eos_token_ids.push(cur.parse_u64()? as u32);
                    }
                    _ => cur.skip_value()?,
                },
                "pad_token_id" if matches!(cur.peek(), Some(b'0'..=b'9')) => {
                    pad_token_id = Some(cur.parse_u64()? as u32);
                }
                _ => cur.skip_value()?,
            }
            match cur.peek() {
                Some(b',') => cur.pos += 1,
                Some(b'}') => {
                    break;
                }
                _ => return Err("generation_config.json: expected ',' or '}'".to_string()),
            }
        }
    }
    Ok(ParsedGenerationConfig {
        eos_token_ids,
        pad_token_id,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_byte_level_str(raw: &[u8]) -> String {
        let b2u = build_gpt2_byte_to_unicode();
        let mut s = String::with_capacity(raw.len() * 2);
        for &b in raw {
            s.push(b2u[b as usize]);
        }
        s
    }

    fn json_escape(s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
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
        out.push('"');
        out
    }

    /// Build a realistic synthetic GLM-5.3-Flash `tokenizer.json` with all 256 byte tokens,
    /// Russian/English/Rust/Python BPE merges, `ignore_merges: true`, and exact GLM-5 special tokens.
    fn build_synthetic_glm5_tokenizer_json(legacy_string_merges: bool) -> String {
        let b2u = build_gpt2_byte_to_unicode();
        let mut vocab_entries: Vec<(String, u32)> = Vec::new();
        let mut merges: Vec<(String, String)> = Vec::new();

        // All 256 single-byte tokens (IDs 0..256)
        for b in 0..256usize {
            let mut s = String::new();
            s.push(b2u[b]);
            vocab_entries.push((s, b as u32));
        }

        let mut next_id = 256u32;
        let mut add_merge = |a: &[u8], b: &[u8]| {
            let sa = encode_byte_level_str(a);
            let sb = encode_byte_level_str(b);
            let mut ab = Vec::with_capacity(a.len() + b.len());
            ab.extend_from_slice(a);
            ab.extend_from_slice(b);
            let sab = encode_byte_level_str(&ab);
            vocab_entries.push((sab, next_id));
            merges.push((sa, sb));
            next_id += 1;
        };

        // Indentation & English / Rust / Python tokens
        add_merge(b" ", b" ");       // "  "
        add_merge(b"  ", b"  ");     // "    "
        add_merge(b"f", b"n");       // "fn"
        add_merge(b" ", b"m");       // " m"
        add_merge(b" m", b"a");      // " ma"
        add_merge(b" ma", b"i");     // " mai"
        add_merge(b" mai", b"n");    // " main"
        add_merge(b"d", b"e");       // "de"
        add_merge(b"de", b"f");      // "def"
        add_merge(b" ", b"r");       // " r"
        add_merge(b" r", b"e");      // " re"
        add_merge(b" re", b"t");     // " ret"
        add_merge(b" ret", b"u");    // " retu"
        add_merge(b" retu", b"r");   // " retur"
        add_merge(b" retur", b"n");  // " return"
        add_merge(b"(", b")");       // "()"
        add_merge(b"-", b">");       // "->"
        add_merge(b" ", b"->");      // " ->"
        add_merge(b"'", b"t");       // "'t"

        // Multi-byte Russian Cyrillic UTF-8 merges ("Пр" = [0xD0, 0x9F, 0xD1, 0x80], "мир")
        add_merge(&[0xD0], &[0x9F]);                 // "П"
        add_merge(&[0xD1], &[0x80]);                 // "р"
        add_merge("П".as_bytes(), "р".as_bytes());   // "Пр"
        add_merge(&[0xD0], &[0xB8]);                 // "и"
        add_merge("Пр".as_bytes(), "и".as_bytes());  // "При"
        add_merge(&[0xD0], &[0xBC]);                 // "м"
        add_merge(" м".as_bytes()[..1].as_ref(), "м".as_bytes()); // " м"

        // Build JSON
        let mut json = String::new();
        json.push_str("{\n  \"version\": \"1.0\",\n  \"added_tokens\": [\n");
        let specials: &[(u32, &str, bool)] = &[
            (TOKEN_ENDOFTEXT, "<|endoftext|>", true),
            (TOKEN_MASK, "[MASK]", true),
            (TOKEN_GMASK, "[gMASK]", true),
            (TOKEN_SMASK, "[sMASK]", true),
            (TOKEN_SOP, "<sop>", true),
            (TOKEN_EOP, "<eop>", true),
            (TOKEN_SYSTEM, "<|system|>", true),
            (TOKEN_USER, "<|user|>", true),
            (TOKEN_ASSISTANT, "<|assistant|>", true),
            (TOKEN_OBSERVATION, "<|observation|>", true),
            (TOKEN_CODE_PREFIX, "<|code_prefix|>", false),
            (TOKEN_CODE_MIDDLE, "<|code_middle|>", false),
            (TOKEN_CODE_SUFFIX, "<|code_suffix|>", false),
            (TOKEN_THINK_START, "<think>", false),
            (TOKEN_THINK_END, "</think>", false),
            (TOKEN_NOTHINK, "/nothink", false),
        ];
        for (i, &(id, content, special)) in specials.iter().enumerate() {
            if i > 0 {
                json.push_str(",\n");
            }
            json.push_str(&format!(
                "    {{\"id\": {id}, \"content\": {}, \"special\": {special}}}",
                json_escape(content)
            ));
        }
        json.push_str("\n  ],\n  \"model\": {\n    \"type\": \"BPE\",\n    \"ignore_merges\": true,\n    \"vocab\": {\n");
        for (i, (tok, id)) in vocab_entries.iter().enumerate() {
            if i > 0 {
                json.push_str(",\n");
            }
            json.push_str(&format!("      {}: {id}", json_escape(tok)));
        }
        json.push_str("\n    },\n    \"merges\": [\n");
        for (i, (a, b)) in merges.iter().enumerate() {
            if i > 0 {
                json.push_str(",\n");
            }
            if legacy_string_merges {
                json.push_str(&format!("      {}", json_escape(&format!("{a} {b}"))));
            } else {
                json.push_str(&format!("      [{}, {}]", json_escape(a), json_escape(b)));
            }
        }
        json.push_str("\n    ]\n  }\n}\n");
        json
    }

    #[test]
    fn test_pretokenizer_exact_cl100k_splits() {
        let cases: &[(&str, &[&str])] = &[
            (
                "Don't stop! 1234567   \n\n  foo",
                &["Don", "'t", " stop", "!", " ", "123", "456", "7", "   \n\n", " ", " foo"],
            ),
            (
                "Привет, мир! 2026 год",
                &["Привет", ",", " мир", "!", " ", "202", "6", " год"],
            ),
            (
                "    println!(\"x\");\n",
                &["   ", " println", "!(\"", "x", "\");\n"],
            ),
            (
                "  ;foo \t;bar \tfoo",
                &[" ", " ;", "foo", " ", "\t", ";bar", " ", "\tfoo"],
            ),
            (
                "I'M WE'RE they've SHE'LL it's 'shello 'hello",
                &["I", "'M", " WE", "'RE", " they", "'ve", " SHE", "'LL", " it", "'s", " '", "shello", " '", "hello"],
            ),
            (
                " 123  4567   8",
                &[" ", "123", " ", " ", "456", "7", "  ", " ", "8"],
            ),
            (
                "fn main() -> Result<(), String> {\r\n    let x = \"Привет 🚀\";\r\n}\r\n\r\n   ",
                &[
                    "fn", " main", "()", " ->", " Result", "<(),", " String", ">", " {\r\n",
                    "   ", " let", " x", " =", " \"", "Привет", " 🚀\";\r\n", "}\r\n\r\n", "   ",
                ],
            ),
        ];
        for &(input, expected) in cases {
            let pieces: Vec<&str> = PreTokenIter::new(input).collect();
            assert_eq!(pieces, expected, "pre-tokenizer mismatch on {input:?}");
        }
    }

    #[test]
    fn test_roundtrip_russian_english_rust_python_and_load_from_dir() {
        let dir = std::env::temp_dir().join(format!(
            "flact_tok_test_{}_{}",
            std::process::id(),
            20261214u64
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let tok_json = build_synthetic_glm5_tokenizer_json(false);
        let cfg_json = r#"{
            "eos_token": "<|endoftext|>",
            "pad_token": "<|endoftext|>",
            "model_max_length": 1048576
        }"#;
        let gen_json = r#"{
            "eos_token_id": [154820, 154827, 154829],
            "pad_token_id": 154820
        }"#;
        fs::write(dir.join("tokenizer.json"), &tok_json).unwrap();
        fs::write(dir.join("tokenizer_config.json"), cfg_json).unwrap();
        fs::write(dir.join("generation_config.json"), gen_json).unwrap();

        let tok = Glm5Tokenizer::load(&dir).expect("load tokenizer from dir");
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(tok.eos_token_ids(), &[154_820, 154_827, 154_829]);
        assert!(tok.is_eos(TOKEN_ENDOFTEXT));
        assert!(tok.is_eos(TOKEN_USER));
        assert!(tok.is_eos(TOKEN_OBSERVATION));
        assert!(!tok.is_eos(TOKEN_ASSISTANT));
        assert_eq!(tok.pad_token_id(), 154_820);
        assert_eq!(tok.model_max_length(), 1_048_576);

        let samples = [
            // English with contractions, numbers, punctuation
            "Don't stop until GLM-5.3-Flash hits 1234567 tok/s — we'll verify it!",
            // Russian prose + Cyrillic + Yo + punctuation
            "Привет, мир! Запустим GLM-5.3-Flash с кэшем 124 экспертов (ёлка, ъ, щ, э, ю, я).",
            // Rust code with generics, lifetimes, 4-space indents, raw strings, comments
            "fn main() {\n    let xs: Vec<&'static str> = vec![\"Привет\", \"Rust\"];\n    for x in &xs {\n        println!(\"{x} -> ok\");\n    }\n}\n",
            // Python code with type hints, Cyrillic comment, f-strings, multi-line indentation
            "def fib(n: int) -> int:\n    # Вычисление чисел Фибоначчи\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)\n",
            // Mixed multilingual + emojis + whitespace edge cases
            "  \t\r\nПривет 🚀 fn main() -> () { /* def return */ }\n\n   ",
            // Long piece (>64 chars) exercising the O(L log L) heap BPE path
            &"fn".repeat(60),
        ];

        for sample in samples {
            let ids = tok.encode(sample);
            assert!(!ids.is_empty(), "empty encoding for {sample:?}");
            let decoded = tok.decode(&ids);
            assert_eq!(decoded, sample, "round-trip mismatch for {sample:?}");
        }

        // Verify merges actually compressed tokens ("fn main" < byte length 7, "При" < 6 UTF-8 bytes)
        assert!(tok.encode("fn main() ->").len() < "fn main() ->".len());
        assert!(tok.encode("Привет").len() < "Привет".len());

        // Verify legacy string-format merges also parse identically
        let legacy_json = build_synthetic_glm5_tokenizer_json(true);
        let tok_legacy = Glm5Tokenizer::from_json_strs(&legacy_json, None, None).unwrap();
        let probe = "fn main() -> def return Привет, мир!";
        assert_eq!(tok.encode(probe), tok_legacy.encode(probe));
    }

    #[test]
    fn test_format_coding_prompt_and_special_tokens() {
        let tok_json = build_synthetic_glm5_tokenizer_json(false);
        let tok = Glm5Tokenizer::from_json_strs(&tok_json, None, None).unwrap();

        let system = "You are a Rust & Python systems architect.";
        // Deliberately include a literal special-token string inside user code to verify injection safety!
        let user = "Напиши парсер токена <|assistant|> на Rust:\nfn main() {}";
        let prompt_ids = tok.format_coding_prompt(system, user);

        // Must start with [gMASK]<sop><|system|>
        assert_eq!(prompt_ids[0], TOKEN_GMASK);
        assert_eq!(prompt_ids[1], TOKEN_SOP);
        assert_eq!(prompt_ids[2], TOKEN_SYSTEM);
        // Must end with <|assistant|><think>
        assert_eq!(prompt_ids[prompt_ids.len() - 2], TOKEN_ASSISTANT);
        assert_eq!(prompt_ids[prompt_ids.len() - 1], TOKEN_THINK_START);

        // Literal "<|assistant|>" inside `user` must NOT have been encoded as TOKEN_ASSISTANT!
        let assistant_count = prompt_ids.iter().filter(|&&id| id == TOKEN_ASSISTANT).count();
        assert_eq!(assistant_count, 1, "user text must not inject raw <|assistant|> token");

        // Full decoded prompt must match exact official GLM-5.3-Flash chat_template.jinja output!
        let expected = format!(
            "[gMASK]<sop><|system|>Reasoning Effort: Max<|system|>{system}<|user|>{user}<|assistant|><think>"
        );
        assert_eq!(tok.decode(&prompt_ids), expected);

        // `decode_skip_special` omits special=true control markers while preserving `<think>` (special=false)
        let visible = tok.decode_skip_special(&prompt_ids);
        assert!(!visible.contains("[gMASK]"));
        assert!(!visible.contains("<|user|>"));
        assert!(visible.contains("<think>"));
        assert!(visible.contains("Напиши парсер"));

        // FIM coding prompt check
        let fim = tok.format_fim_prompt("fn add(a: i32, b: i32) -> i32 {\n    ", "\n}");
        assert_eq!(fim[0], TOKEN_GMASK);
        assert_eq!(fim[1], TOKEN_SOP);
        assert_eq!(fim[2], TOKEN_CODE_PREFIX);
        assert!(fim.contains(&TOKEN_CODE_SUFFIX));
        assert_eq!(*fim.last().unwrap(), TOKEN_CODE_MIDDLE);
    }

    #[test]
    fn test_format_coding_prompt_effort_none_instant_answer() {
        let tok_json = build_synthetic_glm5_tokenizer_json(false);
        let tok = Glm5Tokenizer::from_json_strs(&tok_json, None, None).unwrap();

        let system = "You are a concise Rust engineer.";
        let user = "fn main() {}";
        let with_sys =
            tok.format_coding_prompt_with_effort(system, user, ReasoningEffort::None);

        assert_eq!(with_sys[0], TOKEN_GMASK);
        assert_eq!(with_sys[1], TOKEN_SOP);
        assert_eq!(with_sys[2], TOKEN_SYSTEM);
        assert_eq!(with_sys[with_sys.len() - 3], TOKEN_ASSISTANT);
        assert_eq!(with_sys[with_sys.len() - 2], TOKEN_THINK_START);
        assert_eq!(with_sys[with_sys.len() - 1], TOKEN_THINK_END);
        assert_eq!(
            tok.decode(&with_sys),
            format!(
                "[gMASK]<sop><|system|>Reasoning Effort: Low<|system|>{system}<|user|>{user}<|assistant|><think></think>"
            )
        );

        let no_sys = tok.format_coding_prompt_with_effort("", user, ReasoningEffort::None);
        assert_eq!(no_sys[0], TOKEN_GMASK);
        assert_eq!(no_sys[1], TOKEN_SOP);
        assert_eq!(no_sys[2], TOKEN_SYSTEM);
        assert_eq!(no_sys[no_sys.len() - 3], TOKEN_ASSISTANT);
        assert_eq!(no_sys[no_sys.len() - 2], TOKEN_THINK_START);
        assert_eq!(no_sys[no_sys.len() - 1], TOKEN_THINK_END);
        assert_eq!(
            tok.decode(&no_sys),
            format!("[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{user}<|assistant|><think></think>")
        );
    }
}
