//! Qwen4-35B-A3B (`qwen4exp`) `.fqe` (`FLCTQE01`) & `.fqbb` (`FLCTQB01`) Binary Formats and
//! Multi-Threaded Streaming Compiler from Split GGUF v3.
//!
//! # Formats
//! 1. **`.fqe` (`FLCTQE01`) — Per-Layer MoE Expert File (`qwen4_layer_{l}.fqe`)**
//!    All sections and per-expert strides are 4096-byte page aligned.
//!    For `H = 2048`, `I = 512`, `E = 256`:
//!    - Header (`128 B`): magic `FLCTQE01`, dims, WHT seeds, section offsets & strides.
//!    - Router `[E, H]` `F32` (`2.00 MiB`).
//!    - **All `E` experts in `Base-2b`** (`base2_stride = 794,624 B = 0.758 MiB/exp`):
//!      * Header `8192 B`: `imp[512]`, `gate_sc2[512]`, `up_sc2[512]`, `dn_sc2[512]`
//!      * `gate_base2`: `512 × 512 B = 256 KiB`
//!      * Interleaved neuron bundles `(up_base2[512 B], dn_base2[512 B])`: `1024 B` (`j << 10`)
//!    - **All `E` experts in `LSB-1b`** (`lsb1_stride = 401,408 B = 0.383 MiB/exp`):
//!      * Header `8192 B`: `gate_sc3[512]`, `up_sc3[512]`, `dn_sc3[512]`, `pad[512]`
//!      * `gate_lsb1`: `512 × 256 B = 128 KiB`
//!      * Interleaved neuron bundles `(up_lsb1[256 B], dn_lsb1[256 B])`: `512 B` (`j << 9`)
//!    - **Hot-Expert Q4 Map** (`slot_of_expert: [i32; E]`, `q4_expert_ids: [u32; num_q4]`)
//!    - **Top `num_q4_experts` (default `48`) in Zero-LUT `Q4`** (`q4_stride = 1,581,056 B = 1.508 MiB/exp`):
//!      * Header `8192 B`: `imp[512]`, `gate_sc4[512]`, `up_sc4[512]`, `dn_sc4[512]`
//!      * `gate_q4`: `512 × 1024 B = 512 KiB`
//!      * Interleaved neuron bundles `(up_q4[1024 B], dn_q4[1024 B])`: `2048 B` (`j << 11`)
//!      * Shares exact same `wht_seed_in` / `wht_seed_out` as `Base-2b` and `LSB-1b`!
//!
//! 2. **`.fqbb` (`FLCTQB01`) — Always-Active Backbone File (`qwen4_backbone.fqbb`)**
//!    - Sensitive/high-impact 2D projections (`ssm_out`, `attn_output`, `attn_k`, `attn_v`,
//!      `ffn_{gate,up,down}_shexp`) stored as **Group-32 `Q8_G32`** (`rows × cols` `i8` bytes +
//!      `rows × cols/32` IEEE-754 `f16` group scales).
//!    - Remaining large 2D projections (`attn_qkv_gate`, `attn_q`, `hc_*_down_inject`, `hc_*_up`,
//!      `nextn.eh_proj`, `nextn.hc_head_*`, `output_hc_{down,up}`, `output.weight`,
//!      `output_short16k.weight`, and optionally `token_embd.weight`) stored as **Group-32 `Q4_G32`**
//!      (`rows × cols/2` packed nibble bytes + `rows × cols/32` `f16` group scales), streamed
//!      in `1024`-row chunks (`< 100 MB` peak RAM). Legacy `Q4Row` remains 100% readable.
//!    - Small/sensitive tensors (`*norm*`, `conv1d`, `ssm_a`, `ssm_dt.bias`, `ssm_beta_alpha`,
//!      `ffn_gate_inp*`, `indexer.*`, `ple_*`) stored in exact `F32`.
//!    - Synthesized `short16k_ids: [u32; 16384]` + `output_short16k.weight` (`[16384, 2048]` `Q4_G32`)
//!      always including special/control tokens (EOS, `<|im_end|>`, `<think>`, etc.) + lowest BPE IDs.
//!    - `per_layer_token_embd.weight` (20.5B Engram table) is NEVER copied; read zero-copy from GGUF!

use crate::gguf::{dequant_row, SplitGguf};
use flact_core::q23::encode_row_prog23;
use flact_core::q4::{decode_row_q4_ref, encode_row_q4};
use flact_core::safetensors::MmapFile;
use flact_core::wht::{rademacher_signs, rwht_vec};
use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const _: () = assert!(cfg!(target_endian = "little"));

// ---------------------------------------------------------------------------
// Qwen4-35B-A3B (`qwen4exp`) Architecture & Format Constants
// ---------------------------------------------------------------------------

pub const QWEN4_NUM_LAYERS: usize = 41;
pub const QWEN4_HIDDEN: usize = 2048;
pub const QWEN4_HC_MULT: usize = 4;
pub const QWEN4_HC_DIM: usize = 8192;
pub const QWEN4_HC_LOW_RANK: usize = 256;
pub const QWEN4_NUM_EXPERTS: usize = 256;
pub const QWEN4_TOP_K: usize = 8;
pub const QWEN4_MOE_INTER: usize = 512;
pub const QWEN4_SHARED_INTER: usize = 512;
pub const QWEN4_VOCAB_SIZE: usize = 248_320;
pub const QWEN4_SHORTLIST_K: usize = 16_384;
pub const DEFAULT_Q4_EXPERTS_PER_LAYER: usize = 48;

pub const MAGIC_FQE: [u8; 8] = *b"FLCTQE01";
pub const FQE_HEADER_SIZE: usize = 128;

pub const MAGIC_FQBB: [u8; 8] = *b"FLCTQB01";
pub const FQBB_VERSION: u32 = 1;
pub const FQBB_HEADER_SIZE: usize = 64;
pub const FQBB_TOC_ENTRY_SIZE: usize = 128;

/// Deterministic per-layer WHT Rademacher seeds for Qwen4 MoE experts (`H = 2048 = 2^11`).
#[inline]
pub const fn qwen4_layer_wht_seeds(layer: usize) -> (u64, u64) {
    (
        0x5157_3401_0000_0000u64 ^ (layer as u64),
        0x5157_3402_0000_0000u64 ^ (layer as u64),
    )
}

#[inline]
const fn align_up(x: usize, align: usize) -> usize {
    (x + align - 1) & !(align - 1)
}

#[inline]
const fn align64(x: usize) -> usize {
    align_up(x, 64)
}

#[inline]
const fn align4096(x: usize) -> usize {
    align_up(x, 4096)
}

fn write_zeros(w: &mut BufWriter<File>, mut n: usize) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    let zeros = [0u8; 4096];
    while n > 0 {
        let c = n.min(zeros.len());
        w.write_all(&zeros[..c]).map_err(|e| e.to_string())?;
        n -= c;
    }
    Ok(())
}

fn write_f32_slice(w: &mut BufWriter<File>, data: &[f32]) -> Result<(), String> {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    w.write_all(bytes).map_err(|e| e.to_string())
}

fn write_u16_slice(w: &mut BufWriter<File>, data: &[u16]) -> Result<(), String> {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2) };
    w.write_all(bytes).map_err(|e| e.to_string())
}

fn write_u32_slice(w: &mut BufWriter<File>, data: &[u32]) -> Result<(), String> {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    w.write_all(bytes).map_err(|e| e.to_string())
}

fn write_i32_slice(w: &mut BufWriter<File>, data: &[i32]) -> Result<(), String> {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    w.write_all(bytes).map_err(|e| e.to_string())
}

#[inline]
fn cast_u16_slice(bytes: &[u8]) -> &[u16] {
    assert_eq!(bytes.len() % 2, 0, "unaligned u16 slice len");
    assert_eq!(bytes.as_ptr() as usize % 2, 0, "unaligned u16 slice ptr");
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u16, bytes.len() / 2) }
}

#[inline]
fn cast_f32_slice(bytes: &[u8]) -> &[f32] {
    assert_eq!(bytes.len() % 4, 0, "unaligned f32 slice len");
    assert_eq!(bytes.as_ptr() as usize % 4, 0, "unaligned f32 slice ptr");
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) }
}

#[inline]
fn cast_u32_slice(bytes: &[u8]) -> &[u32] {
    assert_eq!(bytes.len() % 4, 0, "unaligned u32 slice len");
    assert_eq!(bytes.as_ptr() as usize % 4, 0, "unaligned u32 slice ptr");
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u32, bytes.len() / 4) }
}

#[inline]
fn cast_i32_slice(bytes: &[u8]) -> &[i32] {
    assert_eq!(bytes.len() % 4, 0, "unaligned i32 slice len");
    assert_eq!(bytes.as_ptr() as usize % 4, 0, "unaligned i32 slice ptr");
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i32, bytes.len() / 4) }
}

fn atomic_tmp_path(dest: &Path) -> PathBuf {
    let mut os = dest.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

fn commit_tmp_file(tmp: &Path, dest: &Path) -> Result<(), String> {
    fs::rename(tmp, dest).map_err(|e| format!("rename {:?} -> {:?}: {e}", tmp, dest))
}

// ---------------------------------------------------------------------------
// `.fqe` (`FLCTQE01`) Per-Layer MoE Expert File Format
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FqeHeader {
    pub layer_idx: u32,
    pub num_experts: u32,
    pub hidden: u32,
    pub moe_inter: u32,
    pub num_q4_experts: u32,
    pub top_k: u32,
    pub wht_seed_in: u64,
    pub wht_seed_out: u64,
    pub router_off: u64,
    pub base2_off: u64,
    pub base2_stride: u64,
    pub lsb1_off: u64,
    pub lsb1_stride: u64,
    pub q4_map_off: u64,
    pub q4_off: u64,
    pub q4_stride: u64,
    pub total_bytes: u64,
}

impl FqeHeader {
    /// Per-expert scale/importance header size (4 × `moe_inter` × `f32`, 4096B aligned -> `8192 B` for `I=512`).
    #[inline]
    pub const fn expert_hdr_bytes(moe_inter: u32) -> usize {
        align4096((moe_inter as usize) * 16)
    }

    /// Compute exact 4096B-aligned `(base2_stride, lsb1_stride, q4_stride)`.
    ///
    /// For `H = 2048, I = 512`:
    ///   - `base2_stride = 794,624 B`   (`8192 + 512*512 + 512*1024`, bundle `j << 10`)
    ///   - `lsb1_stride  = 401,408 B`   (`8192 + 512*256 + 512*512`,  bundle `j << 9`)
    ///   - `q4_stride    = 1,581,056 B` (`8192 + 512*1024 + 512*2048`, bundle `j << 11`)
    pub const fn compute_strides(hidden: u32, moe_inter: u32) -> (u64, u64, u64) {
        let h = hidden as usize;
        let inter = moe_inter as usize;
        let hdr = Self::expert_hdr_bytes(moe_inter);
        let b2_vec = h / 4; // 512 B for H=2048
        let l1_vec = h / 8; // 256 B for H=2048
        let q4_vec = h / 2; // 1024 B for H=2048
        let base2_stride = align4096(hdr + inter * b2_vec + inter * (2 * b2_vec)) as u64;
        let lsb1_stride = align4096(hdr + inter * l1_vec + inter * (2 * l1_vec)) as u64;
        let q4_stride = align4096(hdr + inter * q4_vec + inter * (2 * q4_vec)) as u64;
        (base2_stride, lsb1_stride, q4_stride)
    }

    #[inline]
    pub const fn hdr_bytes(&self) -> usize {
        Self::expert_hdr_bytes(self.moe_inter)
    }

    pub fn to_bytes(&self) -> [u8; FQE_HEADER_SIZE] {
        let mut b = [0u8; FQE_HEADER_SIZE];
        b[0..8].copy_from_slice(&MAGIC_FQE);
        b[8..12].copy_from_slice(&self.layer_idx.to_le_bytes());
        b[12..16].copy_from_slice(&self.num_experts.to_le_bytes());
        b[16..20].copy_from_slice(&self.hidden.to_le_bytes());
        b[20..24].copy_from_slice(&self.moe_inter.to_le_bytes());
        b[24..28].copy_from_slice(&self.num_q4_experts.to_le_bytes());
        b[28..32].copy_from_slice(&self.top_k.to_le_bytes());
        b[32..40].copy_from_slice(&self.wht_seed_in.to_le_bytes());
        b[40..48].copy_from_slice(&self.wht_seed_out.to_le_bytes());
        b[48..56].copy_from_slice(&self.router_off.to_le_bytes());
        b[56..64].copy_from_slice(&self.base2_off.to_le_bytes());
        b[64..72].copy_from_slice(&self.base2_stride.to_le_bytes());
        b[72..80].copy_from_slice(&self.lsb1_off.to_le_bytes());
        b[80..88].copy_from_slice(&self.lsb1_stride.to_le_bytes());
        b[88..96].copy_from_slice(&self.q4_map_off.to_le_bytes());
        b[96..104].copy_from_slice(&self.q4_off.to_le_bytes());
        b[104..112].copy_from_slice(&self.q4_stride.to_le_bytes());
        b[112..120].copy_from_slice(&self.total_bytes.to_le_bytes());
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < FQE_HEADER_SIZE {
            return Err("file too small for FLCTQE01 header".to_string());
        }
        if b[0..8] != MAGIC_FQE {
            return Err(format!("bad FLCTQE01 magic: {:?}", &b[0..8]));
        }
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        Ok(Self {
            layer_idx: u32_at(8),
            num_experts: u32_at(12),
            hidden: u32_at(16),
            moe_inter: u32_at(20),
            num_q4_experts: u32_at(24),
            top_k: u32_at(28),
            wht_seed_in: u64_at(32),
            wht_seed_out: u64_at(40),
            router_off: u64_at(48),
            base2_off: u64_at(56),
            base2_stride: u64_at(64),
            lsb1_off: u64_at(72),
            lsb1_stride: u64_at(80),
            q4_map_off: u64_at(88),
            q4_off: u64_at(96),
            q4_stride: u64_at(104),
            total_bytes: u64_at(112),
        })
    }
}

/// Encoded payloads for one Qwen4 MoE expert (Base-2b + LSB-1b, plus optional Q4 if hot).
pub struct CompiledQwen4Expert {
    pub imp: Vec<f32>,
    pub gate_sc2: Vec<f32>,
    pub up_sc2: Vec<f32>,
    pub dn_sc2: Vec<f32>,
    pub gate_base2: Vec<u8>, // [inter * H/4]
    pub up_base2: Vec<u8>,   // [inter * H/4]
    pub dn_base2: Vec<u8>,   // [inter * H/4]

    pub gate_sc3: Vec<f32>,
    pub up_sc3: Vec<f32>,
    pub dn_sc3: Vec<f32>,
    pub gate_lsb1: Vec<u8>,  // [inter * H/8]
    pub up_lsb1: Vec<u8>,    // [inter * H/8]
    pub dn_lsb1: Vec<u8>,    // [inter * H/8]

    /// Present only for hot experts selected for Tier-1 Q4.
    pub q4: Option<CompiledQwen4ExpertQ4>,
}

pub struct CompiledQwen4ExpertQ4 {
    pub gate_sc4: Vec<f32>,
    pub up_sc4: Vec<f32>,
    pub dn_sc4: Vec<f32>,
    pub gate_q4: Vec<u8>, // [inter * H/2]
    pub up_q4: Vec<u8>,   // [inter * H/2]
    pub dn_q4: Vec<u8>,   // [inter * H/2]
}

/// Encode a single expert's `(gate [I, H], up [I, H], down [H, I])` into `Base-2b`, `LSB-1b`,
/// and (when `encode_q4` is true) `Q4` using shared WHT Rademacher sign masks.
pub fn encode_qwen4_expert(
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    hidden: usize,
    inter: usize,
    signs_in: &[f32],
    signs_out: &[f32],
    encode_q4: bool,
) -> Result<CompiledQwen4Expert, String> {
    if !hidden.is_power_of_two() || hidden % 128 != 0 {
        return Err(format!("hidden {hidden} must be a power of 2 divisible by 128"));
    }
    if gate.len() != inter * hidden || up.len() != inter * hidden || down.len() != hidden * inter {
        return Err(format!(
            "expert tensor shape mismatch for H={hidden} I={inter}: gate={} up={} down={}",
            gate.len(),
            up.len(),
            down.len()
        ));
    }

    let b2_vec = hidden / 4;
    let l1_vec = hidden / 8;
    let q4_vec = hidden / 2;

    let mut imp = vec![0.0f32; inter];
    let mut gate_sc2 = vec![0.0f32; inter];
    let mut up_sc2 = vec![0.0f32; inter];
    let mut dn_sc2 = vec![0.0f32; inter];
    let mut gate_sc3 = vec![0.0f32; inter];
    let mut up_sc3 = vec![0.0f32; inter];
    let mut dn_sc3 = vec![0.0f32; inter];

    let mut gate_base2 = vec![0u8; inter * b2_vec];
    let mut up_base2 = vec![0u8; inter * b2_vec];
    let mut dn_base2 = vec![0u8; inter * b2_vec];
    let mut gate_lsb1 = vec![0u8; inter * l1_vec];
    let mut up_lsb1 = vec![0u8; inter * l1_vec];
    let mut dn_lsb1 = vec![0u8; inter * l1_vec];

    let mut q4_state = if encode_q4 {
        Some(CompiledQwen4ExpertQ4 {
            gate_sc4: vec![0.0f32; inter],
            up_sc4: vec![0.0f32; inter],
            dn_sc4: vec![0.0f32; inter],
            gate_q4: vec![0u8; inter * q4_vec],
            up_q4: vec![0u8; inter * q4_vec],
            dn_q4: vec![0u8; inter * q4_vec],
        })
    } else {
        None
    };

    // Transpose down_proj [H, I] -> column-major [I, H] so neuron j's column is contiguous!
    let mut down_cols = vec![0.0f32; inter * hidden];
    for r in 0..hidden {
        let src_row = &down[r * inter..(r + 1) * inter];
        for j in 0..inter {
            down_cols[j * hidden + r] = src_row[j];
        }
    }

    let mut rot_buf = vec![0.0f32; hidden];
    for j in 0..inter {
        let g_row = &gate[j * hidden..(j + 1) * hidden];
        let u_row = &up[j * hidden..(j + 1) * hidden];
        let d_col = &down_cols[j * hidden..(j + 1) * hidden];

        let u_norm = u_row
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();
        let d_norm = d_col
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();
        imp[j] = (u_norm * d_norm) as f32;

        // Gate: WHT(row * signs_in) -> Prog2+1 (+ optional Q4 from identical rotated vector!)
        rwht_vec(g_row, signs_in, &mut rot_buf);
        let (s2, s3) = encode_row_prog23(
            &rot_buf,
            &mut gate_base2[j * b2_vec..(j + 1) * b2_vec],
            &mut gate_lsb1[j * l1_vec..(j + 1) * l1_vec],
        );
        gate_sc2[j] = s2;
        gate_sc3[j] = s3;
        if let Some(ref mut q4) = q4_state {
            q4.gate_sc4[j] =
                encode_row_q4(&rot_buf, &mut q4.gate_q4[j * q4_vec..(j + 1) * q4_vec]);
        }

        // Up: WHT(row * signs_in) -> Prog2+1 (+ optional Q4)
        rwht_vec(u_row, signs_in, &mut rot_buf);
        let (s2, s3) = encode_row_prog23(
            &rot_buf,
            &mut up_base2[j * b2_vec..(j + 1) * b2_vec],
            &mut up_lsb1[j * l1_vec..(j + 1) * l1_vec],
        );
        up_sc2[j] = s2;
        up_sc3[j] = s3;
        if let Some(ref mut q4) = q4_state {
            q4.up_sc4[j] = encode_row_q4(&rot_buf, &mut q4.up_q4[j * q4_vec..(j + 1) * q4_vec]);
        }

        // Down col j: WHT(col * signs_out) -> Prog2+1 (+ optional Q4)
        rwht_vec(d_col, signs_out, &mut rot_buf);
        let (s2, s3) = encode_row_prog23(
            &rot_buf,
            &mut dn_base2[j * b2_vec..(j + 1) * b2_vec],
            &mut dn_lsb1[j * l1_vec..(j + 1) * l1_vec],
        );
        dn_sc2[j] = s2;
        dn_sc3[j] = s3;
        if let Some(ref mut q4) = q4_state {
            q4.dn_sc4[j] = encode_row_q4(&rot_buf, &mut q4.dn_q4[j * q4_vec..(j + 1) * q4_vec]);
        }
    }

    Ok(CompiledQwen4Expert {
        imp,
        gate_sc2,
        up_sc2,
        dn_sc2,
        gate_base2,
        up_base2,
        dn_base2,
        gate_sc3,
        up_sc3,
        dn_sc3,
        gate_lsb1,
        up_lsb1,
        dn_lsb1,
        q4: q4_state,
    })
}

/// Rank and select `n_q4` hot experts for a layer using an optional hotmap followed by router L2 norm.
pub fn select_hot_q4_experts(
    router_w: &[f32],
    num_experts: usize,
    hidden: usize,
    n_q4: usize,
    hotmap_ids: Option<&[usize]>,
) -> Vec<usize> {
    let target = n_q4.min(num_experts);
    let mut chosen = Vec::with_capacity(target);
    let mut seen = vec![false; num_experts];

    if let Some(ids) = hotmap_ids {
        for &eid in ids {
            if chosen.len() >= target {
                break;
            }
            if eid < num_experts && !seen[eid] {
                seen[eid] = true;
                chosen.push(eid);
            }
        }
    }

    if chosen.len() < target {
        let mut ranked: Vec<(f64, usize)> = (0..num_experts)
            .filter(|&e| !seen[e])
            .map(|e| {
                let row = &router_w[e * hidden..(e + 1) * hidden];
                let norm2: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
                (norm2, e)
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
        });
        for (_, e) in ranked {
            if chosen.len() >= target {
                break;
            }
            chosen.push(e);
        }
    }
    chosen
}

/// Write a complete `.fqe` (`FLCTQE01`) layer file atomically via `.tmp` + rename.
pub fn write_fqe_layer(
    path: &Path,
    layer_idx: u32,
    hidden: u32,
    moe_inter: u32,
    top_k: u32,
    wht_seed_in: u64,
    wht_seed_out: u64,
    router_w: &[f32],
    experts: &[CompiledQwen4Expert],
    q4_expert_ids: &[usize],
) -> Result<FqeHeader, String> {
    let num_experts = experts.len() as u32;
    let num_q4 = q4_expert_ids.len() as u32;
    let h = hidden as usize;
    let inter = moe_inter as usize;

    if router_w.len() != (num_experts as usize) * h {
        return Err(format!(
            "router_w len {} != {} * {}",
            router_w.len(),
            num_experts,
            h
        ));
    }

    let (base2_stride, lsb1_stride, q4_stride) = FqeHeader::compute_strides(hidden, moe_inter);

    let router_off = align4096(FQE_HEADER_SIZE);
    let router_bytes = router_w.len() * 4;
    let base2_off = align4096(router_off + router_bytes);
    let lsb1_off = align4096(base2_off + (num_experts as usize) * (base2_stride as usize));
    let q4_map_off = align4096(lsb1_off + (num_experts as usize) * (lsb1_stride as usize));
    let q4_map_raw = ((num_experts as usize) + (num_q4 as usize)) * 4;
    let q4_off = align4096(q4_map_off + q4_map_raw);
    let total_bytes = q4_off + (num_q4 as usize) * (q4_stride as usize);

    let header = FqeHeader {
        layer_idx,
        num_experts,
        hidden,
        moe_inter,
        num_q4_experts: num_q4,
        top_k,
        wht_seed_in,
        wht_seed_out,
        router_off: router_off as u64,
        base2_off: base2_off as u64,
        base2_stride,
        lsb1_off: lsb1_off as u64,
        lsb1_stride,
        q4_map_off: q4_map_off as u64,
        q4_off: q4_off as u64,
        q4_stride,
        total_bytes: total_bytes as u64,
    };

    let mut slot_of_expert = vec![-1i32; num_experts as usize];
    let mut q4_ids_u32 = Vec::with_capacity(q4_expert_ids.len());
    for (slot, &eid) in q4_expert_ids.iter().enumerate() {
        if eid >= num_experts as usize {
            return Err(format!("q4 expert id {} >= {}", eid, num_experts));
        }
        if experts[eid].q4.is_none() {
            return Err(format!("expert {} selected for Q4 but not Q4-encoded", eid));
        }
        if slot_of_expert[eid] != -1 {
            return Err(format!("duplicate q4 expert id {}", eid));
        }
        slot_of_expert[eid] = slot as i32;
        q4_ids_u32.push(eid as u32);
    }

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {:?}: {e}", parent))?;
    }
    let tmp = atomic_tmp_path(path);
    {
        let f = File::create(&tmp).map_err(|e| format!("create {:?}: {e}", tmp))?;
        let mut w = BufWriter::with_capacity(16 * 1024 * 1024, f);

        // 1. Header + Router
        w.write_all(&header.to_bytes()).map_err(|e| e.to_string())?;
        write_zeros(&mut w, router_off - FQE_HEADER_SIZE)?;
        write_f32_slice(&mut w, router_w)?;
        write_zeros(&mut w, base2_off - (router_off + router_bytes))?;

        let hdr_bytes = header.hdr_bytes();
        let hdr_pad = hdr_bytes - inter * 16;
        let b2_vec = h / 4;
        let l1_vec = h / 8;
        let q4_vec = h / 2;

        // 2. Base-2b section (all experts)
        for exp in experts {
            write_f32_slice(&mut w, &exp.imp)?;
            write_f32_slice(&mut w, &exp.gate_sc2)?;
            write_f32_slice(&mut w, &exp.up_sc2)?;
            write_f32_slice(&mut w, &exp.dn_sc2)?;
            write_zeros(&mut w, hdr_pad)?;
            w.write_all(&exp.gate_base2).map_err(|e| e.to_string())?;
            for j in 0..inter {
                w.write_all(&exp.up_base2[j * b2_vec..(j + 1) * b2_vec])
                    .map_err(|e| e.to_string())?;
                w.write_all(&exp.dn_base2[j * b2_vec..(j + 1) * b2_vec])
                    .map_err(|e| e.to_string())?;
            }
            let written = hdr_bytes + inter * b2_vec + inter * 2 * b2_vec;
            write_zeros(&mut w, (base2_stride as usize) - written)?;
        }

        // 3. LSB-1b section (all experts)
        let pad_f32 = vec![0.0f32; inter];
        for exp in experts {
            write_f32_slice(&mut w, &exp.gate_sc3)?;
            write_f32_slice(&mut w, &exp.up_sc3)?;
            write_f32_slice(&mut w, &exp.dn_sc3)?;
            write_f32_slice(&mut w, &pad_f32)?;
            write_zeros(&mut w, hdr_pad)?;
            w.write_all(&exp.gate_lsb1).map_err(|e| e.to_string())?;
            for j in 0..inter {
                w.write_all(&exp.up_lsb1[j * l1_vec..(j + 1) * l1_vec])
                    .map_err(|e| e.to_string())?;
                w.write_all(&exp.dn_lsb1[j * l1_vec..(j + 1) * l1_vec])
                    .map_err(|e| e.to_string())?;
            }
            let written = hdr_bytes + inter * l1_vec + inter * 2 * l1_vec;
            write_zeros(&mut w, (lsb1_stride as usize) - written)?;
        }

        // 4. Q4 Slot Map
        write_i32_slice(&mut w, &slot_of_expert)?;
        write_u32_slice(&mut w, &q4_ids_u32)?;
        write_zeros(&mut w, q4_off - (q4_map_off + q4_map_raw))?;

        // 5. Q4 Hot Experts
        for &eid in q4_expert_ids {
            let exp = &experts[eid];
            let q4 = exp.q4.as_ref().unwrap();
            write_f32_slice(&mut w, &exp.imp)?;
            write_f32_slice(&mut w, &q4.gate_sc4)?;
            write_f32_slice(&mut w, &q4.up_sc4)?;
            write_f32_slice(&mut w, &q4.dn_sc4)?;
            write_zeros(&mut w, hdr_pad)?;
            w.write_all(&q4.gate_q4).map_err(|e| e.to_string())?;
            for j in 0..inter {
                w.write_all(&q4.up_q4[j * q4_vec..(j + 1) * q4_vec])
                    .map_err(|e| e.to_string())?;
                w.write_all(&q4.dn_q4[j * q4_vec..(j + 1) * q4_vec])
                    .map_err(|e| e.to_string())?;
            }
            let written = hdr_bytes + inter * q4_vec + inter * 2 * q4_vec;
            write_zeros(&mut w, (q4_stride as usize) - written)?;
        }

        w.flush().map_err(|e| e.to_string())?;
    }
    commit_tmp_file(&tmp, path)?;
    Ok(header)
}

/// Zero-copy memory-mapped `.fqe` (`FLCTQE01`) per-layer MoE reader.
pub struct FqeLayer {
    mmap: MmapFile,
    pub header: FqeHeader,
}

impl FqeLayer {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mmap = MmapFile::open(path)?;
        let bytes = mmap.as_slice();
        let header = FqeHeader::from_bytes(bytes)?;

        if bytes.len() < header.total_bytes as usize {
            return Err(format!(
                "truncated .fqe {:?}: {} < {}",
                path,
                bytes.len(),
                header.total_bytes
            ));
        }

        let ne = header.num_experts as usize;
        let h = header.hidden as usize;
        let nq4 = header.num_q4_experts as usize;

        let router_end = (header.router_off as usize) + ne * h * 4;
        let base2_end = (header.base2_off as usize) + ne * (header.base2_stride as usize);
        let lsb1_end = (header.lsb1_off as usize) + ne * (header.lsb1_stride as usize);
        let map_end = (header.q4_map_off as usize) + (ne + nq4) * 4;
        let q4_end = (header.q4_off as usize) + nq4 * (header.q4_stride as usize);
        if router_end > bytes.len()
            || base2_end > bytes.len()
            || lsb1_end > bytes.len()
            || map_end > bytes.len()
            || q4_end > bytes.len()
        {
            return Err(format!("corrupt/out-of-bounds .fqe section offsets in {:?}", path));
        }
        Ok(Self { mmap, header })
    }

    /// Router weights `[num_experts, hidden]` in exact `F32` (row `e` is `&w[e*H..(e+1)*H]`).
    #[inline]
    pub fn router_w(&self) -> &[f32] {
        let off = self.header.router_off as usize;
        let len = (self.header.num_experts as usize) * (self.header.hidden as usize);
        cast_f32_slice(&self.mmap.as_slice()[off..off + len * 4])
    }

    /// Contiguous raw Base-2b slice across all experts (`num_experts * base2_stride`).
    #[inline]
    pub fn base2_all(&self) -> &[u8] {
        let off = self.header.base2_off as usize;
        let len = (self.header.num_experts as usize) * (self.header.base2_stride as usize);
        &self.mmap.as_slice()[off..off + len]
    }

    /// Contiguous raw LSB-1b slice across all experts (`num_experts * lsb1_stride`).
    #[inline]
    pub fn lsb1_all(&self) -> &[u8] {
        let off = self.header.lsb1_off as usize;
        let len = (self.header.num_experts as usize) * (self.header.lsb1_stride as usize);
        &self.mmap.as_slice()[off..off + len]
    }

    /// Contiguous raw Q4 slice across all `num_q4_experts` hot experts (`num_q4_experts * q4_stride`).
    #[inline]
    pub fn q4_all(&self) -> &[u8] {
        let off = self.header.q4_off as usize;
        let len = (self.header.num_q4_experts as usize) * (self.header.q4_stride as usize);
        &self.mmap.as_slice()[off..off + len]
    }

    /// Mapping `expert_id -> q4_slot` (`-1` if not stored in Q4).
    #[inline]
    pub fn q4_slot_table(&self) -> &[i32] {
        let off = self.header.q4_map_off as usize;
        let ne = self.header.num_experts as usize;
        cast_i32_slice(&self.mmap.as_slice()[off..off + ne * 4])
    }

    /// Ordered list of expert IDs stored in Q4 slots `0..num_q4_experts`.
    #[inline]
    pub fn q4_expert_ids(&self) -> &[u32] {
        let ne = self.header.num_experts as usize;
        let nq4 = self.header.num_q4_experts as usize;
        let off = (self.header.q4_map_off as usize) + ne * 4;
        cast_u32_slice(&self.mmap.as_slice()[off..off + nq4 * 4])
    }

    #[inline]
    pub fn q4_slot_of_expert(&self, e: usize) -> Option<usize> {
        let slot = *self.q4_slot_table().get(e)?;
        if slot >= 0 && (slot as usize) < (self.header.num_q4_experts as usize) {
            Some(slot as usize)
        } else {
            None
        }
    }

    /// Raw 4096B-aligned `Base-2b` record bytes for expert `e` (`base2_stride` bytes).
    #[inline]
    pub fn expert_base2(&self, e: usize) -> &[u8] {
        assert!(e < self.header.num_experts as usize);
        let stride = self.header.base2_stride as usize;
        let off = (self.header.base2_off as usize) + e * stride;
        &self.mmap.as_slice()[off..off + stride]
    }

    /// Raw 4096B-aligned `LSB-1b` record bytes for expert `e` (`lsb1_stride` bytes).
    #[inline]
    pub fn expert_lsb1(&self, e: usize) -> &[u8] {
        assert!(e < self.header.num_experts as usize);
        let stride = self.header.lsb1_stride as usize;
        let off = (self.header.lsb1_off as usize) + e * stride;
        &self.mmap.as_slice()[off..off + stride]
    }

    /// Raw 4096B-aligned `Q4` record bytes for expert `e` if hot (`q4_stride` bytes), else `None`.
    #[inline]
    pub fn expert_q4(&self, e: usize) -> Option<&[u8]> {
        let slot = self.q4_slot_of_expert(e)?;
        let stride = self.header.q4_stride as usize;
        let off = (self.header.q4_off as usize) + slot * stride;
        Some(&self.mmap.as_slice()[off..off + stride])
    }

    #[inline]
    pub fn expert_base2_view(&self, e: usize) -> FqeBase2View<'_> {
        FqeBase2View {
            base: self.expert_base2(e),
            hidden: self.header.hidden as usize,
            inter: self.header.moe_inter as usize,
            hdr_bytes: self.header.hdr_bytes(),
        }
    }

    #[inline]
    pub fn expert_lsb1_view(&self, e: usize) -> FqeLsb1View<'_> {
        FqeLsb1View {
            base: self.expert_lsb1(e),
            hidden: self.header.hidden as usize,
            inter: self.header.moe_inter as usize,
            hdr_bytes: self.header.hdr_bytes(),
        }
    }

    #[inline]
    pub fn expert_q4_view(&self, e: usize) -> Option<FqeQ4View<'_>> {
        Some(FqeQ4View {
            base: self.expert_q4(e)?,
            hidden: self.header.hidden as usize,
            inter: self.header.moe_inter as usize,
            hdr_bytes: self.header.hdr_bytes(),
        })
    }

    /// Release RAM page-cache pages for the Q4 section and all VRAM-resident experts after upload,
    /// freeing ~8+ GB so the remaining cold Q3 experts stay 100% resident in DDR5 RAM.
    pub fn advise_dontneed_q4_and_vram(&self, in_vram: &[bool; QWEN4_NUM_EXPERTS]) {
        // Drop entire Q4 expert section (never touched on CPU after VRAM upload)
        let q4_off = self.header.q4_off as usize;
        let total = self.header.total_bytes as usize;
        if total > q4_off {
            self.mmap.advise_dontneed_range(q4_off, total - q4_off);
        }
        // Drop Base-2b + LSB-1b pages for experts already resident in VRAM
        let b2_off = self.header.base2_off as usize;
        let b2_stride = self.header.base2_stride as usize;
        let l1_off = self.header.lsb1_off as usize;
        let l1_stride = self.header.lsb1_stride as usize;
        let n = (self.header.num_experts as usize).min(QWEN4_NUM_EXPERTS);
        for (e, &resident) in in_vram.iter().enumerate().take(n) {
            if resident {
                self.mmap.advise_dontneed_range(b2_off + e * b2_stride, b2_stride);
                self.mmap.advise_dontneed_range(l1_off + e * l1_stride, l1_stride);
            }
        }
    }

    /// Queue async kernel readahead (`MADV_WILLNEED`) for all cold RAM Q3 experts (`!in_vram[e]`)
    /// so subsequent cold-RAM MoE steps hit 100% DDR5 RAM with zero major SSD page faults.
    pub fn advise_willneed_cold(&self, in_vram: &[bool; QWEN4_NUM_EXPERTS]) {
        let b2_off = self.header.base2_off as usize;
        let b2_stride = self.header.base2_stride as usize;
        let l1_off = self.header.lsb1_off as usize;
        let l1_stride = self.header.lsb1_stride as usize;
        let n = (self.header.num_experts as usize).min(QWEN4_NUM_EXPERTS);
        // Merge contiguous cold expert runs into single madvise syscalls for minimal overhead!
        let mut e = 0usize;
        while e < n {
            if in_vram[e] {
                e += 1;
                continue;
            }
            let start = e;
            while e < n && !in_vram[e] {
                e += 1;
            }
            let count = e - start;
            self.mmap
                .advise_willneed_range(b2_off + start * b2_stride, count * b2_stride);
            self.mmap
                .advise_willneed_range(l1_off + start * l1_stride, count * l1_stride);
        }
    }
}

#[derive(Clone, Copy)]
pub struct FqeBase2View<'a> {
    pub base: &'a [u8],
    pub hidden: usize,
    pub inter: usize,
    pub hdr_bytes: usize,
}

impl<'a> FqeBase2View<'a> {
    #[inline] pub fn imp(&self) -> &'a [f32] { cast_f32_slice(&self.base[0..self.inter * 4]) }
    #[inline] pub fn gate_sc2(&self) -> &'a [f32] { cast_f32_slice(&self.base[self.inter * 4..self.inter * 8]) }
    #[inline] pub fn up_sc2(&self) -> &'a [f32] { cast_f32_slice(&self.base[self.inter * 8..self.inter * 12]) }
    #[inline] pub fn dn_sc2(&self) -> &'a [f32] { cast_f32_slice(&self.base[self.inter * 12..self.inter * 16]) }

    #[inline]
    pub fn gate_base2(&self) -> &'a [u8] {
        let len = self.inter * (self.hidden / 4);
        &self.base[self.hdr_bytes..self.hdr_bytes + len]
    }

    /// Interleaved `(up_base2[j], dn_base2[j])` bundle (`1024 B = 1 << 10` for `H = 2048`).
    #[inline]
    pub fn neuron_base2(&self, j: usize) -> (&'a [u8], &'a [u8]) {
        let vec_b = self.hidden / 4;
        let off = self.hdr_bytes + self.inter * vec_b + j * (2 * vec_b);
        (&self.base[off..off + vec_b], &self.base[off + vec_b..off + 2 * vec_b])
    }
}

#[derive(Clone, Copy)]
pub struct FqeLsb1View<'a> {
    pub base: &'a [u8],
    pub hidden: usize,
    pub inter: usize,
    pub hdr_bytes: usize,
}

impl<'a> FqeLsb1View<'a> {
    #[inline] pub fn gate_sc3(&self) -> &'a [f32] { cast_f32_slice(&self.base[0..self.inter * 4]) }
    #[inline] pub fn up_sc3(&self) -> &'a [f32] { cast_f32_slice(&self.base[self.inter * 4..self.inter * 8]) }
    #[inline] pub fn dn_sc3(&self) -> &'a [f32] { cast_f32_slice(&self.base[self.inter * 8..self.inter * 12]) }

    #[inline]
    pub fn gate_lsb1(&self) -> &'a [u8] {
        let len = self.inter * (self.hidden / 8);
        &self.base[self.hdr_bytes..self.hdr_bytes + len]
    }

    /// Interleaved `(up_lsb1[j], dn_lsb1[j])` bundle (`512 B = 1 << 9` for `H = 2048`).
    #[inline]
    pub fn neuron_lsb1(&self, j: usize) -> (&'a [u8], &'a [u8]) {
        let vec_b = self.hidden / 8;
        let off = self.hdr_bytes + self.inter * vec_b + j * (2 * vec_b);
        (&self.base[off..off + vec_b], &self.base[off + vec_b..off + 2 * vec_b])
    }
}

#[derive(Clone, Copy)]
pub struct FqeQ4View<'a> {
    pub base: &'a [u8],
    pub hidden: usize,
    pub inter: usize,
    pub hdr_bytes: usize,
}

impl<'a> FqeQ4View<'a> {
    #[inline] pub fn imp(&self) -> &'a [f32] { cast_f32_slice(&self.base[0..self.inter * 4]) }
    #[inline] pub fn gate_sc4(&self) -> &'a [f32] { cast_f32_slice(&self.base[self.inter * 4..self.inter * 8]) }
    #[inline] pub fn up_sc4(&self) -> &'a [f32] { cast_f32_slice(&self.base[self.inter * 8..self.inter * 12]) }
    #[inline] pub fn dn_sc4(&self) -> &'a [f32] { cast_f32_slice(&self.base[self.inter * 12..self.inter * 16]) }

    #[inline]
    pub fn gate_q4(&self) -> &'a [u8] {
        let len = self.inter * (self.hidden / 2);
        &self.base[self.hdr_bytes..self.hdr_bytes + len]
    }

    /// Interleaved `(up_q4[j], dn_q4[j])` bundle (`2048 B = 1 << 11` for `H = 2048`).
    #[inline]
    pub fn neuron_q4(&self, j: usize) -> (&'a [u8], &'a [u8]) {
        let vec_b = self.hidden / 2;
        let off = self.hdr_bytes + self.inter * vec_b + j * (2 * vec_b);
        (&self.base[off..off + vec_b], &self.base[off + vec_b..off + 2 * vec_b])
    }
}

// ---------------------------------------------------------------------------
// IEEE-754 Binary16 Helpers & Group-32 (`Q4_G32` / `Q8_G32`) Encoders/Decoders
// ---------------------------------------------------------------------------

/// Convert `f32` to IEEE-754 binary16 (`u16`) with round-to-nearest-even for normals and subnormals.
/// Overflows clamp to max finite `65504.0` (`0x7BFF`) rather than `±Inf` so quantization scales stay finite.
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;

    if exp == 255 {
        return if mant != 0 {
            sign | 0x7E00
        } else {
            sign | 0x7BFF
        };
    }
    if exp == 0 {
        return sign;
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF;
    }

    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        // Subnormal binary16 (or rounding up into min normal 0x0400):
        // sig = 1.mant in 24 bits; shift in 14..=24 converts to units of 2^-24.
        let sig = mant | 0x0080_0000u32;
        let shift = (14 - new_exp) as u32;
        let q = sig >> shift;
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = sig & mask;
        let round_up = rem > half || (rem == half && (q & 1) != 0);
        return sign | ((q + round_up as u32) as u16);
    }

    // Normal binary16 with round-to-nearest-even on the bottom 13 mantissa bits.
    let round_bit = 0x0FFF + ((mant >> 13) & 1);
    let rounded = mant + round_bit;
    let mut h_exp = new_exp as u32;
    let mut h_mant = rounded >> 13;
    if h_mant >= 0x400 {
        h_mant = 0;
        h_exp += 1;
        if h_exp >= 31 {
            return sign | 0x7BFF;
        }
    }
    sign | ((h_exp as u16) << 10) | (h_mant as u16)
}

/// Exact IEEE-754 binary16 (`u16`) to `f32` conversion (normals, subnormals, `±0`, `±Inf`, `NaN`).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1F) as u32;
    let m = (h & 0x3FF) as u32;
    if e == 0 {
        if m == 0 {
            f32::from_bits(s << 31)
        } else {
            // Subnormal: (-1)^s * m * 2^-24
            let v = (m as f32) * f32::from_bits(0x3380_0000);
            if s != 0 { -v } else { v }
        }
    } else if e == 31 {
        if m == 0 {
            f32::from_bits((s << 31) | 0x7F80_0000)
        } else {
            f32::from_bits((s << 31) | 0x7FC0_0000 | (m << 13))
        }
    } else {
        f32::from_bits((s << 31) | ((e + 112) << 23) | (m << 13))
    }
}

/// Encode one row (`row.len() % 32 == 0`) into Group-32 4-bit (`Q4_G32`) layout:
/// - `packed_out`: `row.len() / 2` bytes; each 8 elements `[u0..u7]` (`u = q + 8`, `q ∈ [-8, 7]`)
///   pack into 4 bytes `[u0 | (u4 << 4), u1 | (u5 << 4), u2 | (u6 << 4), u3 | (u7 << 4)]`.
/// - `scales_out`: `row.len() / 32` IEEE-754 binary16 (`u16`) scales.
pub fn encode_row_q4_g32(row: &[f32], packed_out: &mut [u8], scales_out: &mut [u16]) {
    let k = row.len();
    assert_eq!(k % 32, 0, "Q4_G32 row len {k} not divisible by 32");
    assert_eq!(packed_out.len(), k / 2, "Q4_G32 packed_out len mismatch");
    assert_eq!(scales_out.len(), k / 32, "Q4_G32 scales_out len mismatch");

    let n_groups = k / 32;
    for g in 0..n_groups {
        let grp = &row[g * 32..(g + 1) * 32];
        let mut max_abs = 0.0f32;
        for &v in grp {
            max_abs = max_abs.max(v.abs());
        }
        if max_abs <= 1e-12 {
            scales_out[g] = 0;
            packed_out[g * 16..(g + 1) * 16].fill(0x88);
            continue;
        }
        let sc_h = f32_to_f16(max_abs / 7.0);
        let sc = f16_to_f32(sc_h);
        let inv_sc = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        scales_out[g] = sc_h;

        for u_idx in 0..4 {
            let base = u_idx * 8;
            let dst = g * 16 + u_idx * 4;
            let mut u = [0u8; 8];
            for j in 0..8 {
                let q = (grp[base + j] * inv_sc).round().clamp(-8.0, 7.0) as i8;
                u[j] = (q + 8) as u8;
            }
            packed_out[dst] = (u[0] & 0x0F) | ((u[4] & 0x0F) << 4);
            packed_out[dst + 1] = (u[1] & 0x0F) | ((u[5] & 0x0F) << 4);
            packed_out[dst + 2] = (u[2] & 0x0F) | ((u[6] & 0x0F) << 4);
            packed_out[dst + 3] = (u[3] & 0x0F) | ((u[7] & 0x0F) << 4);
        }
    }
}

/// Exact scalar reference decoder for [`encode_row_q4_g32`].
pub fn decode_row_q4_g32_ref(packed: &[u8], scales: &[u16], out: &mut [f32]) {
    let k = out.len();
    assert_eq!(k % 32, 0, "Q4_G32 out len {k} not divisible by 32");
    assert_eq!(packed.len(), k / 2, "Q4_G32 packed len mismatch");
    assert_eq!(scales.len(), k / 32, "Q4_G32 scales len mismatch");

    let n_groups = k / 32;
    for g in 0..n_groups {
        let sc = f16_to_f32(scales[g]);
        for u_idx in 0..4 {
            let base = g * 32 + u_idx * 8;
            let src = g * 16 + u_idx * 4;
            for j in 0..4 {
                let b = packed[src + j];
                let u_lo = (b & 0x0F) as i32;
                let u_hi = ((b >> 4) & 0x0F) as i32;
                out[base + j] = (u_lo - 8) as f32 * sc;
                out[base + 4 + j] = (u_hi - 8) as f32 * sc;
            }
        }
    }
}

/// Encode one row (`row.len() % 32 == 0`) into Group-32 8-bit (`Q8_G32`) layout:
/// - `packed_out`: `row.len()` bytes (signed `i8` bits in `[-127, 127]`).
/// - `scales_out`: `row.len() / 32` IEEE-754 binary16 (`u16`) scales.
pub fn encode_row_q8_g32(row: &[f32], packed_out: &mut [u8], scales_out: &mut [u16]) {
    let k = row.len();
    assert_eq!(k % 32, 0, "Q8_G32 row len {k} not divisible by 32");
    assert_eq!(packed_out.len(), k, "Q8_G32 packed_out len mismatch");
    assert_eq!(scales_out.len(), k / 32, "Q8_G32 scales_out len mismatch");

    let n_groups = k / 32;
    for g in 0..n_groups {
        let base = g * 32;
        let grp = &row[base..base + 32];
        let mut max_abs = 0.0f32;
        for &v in grp {
            max_abs = max_abs.max(v.abs());
        }
        if max_abs <= 1e-12 {
            scales_out[g] = 0;
            packed_out[base..base + 32].fill(0);
            continue;
        }
        let sc_h = f32_to_f16(max_abs / 127.0);
        let sc = f16_to_f32(sc_h);
        let inv_sc = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        scales_out[g] = sc_h;

        for idx in 0..32 {
            let q = (grp[idx] * inv_sc).round().clamp(-127.0, 127.0) as i8;
            packed_out[base + idx] = q as u8;
        }
    }
}

/// Exact scalar reference decoder for [`encode_row_q8_g32`].
pub fn decode_row_q8_g32_ref(packed: &[u8], scales: &[u16], out: &mut [f32]) {
    let k = out.len();
    assert_eq!(k % 32, 0, "Q8_G32 out len {k} not divisible by 32");
    assert_eq!(packed.len(), k, "Q8_G32 packed len mismatch");
    assert_eq!(scales.len(), k / 32, "Q8_G32 scales len mismatch");

    let n_groups = k / 32;
    for g in 0..n_groups {
        let sc = f16_to_f32(scales[g]);
        let base = g * 32;
        for idx in 0..32 {
            out[base + idx] = (packed[base + idx] as i8) as f32 * sc;
        }
    }
}

// ---------------------------------------------------------------------------
// `.fqbb` (`FLCTQB01`) Always-Active Backbone File Format
// ---------------------------------------------------------------------------

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FqbbDtype {
    F32 = 0,
    Q4Row = 1,
    U32 = 2,
    Q4G32 = 3,
    Q8G32 = 4,
}

impl FqbbDtype {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::Q4Row),
            2 => Ok(Self::U32),
            3 => Ok(Self::Q4G32),
            4 => Ok(Self::Q8G32),
            other => Err(format!("unknown FLCTQB01 dtype {other}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FqbbHeader {
    pub version: u32,
    pub num_tensors: u32,
    pub num_layers: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub shortlist_size: u32,
    pub toc_off: u64,
    pub data_off: u64,
    pub total_bytes: u64,
}

impl FqbbHeader {
    pub fn to_bytes(&self) -> [u8; FQBB_HEADER_SIZE] {
        let mut b = [0u8; FQBB_HEADER_SIZE];
        b[0..8].copy_from_slice(&MAGIC_FQBB);
        b[8..12].copy_from_slice(&self.version.to_le_bytes());
        b[12..16].copy_from_slice(&self.num_tensors.to_le_bytes());
        b[16..20].copy_from_slice(&self.num_layers.to_le_bytes());
        b[20..24].copy_from_slice(&self.hidden_size.to_le_bytes());
        b[24..28].copy_from_slice(&self.vocab_size.to_le_bytes());
        b[28..32].copy_from_slice(&self.shortlist_size.to_le_bytes());
        b[32..40].copy_from_slice(&self.toc_off.to_le_bytes());
        b[40..48].copy_from_slice(&self.data_off.to_le_bytes());
        b[48..56].copy_from_slice(&self.total_bytes.to_le_bytes());
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < FQBB_HEADER_SIZE {
            return Err("file too small for FLCTQB01 header".to_string());
        }
        if b[0..8] != MAGIC_FQBB {
            return Err(format!("bad FLCTQB01 magic: {:?}", &b[0..8]));
        }
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let version = u32_at(8);
        if version != FQBB_VERSION {
            return Err(format!("unsupported FLCTQB01 version {version}"));
        }
        Ok(Self {
            version,
            num_tensors: u32_at(12),
            num_layers: u32_at(16),
            hidden_size: u32_at(20),
            vocab_size: u32_at(24),
            shortlist_size: u32_at(28),
            toc_off: u64_at(32),
            data_off: u64_at(40),
            total_bytes: u64_at(48),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FqbbEntry {
    pub name: String,
    pub dtype: FqbbDtype,
    pub ndim: u32,
    /// Logical row-major shape: for 2D matrices, `shape = [rows, cols, 0, 0]`; for 1D, `[len, 0, 0, 0]`.
    pub shape: [u32; 4],
    pub data_off: u64,
    pub data_len: u64,
    pub scale_off: u64,
    pub scale_len: u64,
}

impl FqbbEntry {
    pub fn shape_vec(&self) -> Vec<usize> {
        self.shape[..self.ndim as usize]
            .iter()
            .map(|&d| d as usize)
            .collect()
    }

    pub fn numel(&self) -> usize {
        self.shape[..self.ndim as usize]
            .iter()
            .map(|&d| d as usize)
            .product()
    }

    pub fn to_bytes(&self) -> Result<[u8; FQBB_TOC_ENTRY_SIZE], String> {
        let nb = self.name.as_bytes();
        if nb.len() > 64 {
            return Err(format!("FLCTQB01 tensor name exceeds 64B: '{}'", self.name));
        }
        let mut b = [0u8; FQBB_TOC_ENTRY_SIZE];
        b[0..nb.len()].copy_from_slice(nb);
        b[64..68].copy_from_slice(&(self.dtype as u32).to_le_bytes());
        b[68..72].copy_from_slice(&self.ndim.to_le_bytes());
        for i in 0..4 {
            b[72 + i * 4..76 + i * 4].copy_from_slice(&self.shape[i].to_le_bytes());
        }
        b[88..96].copy_from_slice(&self.data_off.to_le_bytes());
        b[96..104].copy_from_slice(&self.data_len.to_le_bytes());
        b[104..112].copy_from_slice(&self.scale_off.to_le_bytes());
        b[112..120].copy_from_slice(&self.scale_len.to_le_bytes());
        Ok(b)
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < FQBB_TOC_ENTRY_SIZE {
            return Err("truncated FLCTQB01 TOC entry".to_string());
        }
        let name_end = b[0..64].iter().position(|&c| c == 0).unwrap_or(64);
        let name = std::str::from_utf8(&b[0..name_end])
            .map_err(|e| format!("bad FLCTQB01 tensor name utf8: {e}"))?
            .to_string();
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let dtype = FqbbDtype::from_u32(u32_at(64))?;
        let ndim = u32_at(68);
        if ndim == 0 || ndim > 4 {
            return Err(format!("invalid FLCTQB01 ndim {} for '{}'", ndim, name));
        }
        let mut shape = [0u32; 4];
        for i in 0..4 {
            shape[i] = u32_at(72 + i * 4);
        }
        Ok(Self {
            name,
            dtype,
            ndim,
            shape,
            data_off: u64_at(88),
            data_len: u64_at(96),
            scale_off: u64_at(104),
            scale_len: u64_at(112),
        })
    }
}

/// Zero-copy memory-mapped `.fqbb` (`FLCTQB01`) always-active backbone reader.
pub struct FqbbFile {
    mmap: MmapFile,
    pub header: FqbbHeader,
    entries: Vec<FqbbEntry>,
    by_name: HashMap<String, usize>,
}

impl FqbbFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mmap = MmapFile::open(path)?;
        let bytes = mmap.as_slice();
        let header = FqbbHeader::from_bytes(bytes)?;
        if bytes.len() < header.total_bytes as usize {
            return Err(format!(
                "truncated FLCTQB01 {:?}: {} < {}",
                path,
                bytes.len(),
                header.total_bytes
            ));
        }
        let toc_start = header.toc_off as usize;
        let n = header.num_tensors as usize;
        let toc_end = toc_start
            .checked_add(n * FQBB_TOC_ENTRY_SIZE)
            .ok_or_else(|| "FLCTQB01 TOC overflow".to_string())?;
        if toc_end > bytes.len() {
            return Err(format!("truncated FLCTQB01 TOC in {:?}", path));
        }

        let mut entries = Vec::with_capacity(n);
        let mut by_name = HashMap::with_capacity(n);
        for i in 0..n {
            let off = toc_start + i * FQBB_TOC_ENTRY_SIZE;
            let e = FqbbEntry::from_bytes(&bytes[off..off + FQBB_TOC_ENTRY_SIZE])?;
            let d_end = (e.data_off as usize)
                .checked_add(e.data_len as usize)
                .ok_or_else(|| "FLCTQB01 data_off overflow".to_string())?;
            if d_end > bytes.len() {
                return Err(format!("truncated FLCTQB01 tensor '{}'", e.name));
            }
            if e.scale_len > 0 {
                let s_end = (e.scale_off as usize)
                    .checked_add(e.scale_len as usize)
                    .ok_or_else(|| "FLCTQB01 scale_off overflow".to_string())?;
                if s_end > bytes.len() {
                    return Err(format!("truncated FLCTQB01 scales '{}'", e.name));
                }
            }
            by_name.insert(e.name.clone(), i);
            entries.push(e);
        }

        Ok(Self {
            mmap,
            header,
            entries,
            by_name,
        })
    }

    pub fn entry(&self, name: &str) -> Option<&FqbbEntry> {
        self.by_name.get(name).map(|&i| &self.entries[i])
    }

    pub fn entries(&self) -> &[FqbbEntry] {
        &self.entries
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    /// Release all page-cache pages for `.fqbb` after uploading the backbone to GPU VRAM (~2 GB freed).
    pub fn advise_dontneed(&self) {
        self.mmap.advise_dontneed();
    }

    /// Zero-copy `F32` tensor slice.
    pub fn get_f32(&self, name: &str) -> Result<&[f32], String> {
        let e = self
            .entry(name)
            .ok_or_else(|| format!("tensor not found in .fqbb: '{name}'"))?;
        if e.dtype != FqbbDtype::F32 {
            return Err(format!(
                "tensor '{}' in .fqbb has dtype {:?}, expected F32",
                name, e.dtype
            ));
        }
        let s = e.data_off as usize;
        let len = e.data_len as usize;
        Ok(cast_f32_slice(&self.mmap.as_slice()[s..s + len]))
    }

    /// Zero-copy `U32` tensor slice (e.g., `"short16k_ids"`).
    pub fn get_u32(&self, name: &str) -> Result<&[u32], String> {
        let e = self
            .entry(name)
            .ok_or_else(|| format!("tensor not found in .fqbb: '{name}'"))?;
        if e.dtype != FqbbDtype::U32 {
            return Err(format!(
                "tensor '{}' in .fqbb has dtype {:?}, expected U32",
                name, e.dtype
            ));
        }
        let s = e.data_off as usize;
        let len = e.data_len as usize;
        Ok(cast_u32_slice(&self.mmap.as_slice()[s..s + len]))
    }

    /// Convenience accessor for `"short16k_ids"`.
    pub fn short16k_ids(&self) -> Result<&[u32], String> {
        self.get_u32("short16k_ids")
    }

    /// Zero-copy per-row Zero-LUT `Q4` matrix slice: returns `(packed_u8, row_scales_f32, rows, cols)`.
    pub fn get_q4(&self, name: &str) -> Result<(&[u8], &[f32], usize, usize), String> {
        let e = self
            .entry(name)
            .ok_or_else(|| format!("tensor not found in .fqbb: '{name}'"))?;
        if e.dtype != FqbbDtype::Q4Row || e.ndim != 2 {
            return Err(format!(
                "tensor '{}' in .fqbb is {:?} ndim={}, expected 2D Q4Row",
                name, e.dtype, e.ndim
            ));
        }
        let rows = e.shape[0] as usize;
        let cols = e.shape[1] as usize;
        let ds = e.data_off as usize;
        let dl = e.data_len as usize;
        let ss = e.scale_off as usize;
        let sl = e.scale_len as usize;
        let packed = &self.mmap.as_slice()[ds..ds + dl];
        let scales = cast_f32_slice(&self.mmap.as_slice()[ss..ss + sl]);
        Ok((packed, scales, rows, cols))
    }

    /// Zero-copy Group-32 `Q4_G32` matrix slice: returns `(packed_u8, group_scales_f16, rows, cols)`.
    pub fn get_q4_g32(&self, name: &str) -> Result<(&[u8], &[u16], usize, usize), String> {
        let e = self
            .entry(name)
            .ok_or_else(|| format!("tensor not found in .fqbb: '{name}'"))?;
        if e.dtype != FqbbDtype::Q4G32 || e.ndim != 2 {
            return Err(format!(
                "tensor '{}' in .fqbb is {:?} ndim={}, expected 2D Q4G32",
                name, e.dtype, e.ndim
            ));
        }
        let rows = e.shape[0] as usize;
        let cols = e.shape[1] as usize;
        let ds = e.data_off as usize;
        let dl = e.data_len as usize;
        let ss = e.scale_off as usize;
        let sl = e.scale_len as usize;
        let packed = &self.mmap.as_slice()[ds..ds + dl];
        let scales = cast_u16_slice(&self.mmap.as_slice()[ss..ss + sl]);
        Ok((packed, scales, rows, cols))
    }

    /// Zero-copy Group-32 `Q8_G32` matrix slice: returns `(packed_i8_bits, group_scales_f16, rows, cols)`.
    pub fn get_q8_g32(&self, name: &str) -> Result<(&[u8], &[u16], usize, usize), String> {
        let e = self
            .entry(name)
            .ok_or_else(|| format!("tensor not found in .fqbb: '{name}'"))?;
        if e.dtype != FqbbDtype::Q8G32 || e.ndim != 2 {
            return Err(format!(
                "tensor '{}' in .fqbb is {:?} ndim={}, expected 2D Q8G32",
                name, e.dtype, e.ndim
            ));
        }
        let rows = e.shape[0] as usize;
        let cols = e.shape[1] as usize;
        let ds = e.data_off as usize;
        let dl = e.data_len as usize;
        let ss = e.scale_off as usize;
        let sl = e.scale_len as usize;
        let packed = &self.mmap.as_slice()[ds..ds + dl];
        let scales = cast_u16_slice(&self.mmap.as_slice()[ss..ss + sl]);
        Ok((packed, scales, rows, cols))
    }

    /// Decode an `F32`, `Q4Row`, `Q4G32`, or `Q8G32` tensor into an owned `Vec<f32>` along with its logical shape.
    pub fn decode_to_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let e = self
            .entry(name)
            .ok_or_else(|| format!("tensor not found in .fqbb: '{name}'"))?;
        let shape = e.shape_vec();
        match e.dtype {
            FqbbDtype::F32 => Ok((shape, self.get_f32(name)?.to_vec())),
            FqbbDtype::Q4Row => {
                let (packed, scales, rows, cols) = self.get_q4(name)?;
                let row_b = cols / 2;
                let mut out = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    decode_row_q4_ref(
                        &packed[r * row_b..(r + 1) * row_b],
                        scales[r],
                        &mut out[r * cols..(r + 1) * cols],
                    );
                }
                Ok((shape, out))
            }
            FqbbDtype::Q4G32 => {
                let (packed, scales, rows, cols) = self.get_q4_g32(name)?;
                let row_b = cols / 2;
                let row_g = cols / 32;
                let mut out = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    decode_row_q4_g32_ref(
                        &packed[r * row_b..(r + 1) * row_b],
                        &scales[r * row_g..(r + 1) * row_g],
                        &mut out[r * cols..(r + 1) * cols],
                    );
                }
                Ok((shape, out))
            }
            FqbbDtype::Q8G32 => {
                let (packed, scales, rows, cols) = self.get_q8_g32(name)?;
                let row_g = cols / 32;
                let mut out = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    decode_row_q8_g32_ref(
                        &packed[r * cols..(r + 1) * cols],
                        &scales[r * row_g..(r + 1) * row_g],
                        &mut out[r * cols..(r + 1) * cols],
                    );
                }
                Ok((shape, out))
            }
            FqbbDtype::U32 => Err(format!("cannot decode U32 tensor '{}' as f32", name)),
        }
    }
}

// ---------------------------------------------------------------------------
// Backbone Tensor Classification & Shortlist Selection
// ---------------------------------------------------------------------------

/// Decide whether a GGUF tensor belongs in `.fqbb` (`Some(dtype)`) or is skipped (`None`).
///
/// - Routed MoE experts (`*.ffn_{gate,up,down}_exps.weight`) live in `.fqe`.
/// - `per_layer_token_embd.weight` (20.5B Engram table) stays zero-copy in GGUF.
/// - Vision tower tensors (`v.*`, `mm.*`) are skipped.
pub fn classify_fqbb_tensor(
    name: &str,
    gguf_dims: &[usize],
    include_token_embd: bool,
) -> Option<FqbbDtype> {
    if name == "per_layer_token_embd.weight"
        || name.starts_with("v.")
        || name.starts_with("mm.")
        || name.ends_with(".ffn_gate_exps.weight")
        || name.ends_with(".ffn_up_exps.weight")
        || name.ends_with(".ffn_down_exps.weight")
    {
        return None;
    }
    if name == "token_embd.weight" && !include_token_embd {
        return None;
    }

    // All 1D tensors stay exact F32.
    if gguf_dims.len() != 2 {
        return Some(FqbbDtype::F32);
    }

    // Strip optional `blk.{l}.` prefix to match by canonical suffix.
    let suffix = if let Some(rest) = name.strip_prefix("blk.") {
        match rest.find('.') {
            Some(dot) => &rest[dot + 1..],
            None => name,
        }
    } else {
        name
    };

    // Sensitive 2D tensors kept in exact F32.
    if suffix.contains("norm")
        || suffix.contains("bias")
        || suffix.contains("conv1d")
        || suffix.starts_with("indexer.")
        || suffix.starts_with("ple_")
        || suffix == "ssm_a"
        || suffix == "ssm_beta_alpha.weight"
        || suffix == "ffn_gate_inp.weight"
        || suffix == "ffn_gate_inp_shexp.weight"
    {
        return Some(FqbbDtype::F32);
    }

    let cols = gguf_dims[0];
    if cols % 32 == 0 {
        let is_q8_g32 = matches!(
            suffix,
            "ssm_out.weight"
                | "attn_output.weight"
                | "attn_k.weight"
                | "attn_v.weight"
                | "ffn_gate_shexp.weight"
                | "ffn_up_shexp.weight"
                | "ffn_down_shexp.weight"
        );
        if is_q8_g32 {
            return Some(FqbbDtype::Q8G32);
        }

        let is_q4_g32 = matches!(
            suffix,
            "attn_qkv_gate.weight"
                | "attn_q.weight"
                | "hc_attn_down_inject.weight"
                | "hc_ffn_down_inject.weight"
                | "hc_attn_up.weight"
                | "hc_ffn_up.weight"
                | "nextn.eh_proj.weight"
                | "nextn.hc_head_down.weight"
                | "nextn.hc_head_up.weight"
                | "output_hc_down.weight"
                | "output_hc_up.weight"
                | "output.weight"
                | "token_embd.weight"
        );
        if is_q4_g32 {
            return Some(FqbbDtype::Q4G32);
        }
    }

    Some(FqbbDtype::F32)
}

/// Build the sorted `[k]` token ID shortlist for `output_short16k.weight` (`k = vocab_size.min(shortlist_k)`).
///
/// Guarantees:
///   1. All special/control tokens (`tokenizer.ggml.token_type != 1`, plus `eos`/`bos`/`pad` IDs)
///      are ALWAYS included so stop/control tokens (`<|im_end|>`, `<think>`, `<tool_call>`, etc.)
///      are never dropped by the shortlist.
///   2. Remaining slots are filled with the lowest BPE IDs `0, 1, 2, ...` (highest-frequency bytes
///      and top BPE merges in Qwen's GPT-2 BPE vocabulary).
///   3. Returned IDs are strictly increasing, unique, and all `< vocab_size`.
pub fn build_short16k_ids(gguf: &SplitGguf, vocab_size: usize, shortlist_k: usize) -> Vec<u32> {
    let k = vocab_size.min(shortlist_k);
    let mut set = BTreeSet::<u32>::new();

    for key in [
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.padding_token_id",
        "qwen4exp.ple.eos_token_id",
        "qwen4exp.ple.image_token_id",
    ] {
        if let Some(id) = gguf.kv(key).and_then(|v| v.as_u32()) {
            if (id as usize) < vocab_size && set.len() < k {
                set.insert(id);
            }
        }
    }

    if let Some(ttypes) = gguf
        .kv("tokenizer.ggml.token_type")
        .and_then(|v| v.as_i32_slice())
    {
        for (idx, &tt) in ttypes.iter().enumerate() {
            if idx >= vocab_size || set.len() >= k {
                break;
            }
            if tt != 1 {
                set.insert(idx as u32);
            }
        }
    }

    for id in 0..vocab_size {
        if set.len() >= k {
            break;
        }
        set.insert(id as u32);
    }

    set.into_iter().collect()
}

// ---------------------------------------------------------------------------
// Streaming `.fqbb` Compiler (< 100 MB Peak RAM!)
// ---------------------------------------------------------------------------

enum PlanSource {
    GgufF32 { gguf_name: String },
    GgufQ4Row { gguf_name: String, capture_shortlist: bool },
    GgufQ4G32 { gguf_name: String, capture_shortlist: bool },
    GgufQ8G32 { gguf_name: String },
    ShortlistQ4Row,
    ShortlistQ4G32,
    ShortlistIds,
}

struct PlannedTensor {
    entry: FqbbEntry,
    source: PlanSource,
}

/// Stream-encode a 2D GGUF tensor into Group-32 (`Q4_G32` or `Q8_G32`) in 1024-row chunks across
/// `threads`, optionally capturing sorted `short_ids` rows bit-for-bit on the fly.
fn stream_encode_gguf_g32(
    gguf: &SplitGguf,
    gguf_name: &str,
    w: &mut BufWriter<File>,
    written: &mut usize,
    scale_off: usize,
    dst_row_bytes: usize,
    threads: usize,
    encode_row: fn(&[f32], &mut [u8], &mut [u16]),
    mut shortlist: Option<(&[u32], &mut Vec<u8>, &mut Vec<u16>)>,
) -> Result<(), String> {
    let (info, raw) = gguf.tensor_bytes(gguf_name)?;
    let cols = info.dims[0];
    let rows = info.dims[1];
    let n_groups = cols / 32;
    let src_row_bytes = info.ggml_type.row_bytes(cols)?;

    if let Some((short_ids, short_packed, short_scales)) = shortlist.as_mut() {
        **short_packed = vec![0u8; short_ids.len() * dst_row_bytes];
        **short_scales = vec![0u16; short_ids.len() * n_groups];
    }

    const CHUNK_ROWS: usize = 1024;
    let mut all_scales = vec![0u16; rows * n_groups];
    let mut chunk_packed = vec![0u8; CHUNK_ROWS.min(rows) * dst_row_bytes];
    let mut short_cursor = 0usize;

    let mut r0 = 0usize;
    while r0 < rows {
        let r1 = (r0 + CHUNK_ROWS).min(rows);
        let cnt = r1 - r0;
        let packed_slice = &mut chunk_packed[..cnt * dst_row_bytes];
        let scale_slice = &mut all_scales[r0 * n_groups..r1 * n_groups];

        if threads <= 1 || cnt < 64 {
            let mut row_f32 = vec![0.0f32; cols];
            for lr in 0..cnt {
                let gr = r0 + lr;
                let src = &raw[gr * src_row_bytes..(gr + 1) * src_row_bytes];
                dequant_row(info.ggml_type, src, cols, &mut row_f32)?;
                encode_row(
                    &row_f32,
                    &mut packed_slice[lr * dst_row_bytes..(lr + 1) * dst_row_bytes],
                    &mut scale_slice[lr * n_groups..(lr + 1) * n_groups],
                );
            }
        } else {
            let use_t = threads.min(cnt);
            let per_t = (cnt + use_t - 1) / use_t;
            let err_slot: Mutex<Option<String>> = Mutex::new(None);
            thread::scope(|s| {
                let mut p_rem = packed_slice;
                let mut sc_rem = scale_slice;
                let mut start_lr = 0usize;
                while start_lr < cnt {
                    let take = per_t.min(cnt - start_lr);
                    let (p_part, p_rest) = p_rem.split_at_mut(take * dst_row_bytes);
                    let (sc_part, sc_rest) = sc_rem.split_at_mut(take * n_groups);
                    p_rem = p_rest;
                    sc_rem = sc_rest;
                    let base_r = r0 + start_lr;
                    let gtype = info.ggml_type;
                    let err_ref = &err_slot;
                    s.spawn(move || {
                        let mut row_f32 = vec![0.0f32; cols];
                        for i in 0..take {
                            let gr = base_r + i;
                            let src = &raw[gr * src_row_bytes..(gr + 1) * src_row_bytes];
                            if let Err(e) = dequant_row(gtype, src, cols, &mut row_f32) {
                                let mut g = err_ref.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                return;
                            }
                            encode_row(
                                &row_f32,
                                &mut p_part[i * dst_row_bytes..(i + 1) * dst_row_bytes],
                                &mut sc_part[i * n_groups..(i + 1) * n_groups],
                            );
                        }
                    });
                    start_lr += take;
                }
            });
            if let Some(e) = err_slot.into_inner().unwrap() {
                return Err(e);
            }
        }

        if let Some((short_ids, short_packed, short_scales)) = shortlist.as_mut() {
            while short_cursor < short_ids.len() {
                let tid = short_ids[short_cursor] as usize;
                if tid >= r1 {
                    break;
                }
                let lr = tid - r0;
                short_packed[short_cursor * dst_row_bytes..(short_cursor + 1) * dst_row_bytes]
                    .copy_from_slice(&chunk_packed[lr * dst_row_bytes..(lr + 1) * dst_row_bytes]);
                short_scales[short_cursor * n_groups..(short_cursor + 1) * n_groups]
                    .copy_from_slice(&all_scales[tid * n_groups..(tid + 1) * n_groups]);
                short_cursor += 1;
            }
        }

        w.write_all(&chunk_packed[..cnt * dst_row_bytes])
            .map_err(|e| e.to_string())?;
        *written += cnt * dst_row_bytes;
        r0 = r1;
    }

    if let Some((short_ids, _, _)) = shortlist {
        if short_cursor != short_ids.len() {
            return Err(format!(
                "shortlist capture incomplete: {} != {}",
                short_cursor,
                short_ids.len()
            ));
        }
    }

    write_zeros(w, scale_off - *written)?;
    write_u16_slice(w, &all_scales)?;
    *written = scale_off + all_scales.len() * 2;
    Ok(())
}

/// Stream-compile all always-active Qwen4 backbone tensors (plus `output_short16k.weight` and
/// `short16k_ids`) from an open [`SplitGguf`] directly into an atomic `.fqbb` (`FLCTQB01`) file.
///
/// Peak RAM stays well below `100 MB` even when encoding `output.weight` and `token_embd.weight`
/// (`248,320 × 2048` each) by streaming in `1024`-row chunks across `n_threads` worker threads!
pub fn compile_qwen4_backbone(
    gguf: &SplitGguf,
    out_path: &Path,
    include_token_embd: bool,
    shortlist_k: usize,
    n_threads: usize,
) -> Result<(FqbbHeader, usize, usize), String> {
    let threads = n_threads.max(1);
    let mut tensor_names = gguf.tensor_names();
    tensor_names.sort_unstable();

    let mut raw_plan: Vec<(String, FqbbDtype, Vec<usize>, PlanSource)> = Vec::new();
    let mut has_output = false;
    let mut output_rows = 0usize;
    let mut output_cols = 0usize;
    let mut output_dtype = FqbbDtype::Q4G32;
    let mut max_layer_plus1 = 0u32;

    for name in tensor_names {
        let info = gguf.tensor_info(name).unwrap();
        if let Some(rest) = name.strip_prefix("blk.") {
            if let Some(dot) = rest.find('.') {
                if let Ok(l) = rest[..dot].parse::<u32>() {
                    max_layer_plus1 = max_layer_plus1.max(l + 1);
                }
            }
        }
        let Some(dtype) = classify_fqbb_tensor(name, &info.dims, include_token_embd) else {
            continue;
        };
        match dtype {
            FqbbDtype::F32 => {
                // Convert 2D GGUF (cols, rows) -> logical row-major [rows, cols]; 1D stays [n].
                let shape = if info.dims.len() == 2 {
                    vec![info.dims[1], info.dims[0]]
                } else {
                    info.dims.clone()
                };
                raw_plan.push((
                    name.to_string(),
                    FqbbDtype::F32,
                    shape,
                    PlanSource::GgufF32 {
                        gguf_name: name.to_string(),
                    },
                ));
            }
            FqbbDtype::Q4Row => {
                let cols = info.dims[0];
                let rows = info.dims[1];
                let is_output = name == "output.weight";
                if is_output {
                    has_output = true;
                    output_rows = rows;
                    output_cols = cols;
                    output_dtype = FqbbDtype::Q4Row;
                }
                raw_plan.push((
                    name.to_string(),
                    FqbbDtype::Q4Row,
                    vec![rows, cols],
                    PlanSource::GgufQ4Row {
                        gguf_name: name.to_string(),
                        capture_shortlist: is_output && shortlist_k > 0,
                    },
                ));
            }
            FqbbDtype::Q4G32 => {
                let cols = info.dims[0];
                let rows = info.dims[1];
                let is_output = name == "output.weight";
                if is_output {
                    has_output = true;
                    output_rows = rows;
                    output_cols = cols;
                    output_dtype = FqbbDtype::Q4G32;
                }
                raw_plan.push((
                    name.to_string(),
                    FqbbDtype::Q4G32,
                    vec![rows, cols],
                    PlanSource::GgufQ4G32 {
                        gguf_name: name.to_string(),
                        capture_shortlist: is_output && shortlist_k > 0,
                    },
                ));
            }
            FqbbDtype::Q8G32 => {
                let cols = info.dims[0];
                let rows = info.dims[1];
                raw_plan.push((
                    name.to_string(),
                    FqbbDtype::Q8G32,
                    vec![rows, cols],
                    PlanSource::GgufQ8G32 {
                        gguf_name: name.to_string(),
                    },
                ));
            }
            FqbbDtype::U32 => {}
        }
    }

    let short_ids: Vec<u32> = if has_output && shortlist_k > 0 {
        build_short16k_ids(gguf, output_rows, shortlist_k)
    } else {
        Vec::new()
    };

    if !short_ids.is_empty() {
        let (sl_dtype, sl_source) = match output_dtype {
            FqbbDtype::Q4Row => (FqbbDtype::Q4Row, PlanSource::ShortlistQ4Row),
            _ => (FqbbDtype::Q4G32, PlanSource::ShortlistQ4G32),
        };
        raw_plan.push((
            "output_short16k.weight".to_string(),
            sl_dtype,
            vec![short_ids.len(), output_cols],
            sl_source,
        ));
        raw_plan.push((
            "short16k_ids".to_string(),
            FqbbDtype::U32,
            vec![short_ids.len()],
            PlanSource::ShortlistIds,
        ));
    }

    // Compute exact deterministic layout & TOC upfront before streaming a single weight!
    let toc_off = FQBB_HEADER_SIZE;
    let toc_bytes = raw_plan.len() * FQBB_TOC_ENTRY_SIZE;
    let data_off = align4096(toc_off + toc_bytes);

    let mut cur = data_off;
    let mut planned = Vec::with_capacity(raw_plan.len());
    let mut n_q4_tensors = 0usize;
    let mut n_f32_tensors = 0usize;

    for (name, dtype, shape_vec, source) in raw_plan {
        if shape_vec.is_empty() || shape_vec.len() > 4 {
            return Err(format!("unsupported shape {:?} for '{}'", shape_vec, name));
        }
        let mut shape = [0u32; 4];
        for (i, &d) in shape_vec.iter().enumerate() {
            shape[i] = u32::try_from(d)
                .map_err(|_| format!("dim overflow {} for '{}'", d, name))?;
        }
        let (data_len, scale_len) = match dtype {
            FqbbDtype::F32 => {
                n_f32_tensors += 1;
                let numel: usize = shape_vec.iter().product();
                (numel * 4, 0usize)
            }
            FqbbDtype::U32 => {
                let numel: usize = shape_vec.iter().product();
                (numel * 4, 0usize)
            }
            FqbbDtype::Q4Row => {
                n_q4_tensors += 1;
                let rows = shape_vec[0];
                let cols = shape_vec[1];
                (rows * (cols / 2), rows * 4)
            }
            FqbbDtype::Q4G32 => {
                n_q4_tensors += 1;
                let rows = shape_vec[0];
                let cols = shape_vec[1];
                (rows * (cols / 2), rows * (cols / 32) * 2)
            }
            FqbbDtype::Q8G32 => {
                n_q4_tensors += 1;
                let rows = shape_vec[0];
                let cols = shape_vec[1];
                (rows * cols, rows * (cols / 32) * 2)
            }
        };

        let d_off = align64(cur);
        cur = d_off + data_len;
        let s_off = if scale_len > 0 {
            let so = align64(cur);
            cur = so + scale_len;
            so
        } else {
            0
        };

        planned.push(PlannedTensor {
            entry: FqbbEntry {
                name,
                dtype,
                ndim: shape_vec.len() as u32,
                shape,
                data_off: d_off as u64,
                data_len: data_len as u64,
                scale_off: s_off as u64,
                scale_len: scale_len as u64,
            },
            source,
        });
    }

    let total_bytes = align4096(cur);
    let hidden_size = gguf
        .kv("qwen4exp.embedding_length")
        .and_then(|v| v.as_u32())
        .unwrap_or(if output_cols > 0 {
            output_cols as u32
        } else {
            QWEN4_HIDDEN as u32
        });
    let num_layers = gguf
        .kv("qwen4exp.block_count")
        .and_then(|v| v.as_u32())
        .unwrap_or(max_layer_plus1);

    let header = FqbbHeader {
        version: FQBB_VERSION,
        num_tensors: planned.len() as u32,
        num_layers,
        hidden_size,
        vocab_size: output_rows as u32,
        shortlist_size: short_ids.len() as u32,
        toc_off: toc_off as u64,
        data_off: data_off as u64,
        total_bytes: total_bytes as u64,
    };

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {:?}: {e}", parent))?;
    }
    let tmp = atomic_tmp_path(out_path);

    // Pre-allocate shortlist capture buffers (~18.9 MB for 16384 x 2048 Q4_G32!)
    let mut short_packed: Vec<u8> = Vec::new();
    let mut short_scales_f32: Vec<f32> = Vec::new();
    let mut short_scales_u16: Vec<u16> = Vec::new();

    {
        let f = File::create(&tmp).map_err(|e| format!("create {:?}: {e}", tmp))?;
        let mut w = BufWriter::with_capacity(8 * 1024 * 1024, f);

        w.write_all(&header.to_bytes()).map_err(|e| e.to_string())?;
        for pt in &planned {
            w.write_all(&pt.entry.to_bytes()?)
                .map_err(|e| e.to_string())?;
        }
        let mut written = toc_off + toc_bytes;
        write_zeros(&mut w, data_off - written)?;
        written = data_off;

        for pt in &planned {
            let doff = pt.entry.data_off as usize;
            write_zeros(&mut w, doff - written)?;
            written = doff;

            match &pt.source {
                PlanSource::GgufF32 { gguf_name } => {
                    let (_, data) = gguf.load_tensor_f32(gguf_name)?;
                    debug_assert_eq!(data.len() * 4, pt.entry.data_len as usize);
                    write_f32_slice(&mut w, &data)?;
                    written += data.len() * 4;
                }
                PlanSource::GgufQ4Row {
                    gguf_name,
                    capture_shortlist,
                } => {
                    let (info, raw) = gguf.tensor_bytes(gguf_name)?;
                    let cols = info.dims[0];
                    let rows = info.dims[1];
                    let src_row_bytes = info.ggml_type.row_bytes(cols)?;
                    let dst_row_bytes = cols / 2;

                    if *capture_shortlist && !short_ids.is_empty() {
                        short_packed = vec![0u8; short_ids.len() * dst_row_bytes];
                        short_scales_f32 = vec![0.0f32; short_ids.len()];
                    }

                    // Stream in 1024-row chunks: peak chunk buffer = ~1–4 MB regardless of vocab size!
                    const CHUNK_ROWS: usize = 1024;
                    let mut all_scales = vec![0.0f32; rows];
                    let mut chunk_packed = vec![0u8; CHUNK_ROWS.min(rows) * dst_row_bytes];
                    let mut short_cursor = 0usize;

                    let mut r0 = 0usize;
                    while r0 < rows {
                        let r1 = (r0 + CHUNK_ROWS).min(rows);
                        let cnt = r1 - r0;
                        let packed_slice = &mut chunk_packed[..cnt * dst_row_bytes];
                        let scale_slice = &mut all_scales[r0..r1];

                        if threads <= 1 || cnt < 64 {
                            let mut row_f32 = vec![0.0f32; cols];
                            for lr in 0..cnt {
                                let gr = r0 + lr;
                                let src = &raw[gr * src_row_bytes..(gr + 1) * src_row_bytes];
                                dequant_row(info.ggml_type, src, cols, &mut row_f32)?;
                                scale_slice[lr] = encode_row_q4(
                                    &row_f32,
                                    &mut packed_slice[lr * dst_row_bytes..(lr + 1) * dst_row_bytes],
                                );
                            }
                        } else {
                            let use_t = threads.min(cnt);
                            let per_t = (cnt + use_t - 1) / use_t;
                            let err_slot: Mutex<Option<String>> = Mutex::new(None);
                            thread::scope(|s| {
                                let mut p_rem = packed_slice;
                                let mut sc_rem = scale_slice;
                                let mut start_lr = 0usize;
                                while start_lr < cnt {
                                    let take = per_t.min(cnt - start_lr);
                                    let (p_part, p_rest) = p_rem.split_at_mut(take * dst_row_bytes);
                                    let (sc_part, sc_rest) = sc_rem.split_at_mut(take);
                                    p_rem = p_rest;
                                    sc_rem = sc_rest;
                                    let base_r = r0 + start_lr;
                                    let gtype = info.ggml_type;
                                    let err_ref = &err_slot;
                                    s.spawn(move || {
                                        let mut row_f32 = vec![0.0f32; cols];
                                        for i in 0..take {
                                            let gr = base_r + i;
                                            let src =
                                                &raw[gr * src_row_bytes..(gr + 1) * src_row_bytes];
                                            if let Err(e) = dequant_row(gtype, src, cols, &mut row_f32) {
                                                let mut g = err_ref.lock().unwrap();
                                                if g.is_none() {
                                                    *g = Some(e);
                                                }
                                                return;
                                            }
                                            sc_part[i] = encode_row_q4(
                                                &row_f32,
                                                &mut p_part[i * dst_row_bytes..(i + 1) * dst_row_bytes],
                                            );
                                        }
                                    });
                                    start_lr += take;
                                }
                            });
                            if let Some(e) = err_slot.into_inner().unwrap() {
                                return Err(e);
                            }
                        }

                        // Capture shortlist rows directly from already-encoded Q4 chunk!
                        if *capture_shortlist && !short_ids.is_empty() {
                            while short_cursor < short_ids.len() {
                                let tid = short_ids[short_cursor] as usize;
                                if tid >= r1 {
                                    break;
                                }
                                let lr = tid - r0;
                                short_packed
                                    [short_cursor * dst_row_bytes..(short_cursor + 1) * dst_row_bytes]
                                    .copy_from_slice(
                                        &chunk_packed[lr * dst_row_bytes..(lr + 1) * dst_row_bytes],
                                    );
                                short_scales_f32[short_cursor] = all_scales[tid];
                                short_cursor += 1;
                            }
                        }

                        w.write_all(&chunk_packed[..cnt * dst_row_bytes])
                            .map_err(|e| e.to_string())?;
                        written += cnt * dst_row_bytes;
                        r0 = r1;
                    }
                    if *capture_shortlist && !short_ids.is_empty() {
                        if short_cursor != short_ids.len() {
                            return Err(format!(
                                "shortlist capture incomplete: {} != {}",
                                short_cursor,
                                short_ids.len()
                            ));
                        }
                    }

                    let soff = pt.entry.scale_off as usize;
                    write_zeros(&mut w, soff - written)?;
                    write_f32_slice(&mut w, &all_scales)?;
                    written = soff + all_scales.len() * 4;
                }
                PlanSource::GgufQ4G32 {
                    gguf_name,
                    capture_shortlist,
                } => {
                    let cols = pt.entry.shape[1] as usize;
                    let shortlist = if *capture_shortlist && !short_ids.is_empty() {
                        Some((&short_ids[..], &mut short_packed, &mut short_scales_u16))
                    } else {
                        None
                    };
                    stream_encode_gguf_g32(
                        gguf,
                        gguf_name,
                        &mut w,
                        &mut written,
                        pt.entry.scale_off as usize,
                        cols / 2,
                        threads,
                        encode_row_q4_g32,
                        shortlist,
                    )?;
                }
                PlanSource::GgufQ8G32 { gguf_name } => {
                    let cols = pt.entry.shape[1] as usize;
                    stream_encode_gguf_g32(
                        gguf,
                        gguf_name,
                        &mut w,
                        &mut written,
                        pt.entry.scale_off as usize,
                        cols,
                        threads,
                        encode_row_q8_g32,
                        None,
                    )?;
                }
                PlanSource::ShortlistQ4Row => {
                    w.write_all(&short_packed).map_err(|e| e.to_string())?;
                    written += short_packed.len();
                    let soff = pt.entry.scale_off as usize;
                    write_zeros(&mut w, soff - written)?;
                    write_f32_slice(&mut w, &short_scales_f32)?;
                    written = soff + short_scales_f32.len() * 4;
                    short_packed.clear();
                    short_packed.shrink_to_fit();
                    short_scales_f32.clear();
                    short_scales_f32.shrink_to_fit();
                }
                PlanSource::ShortlistQ4G32 => {
                    w.write_all(&short_packed).map_err(|e| e.to_string())?;
                    written += short_packed.len();
                    let soff = pt.entry.scale_off as usize;
                    write_zeros(&mut w, soff - written)?;
                    write_u16_slice(&mut w, &short_scales_u16)?;
                    written = soff + short_scales_u16.len() * 2;
                    short_packed.clear();
                    short_packed.shrink_to_fit();
                    short_scales_u16.clear();
                    short_scales_u16.shrink_to_fit();
                }
                PlanSource::ShortlistIds => {
                    write_u32_slice(&mut w, &short_ids)?;
                    written += short_ids.len() * 4;
                }
            }
        }

        write_zeros(&mut w, total_bytes - written)?;
        w.flush().map_err(|e| e.to_string())?;
    }

    commit_tmp_file(&tmp, out_path)?;
    Ok((header, n_q4_tensors, n_f32_tensors))
}

// ---------------------------------------------------------------------------
// Single-Layer & Full-Model Multi-Threaded Qwen4 Compiler
// ---------------------------------------------------------------------------

/// Compile ONE MoE layer `layer` from an open [`SplitGguf`] into `out_path` (`qwen4_layer_{l}.fqe`).
pub fn compile_qwen4_layer(
    gguf: &SplitGguf,
    layer: usize,
    out_path: &Path,
    n_q4_experts: usize,
    hotmap_ids: Option<&[usize]>,
    n_threads: usize,
) -> Result<FqeHeader, String> {
    let router_name = format!("blk.{layer}.ffn_gate_inp.weight");
    let gate_name = format!("blk.{layer}.ffn_gate_exps.weight");
    let up_name = format!("blk.{layer}.ffn_up_exps.weight");
    let down_name = format!("blk.{layer}.ffn_down_exps.weight");

    let (r_dims, router_w) = gguf.load_tensor_f32(&router_name)?;
    if r_dims.len() != 2 {
        return Err(format!("expected 2D router '{}', got {:?}", router_name, r_dims));
    }
    let hidden = r_dims[0];
    let num_experts = r_dims[1];

    let g_info = gguf
        .tensor_info(&gate_name)
        .ok_or_else(|| format!("missing tensor '{gate_name}'"))?;
    if g_info.dims.len() != 3 || g_info.dims[0] != hidden || g_info.dims[2] != num_experts {
        return Err(format!(
            "unexpected dims {:?} for '{}' (expected [{}, I, {}])",
            g_info.dims, gate_name, hidden, num_experts
        ));
    }
    let moe_inter = g_info.dims[1];

    let q4_ids = select_hot_q4_experts(&router_w, num_experts, hidden, n_q4_experts, hotmap_ids);
    let mut is_q4 = vec![false; num_experts];
    for &eid in &q4_ids {
        is_q4[eid] = true;
    }

    let (seed_in, seed_out) = qwen4_layer_wht_seeds(layer);
    let signs_in = rademacher_signs(hidden, seed_in);
    let signs_out = rademacher_signs(hidden, seed_out);

    let threads = n_threads.max(1).min(num_experts.max(1));
    let next_e = AtomicUsize::new(0);
    let err_slot: Mutex<Option<String>> = Mutex::new(None);
    let results: Vec<Mutex<Option<CompiledQwen4Expert>>> =
        (0..num_experts).map(|_| Mutex::new(None)).collect();

    thread::scope(|s| {
        for _ in 0..threads {
            let next_ref = &next_e;
            let res_ref = &results;
            let err_ref = &err_slot;
            let sin = &signs_in;
            let sout = &signs_out;
            let is_q4_ref = &is_q4;
            let gname = &gate_name;
            let uname = &up_name;
            let dname = &down_name;
            s.spawn(move || loop {
                if err_ref.lock().unwrap().is_some() {
                    break;
                }
                let e = next_ref.fetch_add(1, Ordering::Relaxed);
                if e >= num_experts {
                    break;
                }
                let res = (|| -> Result<CompiledQwen4Expert, String> {
                    let (gr, gc, gate) = gguf.load_expert_slice_f32(gname, e)?;
                    let (ur, uc, up) = gguf.load_expert_slice_f32(uname, e)?;
                    let (dr, dc, down) = gguf.load_expert_slice_f32(dname, e)?;
                    if (gr, gc) != (moe_inter, hidden)
                        || (ur, uc) != (moe_inter, hidden)
                        || (dr, dc) != (hidden, moe_inter)
                    {
                        return Err(format!(
                            "L{layer} E{e} shape mismatch: gate=({gr},{gc}) up=({ur},{uc}) down=({dr},{dc})"
                        ));
                    }
                    encode_qwen4_expert(
                        &gate,
                        &up,
                        &down,
                        hidden,
                        moe_inter,
                        sin,
                        sout,
                        is_q4_ref[e],
                    )
                })();
                match res {
                    Ok(ce) => {
                        *res_ref[e].lock().unwrap() = Some(ce);
                    }
                    Err(msg) => {
                        let mut g = err_ref.lock().unwrap();
                        if g.is_none() {
                            *g = Some(msg);
                        }
                        break;
                    }
                }
            });
        }
    });

    if let Some(err) = err_slot.into_inner().unwrap() {
        return Err(err);
    }

    let experts: Vec<CompiledQwen4Expert> = results
        .into_iter()
        .map(|m| m.into_inner().unwrap().unwrap())
        .collect();

    let top_k = gguf
        .kv("qwen4exp.expert_used_count")
        .and_then(|v| v.as_u32())
        .unwrap_or(QWEN4_TOP_K as u32);

    write_fqe_layer(
        out_path,
        layer as u32,
        hidden as u32,
        moe_inter as u32,
        top_k,
        seed_in,
        seed_out,
        &router_w,
        &experts,
        &q4_ids,
    )
}

/// Compiler configuration options for [`compile_qwen4_from_gguf_with_options`].
#[derive(Clone, Debug)]
pub struct Qwen4CompileOptions {
    pub n_q4_per_layer: usize,
    pub n_threads: usize,
    /// When `true` (default), skip any existing valid `.fqbb` / `.fqe` file (`--resume`).
    pub resume: bool,
    /// Store `token_embd.weight` as per-row Q4 in `.fqbb` (streamed row-by-row, `< 100 MB` RAM).
    pub include_token_embd: bool,
    /// Shortlist row count for `output_short16k.weight` (default `16_384`).
    pub shortlist_k: usize,
    /// Restrict compilation to specific layer indices (`None` compiles all discovered MoE layers).
    pub layers: Option<Vec<usize>>,
    /// Optional per-layer Q4 hot-expert override list (`layer -> expert_ids`).
    pub hotmap: Option<HashMap<usize, Vec<usize>>>,
}

impl Default for Qwen4CompileOptions {
    fn default() -> Self {
        let threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .min(16);
        Self {
            n_q4_per_layer: DEFAULT_Q4_EXPERTS_PER_LAYER,
            n_threads: threads,
            resume: true,
            include_token_embd: true,
            shortlist_k: QWEN4_SHORTLIST_K,
            layers: None,
            hotmap: None,
        }
    }
}

/// Summary statistics returned by [`compile_qwen4_from_gguf`].
#[derive(Clone, Debug)]
pub struct Qwen4CompileStats {
    pub backbone_path: PathBuf,
    pub backbone_bytes: u64,
    pub backbone_skipped: bool,
    pub backbone_q4_tensors: usize,
    pub backbone_f32_tensors: usize,
    pub shortlist_size: usize,
    pub layer_paths: Vec<PathBuf>,
    pub layers_compiled: usize,
    pub layers_skipped: usize,
    pub total_fqe_bytes: u64,
    pub elapsed_secs: f64,
}

/// Discover all MoE layer indices present in `gguf` (sorted ascending).
fn discover_moe_layers(gguf: &SplitGguf) -> Vec<usize> {
    let mut set = BTreeSet::new();
    for name in gguf.tensors().keys() {
        if let Some(rest) = name.strip_prefix("blk.") {
            if let Some(layer_str) = rest.strip_suffix(".ffn_gate_exps.weight") {
                if let Ok(l) = layer_str.parse::<usize>() {
                    set.insert(l);
                }
            }
        }
    }
    set.into_iter().collect()
}

/// High-level multi-threaded compiler turning split Qwen4 GGUF v3 files into `qwen4_backbone.fqbb`
/// and `qwen4_layer_{l}.fqe` (with `--resume` skip of already-valid artifacts).
pub fn compile_qwen4_from_gguf(
    gguf_paths: &[&Path],
    out_dir: &Path,
    n_q4_per_layer: usize,
    n_threads: usize,
) -> Result<Qwen4CompileStats, String> {
    let opts = Qwen4CompileOptions {
        n_q4_per_layer,
        n_threads: n_threads.max(1),
        ..Qwen4CompileOptions::default()
    };
    compile_qwen4_from_gguf_with_options(gguf_paths, out_dir, &opts)
}

/// Configurable version of [`compile_qwen4_from_gguf`] supporting custom hotmaps, resume toggle,
/// shortlist size, and layer subsetting.
pub fn compile_qwen4_from_gguf_with_options(
    gguf_paths: &[&Path],
    out_dir: &Path,
    opts: &Qwen4CompileOptions,
) -> Result<Qwen4CompileStats, String> {
    let t0 = Instant::now();
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {:?}: {e}", out_dir))?;
    let gguf = SplitGguf::open(gguf_paths)?;

    // 1. Backbone `.fqbb` (`qwen4_backbone.fqbb`)
    let backbone_path = out_dir.join("qwen4_backbone.fqbb");
    let (backbone_bytes, backbone_skipped, backbone_q4_tensors, backbone_f32_tensors, shortlist_size) =
        if opts.resume && backbone_path.exists() {
            if let Ok(bb) = FqbbFile::open(&backbone_path) {
                let n_q4 = bb
                    .entries()
                    .iter()
                    .filter(|e| {
                        matches!(
                            e.dtype,
                            FqbbDtype::Q4Row | FqbbDtype::Q4G32 | FqbbDtype::Q8G32
                        )
                    })
                    .count();
                let n_f32 = bb
                    .entries()
                    .iter()
                    .filter(|e| e.dtype == FqbbDtype::F32)
                    .count();
                (
                    bb.header.total_bytes,
                    true,
                    n_q4,
                    n_f32,
                    bb.header.shortlist_size as usize,
                )
            } else {
                let (hdr, n_q4, n_f32) = compile_qwen4_backbone(
                    &gguf,
                    &backbone_path,
                    opts.include_token_embd,
                    opts.shortlist_k,
                    opts.n_threads,
                )?;
                (
                    hdr.total_bytes,
                    false,
                    n_q4,
                    n_f32,
                    hdr.shortlist_size as usize,
                )
            }
        } else {
            let (hdr, n_q4, n_f32) = compile_qwen4_backbone(
                &gguf,
                &backbone_path,
                opts.include_token_embd,
                opts.shortlist_k,
                opts.n_threads,
            )?;
            (
                hdr.total_bytes,
                false,
                n_q4,
                n_f32,
                hdr.shortlist_size as usize,
            )
        };

    // 2. Per-layer MoE `.fqe` (`qwen4_layer_{l}.fqe`)
    let layers = match &opts.layers {
        Some(ls) => ls.clone(),
        None => discover_moe_layers(&gguf),
    };

    let mut layer_paths = Vec::with_capacity(layers.len());
    let mut layers_compiled = 0usize;
    let mut layers_skipped = 0usize;
    let mut total_fqe_bytes = 0u64;

    for l in layers {
        let lpath = out_dir.join(format!("qwen4_layer_{l}.fqe"));
        let gate_name = format!("blk.{l}.ffn_gate_exps.weight");
        let expected_e = gguf
            .tensor_info(&gate_name)
            .and_then(|ti| ti.dims.get(2).copied())
            .unwrap_or(QWEN4_NUM_EXPERTS);
        let expected_q4 = opts.n_q4_per_layer.min(expected_e);

        let skipped = if opts.resume && lpath.exists() {
            match FqeLayer::open(&lpath) {
                Ok(existing)
                    if existing.header.layer_idx == l as u32
                        && existing.header.num_q4_experts == expected_q4 as u32 =>
                {
                    total_fqe_bytes += existing.header.total_bytes;
                    layers_skipped += 1;
                    true
                }
                _ => false,
            }
        } else {
            false
        };

        if !skipped {
            let hot_ids = opts
                .hotmap
                .as_ref()
                .and_then(|m| m.get(&l))
                .map(|v| v.as_slice());
            let hdr = compile_qwen4_layer(
                &gguf,
                l,
                &lpath,
                opts.n_q4_per_layer,
                hot_ids,
                opts.n_threads,
            )?;
            total_fqe_bytes += hdr.total_bytes;
            layers_compiled += 1;
        }
        layer_paths.push(lpath);
    }

    Ok(Qwen4CompileStats {
        backbone_path,
        backbone_bytes,
        backbone_skipped,
        backbone_q4_tensors,
        backbone_f32_tensors,
        shortlist_size,
        layer_paths,
        layers_compiled,
        layers_skipped,
        total_fqe_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::test_writer::{write_gguf_file, GgufTensorSpec};
    use crate::gguf::{GgmlType, GgufArray, GgufValue};
    use flact_core::q23::{decode_row_q2_ref, decode_row_q3_ref};
    use flact_core::q4::decode_row_q4_ref;
    use flact_core::wht::{inv_rwht_vec, Rng};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(tag: &str) -> PathBuf {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "flact_qwen4_compile_{tag}_{}_{ns}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (x as f64, y as f64);
            d += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        d / (na.sqrt() * nb.sqrt()).max(1e-30)
    }

    fn encode_q8_0_rows(data: &[f32]) -> Vec<u8> {
        assert_eq!(data.len() % 32, 0);
        let nb = data.len() / 32;
        let mut out = Vec::with_capacity(nb * 34);
        for b in 0..nb {
            let sl = &data[b * 32..(b + 1) * 32];
            let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
            for &v in sl {
                let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
        out
    }

    fn f32_bytes(data: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len() * 4);
        for &v in data {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn test_fqe_and_fqbb_roundtrip_h2048_i512() {
        let dir = tmp_dir("roundtrip");
        let gguf1 = dir.join("model-00001-of-00002.gguf");
        let gguf2 = dir.join("model-00002-of-00002.gguf");
        let out_dir = dir.join("compiled");

        let h = QWEN4_HIDDEN; // 2048
        let inter = QWEN4_MOE_INTER; // 512
        let num_experts = 6usize;
        let n_q4 = 2usize;
        // Use vocab > 16384 so the FULL 16,384 shortlist + high-ID special tokens are verified!
        let vocab = 16_512usize;
        let eos_id: u32 = 16_490;
        let special_think_id: u32 = 16_505;

        let mut rng = Rng::new(0x5157_4444);

        // Router [num_experts, H]: give experts 4 and 1 the largest L2 norms so they rank top-2!
        let mut router_w = vec![0.0f32; num_experts * h];
        for e in 0..num_experts {
            let mult = match e {
                4 => 5.0,
                1 => 3.5,
                _ => 1.0,
            };
            for d in 0..h {
                router_w[e * h + d] = rng.next_normal() * mult;
            }
        }

        // Experts: gate (H, I, E), up (H, I, E), down (I, H, E)
        let mut gate_all = vec![0.0f32; num_experts * inter * h];
        let mut up_all = vec![0.0f32; num_experts * inter * h];
        let mut down_all = vec![0.0f32; num_experts * h * inter];
        for v in &mut gate_all {
            *v = rng.next_normal() * 0.05;
        }
        for v in &mut up_all {
            *v = rng.next_normal() * 0.05;
        }
        for v in &mut down_all {
            *v = rng.next_normal() * 0.05;
        }

        // Backbone tensors: a Q4 projection, an F32 norm, output_hc_{down,up,norm}, and output.weight!
        let mut attn_k = vec![0.0f32; 512 * h];
        for v in &mut attn_k {
            *v = rng.next_normal() * 0.04;
        }
        let mut hc_norm = vec![0.0f32; 256];
        for (i, v) in hc_norm.iter_mut().enumerate() {
            *v = 0.5 + (i as f32) * 0.01;
        }
        let mut output_hc_down = vec![0.0f32; 256 * 256]; // cols=256 (div by 64), rows=256
        for v in &mut output_hc_down {
            *v = rng.next_normal() * 0.04;
        }
        // Build `output.weight` [vocab=16512, H=2048] in Q8_0 (fast deterministic block pattern)
        let mut output_q8 = Vec::with_capacity(vocab * (h / 32) * 34);
        let mut probe_rows: HashMap<usize, Vec<f32>> = HashMap::new();
        for r in 0..vocab {
            let mut row = vec![0.0f32; h];
            let mut rrng = Rng::new(0xABCD_0000 ^ (r as u64 + 1));
            for c in 0..h {
                row[c] = rrng.next_normal() * 0.05;
            }
            if r == 0 || r == 42 || r == eos_id as usize || r == special_think_id as usize {
                probe_rows.insert(r, row.clone());
            }
            output_q8.extend_from_slice(&encode_q8_0_rows(&row));
        }

        // Token types: mark eos_id and special_think_id as control tokens (3)
        let mut token_types = vec![1i32; vocab];
        token_types[eos_id as usize] = 3;
        token_types[special_think_id as usize] = 3;

        // Shard 2: tiny IQ4_NL Engram table (must be skipped by .fqbb!)
        let ple_data = vec![0u8; 4 * 72];

        write_gguf_file(
            &gguf1,
            32,
            &[
                ("general.architecture", GgufValue::Str("qwen4exp".into())),
                ("qwen4exp.block_count", GgufValue::U32(1)),
                ("qwen4exp.embedding_length", GgufValue::U32(h as u32)),
                ("qwen4exp.expert_used_count", GgufValue::U32(8)),
                ("tokenizer.ggml.eos_token_id", GgufValue::U32(eos_id)),
                (
                    "tokenizer.ggml.token_type",
                    GgufValue::Array(GgufArray::I32(token_types)),
                ),
            ],
            &[
                GgufTensorSpec {
                    name: "blk.0.ffn_gate_inp.weight",
                    dims: vec![h, num_experts],
                    ggml_type: GgmlType::F32,
                    data: f32_bytes(&router_w),
                },
                GgufTensorSpec {
                    name: "blk.0.ffn_gate_exps.weight",
                    dims: vec![h, inter, num_experts],
                    ggml_type: GgmlType::Q8_0,
                    data: encode_q8_0_rows(&gate_all),
                },
                GgufTensorSpec {
                    name: "blk.0.ffn_up_exps.weight",
                    dims: vec![h, inter, num_experts],
                    ggml_type: GgmlType::Q8_0,
                    data: encode_q8_0_rows(&up_all),
                },
                GgufTensorSpec {
                    name: "blk.0.ffn_down_exps.weight",
                    dims: vec![inter, h, num_experts],
                    ggml_type: GgmlType::Q8_0,
                    data: encode_q8_0_rows(&down_all),
                },
                GgufTensorSpec {
                    name: "blk.0.attn_k.weight",
                    dims: vec![h, 512],
                    ggml_type: GgmlType::Q8_0,
                    data: encode_q8_0_rows(&attn_k),
                },
                GgufTensorSpec {
                    name: "blk.0.hc_attn_norm.weight",
                    dims: vec![256],
                    ggml_type: GgmlType::F32,
                    data: f32_bytes(&hc_norm),
                },
                GgufTensorSpec {
                    name: "output_hc_down.weight",
                    dims: vec![256, 256],
                    ggml_type: GgmlType::Q8_0,
                    data: encode_q8_0_rows(&output_hc_down),
                },
                GgufTensorSpec {
                    name: "output.weight",
                    dims: vec![h, vocab],
                    ggml_type: GgmlType::Q8_0,
                    data: output_q8,
                },
            ],
        );

        write_gguf_file(
            &gguf2,
            32,
            &[("split.no", GgufValue::U32(1))],
            &[GgufTensorSpec {
                name: "per_layer_token_embd.weight",
                dims: vec![128, 4],
                ggml_type: GgmlType::IQ4_NL,
                data: ple_data,
            }],
        );

        // Compile via public high-level API
        let stats = compile_qwen4_from_gguf(
            &[gguf1.as_path(), gguf2.as_path()],
            &out_dir,
            n_q4,
            4,
        )
        .unwrap();
        assert!(!stats.backbone_skipped);
        assert_eq!(stats.layers_compiled, 1);
        assert_eq!(stats.layers_skipped, 0);
        assert_eq!(stats.shortlist_size, QWEN4_SHORTLIST_K);

        // Verify `--resume` skips both `.fqbb` and `.fqe`!
        let stats2 = compile_qwen4_from_gguf(
            &[gguf1.as_path(), gguf2.as_path()],
            &out_dir,
            n_q4,
            4,
        )
        .unwrap();
        assert!(stats2.backbone_skipped);
        assert_eq!(stats2.layers_compiled, 0);
        assert_eq!(stats2.layers_skipped, 1);

        // --- Verify `.fqe` alignment, strides, bundle offsets (`j << 10`, `j << 9`, `j << 11`), & W Cos ---
        let fqe = FqeLayer::open(&out_dir.join("qwen4_layer_0.fqe")).unwrap();
        let hdr = fqe.header;
        assert_eq!(hdr.hidden, 2048);
        assert_eq!(hdr.moe_inter, 512);
        assert_eq!(hdr.num_experts, num_experts as u32);
        assert_eq!(hdr.num_q4_experts, n_q4 as u32);

        // Exact 4096B alignment on EVERY section and stride!
        assert_eq!(hdr.router_off % 4096, 0);
        assert_eq!(hdr.base2_off % 4096, 0);
        assert_eq!(hdr.base2_stride % 4096, 0);
        assert_eq!(hdr.lsb1_off % 4096, 0);
        assert_eq!(hdr.lsb1_stride % 4096, 0);
        assert_eq!(hdr.q4_map_off % 4096, 0);
        assert_eq!(hdr.q4_off % 4096, 0);
        assert_eq!(hdr.q4_stride % 4096, 0);

        // Exact Qwen4 H=2048, I=512 strides!
        assert_eq!(hdr.base2_stride, 794_624);
        assert_eq!(hdr.lsb1_stride, 401_408);
        assert_eq!(hdr.q4_stride, 1_581_056);

        // Router L2 norm ranking picked experts 4 and 1 as Q4 hot experts!
        assert_eq!(fqe.q4_expert_ids(), &[4u32, 1u32]);
        assert!(fqe.expert_q4(4).is_some());
        assert!(fqe.expert_q4(1).is_some());
        assert!(fqe.expert_q4(0).is_none());
        assert_eq!(fqe.router_w(), &router_w[..]);

        // Verify exact power-of-2 neuron bundle offsets (`j << 10`, `j << 9`, `j << 11`)!
        let b2v = fqe.expert_base2_view(4);
        let l1v = fqe.expert_lsb1_view(4);
        let q4v = fqe.expert_q4_view(4).unwrap();
        let b2_ptr = b2v.base.as_ptr() as usize;
        let l1_ptr = l1v.base.as_ptr() as usize;
        let q4_ptr = q4v.base.as_ptr() as usize;
        for j in [0usize, 1, 17, 511] {
            let (ub2, db2) = b2v.neuron_base2(j);
            assert_eq!(ub2.as_ptr() as usize - b2_ptr, 8192 + 512 * 512 + (j << 10));
            assert_eq!(db2.as_ptr() as usize - b2_ptr, 8192 + 512 * 512 + (j << 10) + 512);

            let (ul1, dl1) = l1v.neuron_lsb1(j);
            assert_eq!(ul1.as_ptr() as usize - l1_ptr, 8192 + 512 * 256 + (j << 9));
            assert_eq!(dl1.as_ptr() as usize - l1_ptr, 8192 + 512 * 256 + (j << 9) + 256);

            let (uq4, dq4) = q4v.neuron_q4(j);
            assert_eq!(uq4.as_ptr() as usize - q4_ptr, 8192 + 512 * 1024 + (j << 11));
            assert_eq!(dq4.as_ptr() as usize - q4_ptr, 8192 + 512 * 1024 + (j << 11) + 1024);
        }

        // Verify Q4 W Cos > 0.994 and Q3 W Cos > 0.97 (and Q2 > 0.93) on decoded gate/up/down weights!
        let signs_in = rademacher_signs(h, hdr.wht_seed_in);
        let signs_out = rademacher_signs(h, hdr.wht_seed_out);
        let gguf_open = SplitGguf::open(&[gguf1.as_path(), gguf2.as_path()]).unwrap();
        let (_, _, ref_gate4) = gguf_open
            .load_expert_slice_f32("blk.0.ffn_gate_exps.weight", 4)
            .unwrap();
        let (_, _, ref_down4) = gguf_open
            .load_expert_slice_f32("blk.0.ffn_down_exps.weight", 4)
            .unwrap();

        let (mut sum_c2, mut sum_c3, mut sum_c4) = (0.0f64, 0.0f64, 0.0f64);
        let mut rot_dec = vec![0.0f32; h];
        let mut unrot = vec![0.0f32; h];
        let n_check = 32usize;
        for j in 0..n_check {
            let ref_row = &ref_gate4[j * h..(j + 1) * h];
            let g_b2 = &b2v.gate_base2()[j * 512..(j + 1) * 512];
            let g_l1 = &l1v.gate_lsb1()[j * 256..(j + 1) * 256];
            let g_q4 = &q4v.gate_q4()[j * 1024..(j + 1) * 1024];

            decode_row_q2_ref(g_b2, b2v.gate_sc2()[j], &mut rot_dec);
            inv_rwht_vec(&rot_dec, &signs_in, &mut unrot);
            sum_c2 += cosine(ref_row, &unrot);

            decode_row_q3_ref(g_b2, g_l1, l1v.gate_sc3()[j], &mut rot_dec);
            inv_rwht_vec(&rot_dec, &signs_in, &mut unrot);
            sum_c3 += cosine(ref_row, &unrot);

            decode_row_q4_ref(g_q4, q4v.gate_sc4()[j], &mut rot_dec);
            inv_rwht_vec(&rot_dec, &signs_in, &mut unrot);
            sum_c4 += cosine(ref_row, &unrot);
        }
        let c2 = sum_c2 / n_check as f64;
        let c3 = sum_c3 / n_check as f64;
        let c4 = sum_c4 / n_check as f64;
        assert!(c2 > 0.93, "Base-2b W Cos too low: {c2}");
        assert!(c3 > 0.97, "Q3 W Cos too low: {c3}");
        assert!(c4 > 0.994, "Q4 W Cos too low: {c4}");

        // Also check down_proj column 7 roundtrip through neuron bundle + inv_rwht_vec(signs_out)!
        let mut ref_dcol7 = vec![0.0f32; h];
        for r in 0..h {
            ref_dcol7[r] = ref_down4[r * inter + 7];
        }
        let (_, dq4_7) = q4v.neuron_q4(7);
        decode_row_q4_ref(dq4_7, q4v.dn_sc4()[7], &mut rot_dec);
        inv_rwht_vec(&rot_dec, &signs_out, &mut unrot);
        let dn_c4 = cosine(&ref_dcol7, &unrot);
        assert!(dn_c4 > 0.994, "Down col Q4 W Cos too low: {dn_c4}");

        // --- Verify `.fqbb` tensors, Engram exclusion, & `short16k` shortlist integrity ---
        let bb = FqbbFile::open(&out_dir.join("qwen4_backbone.fqbb")).unwrap();
        assert!(!bb.has_tensor("per_layer_token_embd.weight"));
        assert!(!bb.has_tensor("blk.0.ffn_gate_exps.weight"));
        assert_eq!(bb.get_f32("blk.0.hc_attn_norm.weight").unwrap(), &hc_norm[..]);

        assert_eq!(bb.entry("blk.0.attn_k.weight").unwrap().dtype, FqbbDtype::Q8G32);
        let (k_p, k_sc, k_r, k_c) = bb.get_q8_g32("blk.0.attn_k.weight").unwrap();
        assert_eq!((k_r, k_c), (512, h));
        assert_eq!(k_p.len(), 512 * h);
        assert_eq!(k_sc.len(), 512 * (h / 32));
        let (_, k_dec) = bb.decode_to_f32("blk.0.attn_k.weight").unwrap();
        let k_cos = cosine(&attn_k, &k_dec);
        assert!(k_cos > 0.9999, "Backbone attn_k Q8_G32 W Cos too low: {k_cos}");

        assert_eq!(bb.entry("output_hc_down.weight").unwrap().dtype, FqbbDtype::Q4G32);
        let (hc_p, hc_sc, hc_r, hc_c) = bb.get_q4_g32("output_hc_down.weight").unwrap();
        assert_eq!((hc_r, hc_c), (256, 256));
        assert_eq!(hc_p.len(), 256 * 128);
        assert_eq!(hc_sc.len(), 256 * 8);
        let (_, hc_dec) = bb.decode_to_f32("output_hc_down.weight").unwrap();
        let hc_cos = cosine(&output_hc_down, &hc_dec);
        assert!(hc_cos > 0.995, "Backbone output_hc_down Q4_G32 W Cos too low: {hc_cos}");

        // Verify `output.weight` and `output_short16k.weight` + `short16k_ids` bit-for-bit match!
        assert_eq!(bb.entry("output.weight").unwrap().dtype, FqbbDtype::Q4G32);
        assert_eq!(bb.entry("output_short16k.weight").unwrap().dtype, FqbbDtype::Q4G32);
        let (out_p, out_sc, out_r, out_c) = bb.get_q4_g32("output.weight").unwrap();
        let (sh_p, sh_sc, sh_r, sh_c) = bb.get_q4_g32("output_short16k.weight").unwrap();
        let sh_ids = bb.short16k_ids().unwrap();

        assert_eq!((out_r, out_c), (vocab, h));
        assert_eq!((sh_r, sh_c), (QWEN4_SHORTLIST_K, h));
        assert_eq!(sh_ids.len(), QWEN4_SHORTLIST_K);

        // Strictly sorted, unique, contains high-ID special tokens (`eos_id`, `special_think_id`) + token 0 & 42!
        for w in sh_ids.windows(2) {
            assert!(w[0] < w[1], "short16k_ids not strictly sorted");
        }
        assert!(sh_ids.binary_search(&0).is_ok());
        assert!(sh_ids.binary_search(&42).is_ok());
        assert!(sh_ids.binary_search(&eos_id).is_ok());
        assert!(sh_ids.binary_search(&special_think_id).is_ok());

        // Every shortlisted row matches `output.weight` BIT-FOR-BIT in packed Q4_G32 & group scales!
        let row_b = h / 2;
        let row_g = h / 32;
        for (si, &tid) in sh_ids.iter().enumerate() {
            let t = tid as usize;
            assert_eq!(
                &sh_sc[si * row_g..(si + 1) * row_g],
                &out_sc[t * row_g..(t + 1) * row_g],
                "shortlist scale mismatch at slot {si}"
            );
            assert_eq!(
                &sh_p[si * row_b..(si + 1) * row_b],
                &out_p[t * row_b..(t + 1) * row_b],
                "shortlist packed Q4_G32 mismatch at slot {si}"
            );
        }

        // Verify cosine quality on probed shortlist rows vs original unquantized float rows!
        let mut dec_row = vec![0.0f32; h];
        let mut sum_probe_cos = 0.0f64;
        for (&tid, ref_row) in &probe_rows {
            let si = sh_ids.binary_search(&(tid as u32)).unwrap();
            decode_row_q4_g32_ref(
                &sh_p[si * row_b..(si + 1) * row_b],
                &sh_sc[si * row_g..(si + 1) * row_g],
                &mut dec_row,
            );
            let c = cosine(ref_row, &dec_row);
            assert!(c > 0.994, "short16k row {tid} Q4_G32 W Cos too low: {c}");
            sum_probe_cos += c;
        }
        let mean_probe_cos = sum_probe_cos / probe_rows.len() as f64;
        assert!(
            mean_probe_cos > 0.995,
            "short16k mean Q4_G32 W Cos too low: {mean_probe_cos}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_f32_f16_conversion_exact() {
        // Exhaustive round-trip of all 63,488 finite binary16 bit patterns (normals, subnormals, ±0).
        for h in 0u16..=u16::MAX {
            let exp = (h >> 10) & 0x1F;
            if exp == 31 {
                continue;
            }
            let f = f16_to_f32(h);
            assert!(f.is_finite(), "expected finite for h=0x{h:04x}");
            assert_eq!(f32_to_f16(f), h, "f16 round-trip failed for h=0x{h:04x} (f={f})");
        }

        // Exact special values and boundaries.
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        assert_eq!(f16_to_f32(0x0400), 2.0f32.powi(-14));
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));

        // Subnormal RTNE ties and subnormal->normal promotion.
        let half_min_sub = 2.0f32.powi(-25);
        assert_eq!(f32_to_f16(half_min_sub), 0x0000); // tie -> even (0)
        assert_eq!(f32_to_f16(half_min_sub * 1.0001), 0x0001);
        assert_eq!(f32_to_f16(1.5 * 2.0f32.powi(-24)), 0x0002); // tie -> even (2)
        assert_eq!(f32_to_f16(2.5 * 2.0f32.powi(-24)), 0x0002); // tie -> even (2)
        assert_eq!(f32_to_f16(1023.5 * 2.0f32.powi(-24)), 0x0400); // carry into min normal

        // Normal RTNE ties.
        let ulp1 = 2.0f32.powi(-10);
        assert_eq!(f32_to_f16(1.0 + 0.5 * ulp1), 0x3C00); // tie -> even LSB (0)
        assert_eq!(f32_to_f16(1.0 + 1.5 * ulp1), 0x3C02); // tie -> even LSB (2)

        // Overflow clamps to max finite 65504.0 (0x7BFF) rather than Inf for scales.
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16(65519.0), 0x7BFF);
        assert_eq!(f32_to_f16(65520.0), 0x7BFF);
        assert_eq!(f32_to_f16(1e10), 0x7BFF);
        assert_eq!(f32_to_f16(-1e10), 0xFBFF);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7BFF);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFBFF);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn test_q4_g32_and_q8_g32_heavy_tailed_and_bitlayout() {
        // 1. Verify exact Q4_G32 8-elem -> 4-byte nibble layout and zero-group sentinel.
        let mut row = [0.0f32; 64];
        // Group 0: known exact integers [-8..7] scaled by 1.0 -> max_abs = 7.0 => sc = 1.0!
        let vals8: [f32; 8] = [-7.0, -5.0, -3.0, -1.0, 0.0, 2.0, 5.0, 7.0];
        row[0..8].copy_from_slice(&vals8);
        // Group 1: exact zeros (<= 1e-12) -> scale = 0, packed = 0x88.
        let mut p4 = [0u8; 32];
        let mut s4 = [0u16; 2];
        encode_row_q4_g32(&row, &mut p4, &mut s4);
        assert_eq!(s4[0], f32_to_f16(1.0));
        assert_eq!(s4[1], 0);
        // u[0..8] = [1, 3, 5, 7, 8, 10, 13, 15]
        assert_eq!(p4[0], 1 | (8 << 4));
        assert_eq!(p4[1], 3 | (10 << 4));
        assert_eq!(p4[2], 5 | (13 << 4));
        assert_eq!(p4[3], 7 | (15 << 4));
        assert!(p4[16..32].iter().all(|&b| b == 0x88));

        let mut dec4 = [0.0f32; 64];
        decode_row_q4_g32_ref(&p4, &s4, &mut dec4);
        for i in 0..64 {
            assert_eq!(dec4[i], row[i], "exact Q4_G32 integer decode mismatch at {i}");
        }

        // Verify Q8_G32 zero-group sentinel and exact decode.
        let mut p8 = [0u8; 64];
        let mut s8 = [0u16; 2];
        encode_row_q8_g32(&row, &mut p8, &mut s8);
        assert_eq!(s8[1], 0);
        assert!(p8[32..64].iter().all(|&b| b == 0));

        // 2. Synthetic heavy-tailed outlier vectors (mimicking unrotated backbone rows with
        //    heavy-tailed channel-group scale variation + extreme outlier channels where per-row
        //    Q4Row collapses but Group-32 preserves > 0.995 for Q4_G32 and > 0.9999 for Q8_G32).
        let n = 2048usize;
        let mut rng = Rng::new(0x6320_0001);
        let mut vec_ht = vec![0.0f32; n];
        for g in 0..(n / 32) {
            let grp_scale = if g == 1 || g == 19 || g == 47 { 0.45 } else { 0.03 };
            for k in 0..32 {
                vec_ht[g * 32 + k] = rng.next_normal() * grp_scale;
            }
        }
        // Plus isolated extreme spikes (50x+ background) in two additional groups.
        vec_ht[300] = 2.25;
        vec_ht[1610] = -2.40;

        let mut packed_row = vec![0u8; n / 2];
        let mut out_row = vec![0.0f32; n];
        let sc_row = encode_row_q4(&vec_ht, &mut packed_row);
        decode_row_q4_ref(&packed_row, sc_row, &mut out_row);
        let cos_row = cosine(&vec_ht, &out_row);

        let mut packed4 = vec![0u8; n / 2];
        let mut scales4 = vec![0u16; n / 32];
        let mut out4 = vec![0.0f32; n];
        encode_row_q4_g32(&vec_ht, &mut packed4, &mut scales4);
        decode_row_q4_g32_ref(&packed4, &scales4, &mut out4);
        let cos4 = cosine(&vec_ht, &out4);
        assert!(
            cos4 > 0.995,
            "Q4_G32 cosine on heavy-tailed vector too low: {cos4} (legacy Q4Row={cos_row})"
        );
        assert!(
            cos4 > cos_row + 0.02,
            "Q4_G32 ({cos4}) should dramatically beat unrotated Q4Row ({cos_row}) on heavy-tailed vector"
        );

        let mut packed8 = vec![0u8; n];
        let mut scales8 = vec![0u16; n / 32];
        let mut out8 = vec![0.0f32; n];
        encode_row_q8_g32(&vec_ht, &mut packed8, &mut scales8);
        decode_row_q8_g32_ref(&packed8, &scales8, &mut out8);
        let cos8 = cosine(&vec_ht, &out8);
        assert!(
            cos8 > 0.9999,
            "Q8_G32 cosine on heavy-tailed vector too low: {cos8}"
        );
    }

    #[test]
    fn test_classify_fqbb_tensor_dtypes() {
        let q8_names = [
            "blk.0.ssm_out.weight",
            "blk.3.attn_output.weight",
            "blk.3.attn_k.weight",
            "blk.3.attn_v.weight",
            "blk.1.ffn_gate_shexp.weight",
            "blk.1.ffn_up_shexp.weight",
            "blk.1.ffn_down_shexp.weight",
        ];
        for name in q8_names {
            assert_eq!(
                classify_fqbb_tensor(name, &[2048, 512], true),
                Some(FqbbDtype::Q8G32),
                "{name} should be Q8G32"
            );
            assert_eq!(
                classify_fqbb_tensor(name, &[32, 16], true),
                Some(FqbbDtype::Q8G32),
                "{name} with cols=32 should be Q8G32"
            );
            assert_eq!(
                classify_fqbb_tensor(name, &[48, 16], true),
                Some(FqbbDtype::F32),
                "{name} with cols%32!=0 should fall back to F32"
            );
        }

        let q4_names = [
            "blk.0.attn_qkv_gate.weight",
            "blk.3.attn_q.weight",
            "blk.0.hc_attn_down_inject.weight",
            "blk.0.hc_ffn_down_inject.weight",
            "blk.0.hc_attn_up.weight",
            "blk.0.hc_ffn_up.weight",
            "blk.40.nextn.eh_proj.weight",
            "blk.40.nextn.hc_head_down.weight",
            "blk.40.nextn.hc_head_up.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
            "output.weight",
            "token_embd.weight",
        ];
        for name in q4_names {
            assert_eq!(
                classify_fqbb_tensor(name, &[2048, 256], true),
                Some(FqbbDtype::Q4G32),
                "{name} should be Q4G32"
            );
            assert_eq!(
                classify_fqbb_tensor(name, &[32, 16], true),
                Some(FqbbDtype::Q4G32),
                "{name} with cols=32 should be Q4G32"
            );
            assert_eq!(
                classify_fqbb_tensor(name, &[48, 16], true),
                Some(FqbbDtype::F32),
                "{name} with cols%32!=0 should fall back to F32"
            );
        }

        assert_eq!(classify_fqbb_tensor("token_embd.weight", &[2048, 256], false), None);
        assert_eq!(classify_fqbb_tensor("per_layer_token_embd.weight", &[2048, 256], true), None);
        assert_eq!(classify_fqbb_tensor("blk.0.ffn_gate_exps.weight", &[2048, 512, 256], true), None);
        assert_eq!(classify_fqbb_tensor("blk.0.attn_norm.weight", &[2048], true), Some(FqbbDtype::F32));
        assert_eq!(classify_fqbb_tensor("blk.0.ssm_a", &[32, 32], true), Some(FqbbDtype::F32));
        assert_eq!(classify_fqbb_tensor("blk.0.ffn_gate_inp.weight", &[2048, 256], true), Some(FqbbDtype::F32));
    }

    #[test]
    fn test_fqbb_g32_and_legacy_q4row_roundtrip() {
        let dir = tmp_dir("fqbb_g32_roundtrip");
        let gguf_path = dir.join("mini.gguf");
        let fqbb_path = dir.join("qwen4_backbone.fqbb");

        let mut rng = Rng::new(0xBEEF_1234);
        let cols = 256usize;
        let rows = 96usize;

        let mut ssm_out = vec![0.0f32; rows * cols];
        let mut attn_q = vec![0.0f32; rows * cols];
        let mut norm = vec![0.0f32; cols];
        for (i, v) in ssm_out.iter_mut().enumerate() {
            *v = if i % 137 == 0 { 1.5 } else { rng.next_normal() * 0.04 };
        }
        for (i, v) in attn_q.iter_mut().enumerate() {
            let grp = (i % cols) / 32;
            let mult = if grp == 2 { 0.35 } else { 0.04 };
            *v = rng.next_normal() * mult;
        }
        for (i, v) in norm.iter_mut().enumerate() {
            *v = 0.25 + (i as f32) * 0.005;
        }

        write_gguf_file(
            &gguf_path,
            32,
            &[
                ("general.architecture", GgufValue::Str("qwen4exp".into())),
                ("qwen4exp.block_count", GgufValue::U32(1)),
                ("qwen4exp.embedding_length", GgufValue::U32(cols as u32)),
            ],
            &[
                GgufTensorSpec {
                    name: "blk.0.ssm_out.weight",
                    dims: vec![cols, rows],
                    ggml_type: GgmlType::F32,
                    data: f32_bytes(&ssm_out),
                },
                GgufTensorSpec {
                    name: "blk.0.attn_q.weight",
                    dims: vec![cols, rows],
                    ggml_type: GgmlType::F32,
                    data: f32_bytes(&attn_q),
                },
                GgufTensorSpec {
                    name: "blk.0.attn_norm.weight",
                    dims: vec![cols],
                    ggml_type: GgmlType::F32,
                    data: f32_bytes(&norm),
                },
            ],
        );

        let gguf = SplitGguf::open(&[gguf_path.as_path()]).unwrap();
        let (hdr, n_quant, n_f32) =
            compile_qwen4_backbone(&gguf, &fqbb_path, true, 0, 4).unwrap();
        assert_eq!(hdr.num_tensors, 3);
        assert_eq!(n_quant, 2);
        assert_eq!(n_f32, 1);

        let bb = FqbbFile::open(&fqbb_path).unwrap();
        for e in bb.entries() {
            assert_eq!(e.data_off % 64, 0, "unaligned data_off for {}", e.name);
            if e.scale_len > 0 {
                assert_eq!(e.scale_off % 64, 0, "unaligned scale_off for {}", e.name);
            }
        }
        assert_eq!(bb.get_f32("blk.0.attn_norm.weight").unwrap(), &norm[..]);

        let (p8, sc8, r8, c8) = bb.get_q8_g32("blk.0.ssm_out.weight").unwrap();
        assert_eq!((r8, c8, p8.len(), sc8.len()), (rows, cols, rows * cols, rows * (cols / 32)));
        let (sh8, dec8) = bb.decode_to_f32("blk.0.ssm_out.weight").unwrap();
        assert_eq!(sh8, vec![rows, cols]);
        assert!(cosine(&ssm_out, &dec8) > 0.9999);

        let (p4, sc4, r4, c4) = bb.get_q4_g32("blk.0.attn_q.weight").unwrap();
        assert_eq!((r4, c4, p4.len(), sc4.len()), (rows, cols, rows * (cols / 2), rows * (cols / 32)));
        let (sh4, dec4) = bb.decode_to_f32("blk.0.attn_q.weight").unwrap();
        assert_eq!(sh4, vec![rows, cols]);
        assert!(cosine(&attn_q, &dec4) > 0.995);

        // Verify 100% backward compatibility with legacy Q4Row `.fqbb` files.
        let legacy_path = dir.join("legacy_q4row.fqbb");
        let lrows = 4usize;
        let lcols = 64usize;
        let mut lmat = vec![0.0f32; lrows * lcols];
        for v in &mut lmat {
            *v = rng.next_normal() * 0.05;
        }
        let mut lpacked = vec![0u8; lrows * (lcols / 2)];
        let mut lscales = vec![0.0f32; lrows];
        for r in 0..lrows {
            lscales[r] = encode_row_q4(
                &lmat[r * lcols..(r + 1) * lcols],
                &mut lpacked[r * (lcols / 2)..(r + 1) * (lcols / 2)],
            );
        }
        let toc_off = FQBB_HEADER_SIZE;
        let data_off = align4096(toc_off + FQBB_TOC_ENTRY_SIZE);
        let scale_off = align64(data_off + lpacked.len());
        let total_bytes = align4096(scale_off + lscales.len() * 4);
        let lhdr = FqbbHeader {
            version: FQBB_VERSION,
            num_tensors: 1,
            num_layers: 1,
            hidden_size: lcols as u32,
            vocab_size: 0,
            shortlist_size: 0,
            toc_off: toc_off as u64,
            data_off: data_off as u64,
            total_bytes: total_bytes as u64,
        };
        let lentry = FqbbEntry {
            name: "legacy.weight".to_string(),
            dtype: FqbbDtype::Q4Row,
            ndim: 2,
            shape: [lrows as u32, lcols as u32, 0, 0],
            data_off: data_off as u64,
            data_len: lpacked.len() as u64,
            scale_off: scale_off as u64,
            scale_len: (lscales.len() * 4) as u64,
        };
        {
            let f = File::create(&legacy_path).unwrap();
            let mut w = BufWriter::new(f);
            w.write_all(&lhdr.to_bytes()).unwrap();
            w.write_all(&lentry.to_bytes().unwrap()).unwrap();
            write_zeros(&mut w, data_off - (toc_off + FQBB_TOC_ENTRY_SIZE)).unwrap();
            w.write_all(&lpacked).unwrap();
            write_zeros(&mut w, scale_off - (data_off + lpacked.len())).unwrap();
            write_f32_slice(&mut w, &lscales).unwrap();
            write_zeros(&mut w, total_bytes - (scale_off + lscales.len() * 4)).unwrap();
            w.flush().unwrap();
        }
        let lbb = FqbbFile::open(&legacy_path).unwrap();
        let (lp, lsc, lr, lc) = lbb.get_q4("legacy.weight").unwrap();
        assert_eq!((lr, lc), (lrows, lcols));
        assert_eq!(lp, &lpacked[..]);
        assert_eq!(lsc, &lscales[..]);
        let (lsh, ldec) = lbb.decode_to_f32("legacy.weight").unwrap();
        assert_eq!(lsh, vec![lrows, lcols]);
        assert!(cosine(&lmat, &ldec) > 0.99);

        let _ = fs::remove_dir_all(&dir);
    }
}
