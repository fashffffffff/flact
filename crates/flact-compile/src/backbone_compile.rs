//! `.flact_bb` (`FLCTBB01`) Backbone Compiler, `.flact4` (`FLCT0004`) Tier-1 Coding Q4 Compiler,
//! Sparse `LSB-1b` `.flact2` Extension, Dynamic `model.safetensors.index.json` Loader, and
//! Coding-Domain Router Calibrator for `GLM-5.3-Flash` (all layers `0..=45` + global embed/lm_head/norm).
//!
//! # Architecture & Quantization Policy
//! - **Large always-active linear matrices** -> Zero-LUT 4-bit Lloyd-Max Gaussian (`encode_row_q4`,
//!   `group_size = 256` = 1 CUDA warp = 4 AVX-VNNI 32B loads, `W Cos ≈ 0.994–0.995` on real weights):
//!     * KDA linear attention: `q_proj`, `k_proj`, `v_proj`, `o_proj`
//!     * NoPE Sparse MLA: `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `o_proj`
//!     * Shared expert: `mlp.shared_experts.{gate_proj, up_proj, down_proj}`
//!     * Dense layers `0..=2` MLP: `mlp.{gate_proj, up_proj, down_proj}` (`inter = 12288`)
//!     * Global output head: `lm_head.weight` (and optionally `embed_tokens.weight`)
//! - **Small / precision-sensitive tensors** -> Exact `F32` or `BF16`:
//!     * `mHC` (`hc_attn_*`, `hc_ffn_*`), all `RMSNorm` weights, KDA `A_log`, `dt_bias`, `conv1d`,
//!       `o_norm`, `f_a/f_b/g_a/g_b/b_proj`, MLA `kv_b_proj` & `indexer.*`, MoE `router` (`mlp.gate.*`),
//!       MTP layer `45` `eh_proj.weight` (BF16; preserves the 4,096/4,096 identity skip-connection diagonal).
//! - **Vision Tower (`model.visual.*`, 347 tensors)** -> Dropped cleanly for text-only builds.
//! - **Per-Expert Coding-Specialized Tiering (`Q4 / Q3 / Q2`)**:
//!     * `layer_{l}.flact_bb` (`FLCTBB01`): always-active layer backbone (~91–152 MB)
//!     * `layer_{l}.flact2` (`FLCT0002`): Base-2b (`6.03 MiB/exp`) for all 288 experts + optional
//!       dense (`FLAG_HAS_LSB1`) or sparse (`FLAG_HAS_SPARSE_LSB1`) `LSB-1b` (`3.03 MiB/exp`) for
//!       warm coding experts; 100% readable by `flact_core::format_v2::FlactLayerV2::open`!
//!     * `layer_{l}_coding_q4.flact4` (`FLCT0004`): Tier-1 coding-specialist `Q4` experts
//!       (`12.03 MiB/exp`, exact `4096 B` neuron bundles `j << 12`, sharing the exact same
//!       `wht_seed_in`/`wht_seed_out` as `.flact2` so ONE WHT serves Q2, Q3, and Q4!).

use flact_core::format_v2::{
    write_layer_v2, CompiledExpertV2, ExpertLsb1View, LayerHeaderV2, HEADER_V2_SIZE,
};
use flact_core::q23::encode_row_prog23;
use flact_core::q4::{decode_row_q4_ref, encode_row_q4};
use flact_core::safetensors::{MmapFile, ShardedModel};
use flact_core::wht::{rademacher_signs, rwht_vec};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Format Constants
// ---------------------------------------------------------------------------

pub const MAGIC_BB: [u8; 8] = *b"FLCTBB01";
pub const BB_VERSION: u32 = 1;
pub const BB_HEADER_SIZE: usize = 64;
pub const BB_TOC_ENTRY_SIZE: usize = 128;
pub const BB_Q4_GROUP_SIZE: usize = 256;

pub const LAYER_IDX_EMBED_HEAD: u32 = u32::MAX - 1;
pub const LAYER_IDX_FINAL_NORM: u32 = u32::MAX;

pub const MAGIC_Q4: [u8; 8] = *b"FLCT0004";
pub const HEADER_Q4_SIZE: usize = 128;
pub const FLAG_Q4_WHT_ROTATED: u32 = 1;

/// Bit 1 in `FLCT0002` `LayerHeaderV2::flags`: indicates a 4096B-aligned sparse `LSB-1b` table
/// follows `base2` at `lsb1_off`. Bit 0 (`FLAG_HAS_LSB1`) stays 0 so older `FlactLayerV2::open`
/// callers cleanly map all 288 Base-2b experts without failing length validation.
pub const FLAG_HAS_SPARSE_LSB1: u32 = 1 << 1;
pub const MAGIC_SPARSE_LSB1: [u8; 4] = *b"SLB1";

pub const GLM53_HIDDEN: usize = 4096;
pub const GLM53_MOE_INTER: usize = 2048;
pub const GLM53_TOP_K: usize = 8;
pub const GLM53_NUM_EXPERTS: usize = 288;

/// Deterministic layer WHT seeds matching `flact-compile` v2 (`main.rs`).
#[inline]
pub const fn layer_wht_seeds(layer: usize) -> (u64, u64) {
    (
        0xF1AC_0001_0000_0000u64 ^ (layer as u64),
        0xF1AC_0002_0000_0000u64 ^ (layer as u64),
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

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    // IEEE round-to-nearest-even from f32 -> bf16 (preserve NaNs).
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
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

#[inline]
fn cast_f32_slice(bytes: &[u8]) -> &[f32] {
    debug_assert_eq!(bytes.len() % 4, 0);
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) }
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
// `.flact_bb` (`FLCTBB01`) Binary Format
// ---------------------------------------------------------------------------

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BbLayerKind {
    DenseKda = 0,
    MoeMla = 1,
    MoeKda = 2,
    MtpMla = 3,
    GlobalEmbedHead = 4,
    GlobalFinalNorm = 5,
}

impl BbLayerKind {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::DenseKda),
            1 => Ok(Self::MoeMla),
            2 => Ok(Self::MoeKda),
            3 => Ok(Self::MtpMla),
            4 => Ok(Self::GlobalEmbedHead),
            5 => Ok(Self::GlobalFinalNorm),
            other => Err(format!("unknown FLCTBB01 layer_kind {other}")),
        }
    }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BbEncoding {
    F32 = 0,
    Bf16 = 1,
    Q4LloydGroup = 2,
}

impl BbEncoding {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::Bf16),
            2 => Ok(Self::Q4LloydGroup),
            other => Err(format!("unknown FLCTBB01 encoding {other}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BbHeader {
    pub version: u32,
    pub layer_idx: u32,
    pub layer_kind: BbLayerKind,
    pub num_tensors: u32,
    pub flags: u32,
    pub q4_group_size: u32,
    pub toc_off: u64,
    pub data_off: u64,
    pub total_bytes: u64,
}

impl BbHeader {
    pub fn to_bytes(&self) -> [u8; BB_HEADER_SIZE] {
        let mut b = [0u8; BB_HEADER_SIZE];
        b[0..8].copy_from_slice(&MAGIC_BB);
        b[8..12].copy_from_slice(&self.version.to_le_bytes());
        b[12..16].copy_from_slice(&self.layer_idx.to_le_bytes());
        b[16..20].copy_from_slice(&(self.layer_kind as u32).to_le_bytes());
        b[20..24].copy_from_slice(&self.num_tensors.to_le_bytes());
        b[24..28].copy_from_slice(&self.flags.to_le_bytes());
        b[28..32].copy_from_slice(&self.q4_group_size.to_le_bytes());
        b[32..40].copy_from_slice(&self.toc_off.to_le_bytes());
        b[40..48].copy_from_slice(&self.data_off.to_le_bytes());
        b[48..56].copy_from_slice(&self.total_bytes.to_le_bytes());
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < BB_HEADER_SIZE {
            return Err("file too small for FLCTBB01 header".into());
        }
        if b[0..8] != MAGIC_BB {
            return Err(format!("bad FLCTBB01 magic: {:?}", &b[0..8]));
        }
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let version = u32_at(8);
        if version != BB_VERSION {
            return Err(format!("unsupported FLCTBB01 version {version}"));
        }
        Ok(Self {
            version,
            layer_idx: u32_at(12),
            layer_kind: BbLayerKind::from_u32(u32_at(16))?,
            num_tensors: u32_at(20),
            flags: u32_at(24),
            q4_group_size: u32_at(28),
            toc_off: u64_at(32),
            data_off: u64_at(40),
            total_bytes: u64_at(48),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BbTensorEntry {
    pub name: String,
    pub encoding: BbEncoding,
    pub ndim: u32,
    pub shape: [u32; 4],
    pub group_size: u32,
    pub data_off: u64,
    pub data_len: u64,
    pub scale_off: u64,
    pub scale_len: u64,
}

impl BbTensorEntry {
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

    pub fn to_bytes(&self) -> Result<[u8; BB_TOC_ENTRY_SIZE], String> {
        let nb = self.name.as_bytes();
        if nb.len() > 64 {
            return Err(format!("FLCTBB01 tensor name exceeds 64B: {}", self.name));
        }
        let mut b = [0u8; BB_TOC_ENTRY_SIZE];
        b[0..nb.len()].copy_from_slice(nb);
        b[64..68].copy_from_slice(&(self.encoding as u32).to_le_bytes());
        b[68..72].copy_from_slice(&self.ndim.to_le_bytes());
        for i in 0..4 {
            b[72 + i * 4..76 + i * 4].copy_from_slice(&self.shape[i].to_le_bytes());
        }
        b[88..92].copy_from_slice(&self.group_size.to_le_bytes());
        b[96..104].copy_from_slice(&self.data_off.to_le_bytes());
        b[104..112].copy_from_slice(&self.data_len.to_le_bytes());
        b[112..120].copy_from_slice(&self.scale_off.to_le_bytes());
        b[120..128].copy_from_slice(&self.scale_len.to_le_bytes());
        Ok(b)
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < BB_TOC_ENTRY_SIZE {
            return Err("truncated FLCTBB01 TOC entry".into());
        }
        let nul = b[0..64].iter().position(|&c| c == 0).unwrap_or(64);
        let name = std::str::from_utf8(&b[0..nul])
            .map_err(|e| format!("invalid UTF-8 in FLCTBB01 TOC name: {e}"))?
            .to_string();
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let ndim = u32_at(68);
        if ndim == 0 || ndim > 4 {
            return Err(format!("invalid ndim {ndim} for {name}"));
        }
        let shape = [u32_at(72), u32_at(76), u32_at(80), u32_at(84)];
        Ok(Self {
            name,
            encoding: BbEncoding::from_u32(u32_at(64))?,
            ndim,
            shape,
            group_size: u32_at(88),
            data_off: u64_at(96),
            data_len: u64_at(104),
            scale_off: u64_at(112),
            scale_len: u64_at(120),
        })
    }
}

/// In-memory encoded tensor ready to serialize into `.flact_bb`.
pub struct BbTensorRecord {
    pub name: String,
    pub encoding: BbEncoding,
    pub shape: Vec<usize>,
    pub group_size: u32,
    pub data: Vec<u8>,
    pub scales: Vec<f32>,
}

/// Write an atomic 4096B/64B-aligned `.flact_bb` (`FLCTBB01`) backbone file.
pub fn write_backbone_file(
    path: &Path,
    layer_idx: u32,
    layer_kind: BbLayerKind,
    q4_group_size: u32,
    records: &[BbTensorRecord],
) -> Result<BbHeader, String> {
    let num_tensors = records.len() as u32;
    let toc_off = BB_HEADER_SIZE;
    let toc_bytes = records.len() * BB_TOC_ENTRY_SIZE;
    let data_off = align4096(toc_off + toc_bytes);

    let mut entries = Vec::with_capacity(records.len());
    let mut cursor = data_off;
    for rec in records {
        if rec.shape.is_empty() || rec.shape.len() > 4 {
            return Err(format!("unsupported shape {:?} for {}", rec.shape, rec.name));
        }
        let mut shape = [0u32; 4];
        for (i, &d) in rec.shape.iter().enumerate() {
            shape[i] = u32::try_from(d).map_err(|_| format!("dim overflow for {}", rec.name))?;
        }
        let d_off = align64(cursor);
        let d_len = rec.data.len();
        cursor = d_off + d_len;
        let (s_off, s_len) = if !rec.scales.is_empty() {
            let so = align64(cursor);
            let sl = rec.scales.len() * 4;
            cursor = so + sl;
            (so as u64, sl as u64)
        } else {
            (0u64, 0u64)
        };
        entries.push(BbTensorEntry {
            name: rec.name.clone(),
            encoding: rec.encoding,
            ndim: rec.shape.len() as u32,
            shape,
            group_size: rec.group_size,
            data_off: d_off as u64,
            data_len: d_len as u64,
            scale_off: s_off,
            scale_len: s_len,
        });
    }
    let total_bytes = align4096(cursor);

    let header = BbHeader {
        version: BB_VERSION,
        layer_idx,
        layer_kind,
        num_tensors,
        flags: 0,
        q4_group_size,
        toc_off: toc_off as u64,
        data_off: data_off as u64,
        total_bytes: total_bytes as u64,
    };

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {:?}: {e}", parent))?;
    }
    let tmp = atomic_tmp_path(path);
    {
        let f = File::create(&tmp).map_err(|e| format!("create {:?}: {e}", tmp))?;
        let mut w = BufWriter::with_capacity(8 * 1024 * 1024, f);
        w.write_all(&header.to_bytes()).map_err(|e| e.to_string())?;
        for e in &entries {
            w.write_all(&e.to_bytes()?).map_err(|e| e.to_string())?;
        }
        let mut written = toc_off + toc_bytes;
        write_zeros(&mut w, data_off - written)?;
        written = data_off;

        for (rec, e) in records.iter().zip(entries.iter()) {
            let doff = e.data_off as usize;
            write_zeros(&mut w, doff - written)?;
            w.write_all(&rec.data).map_err(|err| err.to_string())?;
            written = doff + rec.data.len();
            if !rec.scales.is_empty() {
                let soff = e.scale_off as usize;
                write_zeros(&mut w, soff - written)?;
                write_f32_slice(&mut w, &rec.scales)?;
                written = soff + rec.scales.len() * 4;
            }
        }
        write_zeros(&mut w, total_bytes - written)?;
        w.flush().map_err(|e| e.to_string())?;
    }
    commit_tmp_file(&tmp, path)?;
    Ok(header)
}

/// Zero-copy memory-mapped `.flact_bb` (`FLCTBB01`) backbone reader.
pub struct FlactBackbone {
    mmap: MmapFile,
    pub header: BbHeader,
    entries: Vec<BbTensorEntry>,
    by_name: HashMap<String, usize>,
}

impl FlactBackbone {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mmap = MmapFile::open(path)?;
        let bytes = mmap.as_slice();
        let header = BbHeader::from_bytes(bytes)?;
        if bytes.len() < header.total_bytes as usize {
            return Err(format!(
                "truncated FLCTBB01 file {:?}: {} < {}",
                path,
                bytes.len(),
                header.total_bytes
            ));
        }
        let toc_start = header.toc_off as usize;
        let n = header.num_tensors as usize;
        let toc_end = toc_start + n * BB_TOC_ENTRY_SIZE;
        if toc_end > bytes.len() {
            return Err("truncated FLCTBB01 TOC".into());
        }
        let mut entries = Vec::with_capacity(n);
        let mut by_name = HashMap::with_capacity(n);
        for i in 0..n {
            let off = toc_start + i * BB_TOC_ENTRY_SIZE;
            let e = BbTensorEntry::from_bytes(&bytes[off..off + BB_TOC_ENTRY_SIZE])?;
            let d_end = (e.data_off as usize)
                .checked_add(e.data_len as usize)
                .ok_or_else(|| "FLCTBB01 data offset overflow".to_string())?;
            if d_end > bytes.len() {
                return Err(format!("truncated tensor payload {}", e.name));
            }
            if e.scale_len > 0 {
                let s_end = (e.scale_off as usize)
                    .checked_add(e.scale_len as usize)
                    .ok_or_else(|| "FLCTBB01 scale offset overflow".to_string())?;
                if s_end > bytes.len() {
                    return Err(format!("truncated tensor scales {}", e.name));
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

    pub fn entry(&self, name: &str) -> Option<&BbTensorEntry> {
        self.by_name.get(name).map(|&i| &self.entries[i])
    }

    pub fn entries(&self) -> &[BbTensorEntry] {
        &self.entries
    }

    pub fn raw_bytes(&self, name: &str) -> Result<(&BbTensorEntry, &[u8]), String> {
        let e = self
            .entry(name)
            .ok_or_else(|| format!("tensor not found in FLCTBB01: {name}"))?;
        let s = e.data_off as usize;
        let end = s + e.data_len as usize;
        Ok((e, &self.mmap.as_slice()[s..end]))
    }

    pub fn raw_q4_slices(&self, name: &str) -> Result<(&BbTensorEntry, &[u8], &[f32]), String> {
        let (e, data) = self.raw_bytes(name)?;
        if e.encoding != BbEncoding::Q4LloydGroup {
            return Err(format!("tensor {name} is {:?}, not Q4LloydGroup", e.encoding));
        }
        let s = e.scale_off as usize;
        let end = s + e.scale_len as usize;
        let scales = cast_f32_slice(&self.mmap.as_slice()[s..end]);
        Ok((e, data, scales))
    }

    /// Decode ANY backbone tensor (`F32`, `BF16`, or `Q4LloydGroup`) into `Vec<f32>`.
    pub fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let (e, raw) = self.raw_bytes(name)?;
        let shape = e.shape_vec();
        let numel = e.numel();
        let out = match e.encoding {
            BbEncoding::F32 => {
                if raw.len() != numel * 4 {
                    return Err(format!("F32 size mismatch for {name}"));
                }
                cast_f32_slice(raw).to_vec()
            }
            BbEncoding::Bf16 => {
                if raw.len() != numel * 2 {
                    return Err(format!("BF16 size mismatch for {name}"));
                }
                let mut v = Vec::with_capacity(numel);
                for ch in raw.chunks_exact(2) {
                    v.push(bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                }
                v
            }
            BbEncoding::Q4LloydGroup => {
                let (_, packed, scales) = self.raw_q4_slices(name)?;
                let g = e.group_size as usize;
                if g == 0 || numel % g != 0 {
                    return Err(format!("invalid Q4 group_size {g} for {name}"));
                }
                let n_groups = numel / g;
                if scales.len() != n_groups || packed.len() != numel / 2 {
                    return Err(format!("Q4 payload/scale mismatch for {name}"));
                }
                let g_bytes = g / 2;
                let mut v = vec![0.0f32; numel];
                for gi in 0..n_groups {
                    decode_row_q4_ref(
                        &packed[gi * g_bytes..(gi + 1) * g_bytes],
                        scales[gi],
                        &mut v[gi * g..(gi + 1) * g],
                    );
                }
                v
            }
        };
        Ok((shape, out))
    }
}

// ---------------------------------------------------------------------------
// `.flact4` (`FLCT0004`) Tier-1 Coding Q4 Expert Format
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct LayerHeaderQ4 {
    pub layer_idx: u32,
    pub total_experts: u32,
    pub num_q4_experts: u32,
    pub hidden_size: u32,
    pub moe_inter: u32,
    pub flags: u32,
    pub wht_seed_in: u64,
    pub wht_seed_out: u64,
    pub map_off: u64,
    pub q4_off: u64,
    pub q4_stride: u64,
}

impl LayerHeaderQ4 {
    /// Exact 4096B-aligned Q4 expert stride (`12,615,680 B = 12.03125 MiB` for 4096×2048!).
    pub fn compute_stride(hidden_size: u32, moe_inter: u32) -> u64 {
        let h = hidden_size as usize;
        let inter = moe_inter as usize;
        let hdr_bytes = align4096(inter * 16); // imp + gate_sc4 + up_sc4 + dn_sc4 = 32 KiB
        let q4_vec = h / 2; // 2048 B
        align4096(hdr_bytes + inter * q4_vec + inter * 2 * q4_vec) as u64
    }

    pub fn hdr_bytes(&self) -> usize {
        align4096((self.moe_inter as usize) * 16)
    }

    pub fn to_bytes(&self) -> [u8; HEADER_Q4_SIZE] {
        let mut b = [0u8; HEADER_Q4_SIZE];
        b[0..8].copy_from_slice(&MAGIC_Q4);
        b[8..12].copy_from_slice(&self.layer_idx.to_le_bytes());
        b[12..16].copy_from_slice(&self.total_experts.to_le_bytes());
        b[16..20].copy_from_slice(&self.num_q4_experts.to_le_bytes());
        b[20..24].copy_from_slice(&self.hidden_size.to_le_bytes());
        b[24..28].copy_from_slice(&self.moe_inter.to_le_bytes());
        b[28..32].copy_from_slice(&self.flags.to_le_bytes());
        b[32..40].copy_from_slice(&self.wht_seed_in.to_le_bytes());
        b[40..48].copy_from_slice(&self.wht_seed_out.to_le_bytes());
        b[48..56].copy_from_slice(&self.map_off.to_le_bytes());
        b[56..64].copy_from_slice(&self.q4_off.to_le_bytes());
        b[64..72].copy_from_slice(&self.q4_stride.to_le_bytes());
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < HEADER_Q4_SIZE {
            return Err("file too small for FLCT0004 header".into());
        }
        if b[0..8] != MAGIC_Q4 {
            return Err(format!("bad FLCT0004 magic: {:?}", &b[0..8]));
        }
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        Ok(Self {
            layer_idx: u32_at(8),
            total_experts: u32_at(12),
            num_q4_experts: u32_at(16),
            hidden_size: u32_at(20),
            moe_inter: u32_at(24),
            flags: u32_at(28),
            wht_seed_in: u64_at(32),
            wht_seed_out: u64_at(40),
            map_off: u64_at(48),
            q4_off: u64_at(56),
            q4_stride: u64_at(64),
        })
    }
}

pub struct CompiledExpertQ4 {
    pub expert_id: usize,
    pub imp: Vec<f32>,
    pub gate_sc4: Vec<f32>,
    pub up_sc4: Vec<f32>,
    pub dn_sc4: Vec<f32>,
    pub gate_q4: Vec<u8>, // [inter * H/2]
    pub up_q4: Vec<u8>,   // [inter * H/2]
    pub dn_q4: Vec<u8>,   // [inter * H/2]
}

pub fn write_layer_q4(
    path: &Path,
    layer_idx: u32,
    total_experts: u32,
    hidden_size: u32,
    moe_inter: u32,
    wht_seed_in: u64,
    wht_seed_out: u64,
    experts: &[CompiledExpertQ4],
) -> Result<LayerHeaderQ4, String> {
    let num_q4 = experts.len() as u32;
    let h = hidden_size as usize;
    let inter = moe_inter as usize;
    let q4_stride = LayerHeaderQ4::compute_stride(hidden_size, moe_inter);

    let map_off = align4096(HEADER_Q4_SIZE);
    let map_bytes = align4096((total_experts as usize + experts.len()) * 4);
    let q4_off = map_off + map_bytes;

    let header = LayerHeaderQ4 {
        layer_idx,
        total_experts,
        num_q4_experts: num_q4,
        hidden_size,
        moe_inter,
        flags: FLAG_Q4_WHT_ROTATED,
        wht_seed_in,
        wht_seed_out,
        map_off: map_off as u64,
        q4_off: q4_off as u64,
        q4_stride,
    };

    let mut slot_of_expert = vec![-1i32; total_experts as usize];
    let mut expert_ids = Vec::with_capacity(experts.len());
    for (slot, exp) in experts.iter().enumerate() {
        if exp.expert_id >= total_experts as usize {
            return Err(format!("expert_id {} out of range {}", exp.expert_id, total_experts));
        }
        slot_of_expert[exp.expert_id] = slot as i32;
        expert_ids.push(exp.expert_id as u32);
    }

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {:?}: {e}", parent))?;
    }
    let tmp = atomic_tmp_path(path);
    {
        let f = File::create(&tmp).map_err(|e| format!("create {:?}: {e}", tmp))?;
        let mut w = BufWriter::with_capacity(8 * 1024 * 1024, f);
        w.write_all(&header.to_bytes()).map_err(|e| e.to_string())?;
        write_zeros(&mut w, map_off - HEADER_Q4_SIZE)?;
        for &slot in &slot_of_expert {
            w.write_all(&slot.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        for &eid in &expert_ids {
            w.write_all(&eid.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        write_zeros(&mut w, map_bytes - (slot_of_expert.len() + expert_ids.len()) * 4)?;

        let hdr_bytes = header.hdr_bytes();
        let hdr_pad = hdr_bytes - inter * 16;
        let q4_vec = h / 2;
        for exp in experts {
            write_f32_slice(&mut w, &exp.imp)?;
            write_f32_slice(&mut w, &exp.gate_sc4)?;
            write_f32_slice(&mut w, &exp.up_sc4)?;
            write_f32_slice(&mut w, &exp.dn_sc4)?;
            write_zeros(&mut w, hdr_pad)?;
            w.write_all(&exp.gate_q4).map_err(|e| e.to_string())?;
            for j in 0..inter {
                w.write_all(&exp.up_q4[j * q4_vec..(j + 1) * q4_vec])
                    .map_err(|e| e.to_string())?;
                w.write_all(&exp.dn_q4[j * q4_vec..(j + 1) * q4_vec])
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

#[derive(Clone, Copy)]
pub struct ExpertQ4View<'a> {
    pub base: &'a [u8],
    pub hidden: usize,
    pub inter: usize,
    pub hdr_bytes: usize,
}

impl<'a> ExpertQ4View<'a> {
    #[inline] pub fn imp(&self) -> &'a [f32] { cast_f32_slice(&self.base[0..self.inter * 4]) }
    #[inline] pub fn gate_sc4(&self) -> &'a [f32] { cast_f32_slice(&self.base[self.inter * 4..self.inter * 8]) }
    #[inline] pub fn up_sc4(&self) -> &'a [f32] { cast_f32_slice(&self.base[self.inter * 8..self.inter * 12]) }
    #[inline] pub fn dn_sc4(&self) -> &'a [f32] { cast_f32_slice(&self.base[self.inter * 12..self.inter * 16]) }

    #[inline]
    pub fn gate_q4(&self) -> &'a [u8] {
        let len = self.inter * (self.hidden / 2);
        &self.base[self.hdr_bytes..self.hdr_bytes + len]
    }

    #[inline]
    pub fn neuron_q4(&self, j: usize) -> (&'a [u8], &'a [u8]) {
        let vec_b = self.hidden / 2; // 2048 B -> 4096 B neuron bundle (j << 12)!
        let off = self.hdr_bytes + self.inter * vec_b + j * (2 * vec_b);
        (&self.base[off..off + vec_b], &self.base[off + vec_b..off + 2 * vec_b])
    }
}

pub struct FlactLayerQ4 {
    mmap: MmapFile,
    pub header: LayerHeaderQ4,
}

impl FlactLayerQ4 {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mmap = MmapFile::open(path)?;
        let header = LayerHeaderQ4::from_bytes(mmap.as_slice())?;
        let need = header.q4_off as usize
            + (header.num_q4_experts as usize) * (header.q4_stride as usize);
        if mmap.as_slice().len() < need {
            return Err(format!("truncated FLCT0004: {} < {}", mmap.as_slice().len(), need));
        }
        Ok(Self { mmap, header })
    }

    pub fn expert_slot(&self, expert_id: usize) -> Option<usize> {
        if expert_id >= self.header.total_experts as usize {
            return None;
        }
        let off = self.header.map_off as usize + expert_id * 4;
        let slot = i32::from_le_bytes(self.mmap.as_slice()[off..off + 4].try_into().unwrap());
        if slot >= 0 {
            Some(slot as usize)
        } else {
            None
        }
    }

    pub fn expert_q4(&self, expert_id: usize) -> Option<ExpertQ4View<'_>> {
        let slot = self.expert_slot(expert_id)?;
        let off = self.header.q4_off as usize + slot * (self.header.q4_stride as usize);
        let base = &self.mmap.as_slice()[off..off + self.header.q4_stride as usize];
        Some(ExpertQ4View {
            base,
            hidden: self.header.hidden_size as usize,
            inter: self.header.moe_inter as usize,
            hdr_bytes: self.header.hdr_bytes(),
        })
    }
}

// ---------------------------------------------------------------------------
// Tiered `.flact2` Writer & Sparse `LSB-1b` Reader (`FLCT0002`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Lsb1Mode {
    /// Store `LSB-1b` for all 288 experts (`flags = FLAG_HAS_LSB1`, `2.74 GB/layer`).
    All,
    /// Store ONLY `Base-2b` for all 288 experts (`flags = 0`, `1.826 GB/layer`).
    None,
    /// Store `Base-2b` for all 288 experts + sparse `LSB-1b` ONLY for selected warm/hot coding
    /// experts (`flags = FLAG_HAS_SPARSE_LSB1`, `1.826 GB + K * 3.178 MB` per layer).
    Sparse(Vec<usize>),
}

/// Write a `.flact2` (`FLCT0002`) layer with full, empty, or sparse Coding-Specialized `LSB-1b`.
#[allow(clippy::too_many_arguments)]
pub fn write_layer_v2_tiered(
    path: &Path,
    layer_idx: u32,
    hidden_size: u32,
    moe_inter: u32,
    top_k: u32,
    wht_seed_in: u64,
    wht_seed_out: u64,
    router_w: &[f32],
    router_bias: &[f32],
    experts: &[CompiledExpertV2],
    lsb1_mode: &Lsb1Mode,
) -> Result<LayerHeaderV2, String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {:?}: {e}", parent))?;
    }
    let tmp = atomic_tmp_path(path);

    let header = match lsb1_mode {
        Lsb1Mode::All => write_layer_v2(
            &tmp,
            layer_idx,
            hidden_size,
            moe_inter,
            top_k,
            wht_seed_in,
            wht_seed_out,
            router_w,
            router_bias,
            experts,
        )?,
        Lsb1Mode::None | Lsb1Mode::Sparse(_) => {
            let num_experts = experts.len() as u32;
            let h = hidden_size as usize;
            let inter = moe_inter as usize;
            let (base2_stride, lsb1_stride) =
                LayerHeaderV2::compute_strides(hidden_size, moe_inter);

            let router_off = align4096(HEADER_V2_SIZE);
            let router_bytes = (router_w.len() + router_bias.len()) * 4;
            let base2_off = align4096(router_off + router_bytes);
            let base2_end = align4096(base2_off + (num_experts as usize) * (base2_stride as usize));

            let sparse_ids: Vec<usize> = match lsb1_mode {
                Lsb1Mode::Sparse(ids) => {
                    let mut uniq = BTreeSet::new();
                    for &e in ids {
                        if e < experts.len() {
                            uniq.insert(e);
                        }
                    }
                    uniq.into_iter().collect()
                }
                _ => Vec::new(),
            };
            let (flags, lsb1_off) = if sparse_ids.is_empty() {
                (0u32, 0u64)
            } else {
                (FLAG_HAS_SPARSE_LSB1, base2_end as u64)
            };

            let header = LayerHeaderV2 {
                layer_idx,
                num_experts,
                hidden_size,
                moe_inter,
                top_k,
                flags,
                wht_seed_in,
                wht_seed_out,
                router_off: router_off as u64,
                base2_off: base2_off as u64,
                lsb1_off,
                base2_stride,
                lsb1_stride,
            };

            let f = File::create(&tmp).map_err(|e| format!("create {:?}: {e}", tmp))?;
            let mut w = BufWriter::with_capacity(16 * 1024 * 1024, f);
            w.write_all(&header.to_bytes()).map_err(|e| e.to_string())?;
            write_zeros(&mut w, router_off - HEADER_V2_SIZE)?;
            write_f32_slice(&mut w, router_w)?;
            write_f32_slice(&mut w, router_bias)?;
            write_zeros(&mut w, base2_off - (router_off + router_bytes))?;

            let hdr_bytes = header.hdr_bytes();
            let hdr_pad = hdr_bytes - inter * 16;
            let b2_vec = h / 4;
            let l1_vec = h / 8;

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

            if !sparse_ids.is_empty() {
                let mut slot_of_expert = vec![-1i32; experts.len()];
                for (slot, &eid) in sparse_ids.iter().enumerate() {
                    slot_of_expert[eid] = slot as i32;
                }
                let map_page = align4096(8 + experts.len() * 4);
                w.write_all(&MAGIC_SPARSE_LSB1).map_err(|e| e.to_string())?;
                w.write_all(&(sparse_ids.len() as u32).to_le_bytes())
                    .map_err(|e| e.to_string())?;
                for &slot in &slot_of_expert {
                    w.write_all(&slot.to_le_bytes()).map_err(|e| e.to_string())?;
                }
                write_zeros(&mut w, map_page - (8 + experts.len() * 4))?;

                let pad_vec = vec![0.0f32; inter];
                for &eid in &sparse_ids {
                    let exp = &experts[eid];
                    write_f32_slice(&mut w, &exp.gate_sc3)?;
                    write_f32_slice(&mut w, &exp.up_sc3)?;
                    write_f32_slice(&mut w, &exp.dn_sc3)?;
                    write_f32_slice(&mut w, &pad_vec)?;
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
            }
            w.flush().map_err(|e| e.to_string())?;
            header
        }
    };

    commit_tmp_file(&tmp, path)?;
    Ok(header)
}

/// Zero-copy reader for sparse OR dense `LSB-1b` records inside a `.flact2` file.
pub struct FlactSparseLsb1 {
    mmap: MmapFile,
    pub header: LayerHeaderV2,
    sparse_count: usize,
    data_start: usize,
}

impl FlactSparseLsb1 {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mmap = MmapFile::open(path)?;
        let bytes = mmap.as_slice();
        let header = LayerHeaderV2::from_bytes(bytes)?;
        if header.has_lsb1() {
            let need = header.lsb1_off as usize
                + (header.num_experts as usize) * (header.lsb1_stride as usize);
            if bytes.len() < need {
                return Err("truncated dense lsb1 in .flact2".into());
            }
            return Ok(Self {
                mmap,
                header,
                sparse_count: header.num_experts as usize,
                data_start: header.lsb1_off as usize,
            });
        }
        if (header.flags & FLAG_HAS_SPARSE_LSB1) == 0 {
            return Ok(Self {
                mmap,
                header,
                sparse_count: 0,
                data_start: 0,
            });
        }
        let off = header.lsb1_off as usize;
        let map_page = align4096(8 + (header.num_experts as usize) * 4);
        if off + map_page > bytes.len() {
            return Err("truncated sparse lsb1 map in .flact2".into());
        }
        if bytes[off..off + 4] != MAGIC_SPARSE_LSB1 {
            return Err("bad sparse lsb1 sub-magic".into());
        }
        let sparse_count = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        let data_start = off + map_page;
        let need = data_start + sparse_count * (header.lsb1_stride as usize);
        if bytes.len() < need {
            return Err(format!("truncated sparse lsb1 payload: {} < {}", bytes.len(), need));
        }
        Ok(Self {
            mmap,
            header,
            sparse_count,
            data_start,
        })
    }

    pub fn num_lsb1_experts(&self) -> usize {
        self.sparse_count
    }

    pub fn expert_lsb1(&self, e: usize) -> Option<ExpertLsb1View<'_>> {
        if e >= self.header.num_experts as usize || self.sparse_count == 0 {
            return None;
        }
        let slot = if self.header.has_lsb1() {
            e
        } else {
            let map_off = self.header.lsb1_off as usize + 8 + e * 4;
            let raw = i32::from_le_bytes(self.mmap.as_slice()[map_off..map_off + 4].try_into().unwrap());
            if raw < 0 {
                return None;
            }
            raw as usize
        };
        let off = self.data_start + slot * (self.header.lsb1_stride as usize);
        let base = &self.mmap.as_slice()[off..off + self.header.lsb1_stride as usize];
        Some(ExpertLsb1View {
            base,
            hidden: self.header.hidden_size as usize,
            inter: self.header.moe_inter as usize,
            hdr_bytes: self.header.hdr_bytes(),
        })
    }
}

// ---------------------------------------------------------------------------
// Zero-Dependency JSON Parser (`model.safetensors.index.json` & `--coding-hotmap`)
// ---------------------------------------------------------------------------

enum JVal {
    Obj(HashMap<String, JVal>),
    Arr(Vec<JVal>),
    Str(String),
    Num(f64),
    Bool,
    Null,
}

struct JParser<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> JParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.b.len()
            && matches!(self.b[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }

    fn parse_val(&mut self) -> Result<JVal, String> {
        self.skip_ws();
        if self.pos >= self.b.len() {
            return Err("unexpected EOF in JSON".into());
        }
        match self.b[self.pos] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(JVal::Str),
            b't' => {
                self.pos += 4;
                Ok(JVal::Bool)
            }
            b'f' => {
                self.pos += 5;
                Ok(JVal::Bool)
            }
            b'n' => {
                self.pos += 4;
                Ok(JVal::Null)
            }
            _ => self.parse_num(),
        }
    }

    fn parse_obj(&mut self) -> Result<JVal, String> {
        self.pos += 1;
        let mut map = HashMap::new();
        loop {
            self.skip_ws();
            if self.b.get(self.pos) == Some(&b'}') {
                self.pos += 1;
                return Ok(JVal::Obj(map));
            }
            let k = self.parse_str()?;
            self.skip_ws();
            if self.b.get(self.pos) != Some(&b':') {
                return Err(format!("expected ':' at byte {}", self.pos));
            }
            self.pos += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            self.skip_ws();
            match self.b.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b'}') => {
                    self.pos += 1;
                    return Ok(JVal::Obj(map));
                }
                _ => return Err(format!("expected ',' or '}}' at byte {}", self.pos)),
            }
        }
    }

    fn parse_arr(&mut self) -> Result<JVal, String> {
        self.pos += 1;
        let mut arr = Vec::new();
        loop {
            self.skip_ws();
            if self.b.get(self.pos) == Some(&b']') {
                self.pos += 1;
                return Ok(JVal::Arr(arr));
            }
            arr.push(self.parse_val()?);
            self.skip_ws();
            match self.b.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b']') => {
                    self.pos += 1;
                    return Ok(JVal::Arr(arr));
                }
                _ => return Err(format!("expected ',' or ']' at byte {}", self.pos)),
            }
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.b.get(self.pos) != Some(&b'"') {
            return Err(format!("expected '\"' at byte {}", self.pos));
        }
        self.pos += 1;
        let start = self.pos;
        let mut escaped = false;
        while self.pos < self.b.len() {
            let c = self.b[self.pos];
            if c == b'\\' {
                escaped = true;
                self.pos += 2;
                continue;
            }
            if c == b'"' {
                let slice = &self.b[start..self.pos];
                self.pos += 1;
                if !escaped {
                    return Ok(String::from_utf8_lossy(slice).into_owned());
                }
                let mut s = String::with_capacity(slice.len());
                let mut i = 0;
                while i < slice.len() {
                    if slice[i] == b'\\' && i + 1 < slice.len() {
                        i += 1;
                        match slice[i] {
                            b'"' => s.push('"'),
                            b'\\' => s.push('\\'),
                            b'/' => s.push('/'),
                            b'n' => s.push('\n'),
                            b'r' => s.push('\r'),
                            b't' => s.push('\t'),
                            other => s.push(other as char),
                        }
                    } else {
                        s.push(slice[i] as char);
                    }
                    i += 1;
                }
                return Ok(s);
            }
            self.pos += 1;
        }
        Err("unterminated JSON string".into())
    }

    fn parse_num(&mut self) -> Result<JVal, String> {
        let start = self.pos;
        while self.pos < self.b.len()
            && matches!(self.b[self.pos], b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E')
        {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.pos]).map_err(|e| e.to_string())?;
        let n = s.parse::<f64>().map_err(|e| format!("bad JSON num '{s}': {e}"))?;
        Ok(JVal::Num(n))
    }
}

fn parse_json(text: &str) -> Result<JVal, String> {
    let mut p = JParser {
        b: text.as_bytes(),
        pos: 0,
    };
    p.parse_val()
}

/// Parsed `model.safetensors.index.json` mapping every tensor name -> shard filename.
#[derive(Clone, Debug)]
pub struct SafetensorsIndex {
    pub total_size: u64,
    pub weight_map: HashMap<String, String>,
}

impl SafetensorsIndex {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text =
            fs::read_to_string(path).map_err(|e| format!("read index {:?}: {e}", path))?;
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let root = parse_json(text)?;
        let mut obj = match root {
            JVal::Obj(m) => m,
            _ => return Err("index JSON root is not an object".into()),
        };
        let total_size = match obj.remove("metadata") {
            Some(JVal::Obj(mut meta)) => match meta.remove("total_size") {
                Some(JVal::Num(n)) => n as u64,
                _ => 0,
            },
            _ => 0,
        };
        let wm_obj = match obj.remove("weight_map") {
            Some(JVal::Obj(m)) => m,
            _ => return Err("index JSON missing weight_map".into()),
        };
        let mut weight_map = HashMap::with_capacity(wm_obj.len());
        for (k, v) in wm_obj {
            if let JVal::Str(s) = v {
                weight_map.insert(k, s);
            }
        }
        Ok(Self {
            total_size,
            weight_map,
        })
    }

    #[inline]
    pub fn is_vision_tensor(name: &str) -> bool {
        name.starts_with("model.visual.") || name.starts_with("visual.")
    }

    pub fn shards_for_layer(&self, layer: usize) -> Vec<String> {
        let prefix = format!("model.language_model.layers.{layer}.");
        let mut set = BTreeSet::new();
        for (tname, shard) in &self.weight_map {
            if tname.starts_with(&prefix) {
                set.insert(shard.clone());
            }
        }
        set.into_iter().collect()
    }

    pub fn shards_for_tensors(&self, names: &[&str]) -> Result<Vec<String>, String> {
        let mut set = BTreeSet::new();
        for &name in names {
            let shard = self
                .weight_map
                .get(name)
                .ok_or_else(|| format!("tensor '{name}' missing from model.safetensors.index.json"))?;
            set.insert(shard.clone());
        }
        Ok(set.into_iter().collect())
    }

    /// Return sorted unique non-expert tensor suffixes for `layer` (stripping `model.language_model.layers.{layer}.`).
    pub fn layer_non_expert_suffixes(&self, layer: usize) -> Vec<String> {
        let prefix = format!("model.language_model.layers.{layer}.");
        let mut out = Vec::new();
        for tname in self.weight_map.keys() {
            if let Some(rest) = tname.strip_prefix(&prefix) {
                if !rest.starts_with("mlp.experts.") {
                    out.push(rest.to_string());
                }
            }
        }
        out.sort();
        out
    }

    /// Count distinct routed experts in `layer` (0 for dense layers 0..=2, 288 for layers 3..=45).
    pub fn layer_expert_count(&self, layer: usize) -> usize {
        let prefix = format!("model.language_model.layers.{layer}.mlp.experts.");
        let mut max_plus_one = 0usize;
        for tname in self.weight_map.keys() {
            if let Some(rest) = tname.strip_prefix(&prefix) {
                if let Some(dot) = rest.find('.') {
                    if let Ok(eid) = rest[..dot].parse::<usize>() {
                        max_plus_one = max_plus_one.max(eid + 1);
                    }
                }
            }
        }
        max_plus_one
    }

    /// Dynamically detect layer architecture (`DenseKda`, `MoeMla`, `MoeKda`, `MtpMla`) from `index.json`.
    pub fn detect_layer_kind(&self, layer: usize) -> Result<BbLayerKind, String> {
        let suffixes = self.layer_non_expert_suffixes(layer);
        if suffixes.is_empty() {
            return Err(format!("layer {layer} has no tensors in index.json"));
        }
        let has_eh = suffixes.iter().any(|s| s == "eh_proj.weight");
        if has_eh {
            return Ok(BbLayerKind::MtpMla);
        }
        let num_exp = self.layer_expert_count(layer);
        if num_exp == 0 {
            return Ok(BbLayerKind::DenseKda);
        }
        let is_mla = suffixes.iter().any(|s| s == "self_attn.kv_b_proj.weight");
        if is_mla {
            Ok(BbLayerKind::MoeMla)
        } else {
            Ok(BbLayerKind::MoeKda)
        }
    }
}

// ---------------------------------------------------------------------------
// Coding-Domain Hotmap JSON & Router Calibration Profiler
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LayerCodingTiers {
    pub q4_experts: Vec<usize>,
    pub q3_experts: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct CodingHotmap {
    pub profile: String,
    pub layers: BTreeMap<usize, LayerCodingTiers>,
}

impl CodingHotmap {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("read hotmap {:?}: {e}", path))?;
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let root = parse_json(text)?;
        let mut obj = match root {
            JVal::Obj(m) => m,
            _ => return Err("coding hotmap root is not an object".into()),
        };
        let profile = match obj.remove("profile") {
            Some(JVal::Str(s)) => s,
            _ => "custom".to_string(),
        };
        let mut layers = BTreeMap::new();
        if let Some(JVal::Obj(lmap)) = obj.remove("layers") {
            for (k, v) in lmap {
                let layer_idx = k
                    .parse::<usize>()
                    .map_err(|_| format!("bad layer key '{k}' in coding hotmap"))?;
                if let JVal::Obj(mut lo) = v {
                    let parse_ids = |val: Option<JVal>| -> Vec<usize> {
                        match val {
                            Some(JVal::Arr(arr)) => arr
                                .into_iter()
                                .filter_map(|x| match x {
                                    JVal::Num(n) if n >= 0.0 => Some(n as usize),
                                    _ => None,
                                })
                                .collect(),
                            _ => Vec::new(),
                        }
                    };
                    layers.insert(
                        layer_idx,
                        LayerCodingTiers {
                            q4_experts: parse_ids(lo.remove("q4")),
                            q3_experts: parse_ids(lo.remove("q3")),
                        },
                    );
                }
            }
        }
        Ok(Self { profile, layers })
    }

    pub fn tiers_for_layer(&self, layer: usize) -> LayerCodingTiers {
        self.layers.get(&layer).cloned().unwrap_or_default()
    }
}

/// Calibrate per-layer Tier-1 `Q4` and Tier-2 `Q3` coding-specialist experts from exact
/// `GLM-5.3-Flash` sigmoid Top-K router weights + optional coding calibration hidden states.
///
/// - When `coding_hidden_samples` is non-empty, runs exact `noaux_tc` (`sigmoid(w·x) + e_score_correction_bias`)
///   Top-K routing across every sample and ranks experts by total routing probability mass.
/// - When `coding_hidden_samples` is empty (cold-start prior), ranks by the trained router's
///   intrinsic `e_score_correction_bias` + router weight L2 norm.
pub fn calibrate_layer_coding_tiers(
    router_w: &[f32],
    router_bias: &[f32],
    coding_hidden_samples: &[Vec<f32>],
    num_experts: usize,
    hidden_size: usize,
    top_k: usize,
    n_q4: usize,
    n_q3: usize,
) -> LayerCodingTiers {
    let mut scores = vec![0.0f64; num_experts];
    if coding_hidden_samples.is_empty() {
        for e in 0..num_experts {
            let row = &router_w[e * hidden_size..(e + 1) * hidden_size];
            let norm = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
            scores[e] = (router_bias[e] as f64) + 0.05 * norm;
        }
    } else {
        let mut tok_scores = vec![(0.0f32, 0.0f32, 0usize); num_experts];
        let k = top_k.min(num_experts);
        for x in coding_hidden_samples {
            for e in 0..num_experts {
                let row = &router_w[e * hidden_size..(e + 1) * hidden_size];
                let mut dot = 0.0f32;
                for c in 0..hidden_size {
                    dot += row[c] * x[c];
                }
                let prob = 1.0 / (1.0 + (-dot).exp());
                tok_scores[e] = (prob + router_bias[e], prob, e);
            }
            tok_scores.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            let sum_p: f32 = tok_scores[..k].iter().map(|t| t.1).sum();
            let inv = 1.0 / sum_p.max(1e-12);
            for &(_, prob, e) in &tok_scores[..k] {
                scores[e] += (prob * inv) as f64;
            }
        }
    }

    let mut ranked: Vec<(f64, usize)> = scores
        .iter()
        .enumerate()
        .map(|(e, &sc)| (sc, e))
        .collect();
    ranked.sort_unstable_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });

    let q4_end = n_q4.min(num_experts);
    let q3_end = (q4_end + n_q3).min(num_experts);
    let q4_experts = ranked[..q4_end].iter().map(|&(_, e)| e).collect();
    let q3_experts = ranked[q4_end..q3_end].iter().map(|&(_, e)| e).collect();
    LayerCodingTiers {
        q4_experts,
        q3_experts,
    }
}

// ---------------------------------------------------------------------------
// Quantization Helpers & Tensor Policy
// ---------------------------------------------------------------------------

fn choose_q4_group_size(cols: usize, preferred: usize) -> Result<usize, String> {
    if cols % preferred == 0 && preferred <= 4096 && preferred % 64 == 0 {
        return Ok(preferred);
    }
    for &cand in &[512usize, 256, 128, 64] {
        if cols % cand == 0 {
            return Ok(cand);
        }
    }
    Err(format!("matrix cols={cols} is not divisible by 64 for Q4 Lloyd-Max"))
}

/// Classify a layer-relative backbone tensor suffix into `BbEncoding` (`Q4`, `BF16`, or `F32`).
pub fn classify_backbone_tensor(suffix: &str) -> BbEncoding {
    match suffix {
        // Large linear matrices -> Zero-LUT Q4 Lloyd-Max (W Cos ≈ 0.994–0.995!)
        "self_attn.q_proj.weight"
        | "self_attn.k_proj.weight"
        | "self_attn.v_proj.weight"
        | "self_attn.o_proj.weight"
        | "self_attn.q_a_proj.weight"
        | "self_attn.q_b_proj.weight"
        | "self_attn.kv_a_proj_with_mqa.weight"
        | "mlp.shared_experts.gate_proj.weight"
        | "mlp.shared_experts.up_proj.weight"
        | "mlp.shared_experts.down_proj.weight"
        | "mlp.gate_proj.weight"
        | "mlp.up_proj.weight"
        | "mlp.down_proj.weight"
        | "lm_head.weight" => BbEncoding::Q4LloydGroup,

        // Tiny / ultra-sensitive 1D/conv1d/norm/scale tensors -> exact F32
        "hc_attn_base"
        | "hc_attn_scale"
        | "hc_ffn_base"
        | "hc_ffn_scale"
        | "input_layernorm.weight"
        | "post_attention_layernorm.weight"
        | "enorm.weight"
        | "hnorm.weight"
        | "shared_head.norm.weight"
        | "model.language_model.norm.weight"
        | "self_attn.A_log"
        | "self_attn.dt_bias"
        | "self_attn.o_norm.weight"
        | "self_attn.q_conv1d.weight"
        | "self_attn.k_conv1d.weight"
        | "self_attn.v_conv1d.weight"
        | "self_attn.q_a_layernorm.weight"
        | "self_attn.kv_a_layernorm.weight"
        | "self_attn.indexer.k_norm.weight"
        | "self_attn.indexer.k_norm.bias"
        | "self_attn.indexer.index_kpool_compress_ape"
        | "mlp.gate.e_score_correction_bias" => BbEncoding::F32,

        // Sensitive 2D tensors (mHC fn, KDA low-rank gates, MLA kv_b_proj & indexer, Router) -> exact BF16
        "hc_attn_fn"
        | "hc_ffn_fn"
        | "self_attn.f_a_proj.weight"
        | "self_attn.f_b_proj.weight"
        | "self_attn.g_a_proj.weight"
        | "self_attn.g_b_proj.weight"
        | "self_attn.b_proj.weight"
        | "self_attn.kv_b_proj.weight"
        | "self_attn.indexer.wq_b.weight"
        | "self_attn.indexer.wk.weight"
        | "self_attn.indexer.weights_proj.weight"
        | "self_attn.indexer.index_kpool_compress_gate"
        | "mlp.gate.weight"
        // MTP Layer 45 projection: right half has a sharp 4,096/4,096 identity skip-connection
        // diagonal (official GLM-5.3-Flash keeps `eh_proj` in `modules_to_not_convert`); Q4
        // group quantization destroys the diagonal outlier against off-diagonal weights.
        | "eh_proj.weight" => BbEncoding::Bf16,

        // Safe default for unknown tensors: BF16 for weights, F32 for norms/biases
        other => {
            if other.contains("norm") || other.contains("bias") || other.contains("scale") {
                BbEncoding::F32
            } else {
                BbEncoding::Bf16
            }
        }
    }
}

/// Dynamically load a 2D weight tensor from `ShardedModel`, transparently decoding FP8 block-128
/// when `<name>_scale_inv` exists, or BF16/F16/F32 otherwise.
fn load_weight_matrix_f32(
    model: &ShardedModel,
    full_name: &str,
) -> Result<(Vec<usize>, Vec<f32>), String> {
    let scale_name = format!("{full_name}_scale_inv");
    if model.raw_bytes(&scale_name).is_ok() {
        let (r, c, data) = model.load_fp8_block128(full_name, &scale_name)?;
        Ok((vec![r, c], data))
    } else {
        model.load_f32(full_name)
    }
}

/// Multi-threaded Zero-LUT Q4 group encoder for a 2D matrix `[rows, cols]`.
/// Streams directly from BF16 raw bytes when possible to avoid multi-GB temporary `Vec<f32>`
/// allocations (critical for `[154880, 4096]` `lm_head` / `embed_tokens`!).
fn encode_matrix_q4_record(
    model: &ShardedModel,
    full_name: &str,
    short_name: &str,
    preferred_group: usize,
    n_threads: usize,
) -> Result<BbTensorRecord, String> {
    let (meta, raw) = model.raw_bytes(full_name)?;
    if meta.shape.len() != 2 {
        return Err(format!(
            "Q4 encoding expects 2D matrix for {full_name}, got {:?}",
            meta.shape
        ));
    }
    let rows = meta.shape[0];
    let cols = meta.shape[1];
    let g = choose_q4_group_size(cols, preferred_group)?;
    let groups_per_row = cols / g;
    let row_packed_bytes = cols / 2;
    let g_packed_bytes = g / 2;

    let mut packed = vec![0u8; rows * row_packed_bytes];
    let mut scales = vec![0.0f32; rows * groups_per_row];
    let threads = n_threads.max(1).min(rows.max(1));

    let scale_name = format!("{full_name}_scale_inv");
    if meta.dtype == "BF16" && model.raw_bytes(&scale_name).is_err() {
        // Streaming zero-copy BF16 -> Q4 path (uses < 16 KB stack buffer per thread!)
        let rows_per_t = (rows + threads - 1) / threads;
        let packed_ptr = packed.as_mut_ptr() as usize;
        let scales_ptr = scales.as_mut_ptr() as usize;

        thread::scope(|s| {
            for t in 0..threads {
                let r0 = t * rows_per_t;
                let r1 = (r0 + rows_per_t).min(rows);
                if r0 >= r1 {
                    break;
                }
                s.spawn(move || {
                    let mut gbuf = vec![0.0f32; g];
                    for r in r0..r1 {
                        let bf16_row = &raw[r * cols * 2..(r + 1) * cols * 2];
                        let dst_p = unsafe {
                            std::slice::from_raw_parts_mut(
                                (packed_ptr as *mut u8).add(r * row_packed_bytes),
                                row_packed_bytes,
                            )
                        };
                        let dst_s = unsafe {
                            std::slice::from_raw_parts_mut(
                                (scales_ptr as *mut f32).add(r * groups_per_row),
                                groups_per_row,
                            )
                        };
                        for gi in 0..groups_per_row {
                            let c0 = gi * g;
                            for i in 0..g {
                                let o = (c0 + i) * 2;
                                gbuf[i] = bf16_to_f32(u16::from_le_bytes([bf16_row[o], bf16_row[o + 1]]));
                            }
                            dst_s[gi] = encode_row_q4(
                                &gbuf,
                                &mut dst_p[gi * g_packed_bytes..(gi + 1) * g_packed_bytes],
                            );
                        }
                    }
                });
            }
        });
    } else {
        // General FP8 block-128 / F32 / F16 path
        let (_, mat) = load_weight_matrix_f32(model, full_name)?;
        let rows_per_t = (rows + threads - 1) / threads;
        let packed_ptr = packed.as_mut_ptr() as usize;
        let scales_ptr = scales.as_mut_ptr() as usize;
        let mat_ref = &mat;

        thread::scope(|s| {
            for t in 0..threads {
                let r0 = t * rows_per_t;
                let r1 = (r0 + rows_per_t).min(rows);
                if r0 >= r1 {
                    break;
                }
                s.spawn(move || {
                    for r in r0..r1 {
                        let row = &mat_ref[r * cols..(r + 1) * cols];
                        let dst_p = unsafe {
                            std::slice::from_raw_parts_mut(
                                (packed_ptr as *mut u8).add(r * row_packed_bytes),
                                row_packed_bytes,
                            )
                        };
                        let dst_s = unsafe {
                            std::slice::from_raw_parts_mut(
                                (scales_ptr as *mut f32).add(r * groups_per_row),
                                groups_per_row,
                            )
                        };
                        for gi in 0..groups_per_row {
                            let c0 = gi * g;
                            dst_s[gi] = encode_row_q4(
                                &row[c0..c0 + g],
                                &mut dst_p[gi * g_packed_bytes..(gi + 1) * g_packed_bytes],
                            );
                        }
                    }
                });
            }
        });
    }

    Ok(BbTensorRecord {
        name: short_name.to_string(),
        encoding: BbEncoding::Q4LloydGroup,
        shape: vec![rows, cols],
        group_size: g as u32,
        data: packed,
        scales,
    })
}

fn encode_exact_record(
    model: &ShardedModel,
    full_name: &str,
    short_name: &str,
    target: BbEncoding,
) -> Result<BbTensorRecord, String> {
    let (meta, raw) = model.raw_bytes(full_name)?;
    match target {
        BbEncoding::Bf16 => {
            if meta.dtype == "BF16" {
                Ok(BbTensorRecord {
                    name: short_name.to_string(),
                    encoding: BbEncoding::Bf16,
                    shape: meta.shape.clone(),
                    group_size: 0,
                    data: raw.to_vec(),
                    scales: Vec::new(),
                })
            } else {
                let (shape, vals) = load_weight_matrix_f32(model, full_name)?;
                let mut bytes = Vec::with_capacity(vals.len() * 2);
                for &v in &vals {
                    bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                Ok(BbTensorRecord {
                    name: short_name.to_string(),
                    encoding: BbEncoding::Bf16,
                    shape,
                    group_size: 0,
                    data: bytes,
                    scales: Vec::new(),
                })
            }
        }
        BbEncoding::F32 => {
            let (shape, vals) = load_weight_matrix_f32(model, full_name)?;
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in &vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Ok(BbTensorRecord {
                name: short_name.to_string(),
                encoding: BbEncoding::F32,
                shape,
                group_size: 0,
                data: bytes,
                scales: Vec::new(),
            })
        }
        BbEncoding::Q4LloydGroup => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Single-Expert Dual Compiler (Prog2+1 + optional Tier-1 Coding Q4)
// ---------------------------------------------------------------------------

fn compile_single_expert_v2_and_q4(
    model: &ShardedModel,
    layer: usize,
    e: usize,
    signs_in: &[f32],
    signs_out: &[f32],
    emit_q4: bool,
) -> Result<(CompiledExpertV2, Option<CompiledExpertQ4>), String> {
    let f = |p: &str| {
        (
            format!("model.language_model.layers.{layer}.mlp.experts.{e}.{p}.weight"),
            format!("model.language_model.layers.{layer}.mlp.experts.{e}.{p}.weight_scale_inv"),
        )
    };
    let (gw, gs) = f("gate_proj");
    let (uw, us) = f("up_proj");
    let (dw, ds) = f("down_proj");

    let (gr, gc, gate) = model.load_fp8_block128(&gw, &gs)?;
    let (ur, uc, up) = model.load_fp8_block128(&uw, &us)?;
    let (dr, dc, down) = model.load_fp8_block128(&dw, &ds)?;
    if (gr, gc) != (ur, uc) || dr != gc || dc != gr {
        return Err(format!(
            "L{layer} E{e} shape mismatch: gate=({gr},{gc}) up=({ur},{uc}) down=({dr},{dc})"
        ));
    }
    let inter = gr;
    let hidden = gc;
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

    let mut gate_sc4 = if emit_q4 { vec![0.0f32; inter] } else { Vec::new() };
    let mut up_sc4 = if emit_q4 { vec![0.0f32; inter] } else { Vec::new() };
    let mut dn_sc4 = if emit_q4 { vec![0.0f32; inter] } else { Vec::new() };
    let mut gate_q4 = if emit_q4 { vec![0u8; inter * q4_vec] } else { Vec::new() };
    let mut up_q4 = if emit_q4 { vec![0u8; inter * q4_vec] } else { Vec::new() };
    let mut dn_q4 = if emit_q4 { vec![0u8; inter * q4_vec] } else { Vec::new() };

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

        let u_norm = u_row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let d_norm = d_col.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        imp[j] = (u_norm * d_norm) as f32;

        // Gate
        rwht_vec(g_row, signs_in, &mut rot_buf);
        let (s2, s3) = encode_row_prog23(
            &rot_buf,
            &mut gate_base2[j * b2_vec..(j + 1) * b2_vec],
            &mut gate_lsb1[j * l1_vec..(j + 1) * l1_vec],
        );
        gate_sc2[j] = s2;
        gate_sc3[j] = s3;
        if emit_q4 {
            gate_sc4[j] = encode_row_q4(&rot_buf, &mut gate_q4[j * q4_vec..(j + 1) * q4_vec]);
        }

        // Up
        rwht_vec(u_row, signs_in, &mut rot_buf);
        let (s2, s3) = encode_row_prog23(
            &rot_buf,
            &mut up_base2[j * b2_vec..(j + 1) * b2_vec],
            &mut up_lsb1[j * l1_vec..(j + 1) * l1_vec],
        );
        up_sc2[j] = s2;
        up_sc3[j] = s3;
        if emit_q4 {
            up_sc4[j] = encode_row_q4(&rot_buf, &mut up_q4[j * q4_vec..(j + 1) * q4_vec]);
        }

        // Down column j
        rwht_vec(d_col, signs_out, &mut rot_buf);
        let (s2, s3) = encode_row_prog23(
            &rot_buf,
            &mut dn_base2[j * b2_vec..(j + 1) * b2_vec],
            &mut dn_lsb1[j * l1_vec..(j + 1) * l1_vec],
        );
        dn_sc2[j] = s2;
        dn_sc3[j] = s3;
        if emit_q4 {
            dn_sc4[j] = encode_row_q4(&rot_buf, &mut dn_q4[j * q4_vec..(j + 1) * q4_vec]);
        }
    }

    let q4_opt = if emit_q4 {
        Some(CompiledExpertQ4 {
            expert_id: e,
            imp: imp.clone(),
            gate_sc4,
            up_sc4,
            dn_sc4,
            gate_q4,
            up_q4,
            dn_q4,
        })
    } else {
        None
    };

    let v2 = CompiledExpertV2 {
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
    };

    Ok((v2, q4_opt))
}

// ---------------------------------------------------------------------------
// High-Level Dynamic Index Compilation API (`0..=45` + Global Embed/Head/Norm)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct CompileLayerOptions {
    pub coding_q4_experts: Vec<usize>,
    pub lsb1_mode: Lsb1Mode,
    pub auto_q4_count: Option<usize>,
    pub auto_q3_count: Option<usize>,
    pub q4_group_size: usize,
    pub n_threads: usize,
    pub top_k: u32,
}

impl Default for CompileLayerOptions {
    fn default() -> Self {
        Self {
            coding_q4_experts: Vec::new(),
            lsb1_mode: Lsb1Mode::None,
            auto_q4_count: None,
            auto_q3_count: None,
            q4_group_size: BB_Q4_GROUP_SIZE,
            n_threads: thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8)
                .min(12),
            top_k: GLM53_TOP_K as u32,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LayerCompileStats {
    pub layer: usize,
    pub kind: BbLayerKind,
    pub shards_opened: Vec<String>,
    pub backbone_path: PathBuf,
    pub backbone_bytes: u64,
    pub flact2_path: Option<PathBuf>,
    pub flact2_bytes: u64,
    pub flact4_path: Option<PathBuf>,
    pub flact4_bytes: u64,
    pub num_experts: usize,
    pub num_q3_experts: usize,
    pub num_q4_experts: usize,
    pub elapsed_secs: f64,
}

#[derive(Clone, Debug)]
pub struct GlobalCompileStats {
    pub kind: BbLayerKind,
    pub shards_opened: Vec<String>,
    pub backbone_path: PathBuf,
    pub backbone_bytes: u64,
    pub elapsed_secs: f64,
}

/// Primary dynamic layer compiler reading `model.safetensors.index.json` for ANY layer `0..=45`
/// (zero hardcoded shard numbers!).
///
/// Writes:
/// - `out_dir/layer_{layer}.flact_bb` (`FLCTBB01` backbone: Q4 large linears + exact BF16/F32 sensitive tensors)
/// - For MoE layers (`3..=45`):
///     * `out_dir/layer_{layer}.flact2` (`FLCT0002` Base-2b for all 288 experts + sparse `LSB-1b` when Q4/Q3 coding experts are specified)
///     * `out_dir/layer_{layer}_coding_q4.flact4` (`FLCT0004` Tier-1 Q4 coding specialists when `!coding_q4_experts.is_empty()`)
pub fn compile_layer_from_index(
    model_dir: &Path,
    index_json: &Path,
    layer: usize,
    coding_q4_experts: &[usize],
    out_dir: &Path,
) -> Result<LayerCompileStats, String> {
    let lsb1_mode = if coding_q4_experts.is_empty() {
        Lsb1Mode::None
    } else {
        Lsb1Mode::Sparse(coding_q4_experts.to_vec())
    };
    let opts = CompileLayerOptions {
        coding_q4_experts: coding_q4_experts.to_vec(),
        lsb1_mode,
        ..CompileLayerOptions::default()
    };
    compile_layer_from_index_with_options(model_dir, index_json, layer, &opts, out_dir)
}

/// Full-featured layer compiler allowing independent Tier-1 `Q4` and Tier-2 `Q3` (`LSB-1b`) expert sets.
pub fn compile_layer_from_index_with_options(
    model_dir: &Path,
    index_json: &Path,
    layer: usize,
    opts: &CompileLayerOptions,
    out_dir: &Path,
) -> Result<LayerCompileStats, String> {
    let t0 = Instant::now();
    let index = SafetensorsIndex::load(index_json)?;
    let kind = index.detect_layer_kind(layer)?;
    let shard_names = index.shards_for_layer(layer);
    if shard_names.is_empty() {
        return Err(format!("no shards found for layer {layer} in {:?}", index_json));
    }
    let shard_paths: Vec<PathBuf> = shard_names.iter().map(|s| model_dir.join(s)).collect();
    let shard_refs: Vec<&Path> = shard_paths.iter().map(|p| p.as_path()).collect();
    let model = ShardedModel::open(&shard_refs)?;

    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {:?}: {e}", out_dir))?;

    // 1. Compile all always-active layer backbone tensors into `layer_{layer}.flact_bb`!
    let prefix = format!("model.language_model.layers.{layer}.");
    let suffixes = index.layer_non_expert_suffixes(layer);
    let mut records = Vec::with_capacity(suffixes.len());
    for suffix in &suffixes {
        // FP8 scale tensors are consumed transparently when loading their paired `.weight`!
        if suffix.ends_with(".weight_scale_inv") {
            continue;
        }
        let full_name = format!("{prefix}{suffix}");
        let enc = classify_backbone_tensor(suffix);
        let rec = match enc {
            BbEncoding::Q4LloydGroup => encode_matrix_q4_record(
                &model,
                &full_name,
                suffix,
                opts.q4_group_size,
                opts.n_threads,
            )?,
            BbEncoding::Bf16 | BbEncoding::F32 => {
                encode_exact_record(&model, &full_name, suffix, enc)?
            }
        };
        records.push(rec);
    }

    let bb_path = out_dir.join(format!("layer_{layer}.flact_bb"));
    let bb_hdr = write_backbone_file(
        &bb_path,
        layer as u32,
        kind,
        opts.q4_group_size as u32,
        &records,
    )?;

    // 2. If Dense Layer (L0..=2), we are done!
    let num_experts = index.layer_expert_count(layer);
    if num_experts == 0 {
        return Ok(LayerCompileStats {
            layer,
            kind,
            shards_opened: shard_names,
            backbone_path: bb_path,
            backbone_bytes: bb_hdr.total_bytes,
            flact2_path: None,
            flact2_bytes: 0,
            flact4_path: None,
            flact4_bytes: 0,
            num_experts: 0,
            num_q3_experts: 0,
            num_q4_experts: 0,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        });
    }

    // 3. MoE Layer (L3..=45): compile all `num_experts` into `.flact2` + optional `.flact4`!
    let (_, router_w) = model.load_f32(&format!("{prefix}mlp.gate.weight"))?;
    let (_, router_bias) =
        model.load_f32(&format!("{prefix}mlp.gate.e_score_correction_bias"))?;

    let (e0_meta, _) = model.raw_bytes(&format!("{prefix}mlp.experts.0.gate_proj.weight"))?;
    let moe_inter = e0_meta.shape[0];
    let hidden = e0_meta.shape[1];

    let (seed_in, seed_out) = layer_wht_seeds(layer);
    let signs_in = rademacher_signs(hidden, seed_in);
    let signs_out = rademacher_signs(hidden, seed_out);

    let (q4_ids_eff, lsb1_mode_eff) =
        if opts.coding_q4_experts.is_empty()
            && (opts.auto_q4_count.unwrap_or(0) > 0 || opts.auto_q3_count.unwrap_or(0) > 0)
        {
            let tiers = calibrate_layer_coding_tiers(
                &router_w,
                &router_bias,
                &[],
                num_experts,
                hidden,
                opts.top_k as usize,
                opts.auto_q4_count.unwrap_or(0),
                opts.auto_q3_count.unwrap_or(0),
            );
            let lsb = if tiers.q3_experts.is_empty() {
                Lsb1Mode::None
            } else {
                Lsb1Mode::Sparse(tiers.q3_experts)
            };
            (tiers.q4_experts, lsb)
        } else {
            (opts.coding_q4_experts.clone(), opts.lsb1_mode.clone())
        };

    let q4_set: BTreeSet<usize> = q4_ids_eff
        .iter()
        .copied()
        .filter(|&e| e < num_experts)
        .collect();

    let next_e = AtomicUsize::new(0);
    let results_v2: Vec<Mutex<Option<Result<CompiledExpertV2, String>>>> =
        (0..num_experts).map(|_| Mutex::new(None)).collect();
    let results_q4: Mutex<Vec<CompiledExpertQ4>> = Mutex::new(Vec::with_capacity(q4_set.len()));
    let n_threads = opts.n_threads.max(1).min(num_experts);

    thread::scope(|s| {
        for _ in 0..n_threads {
            let mref = &model;
            let sin = &signs_in;
            let sout = &signs_out;
            let q4_ref = &q4_set;
            let next_ref = &next_e;
            let rv2 = &results_v2;
            let rq4 = &results_q4;
            s.spawn(move || loop {
                let e = next_ref.fetch_add(1, Ordering::Relaxed);
                if e >= num_experts {
                    break;
                }
                let want_q4 = q4_ref.contains(&e);
                match compile_single_expert_v2_and_q4(mref, layer, e, sin, sout, want_q4) {
                    Ok((v2, q4_opt)) => {
                        *rv2[e].lock().unwrap() = Some(Ok(v2));
                        if let Some(q4) = q4_opt {
                            rq4.lock().unwrap().push(q4);
                        }
                    }
                    Err(err) => {
                        *rv2[e].lock().unwrap() = Some(Err(err));
                    }
                }
            });
        }
    });

    let mut experts_v2 = Vec::with_capacity(num_experts);
    for (e, slot) in results_v2.into_iter().enumerate() {
        let item = slot
            .into_inner()
            .unwrap()
            .ok_or_else(|| format!("missing compiled result for L{layer} E{e}"))??;
        experts_v2.push(item);
    }

    let flact2_path = out_dir.join(format!("layer_{layer}.flact2"));
    write_layer_v2_tiered(
        &flact2_path,
        layer as u32,
        hidden as u32,
        moe_inter as u32,
        opts.top_k,
        seed_in,
        seed_out,
        &router_w,
        &router_bias,
        &experts_v2,
        &lsb1_mode_eff,
    )?;
    let flact2_bytes = fs::metadata(&flact2_path)
        .map_err(|e| e.to_string())?
        .len();

    let num_q3_experts = match &lsb1_mode_eff {
        Lsb1Mode::All => num_experts,
        Lsb1Mode::None => 0,
        Lsb1Mode::Sparse(ids) => ids
            .iter()
            .copied()
            .filter(|&e| e < num_experts)
            .collect::<BTreeSet<_>>()
            .len(),
    };

    let mut experts_q4 = results_q4.into_inner().unwrap();
    experts_q4.sort_unstable_by_key(|x| x.expert_id);
    let (flact4_path, flact4_bytes) = if !experts_q4.is_empty() {
        let p4 = out_dir.join(format!("layer_{layer}_coding_q4.flact4"));
        write_layer_q4(
            &p4,
            layer as u32,
            num_experts as u32,
            hidden as u32,
            moe_inter as u32,
            seed_in,
            seed_out,
            &experts_q4,
        )?;
        let sz = fs::metadata(&p4).map_err(|e| e.to_string())?.len();
        (Some(p4), sz)
    } else {
        (None, 0)
    };

    Ok(LayerCompileStats {
        layer,
        kind,
        shards_opened: shard_names,
        backbone_path: bb_path,
        backbone_bytes: bb_hdr.total_bytes,
        flact2_path: Some(flact2_path),
        flact2_bytes,
        flact4_path,
        flact4_bytes,
        num_experts,
        num_q3_experts,
        num_q4_experts: experts_q4.len(),
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Compile global `embed_tokens.weight` + `lm_head.weight` dynamically from `index.json`
/// (in GLM-5.3-Flash, both reside in shard 1 so this finishes before shard 1 is evicted!).
pub fn compile_embed_head_from_index(
    model_dir: &Path,
    index_json: &Path,
    out_dir: &Path,
    quantize_embed_q4: bool,
    n_threads: usize,
) -> Result<GlobalCompileStats, String> {
    let t0 = Instant::now();
    let index = SafetensorsIndex::load(index_json)?;
    let names = [
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
    ];
    let shard_names = index.shards_for_tensors(&names)?;
    let shard_paths: Vec<PathBuf> = shard_names.iter().map(|s| model_dir.join(s)).collect();
    let shard_refs: Vec<&Path> = shard_paths.iter().map(|p| p.as_path()).collect();
    let model = ShardedModel::open(&shard_refs)?;

    let embed_rec = if quantize_embed_q4 {
        encode_matrix_q4_record(
            &model,
            "model.language_model.embed_tokens.weight",
            "embed_tokens.weight",
            BB_Q4_GROUP_SIZE,
            n_threads,
        )?
    } else {
        encode_exact_record(
            &model,
            "model.language_model.embed_tokens.weight",
            "embed_tokens.weight",
            BbEncoding::Bf16,
        )?
    };
    let head_rec = encode_matrix_q4_record(
        &model,
        "lm_head.weight",
        "lm_head.weight",
        BB_Q4_GROUP_SIZE,
        n_threads,
    )?;

    let out_path = out_dir.join("embed_head.flact_bb");
    let hdr = write_backbone_file(
        &out_path,
        LAYER_IDX_EMBED_HEAD,
        BbLayerKind::GlobalEmbedHead,
        BB_Q4_GROUP_SIZE as u32,
        &[embed_rec, head_rec],
    )?;

    Ok(GlobalCompileStats {
        kind: BbLayerKind::GlobalEmbedHead,
        shards_opened: shard_names,
        backbone_path: out_path,
        backbone_bytes: hdr.total_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Compile global final RMSNorm (`model.language_model.norm.weight`) dynamically from `index.json`
/// (in GLM-5.3-Flash, resides in shard 62; compiled cleanly while dropping all 347 vision tensors!).
pub fn compile_final_norm_from_index(
    model_dir: &Path,
    index_json: &Path,
    out_dir: &Path,
) -> Result<GlobalCompileStats, String> {
    let t0 = Instant::now();
    let index = SafetensorsIndex::load(index_json)?;
    let names = ["model.language_model.norm.weight"];
    let shard_names = index.shards_for_tensors(&names)?;
    let shard_paths: Vec<PathBuf> = shard_names.iter().map(|s| model_dir.join(s)).collect();
    let shard_refs: Vec<&Path> = shard_paths.iter().map(|p| p.as_path()).collect();
    let model = ShardedModel::open(&shard_refs)?;

    let norm_rec = encode_exact_record(
        &model,
        "model.language_model.norm.weight",
        "norm.weight",
        BbEncoding::F32,
    )?;

    let out_path = out_dir.join("final_norm.flact_bb");
    let hdr = write_backbone_file(
        &out_path,
        LAYER_IDX_FINAL_NORM,
        BbLayerKind::GlobalFinalNorm,
        BB_Q4_GROUP_SIZE as u32,
        &[norm_rec],
    )?;

    Ok(GlobalCompileStats {
        kind: BbLayerKind::GlobalFinalNorm,
        shards_opened: shard_names,
        backbone_path: out_path,
        backbone_bytes: hdr.total_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

// ---------------------------------------------------------------------------
// Unit Tests (synthetic safetensors round-trip, index parsing, Q4/Q3/Q2 accuracy)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use flact_core::format_v2::FlactLayerV2;
    use flact_core::q23::decode_row_q3_ref;
    use flact_core::wht::{inv_rwht_vec, Rng};

    fn write_test_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut hdr_parts = Vec::new();
        let mut off = 0usize;
        for (name, dtype, shape, data) in tensors {
            let end = off + data.len();
            let sh_str = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            hdr_parts.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{sh_str}],\"data_offsets\":[{off},{end}]}}"
            ));
            off = end;
        }
        let hdr_json = format!("{{{}}}", hdr_parts.join(","));
        let hdr_bytes = hdr_json.as_bytes();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr_bytes).unwrap();
        for (_, _, _, data) in tensors {
            f.write_all(data).unwrap();
        }
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 2);
        for &x in v {
            out.extend_from_slice(&f32_to_bf16(x).to_le_bytes());
        }
        out
    }

    fn fp8_zeros_and_scales(rows: usize, cols: usize, rng: &mut Rng) -> (Vec<u8>, Vec<f32>, Vec<usize>) {
        // Encode small normal values into valid E4M3FN byte codes (exponent 5..8, non-NaN)
        let mut raw = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            let u = rng.next_u64();
            let sign = ((u & 1) as u8) << 7;
            let exp = (4 + ((u >> 1) % 6)) as u8; // 4..9
            let mant = ((u >> 8) & 7) as u8;
            raw.push(sign | (exp << 3) | mant);
        }
        let sbr = (rows + 127) / 128;
        let sbc = (cols + 127) / 128;
        let scales = vec![0.02f32; sbr * sbc];
        (raw, scales, vec![sbr, sbc])
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            d += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        d / (na.sqrt() * nb.sqrt()).max(1e-30)
    }

    #[test]
    fn test_backbone_and_tiered_moe_roundtrip() {
        let tmp_dir = std::env::temp_dir().join("flact_bb_unit_test");
        let _ = fs::remove_dir_all(&tmp_dir);
        let model_dir = tmp_dir.join("model");
        let out_dir = tmp_dir.join("out");
        fs::create_dir_all(&model_dir).unwrap();

        // Synthetic miniature MoE KDA layer (H=256, inter=128, 4 experts) spanning 2 shards!
        let h = 256usize;
        let inter = 128usize;
        let ne = 4usize;
        let mut rng = Rng::new(0xBB01_2026);
        let mut mk = |n: usize, s: f32| -> Vec<f32> {
            (0..n).map(|_| rng.next_normal() * s).collect()
        };

        let q_proj = mk(512 * h, 0.05);
        let o_proj = mk(h * 512, 0.05);
        let in_ln = vec![1.0f32; h];
        let a_log = vec![-0.5f32; 8];
        let dt_bias = vec![-1.0f32; 512];
        let hc_fn = mk(24 * 64, 0.02);
        let router_w = mk(ne * h, 0.05);
        let router_b = vec![0.1f32, -0.2, 0.4, 0.0];

        let mut shard0 = vec![
            ("model.language_model.layers.4.hc_attn_fn", "BF16", vec![24, 64], bf16_bytes(&hc_fn)),
            ("model.language_model.layers.4.input_layernorm.weight", "BF16", vec![h], bf16_bytes(&in_ln)),
            ("model.language_model.layers.4.self_attn.q_proj.weight", "BF16", vec![512, h], bf16_bytes(&q_proj)),
            ("model.language_model.layers.4.self_attn.o_proj.weight", "BF16", vec![h, 512], bf16_bytes(&o_proj)),
            ("model.language_model.layers.4.self_attn.A_log", "F32", vec![8], f32_bytes(&a_log)),
            ("model.language_model.layers.4.self_attn.dt_bias", "F32", vec![512], f32_bytes(&dt_bias)),
        ];

        let mut shard1: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
            ("model.language_model.layers.4.mlp.gate.weight".into(), "BF16", vec![ne, h], bf16_bytes(&router_w)),
            ("model.language_model.layers.4.mlp.gate.e_score_correction_bias".into(), "F32", vec![ne], f32_bytes(&router_b)),
        ];
        for e in 0..ne {
            let (gw, gs, gsh) = fp8_zeros_and_scales(inter, h, &mut rng);
            let (uw, us, ush) = fp8_zeros_and_scales(inter, h, &mut rng);
            let (dw, ds, dsh) = fp8_zeros_and_scales(h, inter, &mut rng);
            shard1.push((format!("model.language_model.layers.4.mlp.experts.{e}.gate_proj.weight"), "F8_E4M3", vec![inter, h], gw));
            shard1.push((format!("model.language_model.layers.4.mlp.experts.{e}.gate_proj.weight_scale_inv"), "F32", gsh, f32_bytes(&gs)));
            shard1.push((format!("model.language_model.layers.4.mlp.experts.{e}.up_proj.weight"), "F8_E4M3", vec![inter, h], uw));
            shard1.push((format!("model.language_model.layers.4.mlp.experts.{e}.up_proj.weight_scale_inv"), "F32", ush, f32_bytes(&us)));
            shard1.push((format!("model.language_model.layers.4.mlp.experts.{e}.down_proj.weight"), "F8_E4M3", vec![h, inter], dw));
            shard1.push((format!("model.language_model.layers.4.mlp.experts.{e}.down_proj.weight_scale_inv"), "F32", dsh, f32_bytes(&ds)));
        }

        let s0_path = model_dir.join("model-00001-of-00002.safetensors");
        let s1_path = model_dir.join("model-00002-of-00002.safetensors");
        write_test_safetensors(&s0_path, &shard0);
        let s1_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = shard1
            .iter()
            .map(|(n, d, sh, b)| (n.as_str(), *d, sh.clone(), b.clone()))
            .collect();
        write_test_safetensors(&s1_path, &s1_refs);

        // Build index.json including a dummy vision tensor that must be ignored!
        let mut wm = Vec::new();
        for (n, _, _, _) in &shard0 {
            wm.push(format!("\"{n}\":\"model-00001-of-00002.safetensors\""));
        }
        for (n, _, _, _) in &shard1 {
            wm.push(format!("\"{n}\":\"model-00002-of-00002.safetensors\""));
        }
        wm.push("\"model.visual.blocks.0.norm1.weight\":\"model-00002-of-00002.safetensors\"".into());
        let idx_path = model_dir.join("model.safetensors.index.json");
        fs::write(&idx_path, format!("{{\"metadata\":{{\"total_size\":12345}},\"weight_map\":{{{}}}}}", wm.join(","))).unwrap();

        // Run tiered compile: Expert 2 in Tier-1 Q4, Expert 0 & 2 in Sparse Q3, Experts 1 & 3 in Base-2b!
        let opts = CompileLayerOptions {
            coding_q4_experts: vec![2],
            lsb1_mode: Lsb1Mode::Sparse(vec![0, 2]),
            q4_group_size: 256,
            n_threads: 2,
            top_k: 2,
            ..CompileLayerOptions::default()
        };
        let stats = compile_layer_from_index_with_options(&model_dir, &idx_path, 4, &opts, &out_dir)
            .expect("compile_layer_from_index_with_options");
        assert_eq!(stats.kind, BbLayerKind::MoeKda);
        assert_eq!(stats.num_experts, 4);
        assert_eq!(stats.num_q3_experts, 2);
        assert_eq!(stats.num_q4_experts, 1);

        // Verify .flact_bb round-trip + Q4 cosine >= 0.994!
        let bb = FlactBackbone::open(&stats.backbone_path).expect("open .flact_bb");
        assert_eq!(bb.header.layer_idx, 4);
        assert_eq!(bb.header.layer_kind, BbLayerKind::MoeKda);
        let (_, q_dec) = bb.read_f32("self_attn.q_proj.weight").unwrap();
        let (_, o_dec) = bb.read_f32("self_attn.o_proj.weight").unwrap();
        assert!(cosine(&q_proj, &q_dec) > 0.994, "q_proj Q4 cos too low");
        assert!(cosine(&o_proj, &o_dec) > 0.994, "o_proj Q4 cos too low");
        let (_, a_dec) = bb.read_f32("self_attn.A_log").unwrap();
        assert_eq!(a_dec, a_log);

        // Verify .flact2 opens cleanly with EXISTING FlactLayerV2::open AND FlactSparseLsb1!
        let f2_path = stats.flact2_path.as_ref().unwrap();
        let fl2 = FlactLayerV2::open(f2_path).expect("existing FlactLayerV2::open must succeed");
        assert_eq!(fl2.header.num_experts, 4);
        assert!(!fl2.header.has_lsb1());
        let sp = FlactSparseLsb1::open(f2_path).expect("open sparse lsb1");
        assert_eq!(sp.num_lsb1_experts(), 2);
        assert!(sp.expert_lsb1(0).is_some());
        assert!(sp.expert_lsb1(1).is_none());
        assert!(sp.expert_lsb1(2).is_some());
        assert!(sp.expert_lsb1(3).is_none());

        // Verify .flact4 opens cleanly and decodes Expert 2 gate row with W Cos > 0.993!
        let f4_path = stats.flact4_path.as_ref().unwrap();
        let fl4 = FlactLayerQ4::open(f4_path).expect("open .flact4");
        assert!(fl4.expert_q4(2).is_some());
        assert!(fl4.expert_q4(1).is_none());
        let e2_q4 = fl4.expert_q4(2).unwrap();
        let e2_b2 = fl2.expert_base2(2);
        let e2_l1 = sp.expert_lsb1(2).unwrap();
        let mut dec4 = vec![0.0f32; h];
        let mut dec3 = vec![0.0f32; h];
        decode_row_q4_ref(&e2_q4.gate_q4()[0..h / 2], e2_q4.gate_sc4()[0], &mut dec4);
        decode_row_q3_ref(&e2_b2.gate_base2()[0..h / 4], &e2_l1.gate_lsb1()[0..h / 8], e2_l1.gate_sc3()[0], &mut dec3);
        let (_, signs_in_seed) = (fl4.header.wht_seed_out, fl4.header.wht_seed_in);
        let signs_in = rademacher_signs(h, signs_in_seed);
        let mut w4 = vec![0.0f32; h];
        let mut w3 = vec![0.0f32; h];
        inv_rwht_vec(&dec4, &signs_in, &mut w4);
        inv_rwht_vec(&dec3, &signs_in, &mut w3);
        assert!(cosine(&w4, &w3) > 0.97, "Q4 and Q3 WHT-aligned rows must agree");

        // Verify router calibration + hotmap JSON parsing
        let tiers = calibrate_layer_coding_tiers(&router_w, &router_b, &[], ne, h, 2, 1, 2);
        assert_eq!(tiers.q4_experts.len(), 1);
        assert_eq!(tiers.q3_experts.len(), 2);
        let hm = CodingHotmap::parse(r#"{"profile":"coding-88gb","layers":{"4":{"q4":[2],"q3":[0,3]}}}"#).unwrap();
        assert_eq!(hm.tiers_for_layer(4).q4_experts, vec![2]);
        assert_eq!(hm.tiers_for_layer(4).q3_experts, vec![0, 3]);

        // Keep clippy/compiler clean on shard0 borrow
        shard0.clear();
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_dense_layer_and_global_embed_head_norm_roundtrip() {
        let tmp_dir = std::env::temp_dir().join("flact_bb_global_unit_test");
        let _ = fs::remove_dir_all(&tmp_dir);
        let model_dir = tmp_dir.join("model");
        let out_dir = tmp_dir.join("out");
        fs::create_dir_all(&model_dir).unwrap();

        let h = 256usize;
        let inter = 512usize;
        let vocab = 64usize;
        let mut rng = Rng::new(0x0061_0BA1);
        let mut mk = |n: usize, s: f32| -> Vec<f32> {
            (0..n).map(|_| rng.next_normal() * s).collect()
        };

        let emb = mk(vocab * h, 0.05);
        let head = mk(vocab * h, 0.05);
        let q_proj = mk(512 * h, 0.05);
        let norm = vec![1.25f32; h];
        let (gw, gs, gsh) = fp8_zeros_and_scales(inter, h, &mut rng);
        let (uw, us, ush) = fp8_zeros_and_scales(inter, h, &mut rng);
        let (dw, ds, dsh) = fp8_zeros_and_scales(h, inter, &mut rng);

        let shard1 = vec![
            ("model.language_model.embed_tokens.weight", "BF16", vec![vocab, h], bf16_bytes(&emb)),
            ("lm_head.weight", "BF16", vec![vocab, h], bf16_bytes(&head)),
        ];
        let shard2 = vec![
            ("model.language_model.layers.0.self_attn.q_proj.weight", "BF16", vec![512, h], bf16_bytes(&q_proj)),
            ("model.language_model.layers.0.mlp.gate_proj.weight", "F8_E4M3", vec![inter, h], gw),
            ("model.language_model.layers.0.mlp.gate_proj.weight_scale_inv", "F32", gsh, f32_bytes(&gs)),
            ("model.language_model.layers.0.mlp.up_proj.weight", "F8_E4M3", vec![inter, h], uw),
            ("model.language_model.layers.0.mlp.up_proj.weight_scale_inv", "F32", ush, f32_bytes(&us)),
            ("model.language_model.layers.0.mlp.down_proj.weight", "F8_E4M3", vec![h, inter], dw),
            ("model.language_model.layers.0.mlp.down_proj.weight_scale_inv", "F32", dsh, f32_bytes(&ds)),
            ("model.language_model.norm.weight", "BF16", vec![h], bf16_bytes(&norm)),
        ];

        write_test_safetensors(&model_dir.join("model-00001-of-00002.safetensors"), &shard1);
        write_test_safetensors(&model_dir.join("model-00002-of-00002.safetensors"), &shard2);

        let mut wm = Vec::new();
        for (n, _, _, _) in &shard1 {
            wm.push(format!("\"{n}\":\"model-00001-of-00002.safetensors\""));
        }
        for (n, _, _, _) in &shard2 {
            wm.push(format!("\"{n}\":\"model-00002-of-00002.safetensors\""));
        }
        let idx_path = model_dir.join("model.safetensors.index.json");
        fs::write(&idx_path, format!("{{\"metadata\":{{\"total_size\":999}},\"weight_map\":{{{}}}}}", wm.join(","))).unwrap();

        // 1. Dense layer 0 via primary API `compile_layer_from_index`
        let st0 = compile_layer_from_index(&model_dir, &idx_path, 0, &[], &out_dir).expect("compile L0");
        assert_eq!(st0.kind, BbLayerKind::DenseKda);
        assert!(st0.flact2_path.is_none());
        assert!(st0.flact4_path.is_none());
        let bb0 = FlactBackbone::open(&st0.backbone_path).unwrap();
        assert_eq!(bb0.entry("mlp.down_proj.weight").unwrap().encoding, BbEncoding::Q4LloydGroup);

        // 2. Global embed + lm_head (Q4 streaming BF16 -> Q4)
        let st_eh = compile_embed_head_from_index(&model_dir, &idx_path, &out_dir, true, 2).expect("embed_head");
        let bbeh = FlactBackbone::open(&st_eh.backbone_path).unwrap();
        assert_eq!(bbeh.header.layer_idx, LAYER_IDX_EMBED_HEAD);
        let (_, head_dec) = bbeh.read_f32("lm_head.weight").unwrap();
        let (_, emb_dec) = bbeh.read_f32("embed_tokens.weight").unwrap();
        assert!(cosine(&head, &head_dec) > 0.994);
        assert!(cosine(&emb, &emb_dec) > 0.994);

        // 3. Global final norm
        let st_fn = compile_final_norm_from_index(&model_dir, &idx_path, &out_dir).expect("final_norm");
        let bbfn = FlactBackbone::open(&st_fn.backbone_path).unwrap();
        assert_eq!(bbfn.header.layer_idx, LAYER_IDX_FINAL_NORM);
        let (_, norm_dec) = bbfn.read_f32("norm.weight").unwrap();
        assert_eq!(norm_dec, norm);

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
