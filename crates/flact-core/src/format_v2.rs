//! `.flact` v2 (`FLCT0002`) — Zero-LUT Progressive `2+1 bit` Hardware-Adaptive MoE Format!
//!
//! Zero wasted padding, exact power-of-2 neuron bundles (`j << 11` for Base-2b, `j << 10` for LSB-1b),
//! split into TWO independently mappable sections so ONE compiled artifact adapts to ANY machine:
//!
//! File Layout (all sections 4096-byte page aligned!):
//!   [0..64)               Header (64 B):
//!                           magic:           [u8; 8] = b"FLCT0002"
//!                           layer_idx:       u32
//!                           num_experts:     u32 (288)
//!                           hidden_size:     u32 (4096)
//!                           moe_inter:       u32 (2048)
//!                           top_k:           u32 (8)
//!                           flags:           u32 (bit 0 = HAS_LSB1)
//!                           wht_seed_in:     u64
//!                           wht_seed_out:    u64
//!                           router_off:      u64 (router_w[E*H] f32 + router_bias[E] f32)
//!                           base2_off:       u64 (expert_base2[0..E], stride = 6,324,224 B = 6.03 MiB)
//!                           lsb1_off:        u64 (expert_lsb1[0..E],  stride = 3,178,496 B = 3.03 MiB)
//!                         Wait: 64 bytes doesn't fit 5 u64s + 6 u32s -> use 128-byte Header (2 cache lines)!
//!
//!   One Expert Base-2b Record (`base2_stride = 6,324,224 B` for 4096x2048, 4096B aligned):
//!     - `imp[inter]`          : f32 (8,192 B)
//!     - `gate_sc2[inter]`     : f32 (8,192 B)
//!     - `up_sc2[inter]`       : f32 (8,192 B)  <-- hoisted out of neuron bundles -> ZERO 56B waste!
//!     - `dn_sc2[inter]`       : f32 (8,192 B)  <-- total header = 32,768 B (32 KiB, page-aligned!)
//!     - `gate_base2[inter * H/4]`    : 2,097,152 B (2.00 MiB)
//!     - `neurons_base2[inter * H/2]` : 4,194,304 B (4.00 MiB) — each neuron j is EXACTLY 2048 B:
//!         `[0..1024)`    up_base2[j]  (1024 B)
//!         `[1024..2048)` dn_base2[j]  (1024 B)
//!     Total = 32 KiB + 2 MiB + 4 MiB = 6,324,224 B (exact multiple of 4096 B!)
//!
//!   One Expert LSB-1b Refinement Record (`lsb1_stride = 3,178,496 B` for 4096x2048, 4096B aligned):
//!     - `gate_sc3[inter]`     : f32 (8,192 B)
//!     - `up_sc3[inter]`       : f32 (8,192 B)
//!     - `dn_sc3[inter]`       : f32 (8,192 B)
//!     - `_pad[inter]`         : f32 (8,192 B)  <-- total header = 32,768 B (32 KiB, page-aligned!)
//!     - `gate_lsb1[inter * H/8]`     : 1,048,576 B (1.00 MiB)
//!     - `neurons_lsb1[inter * H/4]`  : 2,097,152 B (2.00 MiB) — each neuron j is EXACTLY 1024 B:
//!         `[0..512)`     up_lsb1[j]   (512 B)
//!         `[512..1024)`  dn_lsb1[j]   (512 B)
//!     Total = 32 KiB + 1 MiB + 2 MiB = 3,178,496 B (exact multiple of 4096 B!)

use crate::safetensors::MmapFile;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const MAGIC_V2: [u8; 8] = *b"FLCT0002";
pub const HEADER_V2_SIZE: usize = 128;
pub const FLAG_HAS_LSB1: u32 = 1;

#[inline]
const fn align4096(x: usize) -> usize {
    (x + 4095) & !4095
}

#[derive(Clone, Copy, Debug)]
pub struct LayerHeaderV2 {
    pub layer_idx: u32,
    pub num_experts: u32,
    pub hidden_size: u32,
    pub moe_inter: u32,
    pub top_k: u32,
    pub flags: u32,
    pub wht_seed_in: u64,
    pub wht_seed_out: u64,
    pub router_off: u64,
    pub base2_off: u64,
    pub lsb1_off: u64,
    pub base2_stride: u64,
    pub lsb1_stride: u64,
}

impl LayerHeaderV2 {
    pub fn compute_strides(hidden_size: u32, moe_inter: u32) -> (u64, u64) {
        let h = hidden_size as usize;
        let inter = moe_inter as usize;
        // Header: 4 * inter * 4 bytes (imp, gate_sc2, up_sc2, dn_sc2) -> 32 KiB for inter=2048
        let hdr_bytes = align4096(inter * 16);
        let base2_vec = h / 4; // 1024 B
        let lsb1_vec = h / 8;  // 512 B
        let base2_stride = align4096(hdr_bytes + inter * base2_vec + inter * 2 * base2_vec) as u64;
        let lsb1_stride = align4096(hdr_bytes + inter * lsb1_vec + inter * 2 * lsb1_vec) as u64;
        (base2_stride, lsb1_stride)
    }

    pub fn hdr_bytes(&self) -> usize {
        align4096((self.moe_inter as usize) * 16)
    }

    pub fn has_lsb1(&self) -> bool {
        (self.flags & FLAG_HAS_LSB1) != 0
    }

    pub fn to_bytes(&self) -> [u8; HEADER_V2_SIZE] {
        let mut b = [0u8; HEADER_V2_SIZE];
        b[0..8].copy_from_slice(&MAGIC_V2);
        b[8..12].copy_from_slice(&self.layer_idx.to_le_bytes());
        b[12..16].copy_from_slice(&self.num_experts.to_le_bytes());
        b[16..20].copy_from_slice(&self.hidden_size.to_le_bytes());
        b[20..24].copy_from_slice(&self.moe_inter.to_le_bytes());
        b[24..28].copy_from_slice(&self.top_k.to_le_bytes());
        b[28..32].copy_from_slice(&self.flags.to_le_bytes());
        b[32..40].copy_from_slice(&self.wht_seed_in.to_le_bytes());
        b[40..48].copy_from_slice(&self.wht_seed_out.to_le_bytes());
        b[48..56].copy_from_slice(&self.router_off.to_le_bytes());
        b[56..64].copy_from_slice(&self.base2_off.to_le_bytes());
        b[64..72].copy_from_slice(&self.lsb1_off.to_le_bytes());
        b[72..80].copy_from_slice(&self.base2_stride.to_le_bytes());
        b[80..88].copy_from_slice(&self.lsb1_stride.to_le_bytes());
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < HEADER_V2_SIZE {
            return Err("file too small for FLCT0002 header".into());
        }
        if &b[0..8] != &MAGIC_V2 {
            return Err(format!("bad FLCT0002 magic: {:?}", &b[0..8]));
        }
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        Ok(Self {
            layer_idx: u32_at(8),
            num_experts: u32_at(12),
            hidden_size: u32_at(16),
            moe_inter: u32_at(20),
            top_k: u32_at(24),
            flags: u32_at(28),
            wht_seed_in: u64_at(32),
            wht_seed_out: u64_at(40),
            router_off: u64_at(48),
            base2_off: u64_at(56),
            lsb1_off: u64_at(64),
            base2_stride: u64_at(72),
            lsb1_stride: u64_at(80),
        })
    }
}

pub struct CompiledExpertV2 {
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
}

fn write_f32_slice(w: &mut BufWriter<File>, data: &[f32]) -> Result<(), String> {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    w.write_all(bytes).map_err(|e| e.to_string())
}

fn write_zeros(w: &mut BufWriter<File>, n: usize) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    let zeros = [0u8; 4096];
    let mut rem = n;
    while rem > 0 {
        let chunk = rem.min(zeros.len());
        w.write_all(&zeros[..chunk]).map_err(|e| e.to_string())?;
        rem -= chunk;
    }
    Ok(())
}

/// Write a complete `.flact2` layer (Base-2b section followed by optional LSB-1b refinement section).
pub fn write_layer_v2(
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
) -> Result<LayerHeaderV2, String> {
    let num_experts = experts.len() as u32;
    let h = hidden_size as usize;
    let inter = moe_inter as usize;
    let (base2_stride, lsb1_stride) = LayerHeaderV2::compute_strides(hidden_size, moe_inter);

    let router_off = align4096(HEADER_V2_SIZE);
    let router_bytes = (router_w.len() + router_bias.len()) * 4;
    let base2_off = align4096(router_off + router_bytes);
    let lsb1_off = align4096(base2_off + (num_experts as usize) * (base2_stride as usize));

    let header = LayerHeaderV2 {
        layer_idx,
        num_experts,
        hidden_size,
        moe_inter,
        top_k,
        flags: FLAG_HAS_LSB1,
        wht_seed_in,
        wht_seed_out,
        router_off: router_off as u64,
        base2_off: base2_off as u64,
        lsb1_off: lsb1_off as u64,
        base2_stride,
        lsb1_stride,
    };

    let f = File::create(path).map_err(|e| format!("create {:?}: {e}", path))?;
    let mut w = BufWriter::with_capacity(16 * 1024 * 1024, f);

    // 1. Header + Router
    w.write_all(&header.to_bytes()).map_err(|e| e.to_string())?;
    write_zeros(&mut w, router_off - HEADER_V2_SIZE)?;
    write_f32_slice(&mut w, router_w)?;
    write_f32_slice(&mut w, router_bias)?;
    write_zeros(&mut w, base2_off - (router_off + router_bytes))?;

    let hdr_bytes = header.hdr_bytes();
    let hdr_pad = hdr_bytes - inter * 16;
    let b2_vec = h / 4;
    let l1_vec = h / 8;

    // 2. Base-2b Section (contiguous across all experts!)
    for exp in experts {
        write_f32_slice(&mut w, &exp.imp)?;
        write_f32_slice(&mut w, &exp.gate_sc2)?;
        write_f32_slice(&mut w, &exp.up_sc2)?;
        write_f32_slice(&mut w, &exp.dn_sc2)?;
        write_zeros(&mut w, hdr_pad)?;
        w.write_all(&exp.gate_base2).map_err(|e| e.to_string())?;
        // Interleave neuron bundles: exact power-of-2 [up_base2[j], dn_base2[j]]!
        for j in 0..inter {
            w.write_all(&exp.up_base2[j * b2_vec..(j + 1) * b2_vec]).map_err(|e| e.to_string())?;
            w.write_all(&exp.dn_base2[j * b2_vec..(j + 1) * b2_vec]).map_err(|e| e.to_string())?;
        }
        let written = hdr_bytes + inter * b2_vec + inter * 2 * b2_vec;
        write_zeros(&mut w, (base2_stride as usize) - written)?;
    }

    // 3. LSB-1b Refinement Section (contiguous across all experts!)
    let pad_vec = vec![0.0f32; inter];
    for exp in experts {
        write_f32_slice(&mut w, &exp.gate_sc3)?;
        write_f32_slice(&mut w, &exp.up_sc3)?;
        write_f32_slice(&mut w, &exp.dn_sc3)?;
        write_f32_slice(&mut w, &pad_vec)?;
        write_zeros(&mut w, hdr_pad)?;
        w.write_all(&exp.gate_lsb1).map_err(|e| e.to_string())?;
        for j in 0..inter {
            w.write_all(&exp.up_lsb1[j * l1_vec..(j + 1) * l1_vec]).map_err(|e| e.to_string())?;
            w.write_all(&exp.dn_lsb1[j * l1_vec..(j + 1) * l1_vec]).map_err(|e| e.to_string())?;
        }
        let written = hdr_bytes + inter * l1_vec + inter * 2 * l1_vec;
        write_zeros(&mut w, (lsb1_stride as usize) - written)?;
    }

    w.flush().map_err(|e| e.to_string())?;
    Ok(header)
}

#[inline]
fn cast_f32_slice(bytes: &[u8]) -> &[f32] {
    debug_assert_eq!(bytes.len() % 4, 0);
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) }
}

/// Zero-copy memory-mapped `.flact2` layer reader!
pub struct FlactLayerV2 {
    mmap: MmapFile,
    pub header: LayerHeaderV2,
}

impl FlactLayerV2 {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mmap = MmapFile::open(path)?;
        let header = LayerHeaderV2::from_bytes(mmap.as_slice())?;
        let need_base2 = header.base2_off as usize
            + (header.num_experts as usize) * (header.base2_stride as usize);
        if mmap.as_slice().len() < need_base2 {
            return Err(format!("truncated .flact2 base2: {} < {}", mmap.as_slice().len(), need_base2));
        }
        if header.has_lsb1() {
            let need_lsb1 = header.lsb1_off as usize
                + (header.num_experts as usize) * (header.lsb1_stride as usize);
            if mmap.as_slice().len() < need_lsb1 {
                return Err(format!("truncated .flact2 lsb1: {} < {}", mmap.as_slice().len(), need_lsb1));
            }
        }
        Ok(Self { mmap, header })
    }

    pub fn base2_slice(&self) -> &[u8] {
        let off = self.header.base2_off as usize;
        let len = (self.header.num_experts as usize) * (self.header.base2_stride as usize);
        &self.mmap.as_slice()[off..off + len]
    }

    pub fn lsb1_slice(&self) -> Option<&[u8]> {
        if !self.header.has_lsb1() {
            return None;
        }
        let off = self.header.lsb1_off as usize;
        let len = (self.header.num_experts as usize) * (self.header.lsb1_stride as usize);
        Some(&self.mmap.as_slice()[off..off + len])
    }

    #[inline]
    pub fn expert_base2(&self, e: usize) -> ExpertBase2View<'_> {
        let off = self.header.base2_off as usize + e * (self.header.base2_stride as usize);
        let base = &self.mmap.as_slice()[off..off + self.header.base2_stride as usize];
        ExpertBase2View {
            base,
            hidden: self.header.hidden_size as usize,
            inter: self.header.moe_inter as usize,
            hdr_bytes: self.header.hdr_bytes(),
        }
    }

    #[inline]
    pub fn expert_lsb1(&self, e: usize) -> Option<ExpertLsb1View<'_>> {
        if !self.header.has_lsb1() {
            return None;
        }
        let off = self.header.lsb1_off as usize + e * (self.header.lsb1_stride as usize);
        let base = &self.mmap.as_slice()[off..off + self.header.lsb1_stride as usize];
        Some(ExpertLsb1View {
            base,
            hidden: self.header.hidden_size as usize,
            inter: self.header.moe_inter as usize,
            hdr_bytes: self.header.hdr_bytes(),
        })
    }
}

#[derive(Clone, Copy)]
pub struct ExpertBase2View<'a> {
    pub base: &'a [u8],
    pub hidden: usize,
    pub inter: usize,
    pub hdr_bytes: usize,
}

impl<'a> ExpertBase2View<'a> {
    #[inline] pub fn imp(&self) -> &'a [f32] { cast_f32_slice(&self.base[0..self.inter * 4]) }
    #[inline] pub fn gate_sc2(&self) -> &'a [f32] { cast_f32_slice(&self.base[self.inter * 4..self.inter * 8]) }
    #[inline] pub fn up_sc2(&self) -> &'a [f32] { cast_f32_slice(&self.base[self.inter * 8..self.inter * 12]) }
    #[inline] pub fn dn_sc2(&self) -> &'a [f32] { cast_f32_slice(&self.base[self.inter * 12..self.inter * 16]) }

    #[inline]
    pub fn gate_base2(&self) -> &'a [u8] {
        let len = self.inter * (self.hidden / 4);
        &self.base[self.hdr_bytes..self.hdr_bytes + len]
    }

    #[inline]
    pub fn neuron_base2(&self, j: usize) -> (&'a [u8], &'a [u8]) {
        let vec_b = self.hidden / 4; // 1024 B
        let off = self.hdr_bytes + self.inter * vec_b + j * (2 * vec_b);
        (&self.base[off..off + vec_b], &self.base[off + vec_b..off + 2 * vec_b])
    }
}

#[derive(Clone, Copy)]
pub struct ExpertLsb1View<'a> {
    pub base: &'a [u8],
    pub hidden: usize,
    pub inter: usize,
    pub hdr_bytes: usize,
}

impl<'a> ExpertLsb1View<'a> {
    #[inline] pub fn gate_sc3(&self) -> &'a [f32] { cast_f32_slice(&self.base[0..self.inter * 4]) }
    #[inline] pub fn up_sc3(&self) -> &'a [f32] { cast_f32_slice(&self.base[self.inter * 4..self.inter * 8]) }
    #[inline] pub fn dn_sc3(&self) -> &'a [f32] { cast_f32_slice(&self.base[self.inter * 8..self.inter * 12]) }

    #[inline]
    pub fn gate_lsb1(&self) -> &'a [u8] {
        let len = self.inter * (self.hidden / 8);
        &self.base[self.hdr_bytes..self.hdr_bytes + len]
    }

    #[inline]
    pub fn neuron_lsb1(&self, j: usize) -> (&'a [u8], &'a [u8]) {
        let vec_b = self.hidden / 8; // 512 B
        let off = self.hdr_bytes + self.inter * vec_b + j * (2 * vec_b);
        (&self.base[off..off + vec_b], &self.base[off + vec_b..off + 2 * vec_b])
    }
}
