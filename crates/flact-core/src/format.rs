//! `.flact` v1 Binary Layer Format — Zero-Copy `mmap` Layout for E8P + 2D-Sparse Neuron-Bundled MoE
//!
//! All arrays are 64-byte aligned for direct AVX2/CUDA coalesced reads.
//!
//! File layout (1 compiled MoE layer, e.g., GLM-5.3-Flash L3/L4: 288 experts, hidden=4096, inter=2048):
//!   [0..64)      Header (64 bytes):
//!                  magic: [u8; 8] = b"FLCT0001"
//!                  layer_idx: u32
//!                  num_experts: u32     (288)
//!                  hidden_size: u32     (4096)
//!                  moe_inter: u32       (2048)
//!                  top_k: u32           (8)
//!                  wht_seed_in: u64     (deterministic Rademacher seed for gate/up input WHT)
//!                  wht_seed_out: u64    (deterministic Rademacher seed for down output WHT)
//!                  router_off: u64      (offset to router_w[num_experts * hidden] f32 + router_bias[num_experts] f32)
//!                  experts_off: u64     (offset to expert[0..num_experts] array)
//!                  expert_stride: u64   (exact byte size of one expert record, 64-byte aligned)
//!
//!   One Expert Record (`expert_stride` bytes, ~6.32 MB for 4096x2048):
//!     - `imp[moe_inter]`           : f32  (8,192 B) — neuron importance ||up[j,:]|| * ||down[:,j]||
//!     - `gate_scales[moe_inter]`   : f32  (8,192 B) — per-row E8P scale for gate_proj
//!     - `gate_codes[moe_inter * (hidden/8)]` : u16  (2,097,152 B = 2.00 MiB) — row-major E8P gate_proj
//!     - `neurons[moe_inter]`       : array of `NeuronBundle` (each 2,112 bytes, 64-byte aligned!):
//!          * `up_scale: f32`       (4 B)
//!          * `down_scale: f32`     (4 B)
//!          * `_pad: [u8; 56]`      (56 B — aligns up_codes and down_codes cleanly to 64 bytes!)
//!          * `up_codes[hidden/8]`  (1,024 B = 512 u16 — WHT-rotated row j of up_proj)
//!          * `down_codes[hidden/8]`(1,024 B = 512 u16 — WHT-rotated col j of down_proj)
//!       Total per neuron bundle = 2,112 bytes (33 cache lines).
//!       Reading top-35% (717 neurons) touches ONLY 1.51 MB of up+down sequentially in 2.1 KB bursts!

use crate::safetensors::MmapFile;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const MAGIC: [u8; 8] = *b"FLCT0001";
pub const HEADER_SIZE: usize = 64;
pub const NEURON_HDR_BYTES: usize = 64;

#[derive(Clone, Copy, Debug)]
pub struct LayerHeader {
    pub layer_idx: u32,
    pub num_experts: u32,
    pub hidden_size: u32,
    pub moe_inter: u32,
    pub top_k: u32,
    pub wht_seed_in: u64,
    pub wht_seed_out: u64,
    pub router_off: u64,
    pub experts_off: u64,
    pub expert_stride: u64,
}

impl LayerHeader {
    pub fn blocks_per_vec(&self) -> usize {
        (self.hidden_size as usize) / 8
    }

    pub fn neuron_bundle_bytes(&self) -> usize {
        let code_bytes = self.blocks_per_vec() * 2;
        NEURON_HDR_BYTES + 2 * code_bytes
    }

    pub fn compute_expert_stride(hidden_size: u32, moe_inter: u32) -> u64 {
        let inter = moe_inter as usize;
        let blocks = (hidden_size as usize) / 8;
        let imp_bytes = inter * 4;
        let gate_scales_bytes = inter * 4;
        let gate_codes_bytes = inter * blocks * 2;
        let bundle_bytes = NEURON_HDR_BYTES + 2 * blocks * 2;
        let total = imp_bytes + gate_scales_bytes + gate_codes_bytes + inter * bundle_bytes;
        align64(total) as u64
    }

    pub fn to_bytes(&self) -> [u8; HEADER_SIZE] {
        let mut b = [0u8; HEADER_SIZE];
        b[0..8].copy_from_slice(&MAGIC);
        b[8..12].copy_from_slice(&self.layer_idx.to_le_bytes());
        b[12..16].copy_from_slice(&self.num_experts.to_le_bytes());
        b[16..20].copy_from_slice(&self.hidden_size.to_le_bytes());
        b[20..24].copy_from_slice(&self.moe_inter.to_le_bytes());
        b[24..28].copy_from_slice(&self.top_k.to_le_bytes());
        // 28..32 reserved
        b[32..40].copy_from_slice(&self.wht_seed_in.to_le_bytes());
        b[40..48].copy_from_slice(&self.wht_seed_out.to_le_bytes());
        b[48..56].copy_from_slice(&self.router_off.to_le_bytes());
        b[56..64].copy_from_slice(&self.experts_off.to_le_bytes());
        // Note: expert_stride is deterministic from hidden_size & moe_inter!
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < HEADER_SIZE || b[0..8] != MAGIC {
            return Err("Invalid .flact magic header".to_string());
        }
        let layer_idx = u32::from_le_bytes(b[8..12].try_into().unwrap());
        let num_experts = u32::from_le_bytes(b[12..16].try_into().unwrap());
        let hidden_size = u32::from_le_bytes(b[16..20].try_into().unwrap());
        let moe_inter = u32::from_le_bytes(b[20..24].try_into().unwrap());
        let top_k = u32::from_le_bytes(b[24..28].try_into().unwrap());
        let wht_seed_in = u64::from_le_bytes(b[32..40].try_into().unwrap());
        let wht_seed_out = u64::from_le_bytes(b[40..48].try_into().unwrap());
        let router_off = u64::from_le_bytes(b[48..56].try_into().unwrap());
        let experts_off = u64::from_le_bytes(b[56..64].try_into().unwrap());
        let expert_stride = Self::compute_expert_stride(hidden_size, moe_inter);
        Ok(Self {
            layer_idx,
            num_experts,
            hidden_size,
            moe_inter,
            top_k,
            wht_seed_in,
            wht_seed_out,
            router_off,
            experts_off,
            expert_stride,
        })
    }
}

#[inline]
pub fn align64(n: usize) -> usize {
    (n + 63) & !63
}

/// Compiled expert payload ready to write to `.flact`.
pub struct CompiledExpert {
    pub imp: Vec<f32>,          // [moe_inter]
    pub gate_scales: Vec<f32>,  // [moe_inter]
    pub gate_codes: Vec<u16>,   // [moe_inter * (hidden/8)]
    pub up_scales: Vec<f32>,    // [moe_inter]
    pub down_scales: Vec<f32>,  // [moe_inter]
    pub up_codes: Vec<u16>,     // [moe_inter * (hidden/8)]
    pub down_codes: Vec<u16>,   // [moe_inter * (hidden/8)] (column-major: neuron j is contiguous!)
}

pub struct FlactLayerWriter {
    w: BufWriter<File>,
    pub header: LayerHeader,
    written_experts: u32,
}

impl FlactLayerWriter {
    pub fn create(
        path: &Path,
        layer_idx: u32,
        num_experts: u32,
        hidden_size: u32,
        moe_inter: u32,
        top_k: u32,
        wht_seed_in: u64,
        wht_seed_out: u64,
        router_w: &[f32],
        router_bias: &[f32],
    ) -> Result<Self, String> {
        let f = File::create(path).map_err(|e| format!("create {:?}: {e}", path))?;
        let mut w = BufWriter::with_capacity(8 * 1024 * 1024, f);

        let router_off = HEADER_SIZE as u64;
        let router_bytes = (router_w.len() + router_bias.len()) * 4;
        let experts_off = align64(HEADER_SIZE + router_bytes) as u64;
        let expert_stride = LayerHeader::compute_expert_stride(hidden_size, moe_inter);

        let header = LayerHeader {
            layer_idx,
            num_experts,
            hidden_size,
            moe_inter,
            top_k,
            wht_seed_in,
            wht_seed_out,
            router_off,
            experts_off,
            expert_stride,
        };

        w.write_all(&header.to_bytes()).map_err(|e| e.to_string())?;
        write_f32_slice(&mut w, router_w)?;
        write_f32_slice(&mut w, router_bias)?;
        let pad = (experts_off as usize) - (HEADER_SIZE + router_bytes);
        if pad > 0 {
            w.write_all(&vec![0u8; pad]).map_err(|e| e.to_string())?;
        }

        Ok(Self {
            w,
            header,
            written_experts: 0,
        })
    }

    pub fn write_expert(&mut self, exp: &CompiledExpert) -> Result<(), String> {
        let inter = self.header.moe_inter as usize;
        let blocks = self.header.blocks_per_vec();
        assert_eq!(exp.imp.len(), inter);
        assert_eq!(exp.gate_scales.len(), inter);
        assert_eq!(exp.gate_codes.len(), inter * blocks);
        assert_eq!(exp.up_codes.len(), inter * blocks);
        assert_eq!(exp.down_codes.len(), inter * blocks);

        write_f32_slice(&mut self.w, &exp.imp)?;
        write_f32_slice(&mut self.w, &exp.gate_scales)?;
        write_u16_slice(&mut self.w, &exp.gate_codes)?;

        let zero_pad = [0u8; 56];
        for j in 0..inter {
            self.w.write_all(&exp.up_scales[j].to_le_bytes()).map_err(|e| e.to_string())?;
            self.w.write_all(&exp.down_scales[j].to_le_bytes()).map_err(|e| e.to_string())?;
            self.w.write_all(&zero_pad).map_err(|e| e.to_string())?;
            write_u16_slice(&mut self.w, &exp.up_codes[j * blocks..(j + 1) * blocks])?;
            write_u16_slice(&mut self.w, &exp.down_codes[j * blocks..(j + 1) * blocks])?;
        }

        let raw_len = inter * 4 + inter * 4 + inter * blocks * 2 + inter * self.header.neuron_bundle_bytes();
        let pad = (self.header.expert_stride as usize) - raw_len;
        if pad > 0 {
            self.w.write_all(&vec![0u8; pad]).map_err(|e| e.to_string())?;
        }
        self.written_experts += 1;
        Ok(())
    }

    pub fn finish(mut self) -> Result<(), String> {
        assert_eq!(self.written_experts, self.header.num_experts);
        self.w.flush().map_err(|e| e.to_string())
    }
}

fn write_f32_slice(w: &mut BufWriter<File>, data: &[f32]) -> Result<(), String> {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    w.write_all(bytes).map_err(|e| e.to_string())
}

fn write_u16_slice(w: &mut BufWriter<File>, data: &[u16]) -> Result<(), String> {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2) };
    w.write_all(bytes).map_err(|e| e.to_string())
}

/// Zero-copy memory-mapped `.flact` layer reader!
pub struct FlactLayer {
    mmap: MmapFile,
    pub header: LayerHeader,
}

impl FlactLayer {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mmap = MmapFile::open(path)?;
        let header = LayerHeader::from_bytes(mmap.as_slice())?;
        let need = header.experts_off as usize
            + (header.num_experts as usize) * (header.expert_stride as usize);
        if mmap.as_slice().len() < need {
            return Err(format!("truncated .flact file: {} < {}", mmap.as_slice().len(), need));
        }
        Ok(Self { mmap, header })
    }

    pub fn router_weight(&self) -> &[f32] {
        let off = self.header.router_off as usize;
        let len = (self.header.num_experts as usize) * (self.header.hidden_size as usize);
        cast_f32_slice(&self.mmap.as_slice()[off..off + len * 4])
    }

    pub fn router_bias(&self) -> &[f32] {
        let n_w = (self.header.num_experts as usize) * (self.header.hidden_size as usize);
        let off = self.header.router_off as usize + n_w * 4;
        let len = self.header.num_experts as usize;
        cast_f32_slice(&self.mmap.as_slice()[off..off + len * 4])
    }

    #[inline]
    pub fn expert(&self, e: usize) -> ExpertView<'_> {
        debug_assert!(e < self.header.num_experts as usize);
        let off = self.header.experts_off as usize + e * (self.header.expert_stride as usize);
        let base = &self.mmap.as_slice()[off..off + self.header.expert_stride as usize];
        ExpertView {
            base,
            hidden: self.header.hidden_size as usize,
            inter: self.header.moe_inter as usize,
        }
    }

    pub fn expert_raw_bytes(&self, e: usize) -> &[u8] {
        let off = self.header.experts_off as usize + e * (self.header.expert_stride as usize);
        &self.mmap.as_slice()[off..off + self.header.expert_stride as usize]
    }

    pub fn experts_slice(&self) -> &[u8] {
        let off = self.header.experts_off as usize;
        let len = (self.header.num_experts as usize) * (self.header.expert_stride as usize);
        &self.mmap.as_slice()[off..off + len]
    }
}

#[derive(Clone, Copy)]
pub struct ExpertView<'a> {
    base: &'a [u8],
    pub hidden: usize,
    pub inter: usize,
}

impl<'a> ExpertView<'a> {
    #[inline]
    pub fn imp(&self) -> &'a [f32] {
        cast_f32_slice(&self.base[0..self.inter * 4])
    }

    #[inline]
    pub fn gate_scales(&self) -> &'a [f32] {
        let s = self.inter * 4;
        cast_f32_slice(&self.base[s..s + self.inter * 4])
    }

    #[inline]
    pub fn gate_codes(&self) -> &'a [u16] {
        let s = self.inter * 8;
        let len = self.inter * (self.hidden / 8);
        cast_u16_slice(&self.base[s..s + len * 2])
    }

    #[inline]
    pub fn neuron_bundle(&self, j: usize) -> (f32, f32, &'a [u16], &'a [u16]) {
        let blocks = self.hidden / 8;
        let code_bytes = blocks * 2;
        let bundle_bytes = NEURON_HDR_BYTES + 2 * code_bytes;
        let neurons_off = self.inter * 8 + self.inter * code_bytes;
        let off = neurons_off + j * bundle_bytes;
        let up_scale = f32::from_le_bytes(self.base[off..off + 4].try_into().unwrap());
        let down_scale = f32::from_le_bytes(self.base[off + 4..off + 8].try_into().unwrap());
        let up_off = off + NEURON_HDR_BYTES;
        let dn_off = up_off + code_bytes;
        let up_codes = cast_u16_slice(&self.base[up_off..up_off + code_bytes]);
        let dn_codes = cast_u16_slice(&self.base[dn_off..dn_off + code_bytes]);
        (up_scale, down_scale, up_codes, dn_codes)
    }
}

#[inline]
fn cast_f32_slice(bytes: &[u8]) -> &[f32] {
    assert_eq!(bytes.as_ptr() as usize % 4, 0);
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) }
}

#[inline]
fn cast_u16_slice(bytes: &[u8]) -> &[u16] {
    assert_eq!(bytes.as_ptr() as usize % 2, 0);
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u16, bytes.len() / 2) }
}
