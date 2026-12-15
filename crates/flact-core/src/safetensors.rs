use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr;

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MADV_RANDOM: i32 = 1;
const MADV_WILLNEED: i32 = 3;
const MADV_DONTNEED: i32 = 4;

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
}

/// Issue a non-blocking `madvise(MADV_WILLNEED)` hint for the 4 KiB page(s) backing `slice`.
#[inline]
pub fn advise_slice_willneed(slice: &[u8]) {
    if slice.is_empty() {
        return;
    }
    let raw = slice.as_ptr() as usize;
    let page_start = raw & !4095usize;
    let page_end = (raw + slice.len() + 4095usize) & !4095usize;
    unsafe {
        let _ = madvise(page_start as *mut c_void, page_end - page_start, MADV_WILLNEED);
    }
}

pub struct MmapFile {
    ptr: *const u8,
    len: usize,
    _file: File,
}

impl MmapFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {:?}: {e}", path))?;
        let len = file
            .metadata()
            .map_err(|e| format!("meta {:?}: {e}", path))?
            .len() as usize;
        if len == 0 {
            return Err(format!("empty file {:?}", path));
        }
        let raw = unsafe { mmap(ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if raw as isize == -1 {
            return Err(format!("mmap failed on {:?}", path));
        }
        Ok(Self {
            ptr: raw as *const u8,
            len,
            _file: file,
        })
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Advise the kernel that accesses are random (disables 128 KiB readahead amplification).
    pub fn advise_random(&self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = madvise(self.ptr as *mut c_void, self.len, MADV_RANDOM);
            }
        }
    }

    /// Release all resident page-cache pages for this mapping (e.g. after uploading to VRAM).
    pub fn advise_dontneed(&self) {
        self.advise_dontneed_range(0, self.len);
    }

    /// Release page-cache pages for `[off..off+len)` (4 KiB page-aligned inward).
    pub fn advise_dontneed_range(&self, off: usize, len: usize) {
        if self.ptr.is_null() || len == 0 || off >= self.len {
            return;
        }
        let end = off.saturating_add(len).min(self.len);
        let base = self.ptr as usize;
        let a_start = (base + off + 4095usize) & !4095usize;
        let a_end = (base + end) & !4095usize;
        if a_end > a_start {
            unsafe {
                let _ = madvise(a_start as *mut c_void, a_end - a_start, MADV_DONTNEED);
            }
        }
    }

    /// Queue async kernel readahead for `[off..off+len)` (4 KiB page-aligned outward).
    pub fn advise_willneed_range(&self, off: usize, len: usize) {
        if self.ptr.is_null() || len == 0 || off >= self.len {
            return;
        }
        let end = off.saturating_add(len).min(self.len);
        let base = self.ptr as usize;
        let a_start = (base + off) & !4095usize;
        let a_end = (base + end + 4095usize) & !4095usize;
        if a_end > a_start {
            unsafe {
                let _ = madvise(a_start as *mut c_void, a_end - a_start, MADV_WILLNEED);
            }
        }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

#[derive(Clone, Debug)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

pub struct SafetensorsShard {
    mmap: MmapFile,
    data_base: usize,
    pub tensors: HashMap<String, TensorMeta>,
}

impl SafetensorsShard {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mmap = MmapFile::open(path)?;
        let bytes = mmap.as_slice();
        if bytes.len() < 8 {
            return Err("safetensors too short".to_string());
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        let data_base = 8 + header_len;
        if data_base > bytes.len() {
            return Err("safetensors header_len out of bounds".to_string());
        }
        let header_str =
            std::str::from_utf8(&bytes[8..data_base]).map_err(|e| format!("header utf8: {e}"))?;
        let root = parse_json(header_str)?;
        let obj = match root {
            JsonVal::Obj(m) => m,
            _ => return Err("header root not object".to_string()),
        };

        let mut tensors = HashMap::with_capacity(obj.len());
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            if let JsonVal::Obj(mut t) = val {
                let dtype = match t.remove("dtype") {
                    Some(JsonVal::Str(s)) => s,
                    _ => continue,
                };
                let shape = match t.remove("shape") {
                    Some(JsonVal::Arr(arr)) => arr
                        .into_iter()
                        .filter_map(|v| match v {
                            JsonVal::Num(n) => Some(n as usize),
                            _ => None,
                        })
                        .collect(),
                    _ => continue,
                };
                let offsets = match t.remove("data_offsets") {
                    Some(JsonVal::Arr(arr)) if arr.len() == 2 => {
                        let s = match arr[0] {
                            JsonVal::Num(n) => n as usize,
                            _ => continue,
                        };
                        let e = match arr[1] {
                            JsonVal::Num(n) => n as usize,
                            _ => continue,
                        };
                        (s, e)
                    }
                    _ => continue,
                };
                tensors.insert(
                    name,
                    TensorMeta {
                        dtype,
                        shape,
                        data_start: offsets.0,
                        data_end: offsets.1,
                    },
                );
            }
        }
        Ok(Self {
            mmap,
            data_base,
            tensors,
        })
    }

    pub fn raw_bytes(&self, name: &str) -> Result<(&TensorMeta, &[u8]), String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found: {name}"))?;
        let s = self.data_base + meta.data_start;
        let e = self.data_base + meta.data_end;
        Ok((meta, &self.mmap.as_slice()[s..e]))
    }
}

pub struct ShardedModel {
    shards: Vec<SafetensorsShard>,
    index: HashMap<String, usize>,
    fp8_lut: [f32; 256],
}

impl ShardedModel {
    pub fn open(shard_paths: &[&Path]) -> Result<Self, String> {
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut index = HashMap::new();
        for (i, p) in shard_paths.iter().enumerate() {
            let shard = SafetensorsShard::open(p)?;
            for name in shard.tensors.keys() {
                index.insert(name.clone(), i);
            }
            shards.push(shard);
        }
        Ok(Self {
            shards,
            index,
            fp8_lut: build_fp8_e4m3fn_lut(),
        })
    }

    pub fn raw_bytes(&self, name: &str) -> Result<(&TensorMeta, &[u8]), String> {
        let idx = *self
            .index
            .get(name)
            .ok_or_else(|| format!("tensor missing from loaded shards: {name}"))?;
        self.shards[idx].raw_bytes(name)
    }

    /// Load F32 / BF16 / F16 tensor as Vec<f32>
    pub fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let (meta, raw) = self.raw_bytes(name)?;
        let numel: usize = meta.shape.iter().product();
        let out = match meta.dtype.as_str() {
            "F32" => {
                assert_eq!(raw.len(), numel * 4);
                let mut v = Vec::with_capacity(numel);
                for chunk in raw.chunks_exact(4) {
                    v.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                }
                v
            }
            "BF16" => {
                assert_eq!(raw.len(), numel * 2);
                let mut v = Vec::with_capacity(numel);
                for chunk in raw.chunks_exact(2) {
                    let bits = (u16::from_le_bytes([chunk[0], chunk[1]]) as u32) << 16;
                    v.push(f32::from_bits(bits));
                }
                v
            }
            "F16" => {
                assert_eq!(raw.len(), numel * 2);
                let mut v = Vec::with_capacity(numel);
                for chunk in raw.chunks_exact(2) {
                    v.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
                }
                v
            }
            other => return Err(format!("unsupported dtype {other} for load_f32({name})")),
        };
        Ok((meta.shape.clone(), out))
    }

    /// Load 2D FP8 E4M3FN matrix [rows, cols] with [128, 128] block scale_inv (F32) into Vec<f32>.
    pub fn load_fp8_block128(&self, weight_name: &str, scale_name: &str) -> Result<(usize, usize, Vec<f32>), String> {
        let (w_meta, w_raw) = self.raw_bytes(weight_name)?;
        if w_meta.dtype != "F8_E4M3" || w_meta.shape.len() != 2 {
            return Err(format!(
                "expected 2D F8_E4M3 for {weight_name}, got {} {:?}",
                w_meta.dtype, w_meta.shape
            ));
        }
        let rows = w_meta.shape[0];
        let cols = w_meta.shape[1];
        let (s_shape, scales) = self.load_f32(scale_name)?;
        let sb_r = (rows + 127) / 128;
        let sb_c = (cols + 127) / 128;
        assert_eq!(s_shape, vec![sb_r, sb_c], "scale shape mismatch for {scale_name}");

        let lut = &self.fp8_lut;
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let sr = r >> 7;
            let row_off = r * cols;
            let scale_row = &scales[sr * sb_c..(sr + 1) * sb_c];
            let w_row = &w_raw[row_off..row_off + cols];
            let o_row = &mut out[row_off..row_off + cols];
            for bc in 0..sb_c {
                let sc = scale_row[bc];
                let c0 = bc << 7;
                let c1 = (c0 + 128).min(cols);
                for c in c0..c1 {
                    o_row[c] = lut[w_row[c] as usize] * sc;
                }
            }
        }
        Ok((rows, cols, out))
    }
}

/// Exact OCP FP8 E4M3FN decode table (bias = 7, no Inf, 0x7F/0xFF = NaN -> 0.0).
pub fn build_fp8_e4m3fn_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for b in 0..256u32 {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (b >> 3) & 0x0F;
        let mant = b & 0x07;
        let val = if exp == 0 {
            if mant == 0 {
                0.0
            } else {
                // Subnormal: 2^-6 * (mant / 8) = mant * 2^-9
                (mant as f32) * (2.0f32).powi(-9)
            }
        } else if exp == 15 && mant == 7 {
            // NaN in E4M3FN
            0.0
        } else {
            let e = (exp as i32) - 7;
            (1.0 + (mant as f32) / 8.0) * (2.0f32).powi(e)
        };
        lut[b as usize] = sign * val;
    }
    lut
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as u32;
    if e == 0 {
        if m == 0 {
            f32::from_bits(s << 31)
        } else {
            let v = (m as f32) * (2.0f32).powi(-24);
            if s != 0 { -v } else { v }
        }
    } else if e == 31 {
        0.0
    } else {
        let bits = (s << 31) | (((e - 15 + 127) as u32) << 23) | (m << 13);
        f32::from_bits(bits)
    }
}

// --- Minimal zero-dependency JSON parser for safetensors headers ---

enum JsonVal {
    Obj(HashMap<String, JsonVal>),
    Arr(Vec<JsonVal>),
    Str(String),
    Num(f64),
    Bool(#[allow(dead_code)] bool),
    Null,
}

struct Parser<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.b.len() && matches!(self.b[self.pos], b' ' | b'\n' | b'\r' | b'\t') {
            self.pos += 1;
        }
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        if self.pos >= self.b.len() {
            return Err("unexpected EOF".to_string());
        }
        match self.b[self.pos] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(JsonVal::Str),
            b't' => {
                self.pos += 4;
                Ok(JsonVal::Bool(true))
            }
            b'f' => {
                self.pos += 5;
                Ok(JsonVal::Bool(false))
            }
            b'n' => {
                self.pos += 4;
                Ok(JsonVal::Null)
            }
            _ => self.parse_num(),
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '{'
        let mut map = HashMap::new();
        loop {
            self.skip_ws();
            if self.pos < self.b.len() && self.b[self.pos] == b'}' {
                self.pos += 1;
                return Ok(JsonVal::Obj(map));
            }
            let k = self.parse_str()?;
            self.skip_ws();
            if self.b.get(self.pos) != Some(&b':') {
                return Err("expected ':'".to_string());
            }
            self.pos += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            self.skip_ws();
            match self.b.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.pos)),
            }
        }
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '['
        let mut arr = Vec::new();
        loop {
            self.skip_ws();
            if self.pos < self.b.len() && self.b[self.pos] == b']' {
                self.pos += 1;
                return Ok(JsonVal::Arr(arr));
            }
            arr.push(self.parse_val()?);
            self.skip_ws();
            match self.b.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(arr));
                }
                _ => return Err(format!("expected ',' or ']' at {}", self.pos)),
            }
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.b.get(self.pos) != Some(&b'"') {
            return Err(format!("expected '\"' at {}", self.pos));
        }
        self.pos += 1;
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
                let slice = &self.b[start..self.pos];
                self.pos += 1;
                if !has_escape {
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
        Err("unterminated string".to_string())
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        while self.pos < self.b.len()
            && matches!(self.b[self.pos], b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E')
        {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.pos]).map_err(|e| e.to_string())?;
        let n = s.parse::<f64>().map_err(|e| format!("bad num '{s}': {e}"))?;
        Ok(JsonVal::Num(n))
    }
}

fn parse_json(s: &str) -> Result<JsonVal, String> {
    let mut p = Parser {
        b: s.as_bytes(),
        pos: 0,
    };
    p.parse_val()
}
