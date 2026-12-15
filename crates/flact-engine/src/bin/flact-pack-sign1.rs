//! Standalone parallel `.flact2` -> `.flact1` (`Sign1` 1-bit RWHT) converter CLI.
//!
//! Converts every `layer_*.flact2` in `--compiled-dir` into an `O_DIRECT`-aligned
//! `layer_*.flact1` file (`4096 B` header + `num_experts * 3,178,496 B` contiguous `Sign1`
//! expert records) with zero recompilation and low peak RAM.
//!
//! Usage:
//!   flact-pack-sign1 --compiled-dir /path/to/compiled [--out-dir DIR] [--threads N] [--layers 3-45] [--force]

use flact_core::format_v2::{FlactLayerV2, LayerHeaderV2, HEADER_V2_SIZE};
use flact_engine::tier_dispatcher::{
    extract_sign1_into_buf, LayerHeaderV1, HEADER_V1_SIZE, MAGIC_V1,
};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

struct CliArgs {
    compiled_dir: PathBuf,
    out_dir: PathBuf,
    threads: usize,
    force: bool,
    layer_filter: Option<HashSet<u32>>,
}

fn print_usage(prog: &str) {
    eprintln!(
        "Usage: {prog} --compiled-dir <DIR> [--out-dir <DIR>] [--threads <N>] [--layers <CSV|RANGE>] [--force]\n\
         \n\
         Options:\n\
           --compiled-dir <DIR>   Directory containing layer_*.flact2 files (required)\n\
           --out-dir <DIR>        Output directory for layer_*.flact1 files (default: --compiled-dir)\n\
           --threads <N>          Worker threads per layer (default: available CPU parallelism)\n\
           --layers <SPEC>        Optional comma-separated layer IDs or inclusive ranges (e.g. 3,4,10-45)\n\
           --force                Rebuild even when an existing .flact1 passes header + size verification\n\
           -h, --help             Show this help message"
    );
}

fn parse_layer_spec(spec: &str) -> Result<HashSet<u32>, String> {
    let mut set = HashSet::new();
    for tok in spec.split(',') {
        let tok = tok.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some((a, b)) = tok.split_once('-') {
            let start: u32 = a
                .trim()
                .parse()
                .map_err(|_| format!("invalid layer range start '{a}' in '{spec}'"))?;
            let end: u32 = b
                .trim()
                .parse()
                .map_err(|_| format!("invalid layer range end '{b}' in '{spec}'"))?;
            if end < start {
                return Err(format!("inverted layer range '{tok}' in '{spec}'"));
            }
            for l in start..=end {
                set.insert(l);
            }
        } else {
            let id: u32 = tok
                .parse()
                .map_err(|_| format!("invalid layer id '{tok}' in '{spec}'"))?;
            set.insert(id);
        }
    }
    Ok(set)
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let args: Vec<String> = std::env::args().collect();
    let prog = args
        .first()
        .map(String::as_str)
        .unwrap_or("flact-pack-sign1");

    let mut compiled_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut threads: usize = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(6);
    let mut force = false;
    let mut layer_filter: Option<HashSet<u32>> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage(prog);
                return Ok(None);
            }
            "--compiled-dir" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--compiled-dir requires a path".to_string())?;
                compiled_dir = Some(PathBuf::from(v));
            }
            "--out-dir" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--out-dir requires a path".to_string())?;
                out_dir = Some(PathBuf::from(v));
            }
            "--threads" | "-j" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--threads requires an integer".to_string())?;
                threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --threads value '{v}'"))?
                    .max(1);
            }
            "--layers" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--layers requires a layer list/range".to_string())?;
                layer_filter = Some(parse_layer_spec(v)?);
            }
            "--force" => {
                force = true;
            }
            other => {
                return Err(format!("unknown argument '{other}' (pass --help for usage)"));
            }
        }
        i += 1;
    }

    let compiled_dir = compiled_dir
        .ok_or_else(|| "--compiled-dir is required (pass --help for usage)".to_string())?;
    let out_dir = out_dir.unwrap_or_else(|| compiled_dir.clone());

    Ok(Some(CliArgs {
        compiled_dir,
        out_dir,
        threads,
        force,
        layer_filter,
    }))
}

#[derive(Debug)]
struct DiscoveredLayer {
    layer_num: u32,
    src_path: PathBuf,
    dst_path: PathBuf,
}

fn parse_layer_filename(file_name: &str) -> Option<(u32, &str)> {
    let stem = file_name.strip_suffix(".flact2")?;
    let digits = stem.strip_prefix("layer_")?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let layer_num = digits.parse::<u32>().ok()?;
    Some((layer_num, stem))
}

fn discover_flact2_layers(
    compiled_dir: &Path,
    out_dir: &Path,
    filter: Option<&HashSet<u32>>,
) -> Result<Vec<DiscoveredLayer>, String> {
    let entries = fs::read_dir(compiled_dir)
        .map_err(|e| format!("read_dir({}): {e}", compiled_dir.display()))?;
    let mut layers = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry error: {e}"))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some((layer_num, stem)) = parse_layer_filename(name) else {
            continue;
        };
        if let Some(f) = filter {
            if !f.contains(&layer_num) {
                continue;
            }
        }
        let dst_path = out_dir.join(format!("{stem}.flact1"));
        layers.push(DiscoveredLayer {
            layer_num,
            src_path: path,
            dst_path,
        });
    }
    layers.sort_by_key(|l| l.layer_num);
    Ok(layers)
}

fn read_v2_header(path: &Path) -> Result<LayerHeaderV2, String> {
    let mut f = File::open(path).map_err(|e| format!("open({}): {e}", path.display()))?;
    let mut buf = [0u8; HEADER_V2_SIZE];
    f.read_exact(&mut buf)
        .map_err(|e| format!("read header({}): {e}", path.display()))?;
    LayerHeaderV2::from_bytes(&buf)
}

/// Verify an existing `.flact1` file matches the source `.flact2` header metadata and exact file size.
fn verify_flact1_matches_v2(v1_path: &Path, v2_hdr: &LayerHeaderV2) -> Result<LayerHeaderV1, String> {
    let meta = fs::metadata(v1_path)
        .map_err(|e| format!("stat({}): {e}", v1_path.display()))?;
    let mut f = File::open(v1_path).map_err(|e| format!("open({}): {e}", v1_path.display()))?;
    let mut buf = [0u8; HEADER_V1_SIZE];
    f.read_exact(&mut buf)
        .map_err(|e| format!("read header({}): {e}", v1_path.display()))?;
    let v1_hdr = LayerHeaderV1::from_bytes(&buf)?;

    let expected = LayerHeaderV1::new(
        v2_hdr.layer_idx,
        v2_hdr.num_experts,
        v2_hdr.hidden_size,
        v2_hdr.moe_inter,
        v2_hdr.wht_seed_in,
        v2_hdr.wht_seed_out,
    );
    if v1_hdr != expected {
        return Err(format!(
            "header mismatch in {}: got {:?}, expected {:?}",
            v1_path.display(),
            v1_hdr,
            expected
        ));
    }
    if &buf[0..8] != &MAGIC_V1 {
        return Err(format!("bad magic in {}", v1_path.display()));
    }
    let expected_len = expected.expected_file_len();
    if meta.len() != expected_len {
        return Err(format!(
            "size mismatch in {}: got {} B, expected {} B",
            v1_path.display(),
            meta.len(),
            expected_len
        ));
    }
    Ok(v1_hdr)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PackOutcome {
    SkippedValid { bytes: u64, num_experts: u32 },
    Packed { bytes: u64, num_experts: u32 },
}

fn pack_layer_v2_to_v1(
    src_path: &Path,
    dst_path: &Path,
    threads: usize,
    force: bool,
) -> Result<PackOutcome, String> {
    let v2_hdr = read_v2_header(src_path)?;
    if !force && dst_path.exists() {
        if let Ok(v1_hdr) = verify_flact1_matches_v2(dst_path, &v2_hdr) {
            return Ok(PackOutcome::SkippedValid {
                bytes: v1_hdr.expected_file_len(),
                num_experts: v1_hdr.num_experts,
            });
        }
    }

    if let Some(parent) = dst_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all({}): {e}", parent.display()))?;
        }
    }

    let flact = FlactLayerV2::open(src_path)?;
    let hdr = &flact.header;
    let num_experts = hdr.num_experts as usize;
    let v1_hdr = LayerHeaderV1::new(
        hdr.layer_idx,
        hdr.num_experts,
        hdr.hidden_size,
        hdr.moe_inter,
        hdr.wht_seed_in,
        hdr.wht_seed_out,
    );
    let stride = v1_hdr.sign1_stride as usize;

    let tmp_path = dst_path.with_extension("flact1.tmp");
    let res = (|| -> Result<(), String> {
        let out_file = File::create(&tmp_path)
            .map_err(|e| format!("create({}): {e}", tmp_path.display()))?;
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, out_file);
        writer
            .write_all(&v1_hdr.to_bytes())
            .map_err(|e| format!("write header({}): {e}", tmp_path.display()))?;

        let n_threads = threads.max(1).min(num_experts.max(1));
        let chunk_experts = (n_threads * 2).min(num_experts.max(1)).min(32);
        let mut chunk_buf = vec![0u8; chunk_experts * stride];

        let mut base_eid = 0usize;
        while base_eid < num_experts {
            let cur = (num_experts - base_eid).min(chunk_experts);
            let active_buf = &mut chunk_buf[..cur * stride];
            let next_local = AtomicUsize::new(0);
            let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
            let flact_ref = &flact;

            // Divide `active_buf` into `cur` independent `stride`-byte expert slices and extract in parallel!
            let mut slices: Vec<(usize, &mut [u8])> = active_buf
                .chunks_exact_mut(stride)
                .enumerate()
                .map(|(i, sl)| (base_eid + i, sl))
                .collect();

            if n_threads <= 1 || cur <= 1 {
                for (eid, dst) in &mut slices {
                    let view = flact_ref.expert_base2(*eid);
                    extract_sign1_into_buf(&view, dst)?;
                }
            } else {
                let workers = n_threads.min(cur);
                // Partition slices evenly across workers for zero-overhead parallel extraction.
                let per_worker = cur.div_ceil(workers);
                std::thread::scope(|s| {
                    let next_ref = &next_local;
                    let err_ref = &first_err;
                    for group in slices.chunks_mut(per_worker) {
                        s.spawn(move || {
                            for (eid, dst) in group.iter_mut() {
                                let view = flact_ref.expert_base2(*eid);
                                if let Err(e) = extract_sign1_into_buf(&view, dst) {
                                    let mut lk = err_ref.lock().unwrap();
                                    if lk.is_none() {
                                        *lk = Some(format!("layer {} exp {}: {e}", hdr.layer_idx, *eid));
                                    }
                                    return;
                                }
                                next_ref.fetch_add(1, Ordering::Relaxed);
                            }
                        });
                    }
                });
                if let Some(e) = first_err.into_inner().unwrap() {
                    return Err(e);
                }
            }

            writer
                .write_all(active_buf)
                .map_err(|e| format!("write body({}): {e}", tmp_path.display()))?;
            base_eid += cur;
        }

        writer
            .flush()
            .map_err(|e| format!("flush({}): {e}", tmp_path.display()))?;
        drop(writer);

        // Verify tmp file before atomic rename!
        verify_flact1_matches_v2(&tmp_path, hdr)?;
        fs::rename(&tmp_path, dst_path).map_err(|e| {
            format!(
                "rename({} -> {}): {e}",
                tmp_path.display(),
                dst_path.display()
            )
        })?;
        // Final post-rename verification on destination file
        verify_flact1_matches_v2(dst_path, hdr)?;
        Ok(())
    })();

    if let Err(e) = res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    Ok(PackOutcome::Packed {
        bytes: v1_hdr.expected_file_len(),
        num_experts: v1_hdr.num_experts,
    })
}

fn main() {
    let args = match parse_args() {
        Ok(Some(a)) => a,
        Ok(None) => return,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    let layers = match discover_flact2_layers(
        &args.compiled_dir,
        &args.out_dir,
        args.layer_filter.as_ref(),
    ) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };

    if layers.is_empty() {
        eprintln!(
            "error: no layer_*.flact2 files found in {}",
            args.compiled_dir.display()
        );
        std::process::exit(1);
    }

    println!(
        "flact-pack-sign1: {} layer(s), threads={}, force={}, src={}, dst={}",
        layers.len(),
        args.threads,
        args.force,
        args.compiled_dir.display(),
        args.out_dir.display()
    );

    let t_all = Instant::now();
    let mut n_packed = 0usize;
    let mut n_skipped = 0usize;
    let mut total_written_bytes = 0u64;

    for layer in &layers {
        let t0 = Instant::now();
        match pack_layer_v2_to_v1(&layer.src_path, &layer.dst_path, args.threads, args.force) {
            Ok(PackOutcome::SkippedValid { bytes, num_experts }) => {
                n_skipped += 1;
                println!(
                    "  layer {:02}: skip (valid .flact1, {} experts, {:.1} MiB)",
                    layer.layer_num,
                    num_experts,
                    bytes as f64 / (1024.0 * 1024.0)
                );
            }
            Ok(PackOutcome::Packed { bytes, num_experts }) => {
                n_packed += 1;
                total_written_bytes += bytes;
                let dt = t0.elapsed().as_secs_f64();
                let mib = bytes as f64 / (1024.0 * 1024.0);
                let gib_s = if dt > 0.0 {
                    (bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / dt
                } else {
                    0.0
                };
                println!(
                    "  layer {:02}: packed {} experts -> {:.1} MiB in {:.2}s ({:.2} GiB/s)",
                    layer.layer_num, num_experts, mib, dt, gib_s
                );
            }
            Err(e) => {
                eprintln!(
                    "error converting layer {} ({}): {e}",
                    layer.layer_num,
                    layer.src_path.display()
                );
                std::process::exit(1);
            }
        }
    }

    let dt_all = t_all.elapsed().as_secs_f64();
    println!(
        "flact-pack-sign1: done in {:.2}s — packed={}, skipped={}, written={:.2} GiB",
        dt_all,
        n_packed,
        n_skipped,
        total_written_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use flact_core::format_v2::{write_layer_v2, CompiledExpertV2};
    use flact_core::q23::encode_row_prog23;
    use flact_core::wht::Rng;
    use flact_engine::tier_dispatcher::{
        extract_sign1_from_base2, NvmeColdReader, HIDDEN, MOE_INTER, SIGN1_EXPERT_BYTES,
    };

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_compiled_expert(seed: u64) -> CompiledExpertV2 {
        let mut rng = Rng::new(seed);
        let mut row = vec![0.0f32; HIDDEN];
        for v in &mut row {
            *v = rng.next_normal() * 0.03;
        }
        let mut b2 = vec![0u8; HIDDEN / 4];
        let mut l1 = vec![0u8; HIDDEN / 8];
        let (sc2, sc3) = encode_row_prog23(&row, &mut b2, &mut l1);

        let mut gate_b2 = vec![0u8; MOE_INTER * (HIDDEN / 4)];
        let mut up_b2 = vec![0u8; MOE_INTER * (HIDDEN / 4)];
        let mut dn_b2 = vec![0u8; MOE_INTER * (HIDDEN / 4)];
        let mut gate_l1 = vec![0u8; MOE_INTER * (HIDDEN / 8)];
        let mut up_l1 = vec![0u8; MOE_INTER * (HIDDEN / 8)];
        let mut dn_l1 = vec![0u8; MOE_INTER * (HIDDEN / 8)];
        for j in 0..MOE_INTER {
            gate_b2[j * 1024..(j + 1) * 1024].copy_from_slice(&b2);
            up_b2[j * 1024..(j + 1) * 1024].copy_from_slice(&b2);
            dn_b2[j * 1024..(j + 1) * 1024].copy_from_slice(&b2);
            gate_l1[j * 512..(j + 1) * 512].copy_from_slice(&l1);
            up_l1[j * 512..(j + 1) * 512].copy_from_slice(&l1);
            dn_l1[j * 512..(j + 1) * 512].copy_from_slice(&l1);
        }

        CompiledExpertV2 {
            imp: (0..MOE_INTER).map(|j| 0.5 + (j as f32) * 1e-4).collect(),
            gate_sc2: vec![sc2; MOE_INTER],
            up_sc2: vec![sc2 * 0.9; MOE_INTER],
            dn_sc2: vec![sc2 * 1.1; MOE_INTER],
            gate_base2: gate_b2,
            up_base2: up_b2,
            dn_base2: dn_b2,
            gate_sc3: vec![sc3; MOE_INTER],
            up_sc3: vec![sc3 * 0.9; MOE_INTER],
            dn_sc3: vec![sc3 * 1.1; MOE_INTER],
            gate_lsb1: gate_l1,
            up_lsb1: up_l1,
            dn_lsb1: dn_l1,
        }
    }

    #[test]
    fn test_pack_sign1_roundtrip_skip_force_and_repair() {
        let dir = std::env::temp_dir().join(format!(
            "flact_pack_sign1_test_{}",
            std::process::id()
        ));
        let _guard = TempDirGuard(dir.clone());
        fs::create_dir_all(&dir).unwrap();

        let src = dir.join("layer_03.flact2");
        let n_exp = 4usize;
        let compiled: Vec<CompiledExpertV2> = (0..n_exp)
            .map(|e| make_compiled_expert(0x9AC4_0001 + (e as u64) * 17))
            .collect();
        let router_w = vec![0.0f32; n_exp * HIDDEN];
        let router_b = vec![0.0f32; n_exp];
        write_layer_v2(
            &src,
            3,
            HIDDEN as u32,
            MOE_INTER as u32,
            8,
            0xAAAA,
            0xBBBB,
            &router_w,
            &router_b,
            &compiled,
        )
        .unwrap();

        let discovered = discover_flact2_layers(&dir, &dir, None).unwrap();
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].layer_num, 3);
        let dst = &discovered[0].dst_path;
        assert_eq!(dst.file_name().unwrap().to_str().unwrap(), "layer_03.flact1");

        // 1. Fresh pack with 4 threads
        let out1 = pack_layer_v2_to_v1(&src, dst, 4, false).unwrap();
        let expected_bytes = (HEADER_V1_SIZE + n_exp * SIGN1_EXPERT_BYTES) as u64;
        assert_eq!(
            out1,
            PackOutcome::Packed {
                bytes: expected_bytes,
                num_experts: n_exp as u32
            }
        );

        // Verify byte-for-byte match against `extract_sign1_from_base2` via `NvmeColdReader`!
        let flact = FlactLayerV2::open(&src).unwrap();
        let mut reader = NvmeColdReader::new_sign1(4, 6).unwrap();
        reader.register_layer_sign1_file(3, dst).unwrap();
        assert!(reader.is_layer_sign1(3));
        {
            let batch = reader.submit_cold_reads(3, &[0, 1, 2, 3]).unwrap();
            for eid in 0..n_exp {
                let got = reader.wait_and_get_buf(&batch, eid).unwrap();
                let expected = extract_sign1_from_base2(&flact.expert_base2(eid)).unwrap();
                assert_eq!(got, expected.as_bytes(), "mismatch at exp {eid}");
            }
        }

        // 2. Re-run with `force = false` -> skips cleanly!
        let out2 = pack_layer_v2_to_v1(&src, dst, 4, false).unwrap();
        assert_eq!(
            out2,
            PackOutcome::SkippedValid {
                bytes: expected_bytes,
                num_experts: n_exp as u32
            }
        );

        // 3. Re-run with `force = true` -> repacks!
        let out3 = pack_layer_v2_to_v1(&src, dst, 4, true).unwrap();
        assert_eq!(
            out3,
            PackOutcome::Packed {
                bytes: expected_bytes,
                num_experts: n_exp as u32
            }
        );

        // 4. Truncated/corrupt `.flact1` is automatically rebuilt even when `force = false`!
        fs::write(dst, b"short").unwrap();
        let out4 = pack_layer_v2_to_v1(&src, dst, 2, false).unwrap();
        assert_eq!(
            out4,
            PackOutcome::Packed {
                bytes: expected_bytes,
                num_experts: n_exp as u32
            }
        );

        // 5. Layer range spec parsing check
        let parsed = parse_layer_spec("3, 5-7, 45").unwrap();
        assert_eq!(parsed, HashSet::from([3, 5, 6, 7, 45]));
    }

    #[test]
    fn test_end_to_end_sign1_dynamic_cache_adaptive_k_and_b8_kernels() {
        use flact_core::q23::{decode_row_q2_ref, decode_row_q3_ref};
        use flact_core::q4::{decode_row_q4_ref, encode_row_q4};
        use flact_engine::coding_profile::ExpertTier;
        use flact_engine::tier_dispatcher::{
            clamp_up, decode_row_sign1_ref, extract_sign1_row_from_base2, run_q2_cpu_masked_add,
            run_q3_cpu_masked_add, run_q4_cpu_masked_add, run_sign1_cpu_masked_add, silu_clamped,
            write_layer_v1, AdaptiveKConfig, CpuQ4Expert, CpuRamExpertStore, CpuScratch,
            CpuSpinPool, DispatcherConfig, ModelResidency, OwnedBase2Expert, OwnedLsb1Expert,
            QuantInputBatch, TierDispatcher, MAX_BATCH, PAGE_ALIGN, SIGN1_ROW_BYTES, SWIGLU_LIMIT,
        };
        use std::sync::Arc;

        fn cos(a: &[f32], b: &[f32]) -> f64 {
            let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..a.len() {
                d += (a[i] as f64) * (b[i] as f64);
                na += (a[i] as f64) * (a[i] as f64);
                nb += (b[i] as f64) * (b[i] as f64);
            }
            if na == 0.0 || nb == 0.0 { 0.0 } else { d / (na.sqrt() * nb.sqrt()) }
        }

        // 1. ExpertTier helpers
        assert!(ExpertTier::VramQ4.is_vram() && ExpertTier::VramQ2.is_vram());
        assert!(!ExpertTier::RamSign1.is_vram() && ExpertTier::RamSign1.is_ram());
        assert!(ExpertTier::RamSign1.is_fast_resident() && !ExpertTier::SsdQ2.is_fast_resident());
        for t in [
            ExpertTier::VramQ4,
            ExpertTier::VramQ2,
            ExpertTier::RamQ4,
            ExpertTier::RamQ3,
            ExpertTier::RamQ2,
            ExpertTier::RamSign1,
            ExpertTier::SsdQ2,
        ] {
            assert_eq!(ExpertTier::from_u8(t.to_u8()), t);
        }

        // 2. Official swiglu_limit = 10.0 check
        let exp10 = 10.0f32 / (1.0 + (-10.0f32).exp());
        assert!((silu_clamped(50.0) - exp10).abs() < 1e-6);
        assert_eq!(silu_clamped(50.0), silu_clamped(10.0));
        assert_eq!(clamp_up(42.0), SWIGLU_LIMIT);
        assert_eq!(clamp_up(-42.0), -SWIGLU_LIMIT);

        // 3. Sign1 extraction row scale & cosine vs Base2
        let mut rng = Rng::new(0x7777_0001);
        let mut row = vec![0.0f32; HIDDEN];
        for v in &mut row {
            *v = rng.next_normal() * 0.04;
        }
        let mut b2_row = vec![0u8; HIDDEN / 4];
        let mut l1_row = vec![0u8; HIDDEN / 8];
        let (sc2, _sc3) = encode_row_prog23(&row, &mut b2_row, &mut l1_row);
        let mut s1_row = vec![0u8; SIGN1_ROW_BYTES];
        let sc1 = extract_sign1_row_from_base2(&b2_row, sc2, &mut s1_row);
        assert_eq!(extract_sign1_row_from_base2(&b2_row, 0.0, &mut vec![0u8; SIGN1_ROW_BYTES]), 0.0);
        let mut dec_b2 = vec![0.0f32; HIDDEN];
        let mut dec_s1 = vec![0.0f32; HIDDEN];
        decode_row_q2_ref(&b2_row, sc2, &mut dec_b2);
        decode_row_sign1_ref(&s1_row, sc1, &mut dec_s1);
        for i in 0..HIDDEN {
            assert_eq!(dec_s1[i] > 0.0, dec_b2[i] > 0.0);
        }
        assert!(cos(&dec_s1, &dec_b2) > 0.84);

        // 4. Build 6 synthetic experts with Q2, Q3, Q4, Sign1 and verify B=1, B=4, B=8 kernels!
        let n_exp = 6usize;
        let mut base2s = Vec::with_capacity(n_exp);
        let mut lsb1s = Vec::with_capacity(n_exp);
        let mut sign1s = Vec::with_capacity(n_exp);
        let mut q4s = Vec::with_capacity(n_exp);
        let mut compileds = Vec::with_capacity(n_exp);
        for e in 0..n_exp {
            let c = make_compiled_expert(0x8800_0000 + (e as u64) * 31);
            let b2 = OwnedBase2Expert::from_raw_parts(
                &c.imp, &c.gate_sc2, &c.up_sc2, &c.dn_sc2, &c.gate_base2, &c.up_base2, &c.dn_base2,
            )
            .unwrap();
            let l1 = OwnedLsb1Expert::from_raw_parts(
                &c.gate_sc3, &c.up_sc3, &c.dn_sc3, &c.gate_lsb1, &c.up_lsb1, &c.dn_lsb1,
            )
            .unwrap();
            let s1 = extract_sign1_from_base2(&b2.view()).unwrap();
            assert_eq!(s1.byte_len(), SIGN1_EXPERT_BYTES);
            assert_eq!((s1.as_bytes().as_ptr() as usize) % PAGE_ALIGN, 0);

            let mut r_q4 = vec![0.0f32; HIDDEN];
            for (i, v) in r_q4.iter_mut().enumerate() {
                *v = (((i * 7 + e * 13) % 97) as f32 - 48.0) * 0.001;
            }
            let mut q4_row = vec![0u8; HIDDEN / 2];
            let sc4 = encode_row_q4(&r_q4, &mut q4_row);
            let mut gq = vec![0u8; MOE_INTER * (HIDDEN / 2)];
            let mut uq = vec![0u8; MOE_INTER * (HIDDEN / 2)];
            let mut dq = vec![0u8; MOE_INTER * (HIDDEN / 2)];
            for j in 0..MOE_INTER {
                gq[j * 2048..(j + 1) * 2048].copy_from_slice(&q4_row);
                uq[j * 2048..(j + 1) * 2048].copy_from_slice(&q4_row);
                dq[j * 2048..(j + 1) * 2048].copy_from_slice(&q4_row);
            }
            let q4 = CpuQ4Expert::from_raw_parts(
                &c.imp,
                &vec![sc4; MOE_INTER],
                &vec![sc4; MOE_INTER],
                &vec![sc4; MOE_INTER],
                &gq,
                &uq,
                &dq,
            )
            .unwrap();

            base2s.push(b2);
            lsb1s.push(l1);
            sign1s.push(s1);
            q4s.push(q4);
            compileds.push(c);
        }

        // B = 8 verification for Sign1, Q2, Q3, Q4 with partial & full 8-bit masks!
        let mut x8_i8 = Vec::with_capacity(MAX_BATCH);
        let mut x8_sc = Vec::with_capacity(MAX_BATCH);
        let mut x8_deq = Vec::with_capacity(MAX_BATCH);
        for t in 0..MAX_BATCH {
            let mut raw = [0.0f32; HIDDEN];
            let mut max_abs = 0.0f32;
            for v in &mut raw {
                *v = rng.next_normal();
                max_abs = max_abs.max(v.abs());
            }
            let sc = 127.0 / max_abs.max(1e-12);
            let isc = 1.0 / sc;
            let mut q = [0i8; HIDDEN];
            let mut deq = [0.0f32; HIDDEN];
            for i in 0..HIDDEN {
                q[i] = (raw[i] * sc).round().clamp(-127.0, 127.0) as i8;
                deq[i] = (q[i] as f32) * isc;
            }
            let _ = t;
            x8_i8.push(q);
            x8_sc.push(isc);
            x8_deq.push(deq);
        }
        let xq8 = QuantInputBatch::from_canonical_i8_boxed(&x8_i8, &x8_sc);
        let pool = CpuSpinPool::new(4);
        let mut scratch = CpuScratch::new();
        let w8 = [0.35f32, 0.62, 0.19, 0.84, 0.51, 0.77, 0.28, 0.93];
        let mask8 = 0b1010_0101u8;

        for kind in [1u8, 2, 3, 4] {
            let mut y_got = vec![0.0f32; MAX_BATCH * HIDDEN];
            match kind {
                1 => run_sign1_cpu_masked_add(&pool, &mut scratch, &[(sign1s[0].view(), mask8, w8)], &xq8, 128, 4, &mut y_got),
                2 => run_q2_cpu_masked_add(&pool, &mut scratch, &[(base2s[0].view(), mask8, w8)], &xq8, 128, 4, &mut y_got),
                3 => run_q3_cpu_masked_add(&pool, &mut scratch, &[(base2s[0].view(), lsb1s[0].view(), mask8, w8)], &xq8, 128, 4, &mut y_got),
                _ => run_q4_cpu_masked_add(&pool, &mut scratch, &[(&q4s[0], mask8, w8)], &xq8, 128, 4, &mut y_got),
            }
            // Reference check using decoded rows
            let mut y_ref = vec![0.0f32; MAX_BATCH * HIDDEN];
            let mut dec = vec![0.0f32; HIDDEN];
            let mut scores = vec![(0.0f32, 0usize); MOE_INTER];
            let mut gsilu = vec![[0.0f32; MAX_BATCH]; MOE_INTER];
            for j in 0..MOE_INTER {
                match kind {
                    1 => decode_row_sign1_ref(&sign1s[0].view().gate_sign1()[j * 512..(j + 1) * 512], sign1s[0].view().gate_sc1()[j], &mut dec),
                    2 => decode_row_q2_ref(&base2s[0].view().gate_base2()[j * 1024..(j + 1) * 1024], base2s[0].view().gate_sc2()[j], &mut dec),
                    3 => decode_row_q3_ref(&base2s[0].view().gate_base2()[j * 1024..(j + 1) * 1024], &lsb1s[0].view().gate_lsb1()[j * 512..(j + 1) * 512], lsb1s[0].view().gate_sc3()[j], &mut dec),
                    _ => decode_row_q4_ref(&q4s[0].gate_q4()[j * 2048..(j + 1) * 2048], q4s[0].gate_sc()[j], &mut dec),
                }
                let imp = base2s[0].view().imp()[j];
                let mut msc = 0.0f32;
                for t in 0..MAX_BATCH {
                    if (mask8 & (1u8 << t)) == 0 { continue; }
                    let dot: f32 = dec.iter().zip(x8_deq[t].iter()).map(|(a, b)| a * b).sum();
                    let gs = silu_clamped(dot);
                    gsilu[j][t] = gs;
                    msc = msc.max(gs.abs() * imp);
                }
                scores[j] = (msc, j);
            }
            scores.select_nth_unstable_by(128, |a, b| b.0.total_cmp(&a.0));
            let mut dec_u = vec![0.0f32; HIDDEN];
            let mut dec_d = vec![0.0f32; HIDDEN];
            for &(_, j) in &scores[..128] {
                match kind {
                    1 => {
                        let (us, ds) = sign1s[0].view().neuron_sign1(j);
                        decode_row_sign1_ref(us, sign1s[0].view().up_sc1()[j], &mut dec_u);
                        decode_row_sign1_ref(ds, sign1s[0].view().dn_sc1()[j], &mut dec_d);
                    }
                    2 => {
                        let (ub, db) = base2s[0].view().neuron_base2(j);
                        decode_row_q2_ref(ub, base2s[0].view().up_sc2()[j], &mut dec_u);
                        decode_row_q2_ref(db, base2s[0].view().dn_sc2()[j], &mut dec_d);
                    }
                    3 => {
                        let (ub, db) = base2s[0].view().neuron_base2(j);
                        let (ul, dl) = lsb1s[0].view().neuron_lsb1(j);
                        decode_row_q3_ref(ub, ul, lsb1s[0].view().up_sc3()[j], &mut dec_u);
                        decode_row_q3_ref(db, dl, lsb1s[0].view().dn_sc3()[j], &mut dec_d);
                    }
                    _ => {
                        let (uq, dq) = q4s[0].neuron_q4(j);
                        decode_row_q4_ref(uq, q4s[0].up_sc()[j], &mut dec_u);
                        decode_row_q4_ref(dq, q4s[0].dn_sc()[j], &mut dec_d);
                    }
                }
                for t in 0..MAX_BATCH {
                    if (mask8 & (1u8 << t)) == 0 { continue; }
                    let udot: f32 = dec_u.iter().zip(x8_deq[t].iter()).map(|(a, b)| a * b).sum();
                    let cf = gsilu[j][t] * clamp_up(udot) * w8[t];
                    let dst = &mut y_ref[t * HIDDEN..(t + 1) * HIDDEN];
                    for i in 0..HIDDEN {
                        dst[i] += cf * dec_d[i];
                    }
                }
            }
            for t in 0..MAX_BATCH {
                let got_t = &y_got[t * HIDDEN..(t + 1) * HIDDEN];
                let ref_t = &y_ref[t * HIDDEN..(t + 1) * HIDDEN];
                if (mask8 & (1u8 << t)) != 0 {
                    assert!(cos(got_t, ref_t) > 0.9999, "B=8 kind={kind} tok={t}");
                } else {
                    assert!(got_t.iter().all(|&v| v == 0.0));
                }
            }
        }

        // 5. Dynamic Sign1 promotion + LFU/LRU eviction + aging + O(1) swap + Weight-Aware Adaptive-K!
        let dir = std::env::temp_dir().join(format!("flact_e2e_sign1_{}", std::process::id()));
        let _guard = TempDirGuard(dir.clone());
        fs::create_dir_all(&dir).unwrap();
        let v1_path = dir.join("layer_00.flact1");
        write_layer_v1(&v1_path, 0, HIDDEN as u32, MOE_INTER as u32, 1, 2, &sign1s).unwrap();

        let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
        residency.set_tier(0, 0, ExpertTier::VramQ4, 0);
        residency.set_tier(0, 1, ExpertTier::RamQ4, 0);
        let mut ram_store = CpuRamExpertStore::new(1, n_exp);
        ram_store.insert_q4(0, 1, Arc::new(CpuQ4Expert::from_blob(q4s[1].as_bytes()).unwrap()));
        ram_store.allocate_sign1_pool(0, 2).unwrap();

        let mut nvme = NvmeColdReader::new_sign1(4, 6).unwrap();
        nvme.register_layer_sign1_file(0, &v1_path).unwrap();
        let nvme = Arc::new(nvme);
        let cpu_pool = Arc::new(CpuSpinPool::new(4));

        let mut disp = TierDispatcher::new_mutable(
            residency,
            ram_store,
            Some(Arc::clone(&nvme)),
            cpu_pool,
            DispatcherConfig::default()
                .with_keep_k(96)
                .with_cpu_threads(4)
                .with_max_ssd_misses(None),
        )
        .with_dynamic_sign1_cache(true)
        .with_sign1_aging_interval(6);
        let res_ref = Arc::clone(disp.residency());

        let mut y1 = vec![0.0f32; HIDDEN];
        // Promote 2 -> O(1) swap, hit 3 more times, promote 3, then 4 evicts 3 (keeping 2 & pinned 0,1)
        let s = disp.dispatch_layer(0, &x8_i8[..1], &x8_sc[..1], &[vec![(0, 1.0), (2, 1.5)]], |_| vec![0.0; HIDDEN], &mut y1).unwrap();
        assert_eq!(s.ssd_misses, 1);
        assert_eq!(res_ref.tier(0, 2), ExpertTier::RamSign1);
        assert_eq!(disp.dynamic_cache_stats().zero_copy_swaps, 1);
        for _ in 0..3 {
            let sh = disp.dispatch_layer(0, &x8_i8[..1], &x8_sc[..1], &[vec![(2, 2.5)]], |_| vec![0.0; HIDDEN], &mut y1).unwrap();
            assert_eq!(sh.ssd_misses, 0);
        }
        disp.dispatch_layer(0, &x8_i8[..1], &x8_sc[..1], &[vec![(3, 2.5)]], |_| vec![0.0; HIDDEN], &mut y1).unwrap();
        disp.dispatch_layer(0, &x8_i8[..1], &x8_sc[..1], &[vec![(4, 2.5)]], |_| vec![0.0; HIDDEN], &mut y1).unwrap();
        assert_eq!(res_ref.tier(0, 4), ExpertTier::RamSign1);
        assert_eq!(res_ref.tier(0, 2), ExpertTier::RamSign1);
        assert_eq!(res_ref.tier(0, 3), ExpertTier::SsdQ2);
        assert_eq!(disp.dynamic_cache_stats().evictions, 1);
        assert_eq!(disp.dynamic_cache_stats().zero_copy_swaps, 3);
        // Age out expert 2 while pumping expert 4 -> expert 5 evicts aged expert 2!
        for _ in 0..8 {
            disp.dispatch_layer(0, &x8_i8[..1], &x8_sc[..1], &[vec![(1, 1.0), (4, 1.5)]], |_| vec![0.0; HIDDEN], &mut y1).unwrap();
        }
        assert!(disp.dynamic_cache_stats().aging_passes >= 1);
        disp.dispatch_layer(0, &x8_i8[..1], &x8_sc[..1], &[vec![(5, 2.5)]], |_| vec![0.0; HIDDEN], &mut y1).unwrap();
        assert_eq!(res_ref.tier(0, 5), ExpertTier::RamSign1);
        assert_eq!(res_ref.tier(0, 4), ExpertTier::RamSign1);
        assert_eq!(res_ref.tier(0, 2), ExpertTier::SsdQ2);

        // Adaptive-K admission & exact renormalization check (2 and 3 are currently SsdQ2; 0,1,4,5 are fast-resident)
        disp.set_adaptive_k(Some(AdaptiveKConfig {
            tau_min: 0.15,
            tau_cov: 0.70,
            max_ssd_cap: 1,
        }));
        let routed = [
            vec![(0, 1.3), (1, 1.0), (2, 0.2)], // M_fast = 2.3/2.5 = 0.92 >= 0.70, 2 has 0.08 < 0.15 -> DROP 2!
            vec![(4, 1.0), (2, 0.7), (3, 0.8)], // M_fast = 1.0/2.5 = 0.40 < 0.70 -> both eligible, cap=1 -> KEEP 2 (0.9) over 3 (0.8)!
        ];
        let part = disp.partition_batch(0, &routed);
        assert_eq!(part.ssd_list.len(), 1);
        assert_eq!(part.ssd_list[0].expert_id, 2);
        assert_eq!(part.ssd_dropped, 1);
        let expected_rms_sums = [2.5f32, (1.7f32 * 2.5f32).sqrt()];
        for t in 0..2 {
            let mut sum_t = 0.0f32;
            for list in [&part.vram_list, &part.ram_list, &part.ssd_list] {
                for e in list {
                    if (e.tok_mask & (1u8 << t)) != 0 {
                        sum_t += e.per_tok_weight[t];
                    }
                }
            }
            assert!(
                (sum_t - expected_rms_sums[t]).abs() < 1e-5,
                "tok {t} sum={sum_t} expected={}",
                expected_rms_sums[t]
            );
        }
        assert_eq!(nvme.pool().available(), nvme.pool().capacity());
    }
}
