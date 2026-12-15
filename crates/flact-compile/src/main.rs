//! `flact-compile` v2: Fast Multi-Threaded Zero-LUT Progressive `2+1 bit` (`.flact2`) MoE Compiler!
//!
//! Compiles real FP8 safetensors layers (e.g. GLM-5.3-Flash L3 & L4: 288 experts = 7.25B params/layer)
//! into ONE universal `.flact2` (`FLCT0002`) binary with split `Base-2b` + optional `LSB-1b` planes!
//! Also verifies live compiled `.flact2` outputs against exact FP8 weights across all 4 precision modes:
//!   - 2D-35% Base-2b  (3.40 MB/exp IO)
//!   - 2D-35% Q2+Q3    (4.10 MB/exp IO)
//!   - 2D-35% Full Q3  (5.10 MB/exp IO)
//!   - Dense  Full Q3  (9.00 MB/exp IO)

use flact_compile::backbone_compile::{
    compile_embed_head_from_index, compile_final_norm_from_index,
    compile_layer_from_index_with_options, CodingHotmap, CompileLayerOptions, Lsb1Mode,
};
use flact_core::format_v2::{write_layer_v2, CompiledExpertV2, FlactLayerV2};
use flact_core::kernels::silu;
use flact_core::q23::{decode_row_q2_ref, decode_row_q3_ref, encode_row_prog23};
use flact_core::safetensors::ShardedModel;
use flact_core::wht::{inv_rwht_vec, rademacher_signs, rwht_vec, Rng};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const NUM_EXPERTS: usize = 288;
const HIDDEN: usize = 4096;
const MOE_INTER: usize = 2048;
const TOP_K: usize = 8;

fn compile_single_expert_v2(
    model: &ShardedModel,
    layer: usize,
    e: usize,
    signs_in: &[f32],
    signs_out: &[f32],
) -> CompiledExpertV2 {
    let f = |p: &str| {
        (
            format!("model.language_model.layers.{layer}.mlp.experts.{e}.{p}.weight"),
            format!("model.language_model.layers.{layer}.mlp.experts.{e}.{p}.weight_scale_inv"),
        )
    };
    let (gw, gs) = f("gate_proj");
    let (uw, us) = f("up_proj");
    let (dw, ds) = f("down_proj");

    let (gr, gc, gate) = model.load_fp8_block128(&gw, &gs).expect("gate");
    let (ur, uc, up) = model.load_fp8_block128(&uw, &us).expect("up");
    let (dr, dc, down) = model.load_fp8_block128(&dw, &ds).expect("down");
    assert_eq!((gr, gc), (MOE_INTER, HIDDEN));
    assert_eq!((ur, uc), (MOE_INTER, HIDDEN));
    assert_eq!((dr, dc), (HIDDEN, MOE_INTER));

    let b2_vec = HIDDEN / 4; // 1024 B
    let l1_vec = HIDDEN / 8; // 512 B

    let mut imp = vec![0.0f32; MOE_INTER];
    let mut gate_sc2 = vec![0.0f32; MOE_INTER];
    let mut up_sc2 = vec![0.0f32; MOE_INTER];
    let mut dn_sc2 = vec![0.0f32; MOE_INTER];
    let mut gate_sc3 = vec![0.0f32; MOE_INTER];
    let mut up_sc3 = vec![0.0f32; MOE_INTER];
    let mut dn_sc3 = vec![0.0f32; MOE_INTER];

    let mut gate_base2 = vec![0u8; MOE_INTER * b2_vec];
    let mut up_base2 = vec![0u8; MOE_INTER * b2_vec];
    let mut dn_base2 = vec![0u8; MOE_INTER * b2_vec];
    let mut gate_lsb1 = vec![0u8; MOE_INTER * l1_vec];
    let mut up_lsb1 = vec![0u8; MOE_INTER * l1_vec];
    let mut dn_lsb1 = vec![0u8; MOE_INTER * l1_vec];

    // Transpose down_proj [4096, 2048] -> cols [2048, 4096]
    let mut down_cols = vec![0.0f32; MOE_INTER * HIDDEN];
    for r in 0..HIDDEN {
        let src_row = &down[r * MOE_INTER..(r + 1) * MOE_INTER];
        for j in 0..MOE_INTER {
            down_cols[j * HIDDEN + r] = src_row[j];
        }
    }

    let mut rot_buf = vec![0.0f32; HIDDEN];
    for j in 0..MOE_INTER {
        let g_row = &gate[j * HIDDEN..(j + 1) * HIDDEN];
        let u_row = &up[j * HIDDEN..(j + 1) * HIDDEN];
        let d_col = &down_cols[j * HIDDEN..(j + 1) * HIDDEN];

        let u_norm = u_row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let d_norm = d_col.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        imp[j] = (u_norm * d_norm) as f32;

        // Gate: WHT(row * signs_in) -> Prog2+1
        rwht_vec(g_row, signs_in, &mut rot_buf);
        let (s2, s3) = encode_row_prog23(
            &rot_buf,
            &mut gate_base2[j * b2_vec..(j + 1) * b2_vec],
            &mut gate_lsb1[j * l1_vec..(j + 1) * l1_vec],
        );
        gate_sc2[j] = s2;
        gate_sc3[j] = s3;

        // Up: WHT(row * signs_in) -> Prog2+1
        rwht_vec(u_row, signs_in, &mut rot_buf);
        let (s2, s3) = encode_row_prog23(
            &rot_buf,
            &mut up_base2[j * b2_vec..(j + 1) * b2_vec],
            &mut up_lsb1[j * l1_vec..(j + 1) * l1_vec],
        );
        up_sc2[j] = s2;
        up_sc3[j] = s3;

        // Down column j: WHT(col * signs_out) -> Prog2+1
        rwht_vec(d_col, signs_out, &mut rot_buf);
        let (s2, s3) = encode_row_prog23(
            &rot_buf,
            &mut dn_base2[j * b2_vec..(j + 1) * b2_vec],
            &mut dn_lsb1[j * l1_vec..(j + 1) * l1_vec],
        );
        dn_sc2[j] = s2;
        dn_sc3[j] = s3;
    }

    CompiledExpertV2 {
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
    }
}

fn rel_l2_cos(a: &[f32], b: &[f32]) -> (f32, f32) {
    let (mut d2, mut a2, mut b2, mut dot) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (x as f64, y as f64);
        d2 += (xf - yf) * (xf - yf);
        a2 += xf * xf;
        b2 += yf * yf;
        dot += xf * yf;
    }
    (
        (d2 / a2.max(1e-30)).sqrt() as f32,
        (dot / (a2.sqrt() * b2.sqrt()).max(1e-30)) as f32,
    )
}

fn eval_compiled_v2_expert(
    fl: &FlactLayerV2,
    e: usize,
    x_rot: &[f32],
    gate_q3: bool,
    updn_q3: bool,
    keep_k: usize,
    signs_out: &[f32],
) -> Vec<f32> {
    let b2 = fl.expert_base2(e);
    let l1 = fl.expert_lsb1(e).expect("lsb1");
    let imp = b2.imp();
    let g_b2 = b2.gate_base2();
    let g_l1 = l1.gate_lsb1();

    let mut row_w = vec![0.0f32; HIDDEN];
    let mut gate_silu = vec![0.0f32; MOE_INTER];
    let mut scores = vec![(0.0f32, 0usize); MOE_INTER];

    for j in 0..MOE_INTER {
        if gate_q3 {
            decode_row_q3_ref(&g_b2[j * 1024..(j + 1) * 1024], &g_l1[j * 512..(j + 1) * 512], l1.gate_sc3()[j], &mut row_w);
        } else {
            decode_row_q2_ref(&g_b2[j * 1024..(j + 1) * 1024], b2.gate_sc2()[j], &mut row_w);
        }
        let mut dot = 0.0f32;
        for d in 0..HIDDEN {
            dot += row_w[d] * x_rot[d];
        }
        let gs = silu(dot);
        gate_silu[j] = gs;
        scores[j] = (gs.abs() * imp[j], j);
    }

    let k = keep_k.min(MOE_INTER);
    if k < MOE_INTER {
        scores.select_nth_unstable_by(k, |a, b| b.0.partial_cmp(&a.0).unwrap());
    }

    let mut y_rot = vec![0.0f32; HIDDEN];
    for &(_, j) in &scores[..k] {
        let (ub2, db2) = b2.neuron_base2(j);
        let (ul1, dl1) = l1.neuron_lsb1(j);
        if updn_q3 {
            decode_row_q3_ref(ub2, ul1, l1.up_sc3()[j], &mut row_w);
        } else {
            decode_row_q2_ref(ub2, b2.up_sc2()[j], &mut row_w);
        }
        let mut uval = 0.0f32;
        for d in 0..HIDDEN {
            uval += row_w[d] * x_rot[d];
        }
        let coeff = gate_silu[j] * uval;
        if updn_q3 {
            decode_row_q3_ref(db2, dl1, l1.dn_sc3()[j], &mut row_w);
        } else {
            decode_row_q2_ref(db2, b2.dn_sc2()[j], &mut row_w);
        }
        for d in 0..HIDDEN {
            y_rot[d] += coeff * row_w[d];
        }
    }

    let mut y = vec![0.0f32; HIDDEN];
    inv_rwht_vec(&y_rot, signs_out, &mut y);
    y
}

fn verify_compiled_v2(model: &ShardedModel, flact_path: &Path, layer: usize) {
    let fl = FlactLayerV2::open(flact_path).expect("reopen .flact2");
    let signs_in = rademacher_signs(HIDDEN, fl.header.wht_seed_in);
    let signs_out = rademacher_signs(HIDDEN, fl.header.wht_seed_out);

    let mut rng = Rng::new(0x2026_0000 + layer as u64);
    let mut xs = vec![vec![0.0f32; HIDDEN]; 4];
    let mut x_rots = vec![vec![0.0f32; HIDDEN]; 4];
    for t in 0..4 {
        for v in xs[t].iter_mut() {
            *v = rng.next_normal();
        }
        rwht_vec(&xs[t], &signs_in, &mut x_rots[t]);
    }

    let test_experts = [0usize, 98, 169];
    let mut sums = [0.0f64; 4]; // Q2-35%, Q2+Q3-35%, Q3-35%, Q3-Dense
    let mut n = 0usize;

    for &e in &test_experts {
        let gw = format!("model.language_model.layers.{layer}.mlp.experts.{e}.gate_proj.weight");
        let gs = format!("model.language_model.layers.{layer}.mlp.experts.{e}.gate_proj.weight_scale_inv");
        let uw = format!("model.language_model.layers.{layer}.mlp.experts.{e}.up_proj.weight");
        let us = format!("model.language_model.layers.{layer}.mlp.experts.{e}.up_proj.weight_scale_inv");
        let dw = format!("model.language_model.layers.{layer}.mlp.experts.{e}.down_proj.weight");
        let ds = format!("model.language_model.layers.{layer}.mlp.experts.{e}.down_proj.weight_scale_inv");
        let (_, _, gate) = model.load_fp8_block128(&gw, &gs).unwrap();
        let (_, _, up) = model.load_fp8_block128(&uw, &us).unwrap();
        let (_, _, down) = model.load_fp8_block128(&dw, &ds).unwrap();

        for t in 0..4 {
            let mut hid = vec![0.0f32; MOE_INTER];
            for j in 0..MOE_INTER {
                let (mut gv, mut uv) = (0.0f32, 0.0f32);
                for c in 0..HIDDEN {
                    gv += gate[j * HIDDEN + c] * xs[t][c];
                    uv += up[j * HIDDEN + c] * xs[t][c];
                }
                hid[j] = silu(gv) * uv;
            }
            let mut ref_y = vec![0.0f32; HIDDEN];
            for r in 0..HIDDEN {
                let mut s = 0.0f32;
                for j in 0..MOE_INTER {
                    s += down[r * MOE_INTER + j] * hid[j];
                }
                ref_y[r] = s;
            }

            let y_q2_35 = eval_compiled_v2_expert(&fl, e, &x_rots[t], false, false, 717, &signs_out);
            let y_q23_35 = eval_compiled_v2_expert(&fl, e, &x_rots[t], false, true, 717, &signs_out);
            let y_q3_35 = eval_compiled_v2_expert(&fl, e, &x_rots[t], true, true, 717, &signs_out);
            let y_q3_100 = eval_compiled_v2_expert(&fl, e, &x_rots[t], true, true, MOE_INTER, &signs_out);

            sums[0] += rel_l2_cos(&ref_y, &y_q2_35).1 as f64;
            sums[1] += rel_l2_cos(&ref_y, &y_q23_35).1 as f64;
            sums[2] += rel_l2_cos(&ref_y, &y_q3_35).1 as f64;
            sums[3] += rel_l2_cos(&ref_y, &y_q3_100).1 as f64;
            n += 1;
        }
    }
    let nf = n as f64;
    println!(
        "  [Verify .flact2 L{layer} vs live FP8] 2D-35% Q2: {:.4} | 2D-35% Q2+Q3: {:.4} | 2D-35% Q3: {:.4} | Dense Q3: {:.4}",
        sums[0] / nf, sums[1] / nf, sums[2] / nf, sums[3] / nf
    );
}

fn compile_layer_v2(model_dir: &Path, out_dir: &Path, layer: usize, n_threads: usize) {
    let t0 = Instant::now();
    let shard_files: Vec<PathBuf> = match layer {
        3 => vec![
            model_dir.join("model-00031-of-00062.safetensors"),
            model_dir.join("model-00032-of-00062.safetensors"),
        ],
        4 => vec![
            model_dir.join("model-00046-of-00062.safetensors"),
            model_dir.join("model-00047-of-00062.safetensors"),
        ],
        _ => panic!("Only layers 3 and 4 supported in sample"),
    };
    let shard_refs: Vec<&Path> = shard_files.iter().map(|p| p.as_path()).collect();
    let model = ShardedModel::open(&shard_refs).expect("open shards");

    let (_, router_w) = model
        .load_f32(&format!("model.language_model.layers.{layer}.mlp.gate.weight"))
        .expect("router_w");
    let (_, router_bias) = model
        .load_f32(&format!("model.language_model.layers.{layer}.mlp.gate.e_score_correction_bias"))
        .expect("router_bias");

    let seed_in = 0xF1AC_0001_0000_0000u64 ^ (layer as u64);
    let seed_out = 0xF1AC_0002_0000_0000u64 ^ (layer as u64);
    let signs_in = rademacher_signs(HIDDEN, seed_in);
    let signs_out = rademacher_signs(HIDDEN, seed_out);

    fs::create_dir_all(out_dir).expect("mkdir out_dir");
    let out_path = out_dir.join(format!("glm53_layer{layer}.flact2"));
    println!(
        "[flact-compile v2] Layer {layer}: compiling 288 experts (Prog2+1 Zero-LUT) -> {:?} using {n_threads} threads...",
        out_path
    );

    let next_e = AtomicUsize::new(0);
    let done_cnt = AtomicUsize::new(0);
    let results: Vec<Mutex<Option<CompiledExpertV2>>> = (0..NUM_EXPERTS).map(|_| Mutex::new(None)).collect();

    thread::scope(|s| {
        for _ in 0..n_threads {
            let mref = &model;
            let sin = &signs_in;
            let sout = &signs_out;
            let next_ref = &next_e;
            let done_ref = &done_cnt;
            let res_ref = &results;
            s.spawn(move || loop {
                let e = next_ref.fetch_add(1, Ordering::Relaxed);
                if e >= NUM_EXPERTS {
                    break;
                }
                let ce = compile_single_expert_v2(mref, layer, e, sin, sout);
                *res_ref[e].lock().unwrap() = Some(ce);
                let d = done_ref.fetch_add(1, Ordering::Relaxed) + 1;
                if d % 96 == 0 || d == NUM_EXPERTS {
                    let dt = t0.elapsed().as_secs_f32();
                    println!("  [L{layer}] {d}/{NUM_EXPERTS} experts encoded ({dt:.1}s, {:.1} exp/s)", d as f32 / dt.max(0.01));
                }
            });
        }
    });

    let experts: Vec<CompiledExpertV2> = results
        .into_iter()
        .map(|m| m.into_inner().unwrap().unwrap())
        .collect();

    let tw = Instant::now();
    let hdr = write_layer_v2(
        &out_path,
        layer as u32,
        HIDDEN as u32,
        MOE_INTER as u32,
        TOP_K as u32,
        seed_in,
        seed_out,
        &router_w,
        &router_bias,
        &experts,
    )
    .expect("write .flact2");

    let file_gb = fs::metadata(&out_path).unwrap().len() as f64 / 1e9;
    println!(
        "[flact-compile v2] Layer {layer} DONE in {:.1}s (write {:.1}s) -> {:.3} GB (Base2: {:.2} MiB/exp, LSB1: {:.2} MiB/exp)",
        t0.elapsed().as_secs_f32(),
        tw.elapsed().as_secs_f32(),
        file_gb,
        hdr.base2_stride as f64 / 1048576.0,
        hdr.lsb1_stride as f64 / 1048576.0
    );

    verify_compiled_v2(&model, &out_path, layer);
}

fn parse_csv_usize(s: &str) -> Vec<usize> {
    s.split(',')
        .filter_map(|p| p.trim().parse::<usize>().ok())
        .collect()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut model_dir = PathBuf::from(
        env::var("FLACT_GLM53_MODEL_DIR").unwrap_or_else(|_| "./models/GLM-5.3-Flash".to_string()),
    );
    let mut index_path: Option<PathBuf> = None;
    let mut out_dir = PathBuf::from(
        env::var("FLACT_COMPILED_DIR").unwrap_or_else(|_| "./compiled".to_string()),
    );
    let mut layers: Vec<usize> = Vec::new();
    let mut single_layer: Option<usize> = None;
    let mut global_embed_head = false;
    let mut global_final_norm = false;
    let mut bf16_embed = false;
    let mut coding_q4: Vec<usize> = Vec::new();
    let mut coding_q3: Vec<usize> = Vec::new();
    let mut auto_q4_count: Option<usize> = None;
    let mut auto_q3_count: Option<usize> = None;
    let mut lsb1_all = false;
    let mut lsb1_none = false;
    let mut hotmap_path: Option<PathBuf> = None;
    let mut n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(12).min(12);

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => { i += 1; model_dir = PathBuf::from(&args[i]); }
            "--index" => { i += 1; index_path = Some(PathBuf::from(&args[i])); }
            "--out-dir" => { i += 1; out_dir = PathBuf::from(&args[i]); }
            "--layers" => { i += 1; layers = parse_csv_usize(&args[i]); }
            "--layer" => { i += 1; single_layer = Some(args[i].parse().expect("valid --layer")); }
            "--global-embed-head" => { global_embed_head = true; }
            "--global-final-norm" => { global_final_norm = true; }
            "--bf16-embed" => { bf16_embed = true; }
            "--coding-q4" => { i += 1; coding_q4 = parse_csv_usize(&args[i]); }
            "--coding-q3" => { i += 1; coding_q3 = parse_csv_usize(&args[i]); }
            "--auto-coding-q4" => { i += 1; auto_q4_count = Some(args[i].parse().expect("valid --auto-coding-q4")); }
            "--auto-coding-q3" => { i += 1; auto_q3_count = Some(args[i].parse().expect("valid --auto-coding-q3")); }
            "--lsb1-all" => { lsb1_all = true; }
            "--lsb1-none" => { lsb1_none = true; }
            "--coding-hotmap" => { i += 1; hotmap_path = Some(PathBuf::from(&args[i])); }
            "--threads" => { i += 1; n_threads = args[i].parse().unwrap_or(n_threads); }
            other => {
                eprintln!("[flact-compile] warning: ignoring unknown arg '{other}'");
            }
        }
        i += 1;
    }

    fs::create_dir_all(&out_dir).expect("create out_dir");
    let idx = index_path.unwrap_or_else(|| model_dir.join("model.safetensors.index.json"));

    if global_embed_head {
        let st = compile_embed_head_from_index(&model_dir, &idx, &out_dir, !bf16_embed, n_threads)
            .expect("compile_embed_head_from_index");
        println!(
            "[flact-compile] GLOBAL_EMBED_HEAD DONE in {:.1}s -> {:?} ({:.3} GB)",
            st.elapsed_secs, st.backbone_path, st.backbone_bytes as f64 / 1e9
        );
        return;
    }

    if global_final_norm {
        let st = compile_final_norm_from_index(&model_dir, &idx, &out_dir)
            .expect("compile_final_norm_from_index");
        println!(
            "[flact-compile] GLOBAL_FINAL_NORM DONE in {:.1}s -> {:?} ({:.1} KB)",
            st.elapsed_secs, st.backbone_path, st.backbone_bytes as f64 / 1024.0
        );
        return;
    }

    if let Some(layer) = single_layer {
        let mut q4 = coding_q4;
        let mut q3 = coding_q3;
        if let Some(ref hp) = hotmap_path {
            let hm = CodingHotmap::load(hp).expect("load coding hotmap");
            let t = hm.tiers_for_layer(layer);
            if q4.is_empty() { q4 = t.q4_experts; }
            if q3.is_empty() { q3 = t.q3_experts; }
        }
        let lsb1_mode = if lsb1_all {
            Lsb1Mode::All
        } else if lsb1_none || q3.is_empty() {
            Lsb1Mode::None
        } else {
            Lsb1Mode::Sparse(q3)
        };
        let opts = CompileLayerOptions {
            coding_q4_experts: q4,
            lsb1_mode,
            auto_q4_count,
            auto_q3_count,
            n_threads,
            ..CompileLayerOptions::default()
        };
        let st = compile_layer_from_index_with_options(&model_dir, &idx, layer, &opts, &out_dir)
            .expect("compile_layer_from_index_with_options");
        println!(
            "[flact-compile] Layer {} ({:?}) DONE in {:.1}s | bb={:.1} MB | flact2={:.3} GB (q3={}) | flact4={:.1} MB (q4={})",
            st.layer,
            st.kind,
            st.elapsed_secs,
            st.backbone_bytes as f64 / 1e6,
            st.flact2_bytes as f64 / 1e9,
            st.num_q3_experts,
            st.flact4_bytes as f64 / 1e6,
            st.num_q4_experts
        );
        return;
    }

    if layers.is_empty() {
        layers = vec![3, 4];
    }
    for &l in &layers {
        compile_layer_v2(&model_dir, &out_dir, l, n_threads);
    }
}
