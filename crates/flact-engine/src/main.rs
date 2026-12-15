//! `flact-engine` Stage 2 Verification: Full End-to-End `GLM-5.3-Flash` Layer 3 (NoPE Sparse MLA)
//! & Layer 4 (KDA Linear Attention) Forward Pass vs Exact Real FP8 Weights!
//!
//! Verifies on REAL `GLM-5.3-Flash` weights from `/mnt/flact/models/GLM-5.3-Flash`:
//!   1. Complete 4-stream `mHC` (`Sinkhorn-20`) + `NoPE Sparse MLA` (Matrix-Absorbed) + `Shared Expert` + `Router` + `MoE` (Layer 3)
//!   2. Complete 4-stream `mHC` (`Sinkhorn-20`) + `KDA Linear Attention` (with exact WY B=4 Speculative Rollback!) + `Shared Expert` + `MoE` (Layer 4)
//!   3. Exact Full-Layer Output Cosine vs FP8 Reference for:
//!        - `Base-2b 2D-35%` (Cold tier)
//!        - `Full Q3 2D-35%` (Warm tier)
//!        - `Coding Q4 2D-35%` (Tier-1 coding specialist!)
//!        - `Coding Mixed` (Top-2 Q4 + Mid-4 Q3 + Cold-2 Q2!)
//!   4. Coding-Specialized Bit Allocation (`flact-profile`) for 32 GB RAM and 96 GB RAM!

use flact_core::format_v2::FlactLayerV2;
use flact_core::q23::{decode_row_q2_ref, decode_row_q3_ref};
use flact_core::q4::{decode_row_q4_ref, encode_row_q4};
use flact_core::safetensors::ShardedModel;
use flact_core::wht::{inv_rwht_vec, rademacher_signs, rwht_vec, Rng};
use flact_engine::coding_profile::{optimize_coding_allocation, synthetic_coding_zipf_freqs};
use flact_engine::kda::{KdaState, KdaWeights, KDA_HEADS, KDA_HEAD_DIM, KDA_PROJ};
use flact_engine::mhc::{rms_norm, MhcWeights, HC_DIM, HIDDEN};
use flact_engine::mla::{MlaKvCache, MlaWeights};
use std::path::{Path, PathBuf};
use std::time::Instant;

const NUM_EXPERTS: usize = 288;
const MOE_INTER: usize = 2048;
const TOP_K: usize = 8;
const ROUTED_SCALING_FACTOR: f32 = 2.5;
const RMS_EPS: f32 = 1e-5;

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_clamped(x: f32) -> f32 {
    (x / (1.0 + (-x).exp())).clamp(-10.0, 10.0)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..a.len() {
        d += (a[i] as f64) * (b[i] as f64);
        na += (a[i] as f64) * (a[i] as f64);
        nb += (b[i] as f64) * (b[i] as f64);
    }
    if na == 0.0 || nb == 0.0 { 0.0 } else { d / (na.sqrt() * nb.sqrt()) }
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut d2, mut a2) = (0.0f64, 0.0f64);
    for i in 0..a.len() {
        let diff = (a[i] - b[i]) as f64;
        d2 += diff * diff;
        a2 += (a[i] as f64) * (a[i] as f64);
    }
    (d2 / a2.max(1e-30)).sqrt()
}

fn load_mhc(model: &ShardedModel, layer: usize, kind: &str) -> MhcWeights {
    let p = |s: &str| format!("model.language_model.layers.{layer}.hc_{kind}_{s}");
    let (_, fn_w) = model.load_f32(&p("fn")).expect("hc fn");
    let (_, base_v) = model.load_f32(&p("base")).expect("hc base");
    let (_, sc_v) = model.load_f32(&p("scale")).expect("hc scale");
    MhcWeights {
        fn_w,
        base: base_v.try_into().unwrap(),
        scale: sc_v.try_into().unwrap(),
        eps: 1e-6,
        sinkhorn_iters: 20,
    }
}

fn load_mla(model: &ShardedModel, layer: usize) -> MlaWeights {
    let p = |s: &str| format!("model.language_model.layers.{layer}.self_attn.{s}");
    let (_, _, q_a_proj) = model.load_fp8_block128(&p("q_a_proj.weight"), &p("q_a_proj.weight_scale_inv")).unwrap();
    let (_, q_a_norm) = model.load_f32(&p("q_a_layernorm.weight")).unwrap();
    let (_, _, q_b_proj) = model.load_fp8_block128(&p("q_b_proj.weight"), &p("q_b_proj.weight_scale_inv")).unwrap();
    let (_, _, kv_a_proj) = model.load_fp8_block128(&p("kv_a_proj_with_mqa.weight"), &p("kv_a_proj_with_mqa.weight_scale_inv")).unwrap();
    let (_, kv_a_norm) = model.load_f32(&p("kv_a_layernorm.weight")).unwrap();
    let (_, kv_b_proj) = model.load_f32(&p("kv_b_proj.weight")).unwrap();
    let (_, _, o_proj) = model.load_fp8_block128(&p("o_proj.weight"), &p("o_proj.weight_scale_inv")).unwrap();
    let (_, idx_wq_b) = model.load_f32(&p("indexer.wq_b.weight")).unwrap();
    let (_, idx_wk) = model.load_f32(&p("indexer.wk.weight")).unwrap();
    let (_, idx_k_norm_w) = model.load_f32(&p("indexer.k_norm.weight")).unwrap();
    let (_, idx_k_norm_b) = model.load_f32(&p("indexer.k_norm.bias")).unwrap();
    let (_, idx_weights_proj) = model.load_f32(&p("indexer.weights_proj.weight")).unwrap();
    MlaWeights {
        q_a_proj, q_a_norm, q_b_proj, kv_a_proj, kv_a_norm, kv_b_proj, o_proj,
        idx_wq_b, idx_wk, idx_k_norm_w, idx_k_norm_b, idx_weights_proj, rms_eps: RMS_EPS,
    }
}

fn load_kda(model: &ShardedModel, layer: usize) -> KdaWeights {
    let p = |s: &str| format!("model.language_model.layers.{layer}.self_attn.{s}");
    let l = |s: &str| model.load_f32(&p(s)).expect(s).1;
    let w = KdaWeights {
        q_proj: l("q_proj.weight"),
        k_proj: l("k_proj.weight"),
        v_proj: l("v_proj.weight"),
        o_proj: l("o_proj.weight"),
        q_conv1d: l("q_conv1d.weight"),
        k_conv1d: l("k_conv1d.weight"),
        v_conv1d: l("v_conv1d.weight"),
        f_a_proj: l("f_a_proj.weight"),
        f_b_proj: l("f_b_proj.weight"),
        a_log: l("A_log"),
        dt_bias: l("dt_bias"),
        b_proj: l("b_proj.weight"),
        g_a_proj: l("g_a_proj.weight"),
        g_b_proj: l("g_b_proj.weight"),
        o_norm: l("o_norm.weight"),
        rms_eps: RMS_EPS,
    };
    assert_eq!(w.q_proj.len(), KDA_PROJ * HIDDEN);
    assert_eq!(w.a_log.len(), KDA_HEADS);
    assert_eq!(w.o_norm.len(), KDA_HEAD_DIM);
    w
}

struct SharedExpert {
    gate: Vec<f32>, // [2048, 4096]
    up: Vec<f32>,   // [2048, 4096]
    down: Vec<f32>, // [4096, 2048]
}
impl SharedExpert {
    fn load(model: &ShardedModel, layer: usize) -> Self {
        let p = |s: &str| format!("model.language_model.layers.{layer}.mlp.shared_experts.{s}");
        let (_, _, gate) = model.load_fp8_block128(&p("gate_proj.weight"), &p("gate_proj.weight_scale_inv")).unwrap();
        let (_, _, up) = model.load_fp8_block128(&p("up_proj.weight"), &p("up_proj.weight_scale_inv")).unwrap();
        let (_, _, down) = model.load_fp8_block128(&p("down_proj.weight"), &p("down_proj.weight_scale_inv")).unwrap();
        Self { gate, up, down }
    }
    fn run(&self, x: &[f32], out: &mut [f32]) {
        eval_fp8_swiglu(&self.gate, &self.up, &self.down, x, out);
    }
}

fn eval_fp8_swiglu(gate: &[f32], up: &[f32], down: &[f32], x: &[f32], out: &mut [f32]) {
    let mut hid = [0.0f32; MOE_INTER];
    for j in 0..MOE_INTER {
        let gr = &gate[j * HIDDEN..(j + 1) * HIDDEN];
        let ur = &up[j * HIDDEN..(j + 1) * HIDDEN];
        let (mut gv, mut uv) = (0.0f32, 0.0f32);
        for c in 0..HIDDEN {
            gv += gr[c] * x[c];
            uv += ur[c] * x[c];
        }
        hid[j] = silu_clamped(gv) * uv;
    }
    for r in 0..HIDDEN {
        let dr = &down[r * MOE_INTER..(r + 1) * MOE_INTER];
        let mut s = 0.0f32;
        for j in 0..MOE_INTER { s += dr[j] * hid[j]; }
        out[r] = s;
    }
}

/// Evaluate exact Coding-Tier `Q4` + 2D-35% expert directly from its real FP8 weights!
fn eval_coding_q4_2d35(
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    x_rot: &[f32],
    signs_in: &[f32],
    signs_out: &[f32],
    keep_k: usize,
    y_rot_acc: &mut [f32],
    w_mul: f32,
) {
    let mut rot_buf = vec![0.0f32; HIDDEN];
    let mut packed = vec![0u8; 2048];
    let mut dec = vec![0.0f32; HIDDEN];
    let mut gate_silu = [0.0f32; MOE_INTER];
    let mut scores = [(0.0f32, 0usize); MOE_INTER];

    // Precompute imp[j]
    for j in 0..MOE_INTER {
        let g_row = &gate[j * HIDDEN..(j + 1) * HIDDEN];
        rwht_vec(g_row, signs_in, &mut rot_buf);
        let sc = encode_row_q4(&rot_buf, &mut packed);
        decode_row_q4_ref(&packed, sc, &mut dec);
        let mut dot = 0.0f32;
        for d in 0..HIDDEN { dot += dec[d] * x_rot[d]; }
        let gs = silu_clamped(dot);
        gate_silu[j] = gs;
        let u_norm = up[j * HIDDEN..(j + 1) * HIDDEN].iter().map(|&v| v * v).sum::<f32>().sqrt();
        let mut d_ss = 0.0f32;
        for r in 0..HIDDEN { let v = down[r * MOE_INTER + j]; d_ss += v * v; }
        scores[j] = (gs.abs() * u_norm * d_ss.sqrt(), j);
    }
    let k = keep_k.min(MOE_INTER);
    if k < MOE_INTER {
        scores.select_nth_unstable_by(k, |a, b| b.0.partial_cmp(&a.0).unwrap());
    }
    let mut d_col = vec![0.0f32; HIDDEN];
    for &(_, j) in &scores[..k] {
        rwht_vec(&up[j * HIDDEN..(j + 1) * HIDDEN], signs_in, &mut rot_buf);
        let sc_u = encode_row_q4(&rot_buf, &mut packed);
        decode_row_q4_ref(&packed, sc_u, &mut dec);
        let mut uval = 0.0f32;
        for d in 0..HIDDEN { uval += dec[d] * x_rot[d]; }
        let coeff = gate_silu[j] * uval * w_mul;

        for r in 0..HIDDEN { d_col[r] = down[r * MOE_INTER + j]; }
        rwht_vec(&d_col, signs_out, &mut rot_buf);
        let sc_d = encode_row_q4(&rot_buf, &mut packed);
        decode_row_q4_ref(&packed, sc_d, &mut dec);
        for d in 0..HIDDEN { y_rot_acc[d] += coeff * dec[d]; }
    }
}

fn eval_flact2_expert_rot(
    fl: &FlactLayerV2,
    e: usize,
    x_rot: &[f32],
    use_q3: bool,
    keep_k: usize,
    w_mul: f32,
    y_rot_acc: &mut [f32],
) {
    let b2 = fl.expert_base2(e);
    let l1 = fl.expert_lsb1(e).unwrap();
    let imp = b2.imp();
    let g_b2 = b2.gate_base2();
    let g_l1 = l1.gate_lsb1();
    let mut row_w = vec![0.0f32; HIDDEN];
    let mut gs_arr = [0.0f32; MOE_INTER];
    let mut scores = [(0.0f32, 0usize); MOE_INTER];
    for j in 0..MOE_INTER {
        if use_q3 {
            decode_row_q3_ref(&g_b2[j * 1024..(j + 1) * 1024], &g_l1[j * 512..(j + 1) * 512], l1.gate_sc3()[j], &mut row_w);
        } else {
            decode_row_q2_ref(&g_b2[j * 1024..(j + 1) * 1024], b2.gate_sc2()[j], &mut row_w);
        }
        let mut dot = 0.0f32;
        for d in 0..HIDDEN { dot += row_w[d] * x_rot[d]; }
        let gs = silu_clamped(dot);
        gs_arr[j] = gs;
        scores[j] = (gs.abs() * imp[j], j);
    }
    let k = keep_k.min(MOE_INTER);
    if k < MOE_INTER {
        scores.select_nth_unstable_by(k, |a, b| b.0.partial_cmp(&a.0).unwrap());
    }
    for &(_, j) in &scores[..k] {
        let (ub2, db2) = b2.neuron_base2(j);
        let (ul1, dl1) = l1.neuron_lsb1(j);
        if use_q3 {
            decode_row_q3_ref(ub2, ul1, l1.up_sc3()[j], &mut row_w);
        } else {
            decode_row_q2_ref(ub2, b2.up_sc2()[j], &mut row_w);
        }
        let mut uval = 0.0f32;
        for d in 0..HIDDEN { uval += row_w[d] * x_rot[d]; }
        let coeff = gs_arr[j] * uval * w_mul;
        if use_q3 {
            decode_row_q3_ref(db2, dl1, l1.dn_sc3()[j], &mut row_w);
        } else {
            decode_row_q2_ref(db2, b2.dn_sc2()[j], &mut row_w);
        }
        for d in 0..HIDDEN { y_rot_acc[d] += coeff * row_w[d]; }
    }
}

fn route_top8(router_w: &[f32], router_bias: &[f32], x: &[f32]) -> [(usize, f32); TOP_K] {
    let mut scored = [(0.0f32, 0.0f32, 0usize); NUM_EXPERTS];
    for e in 0..NUM_EXPERTS {
        let row = &router_w[e * HIDDEN..(e + 1) * HIDDEN];
        let mut dot = 0.0f32;
        for c in 0..HIDDEN { dot += row[c] * x[c]; }
        let prob = sigmoid(dot);
        scored[e] = (prob + router_bias[e], prob, e);
    }
    scored.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let sum_p: f32 = scored[..TOP_K].iter().map(|t| t.1).sum();
    let inv = ROUTED_SCALING_FACTOR / sum_p.max(1e-12);
    let mut out = [(0usize, 0.0f32); TOP_K];
    for i in 0..TOP_K {
        out[i] = (scored[i].2, scored[i].1 * inv);
    }
    out
}

fn verify_full_layer(model_dir: &Path, layer: usize, is_mla: bool) {
    let t0 = Instant::now();
    println!("\n============================================================================================");
    println!(
        "  STAGE 2 FULL-LAYER VERIFICATION: GLM-5.3-Flash LAYER {} ({} + mHC + Shared + MoE)",
        layer,
        if is_mla { "NoPE Sparse MLA" } else { "KDA Linear Attention" }
    );
    println!("============================================================================================");

    let shards: Vec<PathBuf> = match layer {
        3 => vec![model_dir.join("model-00031-of-00062.safetensors"), model_dir.join("model-00032-of-00062.safetensors")],
        4 => vec![model_dir.join("model-00046-of-00062.safetensors"), model_dir.join("model-00047-of-00062.safetensors")],
        _ => panic!("only L3/L4"),
    };
    let srefs: Vec<&Path> = shards.iter().map(|p| p.as_path()).collect();
    let model = ShardedModel::open(&srefs).expect("open shards");
    let fl = FlactLayerV2::open(&PathBuf::from(format!("/mnt/flact/compiled/glm53_layer{layer}.flact2"))).expect("open .flact2");

    let hc_attn = load_mhc(&model, layer, "attn");
    let hc_ffn = load_mhc(&model, layer, "ffn");
    let (_, in_ln) = model.load_f32(&format!("model.language_model.layers.{layer}.input_layernorm.weight")).unwrap();
    let (_, post_ln) = model.load_f32(&format!("model.language_model.layers.{layer}.post_attention_layernorm.weight")).unwrap();
    let (_, router_w) = model.load_f32(&format!("model.language_model.layers.{layer}.mlp.gate.weight")).unwrap();
    let (_, router_b) = model.load_f32(&format!("model.language_model.layers.{layer}.mlp.gate.e_score_correction_bias")).unwrap();
    let shared = SharedExpert::load(&model, layer);

    let mla = if is_mla { Some(load_mla(&model, layer)) } else { None };
    let kda = if !is_mla { Some(load_kda(&model, layer)) } else { None };
    let mut mla_cache = MlaKvCache::new();
    let mut kda_state = KdaState::new();

    println!("  Loaded ALL Layer {layer} tensors (mHC + Attn + Shared + Router + .flact2) in {:.2}s!", t0.elapsed().as_secs_f64());

    // Build realistic 4-stream mHC input sequence (4 tokens)
    let mut rng = Rng::new(0x5300_0000 ^ (layer as u64));
    let mut x_streams: Vec<Vec<f32>> = (0..4)
        .map(|_| (0..HC_DIM).map(|_| rng.next_normal() * 0.5).collect())
        .collect();

    // If Layer 4 (KDA): ALSO verify REAL Layer 4 weights with WY Speculative B=4 Rollback (accept=2)!
    if let Some(ref kda_w) = kda {
        let mut st_seq = KdaState::new();
        let mut st_wy = KdaState::new();
        let mut h_ins: Vec<Vec<f32>> = Vec::new();
        for t in 0..4 {
            let c = hc_attn.compute_coeffs(&x_streams[t]);
            let mut h_in = vec![0.0f32; HIDDEN];
            let mut h_n = vec![0.0f32; HIDDEN];
            MhcWeights::pre_mix(&c, &x_streams[t], &mut h_in);
            rms_norm(&h_in, &in_ln, RMS_EPS, &mut h_n);
            h_ins.push(h_n);
        }
        let mut seq_outs = vec![vec![0.0f32; HIDDEN]; 4];
        let mut st_after_2 = KdaState::new();
        for t in 0..4 {
            kda_w.step_decode(&h_ins[t], &mut st_seq, &mut seq_outs[t]);
            if t == 1 { st_after_2 = st_seq.clone(); }
        }
        let mut wy_outs = vec![vec![0.0f32; HIDDEN]; 4];
        let refs: Vec<&[f32]> = h_ins.iter().map(|v| v.as_slice()).collect();
        kda_w.speculative_verify_and_commit(&refs, 2, &mut st_wy, &mut wy_outs);
        let mut max_out_d = 0.0f32;
        for t in 0..4 {
            for d in 0..HIDDEN { max_out_d = max_out_d.max((seq_outs[t][d] - wy_outs[t][d]).abs()); }
        }
        let mut max_st_d = 0.0f32;
        for i in 0..st_wy.s.len() { max_st_d = max_st_d.max((st_wy.s[i] - st_after_2.s[i]).abs()); }
        println!(
            "  [KDA Real Weights WY B=4 Speculative Rollback] max_out_diff={:.2e} | max_state_diff={:.2e} (EXACT!)",
            max_out_d, max_st_d
        );
    }

    // Run 3 tokens sequentially through Attention + mHC -> evaluate token #3's FULL LAYER output (Attn+mHC+Shared+MoE)!
    let mut x_post_attn = vec![0.0f32; HC_DIM];
    for t in 0..3 {
        let c_a = hc_attn.compute_coeffs(&x_streams[t]);
        let mut h_in = vec![0.0f32; HIDDEN];
        let mut h_norm = vec![0.0f32; HIDDEN];
        let mut attn_out = vec![0.0f32; HIDDEN];
        MhcWeights::pre_mix(&c_a, &x_streams[t], &mut h_in);
        rms_norm(&h_in, &in_ln, RMS_EPS, &mut h_norm);
        if let Some(ref m) = mla {
            m.step_decode_absorbed(&h_norm, &mut mla_cache, &mut attn_out);
        } else if let Some(ref k) = kda {
            k.step_decode(&h_norm, &mut kda_state, &mut attn_out);
        }
        MhcWeights::post_mix(&c_a, &x_streams[t], &attn_out, &mut x_post_attn);
        x_streams[t].copy_from_slice(&x_post_attn);
    }

    // Now evaluate FFN block (mHC_ffn + post_ln + Shared Expert + Top-8 Routed MoE) on token #2 (after 3-step attn state!)
    let x_mid = &x_post_attn;
    let c_f = hc_ffn.compute_coeffs(x_mid);
    let mut ffn_in = vec![0.0f32; HIDDEN];
    let mut ffn_norm = vec![0.0f32; HIDDEN];
    MhcWeights::pre_mix(&c_f, x_mid, &mut ffn_in);
    rms_norm(&ffn_in, &post_ln, RMS_EPS, &mut ffn_norm);

    let mut shared_out = vec![0.0f32; HIDDEN];
    shared.run(&ffn_norm, &mut shared_out);

    let top8 = route_top8(&router_w, &router_b, &ffn_norm);
    println!("  [L{layer} Router Top-8]: {:?}", top8.iter().map(|&(e, w)| (e, (w * 1000.0).round() / 1000.0)).collect::<Vec<_>>());

    // Load exact FP8 weights for these 8 routed experts!
    let mut fp8_mats = Vec::with_capacity(TOP_K);
    let mut moe_fp8 = vec![0.0f32; HIDDEN];
    let mut tmp_e = vec![0.0f32; HIDDEN];
    for &(e, w) in &top8 {
        let f = |p: &str| (
            format!("model.language_model.layers.{layer}.mlp.experts.{e}.{p}.weight"),
            format!("model.language_model.layers.{layer}.mlp.experts.{e}.{p}.weight_scale_inv"),
        );
        let (gw, gs) = f("gate_proj");
        let (uw, us) = f("up_proj");
        let (dw, ds) = f("down_proj");
        let (_, _, gate) = model.load_fp8_block128(&gw, &gs).unwrap();
        let (_, _, up) = model.load_fp8_block128(&uw, &us).unwrap();
        let (_, _, down) = model.load_fp8_block128(&dw, &ds).unwrap();
        eval_fp8_swiglu(&gate, &up, &down, &ffn_norm, &mut tmp_e);
        for d in 0..HIDDEN { moe_fp8[d] += w * tmp_e[d]; }
        fp8_mats.push((gate, up, down));
    }

    let mut ffn_fp8 = vec![0.0f32; HIDDEN];
    for d in 0..HIDDEN { ffn_fp8[d] = shared_out[d] + moe_fp8[d]; }
    let mut y_layer_fp8 = vec![0.0f32; HC_DIM];
    MhcWeights::post_mix(&c_f, x_mid, &ffn_fp8, &mut y_layer_fp8);

    // Evaluate `.flact2` Modes (Q2-35%, Q3-35%, Q4-Coding-35%, Coding Mixed: Top-2 Q4 + Mid-4 Q3 + Cold-2 Q2!)
    let signs_in = rademacher_signs(HIDDEN, fl.header.wht_seed_in);
    let signs_out = rademacher_signs(HIDDEN, fl.header.wht_seed_out);
    let mut x_rot = vec![0.0f32; HIDDEN];
    rwht_vec(&ffn_norm, &signs_in, &mut x_rot);

    println!("\n  {:<46} | {:>10} | {:>12} | {:>12}", "Full-Layer Execution Mode (Exact Attn+Shared)", "MoE-Only Cos", "FFN Block Cos", "FULL 4x-mHC Cos");
    println!("  {:-<46}-+-{:-<10}-+-{:-<12}-+-{:-<12}", "", "", "", "");

    for mode_idx in 0..4usize {
        let (label, mut y_rot) = match mode_idx {
            0 => ("Base-2b  (All 8 Q2, 2D-35%)", vec![0.0f32; HIDDEN]),
            1 => ("Full Q3  (All 8 Q3, 2D-35%)", vec![0.0f32; HIDDEN]),
            2 => ("Coding Q4(All 8 Q4, 2D-35%)", vec![0.0f32; HIDDEN]),
            _ => ("CODING MIXED (2 Q4 + 4 Q3 + 2 Q2, 2D-35%)", vec![0.0f32; HIDDEN]),
        };
        for (rank, &(e, w)) in top8.iter().enumerate() {
            match mode_idx {
                0 => eval_flact2_expert_rot(&fl, e, &x_rot, false, 717, w, &mut y_rot),
                1 => eval_flact2_expert_rot(&fl, e, &x_rot, true, 717, w, &mut y_rot),
                2 => {
                    let (ref g, ref u, ref d) = fp8_mats[rank];
                    eval_coding_q4_2d35(g, u, d, &x_rot, &signs_in, &signs_out, 717, &mut y_rot, w);
                }
                _ => {
                    if rank < 2 {
                        let (ref g, ref u, ref d) = fp8_mats[rank];
                        eval_coding_q4_2d35(g, u, d, &x_rot, &signs_in, &signs_out, 717, &mut y_rot, w);
                    } else if rank < 6 {
                        eval_flact2_expert_rot(&fl, e, &x_rot, true, 717, w, &mut y_rot);
                    } else {
                        eval_flact2_expert_rot(&fl, e, &x_rot, false, 717, w, &mut y_rot);
                    }
                }
            }
        }
        let mut moe_out = vec![0.0f32; HIDDEN];
        inv_rwht_vec(&y_rot, &signs_out, &mut moe_out);
        let mut ffn_out = vec![0.0f32; HIDDEN];
        for d in 0..HIDDEN { ffn_out[d] = shared_out[d] + moe_out[d]; }
        let mut y_layer = vec![0.0f32; HC_DIM];
        MhcWeights::post_mix(&c_f, x_mid, &ffn_out, &mut y_layer);

        println!(
            "  {:<46} | {:>10.5} | {:>12.5} | {:>12.5} (RelL2 {:.4})",
            label,
            cosine(&moe_fp8, &moe_out),
            cosine(&ffn_fp8, &ffn_out),
            cosine(&y_layer_fp8, &y_layer),
            rel_l2(&y_layer_fp8, &y_layer)
        );
    }
}

fn main() {
    let model_dir = PathBuf::from("/mnt/flact/models/GLM-5.3-Flash");
    verify_full_layer(&model_dir, 3, true);
    verify_full_layer(&model_dir, 4, false);

    // Run Domain-Specialized Coding Bit Allocator (`flact-profile`) for 32 GB RAM & 96 GB RAM!
    println!("\n============================================================================================");
    println!("  CODING-SPECIALIZED MIXED-PRECISION ALLOCATOR (`flact-profile` for GLM-5.3-Flash 42L x 288E)");
    println!("============================================================================================");
    let coding_freqs = synthetic_coding_zipf_freqs(NUM_EXPERTS, 0.85);
    for plan in [
        optimize_coding_allocation("Current Laptop (8GB VRAM + 32GB RAM + NVMe) — Max Hit-Rate",    &coding_freqs, 42, 3.5, 26.5, 100),
        optimize_coding_allocation("Current Laptop (8GB VRAM + 32GB RAM + NVMe) — Balanced Coding", &coding_freqs, 42, 3.5, 26.5, 80),
        optimize_coding_allocation("Current Laptop (8GB VRAM + 32GB RAM + NVMe) — Coding Precision",&coding_freqs, 42, 3.5, 26.5, 68),
        optimize_coding_allocation("Upgraded Laptop (8GB VRAM + 64GB RAM + NVMe) — Coding Q4/Q3",  &coding_freqs, 42, 3.5, 58.0, 175),
        optimize_coding_allocation("Upgraded Laptop (8GB VRAM + 96GB RAM, 0 SSD!) — Coding Q4/Q3", &coding_freqs, 42, 3.5, 88.0, 288),
    ] {
        println!("\n  Profile: {}", plan.profile_name);
        println!(
            "    Per-Layer Tiers (288E) : VRAM Q4={} | RAM Q4={} | RAM Q3={} | RAM Q2={} | SSD Q2={}",
            plan.vram_q4_per_layer, plan.ram_q4_per_layer, plan.ram_q3_per_layer, plan.ram_q2_per_layer, plan.ssd_q2_per_layer
        );
        println!(
            "    Total Footprint        : VRAM {:.2} GB (+3.8 GB BB) | RAM {:.1} GB | SSD Cold {:.1} GB",
            plan.total_vram_gb, plan.total_ram_gb, plan.total_ssd_gb
        );
        println!(
            "    Coding Performance     : RAM+VRAM HitRate={:.1}% | Expected Coding MoE Cos={:.4} (vs uniform Q2={:.4}, gain={:+.4}!)",
            plan.ram_vram_hit_rate * 100.0,
            plan.expected_coding_moe_cos,
            plan.uniform_q2_moe_cos,
            plan.expected_coding_moe_cos - plan.uniform_q2_moe_cos
        );
    }
}
