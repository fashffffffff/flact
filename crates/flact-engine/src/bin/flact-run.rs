//! `flact-run`: Unified `GLM-5.3-Flash` (`Glm5Next`) 320B Inference, Chat & Overlapped Benchmark CLI!
//!
//! Modes:
//!   - `--status`   : inspect compiled directory (`48` units: `embed_head`, `final_norm`, `L0..2` Dense, `L3..44` MoE, `L45` MTP)
//!   - `--prompt`   : full 45-layer + Layer 45 MTP streaming generation (auto-activates when `full_45l_ready`)
//!   - `--chat`     : interactive coding REPL over stdin/stdout (when `full_45l_ready`)
//!   - `--bench`    : 4-way overlapped GPU-resident `OverlappedLayerPipeline` benchmark on compiled MoE layers

#[cfg(flact_cuda)]
use flact_compile::backbone_compile::{BbLayerKind, FlactBackbone, FlactLayerQ4, FlactSparseLsb1};
#[cfg(flact_cuda)]
use flact_core::format_v2::FlactLayerV2;
#[cfg(flact_cuda)]
use flact_core::q4::encode_row_q4;
#[cfg(flact_cuda)]
use flact_core::wht::{rademacher_signs, Rng};
#[cfg(flact_cuda)]
use flact_engine::coding_profile::ExpertTier;
#[cfg(flact_cuda)]
use flact_engine::fast_overlap::{
    GpuAttnView, GpuMhcView, GpuMlaKvBView, GpuMoeLayerView, GpuQ4MatView, LiveCodingHotmap,
    OverlappedLayerPipeline,
};
use flact_engine::full_model::{
    CompiledModelInventory, GenerateConfig, Glm5FullModel, Glm5GenerationRunner, ModelLoadConfig,
    SamplingConfig, GLM5_TOP_K,
};
#[cfg(flact_cuda)]
use flact_engine::mhc::{HC_DIM, HIDDEN};
#[cfg(flact_cuda)]
use flact_engine::mla::MLA_KV_LORA;
#[cfg(flact_cuda)]
use flact_engine::tier_dispatcher::{
    CpuRamExpertStore, CpuSpinPool, DispatcherConfig, ModelResidency, NvmeColdReader,
    OwnedBase2Expert, OwnedLsb1Expert, TierDispatcher, NUM_EXPERTS,
};
use flact_engine::tier_dispatcher::{AdaptiveKConfig, HybridRankPolicy};
use flact_engine::tokenizer::{Glm5Tokenizer, ReasoningEffort};
use std::env;
use std::io::{self, BufRead, Write};
#[cfg(flact_cuda)]
use std::path::Path;
use std::path::PathBuf;
#[cfg(flact_cuda)]
use std::sync::Arc;
use std::time::Instant;

#[cfg(flact_cuda)]
const KDA_PROJ: usize = 8192;
#[cfg(flact_cuda)]
const KDA_STATE_LEN: usize = 64 * 128 * 128;

#[cfg(flact_cuda)]
mod bench_gpu {
    use super::*;
    use std::ffi::c_void;
    use std::ptr;

    const CUDA_H2D: i32 = 1;

    extern "C" {
        fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaFree(dev_ptr: *mut c_void) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaMemset(dev_ptr: *mut c_void, val: i32, count: usize) -> i32;
    }

    fn ck(code: i32, ctx: &str) {
        assert_eq!(code, 0, "CUDA error in {ctx}: {code}");
    }

    pub struct DevBuf<T> {
        pub ptr: *mut T,
        pub len: usize,
    }
    impl<T> DevBuf<T> {
        pub fn alloc(len: usize) -> Self {
            let mut p = ptr::null_mut();
            let bytes = (len * std::mem::size_of::<T>()).max(4);
            ck(unsafe { cudaMalloc(&mut p, bytes) }, "cudaMalloc");
            ck(unsafe { cudaMemset(p, 0, bytes) }, "cudaMemset");
            Self { ptr: p as *mut T, len }
        }
        pub fn upload(data: &[T]) -> Self {
            let b = Self::alloc(data.len());
            if !data.is_empty() {
                ck(
                    unsafe {
                        cudaMemcpy(
                            b.ptr as *mut c_void,
                            data.as_ptr() as *const c_void,
                            data.len() * std::mem::size_of::<T>(),
                            CUDA_H2D,
                        )
                    },
                    "H2D",
                );
            }
            b
        }
    }
    impl<T> Drop for DevBuf<T> {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { cudaFree(self.ptr as *mut c_void) };
            }
        }
    }

    pub struct GpuQ4Mat {
        pub data: DevBuf<u8>,
        pub scales: DevBuf<f32>,
        pub rows: i32,
        pub cols: i32,
    }
    impl GpuQ4Mat {
        pub fn from_bb(bb: &FlactBackbone, name: &str) -> Result<Self, String> {
            let (shape, f) = bb.read_f32(name)?;
            assert_eq!(shape.len(), 2, "expected 2D tensor for {name}");
            let (rows, cols) = (shape[0], shape[1]);
            let rb = cols / 2;
            let mut packed = vec![0u8; rows * rb];
            let mut scales = vec![0.0f32; rows];
            for r in 0..rows {
                scales[r] = encode_row_q4(
                    &f[r * cols..(r + 1) * cols],
                    &mut packed[r * rb..(r + 1) * rb],
                );
            }
            Ok(Self {
                data: DevBuf::upload(&packed),
                scales: DevBuf::upload(&scales),
                rows: rows as i32,
                cols: cols as i32,
            })
        }
        pub fn view(&self) -> GpuQ4MatView {
            GpuQ4MatView {
                data: self.data.ptr,
                scales: self.scales.ptr,
                rows: self.rows,
                cols: self.cols,
            }
        }
    }

    pub struct GpuMhc {
        pub fn_w: DevBuf<f32>,
        pub base: DevBuf<f32>,
        pub scale: DevBuf<f32>,
    }
    impl GpuMhc {
        pub fn from_bb(bb: &FlactBackbone, kind: &str) -> Result<Self, String> {
            Ok(Self {
                fn_w: DevBuf::upload(&bb.read_f32(&format!("hc_{kind}_fn"))?.1),
                base: DevBuf::upload(&bb.read_f32(&format!("hc_{kind}_base"))?.1),
                scale: DevBuf::upload(&bb.read_f32(&format!("hc_{kind}_scale"))?.1),
            })
        }
        pub fn view(&self) -> GpuMhcView {
            GpuMhcView {
                fn_w: self.fn_w.ptr,
                base: self.base.ptr,
                scale: self.scale.ptr,
            }
        }
    }

    pub enum GpuAttnWeights {
        Mla {
            q_a: GpuQ4Mat,
            q_a_norm: DevBuf<f32>,
            q_b: GpuQ4Mat,
            kv_a: GpuQ4Mat,
            kv_a_norm: DevBuf<f32>,
            kv_b_q4: GpuQ4Mat,
            o_proj: GpuQ4Mat,
            c_kv_cache: DevBuf<f32>,
            seq_len: i32,
        },
        Kda {
            q_proj: GpuQ4Mat,
            k_proj: GpuQ4Mat,
            v_proj: GpuQ4Mat,
            o_proj: GpuQ4Mat,
            f_a: GpuQ4Mat,
            f_b: GpuQ4Mat,
            g_a: GpuQ4Mat,
            g_b: GpuQ4Mat,
            b_proj: GpuQ4Mat,
            q_conv1d: DevBuf<f32>,
            k_conv1d: DevBuf<f32>,
            v_conv1d: DevBuf<f32>,
            a_log: DevBuf<f32>,
            dt_bias: DevBuf<f32>,
            o_norm: DevBuf<f32>,
            s_state: DevBuf<f32>,
            q_hist: DevBuf<f32>,
            k_hist: DevBuf<f32>,
            v_hist: DevBuf<f32>,
        },
    }

    pub struct GpuCompiledLayer {
        pub layer_idx: usize,
        pub kind: BbLayerKind,
        pub hc_attn: GpuMhc,
        pub hc_ffn: GpuMhc,
        pub input_ln: DevBuf<f32>,
        pub post_ln: DevBuf<f32>,
        pub attn: GpuAttnWeights,
        pub sh_gate: GpuQ4Mat,
        pub sh_up: GpuQ4Mat,
        pub sh_down: GpuQ4Mat,
        pub router_w: DevBuf<f32>,
        pub router_bias: DevBuf<f32>,
        pub vram_q4_experts: Vec<DevBuf<u8>>,
        pub vram_q4_ids: Vec<usize>,
        pub signs_in: Vec<f32>,
        pub signs_out: Vec<f32>,
        pub vram_bytes: usize,
    }

    impl GpuCompiledLayer {
        pub fn load(compiled_dir: &Path, layer_idx: usize, max_mla_ctx: usize) -> Result<Self, String> {
            let bb_path = compiled_dir.join(format!("layer_{layer_idx}.flact_bb"));
            let bb = FlactBackbone::open(&bb_path)?;
            let kind = bb.header.layer_kind;

            let hc_attn = GpuMhc::from_bb(&bb, "attn")?;
            let hc_ffn = GpuMhc::from_bb(&bb, "ffn")?;
            let input_ln = DevBuf::upload(&bb.read_f32("input_layernorm.weight")?.1);
            let post_ln = DevBuf::upload(&bb.read_f32("post_attention_layernorm.weight")?.1);

            let attn = match kind {
                BbLayerKind::MoeMla => GpuAttnWeights::Mla {
                    q_a: GpuQ4Mat::from_bb(&bb, "self_attn.q_a_proj.weight")?,
                    q_a_norm: DevBuf::upload(&bb.read_f32("self_attn.q_a_layernorm.weight")?.1),
                    q_b: GpuQ4Mat::from_bb(&bb, "self_attn.q_b_proj.weight")?,
                    kv_a: GpuQ4Mat::from_bb(&bb, "self_attn.kv_a_proj_with_mqa.weight")?,
                    kv_a_norm: DevBuf::upload(&bb.read_f32("self_attn.kv_a_layernorm.weight")?.1),
                    kv_b_q4: GpuQ4Mat::from_bb(&bb, "self_attn.kv_b_proj.weight")?,
                    o_proj: GpuQ4Mat::from_bb(&bb, "self_attn.o_proj.weight")?,
                    c_kv_cache: DevBuf::alloc(max_mla_ctx * MLA_KV_LORA),
                    seq_len: 128,
                },
                BbLayerKind::MoeKda => GpuAttnWeights::Kda {
                    q_proj: GpuQ4Mat::from_bb(&bb, "self_attn.q_proj.weight")?,
                    k_proj: GpuQ4Mat::from_bb(&bb, "self_attn.k_proj.weight")?,
                    v_proj: GpuQ4Mat::from_bb(&bb, "self_attn.v_proj.weight")?,
                    o_proj: GpuQ4Mat::from_bb(&bb, "self_attn.o_proj.weight")?,
                    f_a: GpuQ4Mat::from_bb(&bb, "self_attn.f_a_proj.weight")?,
                    f_b: GpuQ4Mat::from_bb(&bb, "self_attn.f_b_proj.weight")?,
                    g_a: GpuQ4Mat::from_bb(&bb, "self_attn.g_a_proj.weight")?,
                    g_b: GpuQ4Mat::from_bb(&bb, "self_attn.g_b_proj.weight")?,
                    b_proj: GpuQ4Mat::from_bb(&bb, "self_attn.b_proj.weight")?,
                    q_conv1d: DevBuf::upload(&bb.read_f32("self_attn.q_conv1d.weight")?.1),
                    k_conv1d: DevBuf::upload(&bb.read_f32("self_attn.k_conv1d.weight")?.1),
                    v_conv1d: DevBuf::upload(&bb.read_f32("self_attn.v_conv1d.weight")?.1),
                    a_log: DevBuf::upload(&bb.read_f32("self_attn.A_log")?.1),
                    dt_bias: DevBuf::upload(&bb.read_f32("self_attn.dt_bias")?.1),
                    o_norm: DevBuf::upload(&bb.read_f32("self_attn.o_norm.weight")?.1),
                    s_state: DevBuf::alloc(KDA_STATE_LEN),
                    q_hist: DevBuf::alloc(3 * KDA_PROJ),
                    k_hist: DevBuf::alloc(3 * KDA_PROJ),
                    v_hist: DevBuf::alloc(3 * KDA_PROJ),
                },
                other => return Err(format!("layer {layer_idx} kind {other:?} not MoE")),
            };

            let sh_gate = GpuQ4Mat::from_bb(&bb, "mlp.shared_experts.gate_proj.weight")?;
            let sh_up = GpuQ4Mat::from_bb(&bb, "mlp.shared_experts.up_proj.weight")?;
            let sh_down = GpuQ4Mat::from_bb(&bb, "mlp.shared_experts.down_proj.weight")?;
            let router_w = DevBuf::upload(&bb.read_f32("mlp.gate.weight")?.1);
            let router_bias = DevBuf::upload(&bb.read_f32("mlp.gate.e_score_correction_bias")?.1);

            let v2_path = compiled_dir.join(format!("layer_{layer_idx}.flact2"));
            let v2 = FlactLayerV2::open(&v2_path)?;
            let signs_in = rademacher_signs(HIDDEN, v2.header.wht_seed_in);
            let signs_out = rademacher_signs(HIDDEN, v2.header.wht_seed_out);

            let mut vram_q4_experts = Vec::new();
            let mut vram_q4_ids = Vec::new();
            let q4_path = compiled_dir.join(format!("layer_{layer_idx}_coding_q4.flact4"));
            if q4_path.exists() {
                let q4 = FlactLayerQ4::open(&q4_path)?;
                for e in 0..NUM_EXPERTS {
                    if let Some(view) = q4.expert_q4(e) {
                        vram_q4_experts.push(DevBuf::upload(view.base));
                        vram_q4_ids.push(e);
                    }
                }
            }

            let vram_bytes = bb.header.total_bytes as usize
                + vram_q4_experts.iter().map(|b| b.len).sum::<usize>();

            Ok(Self {
                layer_idx,
                kind,
                hc_attn,
                hc_ffn,
                input_ln,
                post_ln,
                attn,
                sh_gate,
                sh_up,
                sh_down,
                router_w,
                router_bias,
                vram_q4_experts,
                vram_q4_ids,
                signs_in,
                signs_out,
                vram_bytes,
            })
        }

        pub fn as_moe_view<'a>(&'a self, vram_q4_ptrs: &'a [*const u8]) -> GpuMoeLayerView<'a> {
            let attn = match &self.attn {
                GpuAttnWeights::Mla {
                    q_a, q_a_norm, q_b, kv_a, kv_a_norm, kv_b_q4, o_proj, c_kv_cache, seq_len,
                } => GpuAttnView::Mla {
                    q_a: q_a.view(),
                    q_a_norm: q_a_norm.ptr,
                    q_b: q_b.view(),
                    kv_a: kv_a.view(),
                    kv_a_norm: kv_a_norm.ptr,
                    kv_b: GpuMlaKvBView::Q4 {
                        kv_b_q4: kv_b_q4.data.ptr,
                        kv_b_scales: kv_b_q4.scales.ptr,
                        c_kv_cache: c_kv_cache.ptr,
                    },
                    o_proj: o_proj.view(),
                    active_pos: ptr::null(),
                    seq_len: *seq_len,
                    n_active: 0,
                },
                GpuAttnWeights::Kda {
                    q_proj, k_proj, v_proj, o_proj, f_a, f_b, g_a, g_b, b_proj,
                    q_conv1d, k_conv1d, v_conv1d, a_log, dt_bias, o_norm,
                    s_state, q_hist, k_hist, v_hist,
                } => GpuAttnView::Kda {
                    q_proj: q_proj.view(),
                    k_proj: k_proj.view(),
                    v_proj: v_proj.view(),
                    o_proj: o_proj.view(),
                    f_a: f_a.view(),
                    f_b: f_b.view(),
                    g_a: g_a.view(),
                    g_b: g_b.view(),
                    b_proj: b_proj.view(),
                    q_conv1d: q_conv1d.ptr,
                    k_conv1d: k_conv1d.ptr,
                    v_conv1d: v_conv1d.ptr,
                    a_log: a_log.ptr,
                    dt_bias: dt_bias.ptr,
                    o_norm: o_norm.ptr,
                    s_state: s_state.ptr,
                    q_hist: q_hist.ptr,
                    k_hist: k_hist.ptr,
                    v_hist: v_hist.ptr,
                    wy_k: ptr::null_mut(),
                    wy_g: ptr::null_mut(),
                    wy_d: ptr::null_mut(),
                },
            };
            GpuMoeLayerView {
                hc_attn: self.hc_attn.view(),
                hc_ffn: self.hc_ffn.view(),
                input_ln: self.input_ln.ptr,
                post_ln: self.post_ln.ptr,
                attn,
                sh_gate: self.sh_gate.view(),
                sh_up: self.sh_up.view(),
                sh_down: self.sh_down.view(),
                router_w: self.router_w.ptr,
                router_bias: self.router_bias.ptr,
                vram_q4_ptrs,
                signs_in: &self.signs_in,
                signs_out: &self.signs_out,
            }
        }
    }
}

struct CliOpts {
    compiled_dir: PathBuf,
    model_dir: PathBuf,
    prompt: String,
    system: String,
    status_only: bool,
    chat_mode: bool,
    bench_mode: bool,
    fast_mode: bool,
    exact_mode: bool,
    calibrate_demo: bool,
    hotmap: Option<PathBuf>,
    no_hotmap: bool,
    save_hotmap: Option<PathBuf>,
    max_tokens: usize,
    spec_batch: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    sample_top_k: Option<usize>,
    rep_penalty: Option<f32>,
    seed: u64,
    cache_lambda: f32,
    max_ctx: usize,
    vram_experts: Option<usize>,
    vram_q2_experts: Option<usize>,
    vram_q2_extra: Option<usize>,
    prefetch_k: Option<usize>,
    ram_q2_experts: Option<usize>,
    pinned_q2: Option<usize>,
    ram_q2_half_experts: Option<usize>,
    q2_half_k: Option<usize>,
    ram_sign1_experts: Option<usize>,
    ram_experts: Option<usize>,
    keep_k: Option<usize>,
    tail_keep_k: Option<usize>,
    gate_skip_eps: Option<f32>,
    tail_gate_skip_eps: Option<f32>,
    top_k: Option<usize>,
    no_dynamic_cache: bool,
    use_flact1: bool,
    adaptive_k: Option<bool>,
    tau_min: Option<f32>,
    tau_cov: Option<f32>,
    max_ssd: Option<usize>,
    hybrid_rank: Option<bool>,
    sacred_rank_all: Option<u8>,
    sacred_frac: Option<f32>,
    anchor_tokens: Option<usize>,
    sacred_rank_anchor: Option<u8>,
    sacred_frac_anchor: Option<f32>,
    spec_tau_min: Option<f32>,
    max_renorm: Option<f32>,
    no_drop_rank: Option<u8>,
    ssd_sign1_tail: Option<bool>,
    upgrade_q2_half_tokens: Option<usize>,
    proportional_ram: Option<bool>,
    mtp_min_conf: Option<f32>,
    mtp_chain_conf: Option<f32>,
    no_ngram: bool,
    debug_mtp: bool,
    cpu_threads: Option<usize>,
    no_mtp: bool,
    effort: Option<ReasoningEffort>,
    iters: usize,
}

fn print_usage() {
    println!(
        "Usage: flact-run [OPTIONS]\n\
         \n\
         Modes:\n\
           --chat                       Interactive coding REPL (default verified fast preset)\n\
           --prompt <TEXT>              Single-turn generation\n\
           --system <TEXT>              Optional system prompt\n\
           --status                     Inspect compiled model inventory and exit\n\
           --bench                      Run 4-way overlapped layer microbenchmark\n\
           --exact                      Strict lossless Pure-Q2 Top-8 full-width mode (no hybrid/drop)\n\
         \n\
         Common Tuning:\n\
           --compiled-dir <PATH>        Compiled FLACT directory (env: FLACT_COMPILED_DIR)\n\
           --model-dir <PATH>           HF tokenizer directory (env: FLACT_GLM53_MODEL_DIR)\n\
           --hotmap <PATH>              Explicit hotmap JSON (auto-detects hotmap_multidomain_k2048.json)\n\
           --no-hotmap                  Disable hotmap auto-detection\n\
           --max-tokens <N>             Max generated tokens per turn (default: 640)\n\
           --max-ctx <N>                Max context length (default: 2048)\n\
           --effort <none|low|high|max|omit>  Reasoning effort (default: low)\n\
           --spec-batch <1..8>          Speculative verify batch size (default: 4)\n\
           --temperature <F>            Sampling temperature (default: 0.20)\n\
           --top-p <F>                  Nucleus top-p (default: 0.95)\n\
           --sample-top-k <N>           Sampling top-k (0..=64 for GPU fast path, default: 0)\n\
           --rep-penalty <F>            Repetition penalty on generated ordinary tokens (default: 1.05)\n\
           --seed <U64>                 RNG seed (default: 42)\n\
           --cpu-threads <N>            CPU worker threads (default: 12)\n\
           --vram-q2-extra <N|auto>     Extra VRAM Q2 slots across hottest layers (default: auto)\n\
           --vram-q2-auto               Shorthand for `--vram-q2-extra auto`\n\
           --mtp-min-conf <F>           Min raw T=1.0 MTP confidence before CAP B=1 fallback (default: 0.22)\n\
           --mtp-chain-conf <F>         Min cumulative confidence for chained MTP drafts (default: 0.38)\n\
           --ram-q2-half-experts <N>    Tier-2 RamQ2Half neuron-pruned Q2 experts per layer (default: 0)\n\
           --q2-half-k <K>              Retained intermediate neurons K for RamQ2Half (default: 1024; e.g. 768, 1024, 1280)\n\
           --upgrade-q2-half-tokens <N> Upgrade sacred RamQ2Half hits to full Q2 for first N batch tokens (default: 1; 0=never, 1=t0, 2=t0..1)"
    );
}

fn resolve_hotmap_path(opts: &CliOpts) -> Option<(PathBuf, &'static str)> {
    if opts.no_hotmap {
        return None;
    }
    if let Some(ref p) = opts.hotmap {
        return Some((p.clone(), "explicit"));
    }
    for name in [
        "hotmap_multidomain_k2048.json",
        "coding_hotmap.json",
        "hotmap.json",
    ] {
        let cand = opts.compiled_dir.join(name);
        if cand.is_file() {
            return Some((cand, "auto"));
        }
    }
    None
}

fn parse_cli() -> CliOpts {
    let args: Vec<String> = env::args().collect();
    let compiled_dir = PathBuf::from(
        env::var("FLACT_COMPILED_DIR")
            .unwrap_or_else(|_| "/mnt/flact/glm53_compiled".to_string()),
    );
    let model_dir = PathBuf::from(
        env::var("FLACT_GLM53_MODEL_DIR")
            .unwrap_or_else(|_| "/mnt/flact/models/GLM-5.3-Flash".to_string()),
    );
    let mut opts = CliOpts {
        compiled_dir,
        model_dir,
        prompt: "Write a fixed-size safe Rust RingBuffer<T> with push and pop methods.".to_string(),
        system: String::new(),
        status_only: false,
        chat_mode: false,
        bench_mode: false,
        fast_mode: false,
        exact_mode: false,
        calibrate_demo: false,
        hotmap: None,
        no_hotmap: false,
        save_hotmap: None,
        max_tokens: 640,
        spec_batch: None,
        temperature: None,
        top_p: None,
        sample_top_k: None,
        rep_penalty: None,
        seed: 42,
        cache_lambda: 0.0,
        max_ctx: 2048,
        vram_experts: None,
        vram_q2_experts: None,
        vram_q2_extra: None,
        prefetch_k: None,
        ram_q2_experts: None,
        pinned_q2: None,
        ram_q2_half_experts: None,
        q2_half_k: None,
        ram_sign1_experts: None,
        ram_experts: None,
        keep_k: None,
        tail_keep_k: None,
        gate_skip_eps: None,
        tail_gate_skip_eps: None,
        top_k: None,
        no_dynamic_cache: false,
        use_flact1: false,
        adaptive_k: None,
        tau_min: None,
        tau_cov: None,
        max_ssd: None,
        hybrid_rank: None,
        sacred_rank_all: None,
        sacred_frac: None,
        anchor_tokens: None,
        sacred_rank_anchor: None,
        sacred_frac_anchor: None,
        spec_tau_min: None,
        max_renorm: None,
        no_drop_rank: None,
        ssd_sign1_tail: None,
        upgrade_q2_half_tokens: None,
        proportional_ram: None,
        mtp_min_conf: None,
        mtp_chain_conf: None,
        no_ngram: false,
        debug_mtp: false,
        cpu_threads: None,
        no_mtp: false,
        effort: None,
        iters: 8,
    };
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            "--compiled-dir" if i + 1 < args.len() => { i += 1; opts.compiled_dir = PathBuf::from(&args[i]); }
            "--model-dir" if i + 1 < args.len() => { i += 1; opts.model_dir = PathBuf::from(&args[i]); }
            "--prompt" if i + 1 < args.len() => { i += 1; opts.prompt = args[i].clone(); }
            "--system" if i + 1 < args.len() => { i += 1; opts.system = args[i].clone(); }
            "--status" => { opts.status_only = true; }
            "--chat" => { opts.chat_mode = true; }
            "--bench" => { opts.bench_mode = true; }
            "--fast" => { opts.fast_mode = true; }
            "--exact" => { opts.exact_mode = true; }
            "--calibrate-demo" => { opts.calibrate_demo = true; }
            "--hotmap" if i + 1 < args.len() => { i += 1; opts.hotmap = Some(PathBuf::from(&args[i])); }
            "--no-hotmap" => { opts.no_hotmap = true; }
            "--save-hotmap" if i + 1 < args.len() => { i += 1; opts.save_hotmap = Some(PathBuf::from(&args[i])); }
            "--max-tokens" if i + 1 < args.len() => { i += 1; opts.max_tokens = args[i].parse().unwrap_or(opts.max_tokens); }
            "--spec-batch" if i + 1 < args.len() => { i += 1; opts.spec_batch = args[i].parse().ok(); }
            "--temperature" if i + 1 < args.len() => { i += 1; opts.temperature = args[i].parse().ok(); }
            "--top-p" if i + 1 < args.len() => { i += 1; opts.top_p = args[i].parse().ok(); }
            "--sample-top-k" if i + 1 < args.len() => { i += 1; opts.sample_top_k = args[i].parse().ok(); }
            "--rep-penalty" if i + 1 < args.len() => { i += 1; opts.rep_penalty = args[i].parse().ok(); }
            "--seed" if i + 1 < args.len() => { i += 1; opts.seed = args[i].parse().unwrap_or(opts.seed); }
            "--cache-lambda" if i + 1 < args.len() => { i += 1; opts.cache_lambda = args[i].parse().unwrap_or(opts.cache_lambda); }
            "--max-ctx" if i + 1 < args.len() => { i += 1; opts.max_ctx = args[i].parse().unwrap_or(opts.max_ctx); }
            "--vram-experts" if i + 1 < args.len() => { i += 1; opts.vram_experts = args[i].parse().ok(); }
            "--vram-q2-experts" if i + 1 < args.len() => { i += 1; opts.vram_q2_experts = args[i].parse().ok(); }
            "--vram-q2-extra" if i + 1 < args.len() => {
                i += 1;
                opts.vram_q2_extra = if args[i].eq_ignore_ascii_case("auto") {
                    Some(usize::MAX)
                } else {
                    args[i].parse().ok()
                };
            }
            "--vram-q2-auto" => {
                opts.vram_q2_extra = Some(usize::MAX);
            }
            "--prefetch-k" if i + 1 < args.len() => { i += 1; opts.prefetch_k = args[i].parse().ok(); }
            "--ram-q2-experts" if i + 1 < args.len() => { i += 1; opts.ram_q2_experts = args[i].parse().ok(); }
            "--pinned-q2" if i + 1 < args.len() => { i += 1; opts.pinned_q2 = args[i].parse().ok(); }
            "--ram-q2-half-experts" if i + 1 < args.len() => { i += 1; opts.ram_q2_half_experts = args[i].parse().ok(); }
            "--q2-half-k" if i + 1 < args.len() => { i += 1; opts.q2_half_k = args[i].parse().ok(); }
            "--ram-sign1-experts" if i + 1 < args.len() => { i += 1; opts.ram_sign1_experts = args[i].parse().ok(); }
            "--ram-experts" if i + 1 < args.len() => { i += 1; opts.ram_experts = args[i].parse().ok(); }
            "--keep-k" if i + 1 < args.len() => { i += 1; opts.keep_k = args[i].parse().ok(); }
            "--tail-keep-k" if i + 1 < args.len() => { i += 1; opts.tail_keep_k = args[i].parse().ok(); }
            "--gate-skip-eps" if i + 1 < args.len() => { i += 1; opts.gate_skip_eps = args[i].parse().ok(); }
            "--tail-gate-skip-eps" if i + 1 < args.len() => { i += 1; opts.tail_gate_skip_eps = args[i].parse().ok(); }
            "--top-k" if i + 1 < args.len() => { i += 1; opts.top_k = args[i].parse().ok(); }
            "--no-dynamic-cache" => { opts.no_dynamic_cache = true; }
            "--use-flact1" => { opts.use_flact1 = true; }
            "--adaptive-k" => { opts.adaptive_k = Some(true); }
            "--no-adaptive-k" => { opts.adaptive_k = Some(false); }
            "--tau-min" if i + 1 < args.len() => { i += 1; opts.tau_min = args[i].parse().ok(); }
            "--tau-cov" if i + 1 < args.len() => { i += 1; opts.tau_cov = args[i].parse().ok(); }
            "--max-ssd" if i + 1 < args.len() => { i += 1; opts.max_ssd = args[i].parse().ok(); }
            "--hybrid-rank" => { opts.hybrid_rank = Some(true); }
            "--no-hybrid-rank" => { opts.hybrid_rank = Some(false); }
            "--sacred-rank-all" if i + 1 < args.len() => { i += 1; opts.sacred_rank_all = args[i].parse().ok(); }
            "--sacred-frac" if i + 1 < args.len() => { i += 1; opts.sacred_frac = args[i].parse().ok(); }
            "--anchor-tokens" if i + 1 < args.len() => { i += 1; opts.anchor_tokens = args[i].parse().ok(); }
            "--sacred-rank-anchor" if i + 1 < args.len() => { i += 1; opts.sacred_rank_anchor = args[i].parse().ok(); }
            "--sacred-frac-anchor" if i + 1 < args.len() => { i += 1; opts.sacred_frac_anchor = args[i].parse().ok(); }
            "--spec-tau-min" if i + 1 < args.len() => { i += 1; opts.spec_tau_min = args[i].parse().ok(); }
            "--max-renorm" if i + 1 < args.len() => { i += 1; opts.max_renorm = args[i].parse().ok(); }
            "--no-drop-rank" if i + 1 < args.len() => { i += 1; opts.no_drop_rank = args[i].parse().ok(); }
            "--ssd-sign1-tail" => { opts.ssd_sign1_tail = Some(true); }
            "--no-ssd-sign1-tail" => { opts.ssd_sign1_tail = Some(false); }
            "--upgrade-q2-half-tokens" if i + 1 < args.len() => { i += 1; opts.upgrade_q2_half_tokens = args[i].parse().ok(); }
            "--proportional-ram" => { opts.proportional_ram = Some(true); }
            "--no-proportional-ram" => { opts.proportional_ram = Some(false); }
            "--mtp-min-conf" if i + 1 < args.len() => { i += 1; opts.mtp_min_conf = args[i].parse().ok(); }
            "--mtp-chain-conf" if i + 1 < args.len() => { i += 1; opts.mtp_chain_conf = args[i].parse().ok(); }
            "--no-ngram" => { opts.no_ngram = true; }
            "--debug-mtp" => { opts.debug_mtp = true; }
            "--cpu-threads" if i + 1 < args.len() => { i += 1; opts.cpu_threads = args[i].parse().ok(); }
            "--no-mtp" => { opts.no_mtp = true; }
            "--iters" if i + 1 < args.len() => { i += 1; opts.iters = args[i].parse().unwrap_or(opts.iters); }
            "--effort" if i + 1 < args.len() => {
                i += 1;
                opts.effort = Some(match args[i].to_lowercase().as_str() {
                    "none" | "off" | "nothink" => ReasoningEffort::None,
                    "low" => ReasoningEffort::Low,
                    "high" => ReasoningEffort::High,
                    "max" => ReasoningEffort::Max,
                    "omit" => ReasoningEffort::Omit,
                    other => {
                        eprintln!(
                            "  [Warn] Unknown --effort {:?} (expected none|low|high|max|omit); falling back to high",
                            other
                        );
                        ReasoningEffort::High
                    }
                });
            }
            _ => {}
        }
        i += 1;
    }
    opts
}

fn print_profile_and_dyncache(model: &Glm5FullModel) {
    println!("{}", model.profile().summary_lines());
    if let Some(disp) = model.dispatcher() {
        let dc = disp.dynamic_cache_stats();
        println!(
            "  [DynCache] q2_dyn={} q2h_dyn={} s1_dyn={} promotions={} evictions={} zero_copy_swaps={} base2_extractions={} aging_passes={} sacred_up={} q2h_hits={} q2h_prom={} q2h_dem={} s1_hits={} pf_iss={} pf_hit={} pf_miss={}",
            disp.dynamic_q2_cache_enabled(),
            disp.dynamic_q2_half_cache_enabled(),
            disp.dynamic_sign1_cache_enabled(),
            dc.promotions,
            dc.evictions,
            dc.zero_copy_swaps,
            dc.base2_extractions,
            dc.aging_passes,
            dc.sacred_upgrades,
            dc.q2_half_hits,
            dc.q2_half_promotions,
            dc.q2_half_demotions,
            dc.sign1_hits,
            dc.prefetch_issued,
            dc.prefetch_hits,
            dc.prefetch_misses
        );
    }
}

fn run_full_generation(opts: &CliOpts, tok: &Glm5Tokenizer) {
    let mut load_cfg = ModelLoadConfig::default();
    load_cfg.max_ctx = opts.max_ctx;
    load_cfg.max_ssd_misses_per_layer = if opts.fast_mode { Some(1) } else { None };

    // Stage 1: Base Preset (`default` verified fast/accurate profile vs `--exact` pure-Q2 lossless)
    let resolved_hotmap = resolve_hotmap_path(opts);
    if let Some((ref hm_path, src)) = resolved_hotmap {
        println!("  [Hotmap] Using ({src}) {:?}", hm_path);
        load_cfg.hotmap_path = Some(hm_path.clone());
    } else {
        println!("  [Hotmap] None (router-bias fallback)");
    }

    // Shared lossless placement/prefetch wins (enabled in BOTH default and `--exact`!)
    load_cfg.max_vram_q4_per_layer = 0;
    load_cfg.max_vram_q2_per_layer = 8;
    load_cfg.vram_q2_extra_slots = usize::MAX; // auto-pack single contiguous slab with 280 MiB headroom
    load_cfg.prefetch_k = 1;
    load_cfg.cpu_threads = 12;
    load_cfg.keep_k_b1 = 2048;
    load_cfg.keep_k_b4 = 2048;
    load_cfg.tail_keep_k = 0;
    load_cfg.gate_skip_eps = 0.0;
    load_cfg.tail_gate_skip_eps = 0.0;
    load_cfg.active_top_k = GLM5_TOP_K;
    load_cfg.proportional_ram = resolved_hotmap.is_some();

    if opts.exact_mode {
        // Strict lossless Pure-Q2 Top-8 full-width mode (no Sign1, no Q2Half, no AdaptiveK, no HybridRank drops)
        load_cfg.max_ram_q2_per_layer = 86;
        load_cfg.pinned_ram_q2_per_layer = 48;
        load_cfg.max_ram_q2_half_per_layer = 0;
        load_cfg.max_ram_sign1_per_layer = 0;
        load_cfg.adaptive_k = None;
        load_cfg.hybrid_rank_policy = None;
    } else {
        // Verified 320B hybrid preset (~22.97 GiB Pure-Q2 RAM, ~7.6 GiB VRAM via auto slab, CAP B=1 + strict 1.60 spec guard)
        load_cfg.max_ram_q2_per_layer = 86;
        load_cfg.pinned_ram_q2_per_layer = 46;
        load_cfg.max_ram_q2_half_per_layer = 0;
        load_cfg.max_ram_sign1_per_layer = 0;
        load_cfg.adaptive_k = Some(AdaptiveKConfig {
            tau_min: 0.14,
            tau_cov: 0.80,
            max_ssd_cap: 0,
        });
        let mut pol = HybridRankPolicy::default();
        pol.sacred_q2_rank_all = 255;
        pol.sacred_q2_frac_all = 0.35;
        pol.anchor_tokens = 2;
        pol.sacred_q2_rank_anchor = 0;
        pol.sacred_q2_frac_anchor = 0.24;
        pol.no_drop_rank_all = 255;
        pol.max_renorm = 1.35;
        pol.use_sign1_for_non_sacred_ssd = true;
        load_cfg.hybrid_rank_policy = Some(pol);
    }

    // Stage 2: Explicit CLI Overrides
    if let Some(v) = opts.vram_experts {
        load_cfg.max_vram_q4_per_layer = v;
    }
    if let Some(vq2) = opts.vram_q2_experts {
        load_cfg.max_vram_q2_per_layer = vq2;
    }
    if let Some(ve) = opts.vram_q2_extra {
        load_cfg.vram_q2_extra_slots = ve;
    }
    if let Some(pf) = opts.prefetch_k {
        load_cfg.prefetch_k = pf;
    }
    if let Some(r) = opts.ram_experts {
        load_cfg.max_ram_experts_per_layer = r;
        if opts.ram_q2_experts.is_none()
            && opts.ram_q2_half_experts.is_none()
            && opts.ram_sign1_experts.is_none()
        {
            let q2 = load_cfg.max_ram_q2_per_layer.min(r);
            load_cfg.max_ram_q2_per_layer = q2;
            load_cfg.max_ram_sign1_per_layer = r.saturating_sub(q2);
        }
    }
    if let Some(rq2) = opts.ram_q2_experts {
        load_cfg.max_ram_q2_per_layer = rq2;
    }
    if let Some(pq2) = opts.pinned_q2 {
        load_cfg.pinned_ram_q2_per_layer = pq2;
    }
    if let Some(rq2h) = opts.ram_q2_half_experts {
        load_cfg.max_ram_q2_half_per_layer = rq2h;
    }
    if let Some(q2hk) = opts.q2_half_k {
        load_cfg.q2_half_inter = q2hk.clamp(256, 2048) & !7;
    }
    if let Some(rs1) = opts.ram_sign1_experts {
        load_cfg.max_ram_sign1_per_layer = rs1;
    }
    load_cfg.max_ram_experts_per_layer = load_cfg.max_ram_q2_per_layer
        + load_cfg.max_ram_q2_half_per_layer
        + load_cfg.max_ram_sign1_per_layer;
    if let Some(k) = opts.keep_k {
        load_cfg.keep_k_b1 = k;
        load_cfg.keep_k_b4 = k;
    }
    if let Some(tk) = opts.tail_keep_k {
        load_cfg.tail_keep_k = tk;
    }
    if let Some(ge) = opts.gate_skip_eps {
        load_cfg.gate_skip_eps = ge.max(0.0);
    }
    if let Some(tge) = opts.tail_gate_skip_eps {
        load_cfg.tail_gate_skip_eps = tge.max(0.0);
    }
    if let Some(k) = opts.top_k {
        load_cfg.active_top_k = k.clamp(1, GLM5_TOP_K);
    }
    if opts.no_dynamic_cache {
        load_cfg.dynamic_q2_cache = false;
        load_cfg.dynamic_q2_half_cache = false;
        load_cfg.dynamic_sign1_cache = false;
    }
    if opts.use_flact1 {
        load_cfg.use_flact1 = true;
    }
    if opts.adaptive_k == Some(false) {
        load_cfg.adaptive_k = None;
    } else if opts.adaptive_k == Some(true)
        || opts.tau_min.is_some()
        || opts.tau_cov.is_some()
        || opts.max_ssd.is_some()
    {
        let base_ak = load_cfg.adaptive_k.unwrap_or(AdaptiveKConfig {
            tau_min: 0.14,
            tau_cov: 0.80,
            max_ssd_cap: 0,
        });
        load_cfg.adaptive_k = Some(AdaptiveKConfig {
            tau_min: opts.tau_min.unwrap_or(base_ak.tau_min),
            tau_cov: opts.tau_cov.unwrap_or(base_ak.tau_cov),
            max_ssd_cap: opts.max_ssd.unwrap_or(base_ak.max_ssd_cap),
        });
    }
    if opts.hybrid_rank == Some(false) {
        load_cfg.hybrid_rank_policy = None;
    } else if opts.hybrid_rank == Some(true)
        || opts.sacred_rank_all.is_some()
        || opts.sacred_frac.is_some()
        || opts.anchor_tokens.is_some()
        || opts.sacred_rank_anchor.is_some()
        || opts.sacred_frac_anchor.is_some()
        || opts.spec_tau_min.is_some()
        || opts.max_renorm.is_some()
        || opts.no_drop_rank.is_some()
        || opts.ssd_sign1_tail.is_some()
        || opts.upgrade_q2_half_tokens.is_some()
    {
        let mut pol = load_cfg.hybrid_rank_policy.unwrap_or_default();
        if let Some(sr) = opts.sacred_rank_all {
            pol.sacred_q2_rank_all = sr;
        }
        if let Some(sf) = opts.sacred_frac {
            pol.sacred_q2_frac_all = sf;
        }
        if let Some(at) = opts.anchor_tokens {
            pol.anchor_tokens = at;
        }
        if let Some(sra) = opts.sacred_rank_anchor {
            pol.sacred_q2_rank_anchor = sra;
        }
        if let Some(sfa) = opts.sacred_frac_anchor {
            pol.sacred_q2_frac_anchor = sfa;
        }
        if let Some(st) = opts.spec_tau_min {
            pol.spec_tau_min = st;
        }
        if let Some(mr) = opts.max_renorm {
            pol.max_renorm = mr;
        }
        if let Some(ndr) = opts.no_drop_rank {
            pol.no_drop_rank_all = ndr;
        }
        if let Some(sst) = opts.ssd_sign1_tail {
            pol.use_sign1_for_non_sacred_ssd = sst;
        }
        if let Some(uq2h) = opts.upgrade_q2_half_tokens {
            pol.upgrade_q2_half_tokens = uq2h;
        }
        load_cfg.hybrid_rank_policy = Some(pol);
    }
    if let Some(prop) = opts.proportional_ram {
        load_cfg.proportional_ram = prop;
    }
    if let Some(t) = opts.cpu_threads {
        load_cfg.cpu_threads = t.max(1);
    }
    if opts.no_mtp {
        load_cfg.load_mtp = false;
    }

    let eff_spec_batch = opts.spec_batch.unwrap_or(4);
    let eff_effort = opts.effort.unwrap_or(ReasoningEffort::Low);
    let eff_temp = opts.temperature.unwrap_or(0.20);
    let eff_top_p = opts.top_p.unwrap_or(0.95);
    let eff_sample_top_k = opts.sample_top_k.unwrap_or(0);
    let eff_rep_penalty = opts.rep_penalty.unwrap_or(1.05);
    let eff_mtp_min_conf = opts.mtp_min_conf.unwrap_or(0.22);
    let eff_mtp_chain_conf = opts.mtp_chain_conf.unwrap_or(0.38);

    let tail_k_str = if load_cfg.tail_keep_k > 0 {
        format!(" tail_k={}", load_cfg.tail_keep_k)
    } else {
        String::new()
    };
    let gate_eps_str = if load_cfg.gate_skip_eps > 0.0 || load_cfg.tail_gate_skip_eps > 0.0 {
        format!(
            " gate_eps={:.2}/{:.2}",
            load_cfg.gate_skip_eps,
            if load_cfg.tail_gate_skip_eps > 0.0 {
                load_cfg.tail_gate_skip_eps
            } else {
                load_cfg.gate_skip_eps
            }
        )
    } else {
        String::new()
    };
    let top_k_str = if load_cfg.active_top_k < GLM5_TOP_K {
        format!(" top_k={}", load_cfg.active_top_k)
    } else {
        String::new()
    };
    let vram_extra_str = if load_cfg.vram_q2_extra_slots == usize::MAX {
        "auto".to_string()
    } else {
        format!("+{}", load_cfg.vram_q2_extra_slots)
    };
    println!(
        "  [FullModel] Loading 45L + MTP={} mode={} from {:?} (VRAM_Q4={}/L VRAM_Q2={}/L[{}] pf_k={}, RAM_Q2={}/L[pin={}] RAM_Q2_HALF={}/L[k={}] RAM_SIGN1={}/L prop={}, q2_dyn={} q2h_dyn={} s1_dyn={} flact1={}, adaptive_k={:?}, hybrid_rank={}, keep_k={}{}{}{}, spec_b={} effort={:?} temp={:.2} rep_pen={:.2}, threads={}, max_ctx={}, fast={})...",
        load_cfg.load_mtp,
        if opts.exact_mode { "exact" } else { "default" },
        opts.compiled_dir,
        load_cfg.max_vram_q4_per_layer,
        load_cfg.max_vram_q2_per_layer,
        vram_extra_str,
        load_cfg.prefetch_k,
        load_cfg.max_ram_q2_per_layer,
        load_cfg.pinned_ram_q2_per_layer,
        load_cfg.max_ram_q2_half_per_layer,
        load_cfg.q2_half_inter,
        load_cfg.max_ram_sign1_per_layer,
        load_cfg.proportional_ram,
        load_cfg.dynamic_q2_cache,
        load_cfg.dynamic_q2_half_cache,
        load_cfg.dynamic_sign1_cache,
        load_cfg.use_flact1,
        load_cfg.adaptive_k,
        load_cfg.hybrid_rank_policy.is_some(),
        load_cfg.keep_k_b1,
        tail_k_str,
        gate_eps_str,
        top_k_str,
        eff_spec_batch,
        eff_effort,
        eff_temp,
        eff_rep_penalty,
        load_cfg.cpu_threads,
        load_cfg.max_ctx,
        opts.fast_mode
    );
    let t0 = Instant::now();
    let mut model = Glm5FullModel::load(&opts.compiled_dir, load_cfg).expect("Glm5FullModel::load");
    println!(
        "  [FullModel] Ready in {:.2}s! (RAM experts={:.2} GiB | gpu_lm_head={} | gpu_fast_sample={} | mtp={} mtp_bf16={})",
        t0.elapsed().as_secs_f64(),
        model.ram_resident_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        model.embed_head().is_lm_head_on_gpu(),
        model.is_fast_gpu_sampling_available(),
        model.has_mtp(),
        model.mtp_eh_proj_is_bf16()
    );

    let gen_cfg = GenerateConfig {
        max_new_tokens: opts.max_tokens,
        spec_batch: eff_spec_batch,
        sampling: SamplingConfig {
            temperature: eff_temp,
            top_p: eff_top_p,
            top_k: eff_sample_top_k,
            repetition_penalty: eff_rep_penalty,
            seed: opts.seed,
        },
        cache_bonus_lambda: opts.cache_lambda,
        use_ngram_draft: !opts.no_ngram,
        mtp_min_conf: eff_mtp_min_conf,
        mtp_chain_conf: eff_mtp_chain_conf,
        debug_mtp: opts.debug_mtp,
        ..GenerateConfig::default()
    };

    let mut runner = Glm5GenerationRunner::new(&mut model);
    if opts.chat_mode {
        println!("  [Chat] Interactive GLM-5.3-Flash coding mode (empty line or Ctrl-D to exit)");
        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            let Ok(user_msg) = line else { break };
            let trimmed = user_msg.trim();
            if trimmed.is_empty() {
                break;
            }
            print!("\nAssistant> ");
            let _ = io::stdout().flush();
            let stats = runner
                .generate_coding_prompt_streaming(
                    tok,
                    &opts.system,
                    trimmed,
                    eff_effort,
                    &gen_cfg,
                    |_id, piece| {
                        print!("{piece}");
                        let _ = io::stdout().flush();
                    },
                )
                .expect("generate");
            println!(
                "\n\n  [Stats] {} tok in {:.2}s = {:.1} tok/s | prefill {:.0} ms | MTP accept={:.2} | VRAM={:.0}% RAM={:.0}% SSD={:.0}% | stop={:?}",
                stats.generated_tokens,
                stats.decode_ms / 1000.0,
                stats.decode_tps,
                stats.prefill_ms,
                stats.mean_mtp_accept,
                stats.vram_hit_rate * 100.0,
                stats.ram_hit_rate * 100.0,
                stats.ssd_miss_rate * 100.0,
                stats.stop_reason
            );
            print_profile_and_dyncache(runner.backend());
            println!();
        }
    } else {
        println!("\nPrompt> {}\n\nAssistant> ", opts.prompt);
        let _ = io::stdout().flush();
        let stats = runner
            .generate_coding_prompt_streaming(
                tok,
                &opts.system,
                &opts.prompt,
                eff_effort,
                &gen_cfg,
                |_id, piece| {
                    print!("{piece}");
                    let _ = io::stdout().flush();
                },
            )
            .expect("generate");
        println!(
            "\n\n  [Stats] {} tok in {:.2}s = {:.1} tok/s | prefill {:.0} ms | MTP accept={:.2} | VRAM={:.0}% RAM={:.0}% SSD={:.0}% | stop={:?}",
            stats.generated_tokens,
            stats.decode_ms / 1000.0,
            stats.decode_tps,
            stats.prefill_ms,
            stats.mean_mtp_accept,
            stats.vram_hit_rate * 100.0,
            stats.ram_hit_rate * 100.0,
            stats.ssd_miss_rate * 100.0,
            stats.stop_reason
        );
        print_profile_and_dyncache(runner.backend());
    }

    if let Some(ref hm_path) = opts.save_hotmap {
        let m = runner.backend();
        m.profile()
            .save_hotmap_json(hm_path, m.moe_layer_indices())
            .expect("save_hotmap_json");
        println!("  [Hotmap] Saved observed routing hotmap -> {:?}", hm_path);
    }
}

#[cfg(flact_cuda)]
fn run_overlapped_bench(opts: &CliOpts, found_layers: &[usize]) {
    use bench_gpu::GpuCompiledLayer;

    let n_loaded = found_layers.len();
    let mut gpu_layers = Vec::with_capacity(n_loaded);
    let mut residency = ModelResidency::new_uniform(n_loaded, NUM_EXPERTS, ExpertTier::SsdQ2);
    let mut ram_store = CpuRamExpertStore::new(n_loaded, NUM_EXPERTS);
    let mut nvme_reader = NvmeColdReader::new(4, 16).expect("NvmeColdReader");

    let t_load = Instant::now();
    let mut total_vram_mb = 0.0f64;
    for (slot_l, &l) in found_layers.iter().enumerate() {
        let gl = GpuCompiledLayer::load(&opts.compiled_dir, l, 512).expect("load GpuCompiledLayer");
        total_vram_mb += gl.vram_bytes as f64 / 1e6;

        let v2_path = opts.compiled_dir.join(format!("layer_{l}.flact2"));
        let v2 = FlactLayerV2::open(&v2_path).expect("open .flact2");
        let sparse_l1 = FlactSparseLsb1::open(&v2_path).expect("open sparse SLB1");
        nvme_reader
            .register_layer_file(slot_l, &v2_path)
            .expect("register NVMe O_DIRECT");

        for (vslot, &eid) in gl.vram_q4_ids.iter().enumerate() {
            residency.set_tier(slot_l, eid, ExpertTier::VramQ4, vslot as u32);
        }
        let mut order: Vec<usize> = (0..NUM_EXPERTS).collect();
        if opts.calibrate_demo {
            let bb_path = opts.compiled_dir.join(format!("layer_{l}.flact_bb"));
            let bb_tmp = FlactBackbone::open(&bb_path).expect("open bb");
            let (_, rb) = bb_tmp.read_f32("mlp.gate.e_score_correction_bias").unwrap();
            order.sort_by(|&a, &b| rb[b].total_cmp(&rb[a]));
        }
        let (mut ram_q3_cnt, mut ram_q2_cnt) = (0usize, 0usize);
        for &e in &order {
            if residency.tier(slot_l, e) == ExpertTier::VramQ4 {
                continue;
            }
            if let Some(l1_view) = sparse_l1.expert_lsb1(e) {
                let b2 = Arc::new(OwnedBase2Expert::from_view(v2.expert_base2(e)).unwrap());
                let l1 = Arc::new(OwnedLsb1Expert::from_view(l1_view).unwrap());
                ram_store.insert_q3(slot_l, e, b2, l1);
                residency.set_tier(slot_l, e, ExpertTier::RamQ3, e as u32);
                ram_q3_cnt += 1;
            } else if ram_q3_cnt + ram_q2_cnt < 100 {
                let b2 = Arc::new(OwnedBase2Expert::from_view(v2.expert_base2(e)).unwrap());
                ram_store.insert_q2(slot_l, e, b2);
                residency.set_tier(slot_l, e, ExpertTier::RamQ2, e as u32);
                ram_q2_cnt += 1;
            }
        }
        println!(
            "  [Loaded L{:02}] {:?} | VRAM Q4={} ({:.1} MB incl. BB) | RAM Q3={} RAM Q2={} | NVMe={} ({})",
            l,
            gl.kind,
            gl.vram_q4_ids.len(),
            gl.vram_bytes as f64 / 1e6,
            ram_q3_cnt,
            ram_q2_cnt,
            NUM_EXPERTS - gl.vram_q4_ids.len() - ram_q3_cnt - ram_q2_cnt,
            if nvme_reader.is_layer_direct_io(slot_l) { "O_DIRECT ON" } else { "buffered" }
        );
        gpu_layers.push(gl);
    }
    println!(
        "  [Mounted] {} layers in {:.2}s | VRAM={:.1} MB | RAM={:.2} GB",
        n_loaded,
        t_load.elapsed().as_secs_f64(),
        total_vram_mb,
        ram_store.resident_bytes() as f64 / 1e9
    );

    let pool = Arc::new(CpuSpinPool::new(14));
    let cfg = DispatcherConfig::default()
        .with_cpu_threads(14)
        .with_max_ssd_misses(if opts.fast_mode { Some(1) } else { None });
    let mut dispatcher = TierDispatcher::new(
        Arc::new(residency),
        Arc::new(ram_store),
        Some(Arc::new(nvme_reader)),
        Arc::clone(&pool),
        cfg,
    );
    let mut pipeline = OverlappedLayerPipeline::new(Arc::clone(&pool)).expect("OverlappedLayerPipeline");
    let live_hotmap = LiveCodingHotmap::new("live-session", found_layers, NUM_EXPERTS);
    let vram_ptrs_per_layer: Vec<Vec<*const u8>> = gpu_layers
        .iter()
        .map(|gl| gl.vram_q4_experts.iter().map(|b| b.ptr as *const u8).collect())
        .collect();

    let mut rng = Rng::new(0xF1AC_7000);
    let mut x4_uncorr = vec![0.0f32; 4 * HC_DIM];
    for v in &mut x4_uncorr { *v = rng.next_f32() * 0.2; }
    // Realistic coding manifold B=4: 4 consecutive draft tokens sharing 80% base hidden state + 20% token delta!
    let mut x4_corr = vec![0.0f32; 4 * HC_DIM];
    for t in 0..4 {
        for i in 0..HC_DIM {
            x4_corr[t * HC_DIM + i] = 0.85 * x4_uncorr[i] + 0.15 * x4_uncorr[t * HC_DIM + i];
        }
    }
    let mut x4_out = vec![0.0f32; 4 * HC_DIM];

    for (label, batch, acc, x_src) in [
        ("B=1 Decode (4-Way Overlapped GPU-Resident)", 1usize, 1i32, &x4_uncorr),
        ("B=4 Speculative WY — Uncorrelated Noise (worst-case)", 4usize, 3i32, &x4_uncorr),
        ("B=4 Speculative WY — Correlated Coding Manifold (2.5x MTP)", 4usize, 3i32, &x4_corr),
    ] {
        println!("\n  --- {label} (fast_cap={}) ---", opts.fast_mode);
        pipeline.upload_x4(x_src, batch).unwrap();
        for _ in 0..2 {
            for (sl, gl) in gpu_layers.iter().enumerate() {
                let view = gl.as_moe_view(&vram_ptrs_per_layer[sl]);
                pipeline
                    .run_compiled_moe_layer(sl, gl.layer_idx, batch, acc, &view, &mut dispatcher, Some(&live_hotmap))
                    .unwrap();
            }
        }
        pipeline.sync_all().unwrap();

        let (mut sum_bb, mut sum_wht, mut sum_moe, mut sum_tot, mut sum_nvme, mut sum_cpu) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut tot_vh, mut tot_rh, mut tot_sm, mut tot_sd) = (0usize, 0usize, 0usize, 0usize);
        for _ in 0..opts.iters {
            for (sl, gl) in gpu_layers.iter().enumerate() {
                let view = gl.as_moe_view(&vram_ptrs_per_layer[sl]);
                let st = pipeline
                    .run_compiled_moe_layer(sl, gl.layer_idx, batch, acc, &view, &mut dispatcher, Some(&live_hotmap))
                    .unwrap();
                sum_bb += st.backbone_to_router_us;
                sum_wht += st.wht_quant_us;
                sum_moe += st.moe_overlapped_us;
                sum_tot += st.total_us;
                sum_nvme += st.dispatch.nvme_us as f64;
                sum_cpu += st.dispatch.cpu_us as f64;
                tot_vh += st.dispatch.vram_hits;
                tot_rh += st.dispatch.ram_hits;
                tot_sm += st.dispatch.ssd_misses;
                tot_sd += st.dispatch.ssd_dropped;
            }
        }
        pipeline.download_x4(batch, &mut x4_out).unwrap();
        let calls = (opts.iters * n_loaded) as f64;
        let avg_layer_ms = (sum_tot / calls) / 1000.0;
        let est_45l_ms = avg_layer_ms * 45.0;
        let eff_toks = if batch == 1 { 1.0 } else { 2.5 };
        let est_tps = (1000.0 / est_45l_ms) * eff_toks;
        let finite = x4_out[..batch * HC_DIM].iter().all(|v| v.is_finite());
        println!(
            "    Per-Layer Avg : BB->Router={:.2} ms | WHT+Q={:.0} us | MoE={:.2} ms (nvme={:.2}, cpu={:.2}) | TOTAL={:.2} ms/L (finite={finite})",
            (sum_bb / calls) / 1000.0,
            sum_wht / calls,
            (sum_moe / calls) / 1000.0,
            (sum_nvme / calls) / 1000.0,
            (sum_cpu / calls) / 1000.0,
            avg_layer_ms
        );
        println!(
            "    Tier Hits/L   : VRAM_Q4={:.1} | RAM_Q3/Q2={:.1} | NVMe_O_DIRECT={:.1} (dropped={:.1})",
            tot_vh as f64 / calls,
            tot_rh as f64 / calls,
            tot_sm as f64 / calls,
            tot_sd as f64 / calls
        );
        println!("    45L Extrap    : {est_45l_ms:.1} ms/step -> {est_tps:.1} tok/s (eff_tok={eff_toks:.1})");
    }

    if let Some(ref hm_path) = opts.save_hotmap {
        live_hotmap.save_json(hm_path, 6, 24).expect("save_json");
        println!("  [Hotmap] Saved live coding hotmap -> {:?}", hm_path);
    }
}

fn main() {
    let opts = parse_cli();

    println!("============================================================================================");
    println!("  FLACT-RUN: Unified GLM-5.3-Flash (320B MoE) Runtime — RTX 4060 + AVX-VNNI + NVMe O_DIRECT");
    println!("============================================================================================");

    let inv = CompiledModelInventory::scan(&opts.compiled_dir);
    println!("  [Inventory] {}", inv.summary_line());
    if opts.status_only {
        let missing = inv.missing_units();
        println!(
            "  [Status] ready={}/{} ({:.2} GB) | full_45l_ready={} | mtp_ready={}",
            inv.ready_units, inv.total_units, inv.total_gb, inv.full_45l_ready, inv.mtp_ready
        );
        if !missing.is_empty() {
            println!("  [Missing] {} units pending (first 12: {:?})", missing.len(), &missing[..missing.len().min(12)]);
        }
        return;
    }

    let tok_opt = if opts.model_dir.join("tokenizer.json").exists() {
        let t0 = Instant::now();
        let tok = Glm5Tokenizer::load(&opts.model_dir).expect("load Glm5Tokenizer");
        let ids = tok.format_coding_prompt_with_effort(
            &opts.system,
            &opts.prompt,
            opts.effort.unwrap_or(ReasoningEffort::Low),
        );
        println!(
            "  [Tokenizer] Loaded 154,880-vocab BPE in {:.1} ms | Prompt -> {} tokens",
            t0.elapsed().as_secs_f64() * 1000.0,
            ids.len()
        );
        Some(tok)
    } else {
        None
    };

    if inv.full_45l_ready && !opts.bench_mode {
        let tok = tok_opt.expect("tokenizer.json required for full 45L generation");
        run_full_generation(&opts, &tok);
        return;
    }

    // Partial compiled layers or explicit `--bench`: run 4-way overlapped GPU-resident benchmark!
    let found_layers: Vec<usize> = inv
        .moe_layers
        .iter()
        .filter(|u| u.ready)
        .filter_map(|u| u.layer_idx)
        .collect();
    if found_layers.is_empty() {
        println!(
            "  [Pending] No compiled MoE layers found in {:?}. Compile layers first via flact-compile or scripts/stream_compile_glm53.py.",
            opts.compiled_dir
        );
        return;
    }

    #[cfg(flact_cuda)]
    run_overlapped_bench(&opts, &found_layers);

    #[cfg(not(flact_cuda))]
    println!("  [Runtime] Built without CUDA (CPU host) — {} compiled MoE layers detected.", found_layers.len());

    println!("============================================================================================");
}
