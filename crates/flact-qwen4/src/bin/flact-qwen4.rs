//! `flact-qwen4`: Live End-to-End Inference CLI, Interactive Chat, Logit Verification Harness,
//! and Zero-Dependency OpenAI-Compatible HTTP Server for `Qwen4-35B-A3B` (`qwen4exp`).
//!
//! Modes:
//! - `--prompt "..."` (+ optional `--verify`, `--raw`): one-shot completion/chat + Top-10 logits & telemetry
//! - `--chat`: interactive multi-turn streaming terminal chat with prefix-cache reuse (`/reset`, `/stats`, `/quit`)
//! - `--serve <host:port>`: OpenAI-compatible HTTP server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions` SSE & JSON)

use flact_qwen4::live_engine::{
    resolve_default_data_dir, resolve_default_gguf_path, EngineLoadSummary, GenerationStats,
    KvCacheMode, Qwen4LiveConfig, Qwen4LiveEngine, SamplingParams, DEFAULT_CPU_THREADS,
    DEFAULT_DATA_DIR, DEFAULT_LIVE_KEEP_K, DEFAULT_MAX_CTX,
    DEFAULT_MAX_VRAM_Q4, DEFAULT_MTP_DRAFT_K, DEFAULT_MTP_SHORTLIST_K,
};
use flact_qwen4::tokenizer::ChatMessage;
use std::env;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MODEL_ID: &str = "Qwen4-35B-A3B";

// ============================================================================
// CLI Argument Parsing
// ============================================================================

#[derive(Clone, Debug)]
enum RunMode {
    Prompt(String),
    Diag(String),
    Chat,
    Serve(String),
}

struct CliArgs {
    mode: RunMode,
    data_dir: PathBuf,
    gguf_path: PathBuf,
    gguf2_path: Option<PathBuf>,
    keep_k: usize,
    max_ctx: usize,
    threads: usize,
    temp: f32,
    top_p: f32,
    top_k: usize,
    max_tokens: usize,
    seed: u64,
    enable_mtp: bool,
    mtp_draft_k: usize,
    mtp_shortlist_k: usize,
    mtp_use_q3: bool,
    adaptive_mtp: bool,
    enable_suffix_draft: bool,
    kv_mode: KvCacheMode,
    allow_q2: bool,
    max_vram_q4: usize,
    max_vram_experts: Option<usize>,
    prefill_b1: bool,
    prefill_b4: bool,
    prefill_cold_q2: bool,
    expert_profile_path: Option<PathBuf>,
    save_profile_path: Option<PathBuf>,
    enable_thinking: bool,
    system_prompt: Option<String>,
    raw_prompt: bool,
    verify: bool,
}

fn print_usage() {
    eprintln!(
        "Usage: flact-qwen4 [MODE] [OPTIONS]\n\
         \n\
         Modes (choose one; defaults to --chat if none specified):\n\
         \x20 --prompt <TEXT>        One-shot prompt generation (use --raw for unformatted prompt)\n\
         \x20 --prompt-file <PATH>   Read one-shot prompt from a UTF-8 text file (great for 4K/16K tests)\n\
         \x20 --chat                 Interactive multi-turn streaming terminal chat\n\
         \x20 --serve <HOST:PORT>    OpenAI-compatible HTTP server (e.g. 127.0.0.1:18085)\n\
         \n\
         Model & Runtime Options:\n\
         \x20 --data-dir <DIR>       Compiled .fqbb/.fqe dir (default: {DEFAULT_DATA_DIR})\n\
         \x20 --gguf <PATH>          GGUF shard 1 path (auto-discovers shard 2)\n\
         \x20 --gguf2 <PATH>         Optional explicit GGUF shard 2 path\n\
         \x20 --keep-k <N>           MoE active neurons/expert: 512 (100% dense, default), 256, or 180 [default: {DEFAULT_LIVE_KEEP_K}]\n\
         \x20 --max-ctx <N>          Max QSA KV context length (elastic growth from 16K) [default: {DEFAULT_MAX_CTX}]\n\
         \x20 --kv <MODE>            QSA KV cache format: k8v4 (default), q8, q4, or bf16\n\
         \x20 --threads <N>          CPU cold-RAM MoE P-core threads [default: {DEFAULT_CPU_THREADS}]\n\
         \x20 --mtp / --no-mtp       Enable/disable Layer 40 MTP speculative decoding [default: --mtp]\n\
         \x20 --mtp-draft-k <1..3>   Max MTP draft burst length [default: {DEFAULT_MTP_DRAFT_K}]\n\
         \x20 --adaptive-mtp / --no-adaptive-mtp  Confidence-gated K in {{1..=draft_k}} [default: --adaptive-mtp]\n\
         \x20 --suffix / --no-suffix Zero-cost prompt/history N-gram suffix drafting [default: --suffix]\n\
         \x20 --mtp-shortlist <K>    Multilingual Cyrillic+EN MTP shortlist (0 = full 248k head) [default: {DEFAULT_MTP_SHORTLIST_K}]\n\
         \x20 --mtp-q2               Use 2-bit Q2 for Layer 40 MTP experts instead of 3-bit Q3\n\
         \x20 --allow-q2 / --no-q2   Allow/disallow 2-bit Q2 trunk VRAM experts [default: --no-q2 (100% Q4+Q3)]\n\
         \x20 --max-q4 <N>           Max Q4 experts/layer in VRAM [default: {DEFAULT_MAX_VRAM_Q4}]\n\
         \x20 --vram-experts <N>     Cap total VRAM experts/layer (0 = 100% CPU Q3)\n\
         \x20 --prefill-b1           Force B=1 prompt prefill (diagnostic parity check vs chunked)\n\
         \x20 --prefill-b4           Force B=4 decode-style prompt prefill (disables Tensor Core chunked prefill)\n\
         \x20 --prefill-q2           Use 2-bit Base-2b for PCIe cold experts during prefill (+15-20% prefill tok/s)\n\
         \x20 --expert-profile <P>   Load FLCTEP01 40x256 expert frequency profile for VRAM ranking\n\
         \x20 --save-profile <P>     Save/merge observed router counts into FLCTEP01 profile\n\
         \n\
         Sampling & Formatting Options:\n\
         \x20 --temp <F32>           Temperature (default: 0.0 for --prompt/--verify, 0.6 for --chat/--serve)\n\
         \x20 --top-p <F32>          Nucleus sampling top-p [default: 0.95]\n\
         \x20 --top-k <N>            Top-K sampling cutoff (0 = disabled) [default: 20]\n\
         \x20 --max-tokens <N>       Max tokens to generate [default: 512]\n\
         \x20 --seed <U64>           PRNG seed [default: 42]\n\
         \x20 --thinking             Enable Qwen4 <think> reasoning mode [default: off]\n\
         \x20 --system <TEXT>        Optional system prompt\n\
         \x20 --raw                  In --prompt mode, tokenize raw text without chat template\n\
         \x20 --verify               Print Top-10 first-token logits for verification\n\
         \x20 -h, --help             Show this help message"
    );
}

fn parse_args() -> Result<CliArgs, String> {
    let raw: Vec<String> = env::args().collect();
    let mut mode: Option<RunMode> = None;
    let mut data_dir = resolve_default_data_dir();
    let mut gguf_path = resolve_default_gguf_path();
    let mut gguf2_path: Option<PathBuf> = None;
    let mut keep_k = DEFAULT_LIVE_KEEP_K;
    let mut max_ctx = DEFAULT_MAX_CTX;
    let mut threads = DEFAULT_CPU_THREADS;
    let mut temp_opt: Option<f32> = None;
    let mut top_p = 0.95f32;
    let mut top_k = 20usize;
    let mut max_tokens = 512usize;
    let mut seed = 42u64;
    let mut enable_mtp = true;
    let mut mtp_draft_k = DEFAULT_MTP_DRAFT_K;
    let mut mtp_shortlist_k = DEFAULT_MTP_SHORTLIST_K;
    let mut mtp_use_q3 = true;
    let mut adaptive_mtp = true;
    let mut enable_suffix_draft = true;
    let mut kv_mode = KvCacheMode::default();
    let mut allow_q2 = false;
    let mut max_vram_q4 = DEFAULT_MAX_VRAM_Q4;
    let mut max_vram_experts: Option<usize> = None;
    let mut prefill_b1 = false;
    let mut prefill_b4 = false;
    let mut prefill_cold_q2 = false;
    let mut expert_profile_path: Option<PathBuf> = None;
    let mut save_profile_path: Option<PathBuf> = None;
    let mut enable_thinking = false;
    let mut system_prompt: Option<String> = None;
    let mut raw_prompt = false;
    let mut verify = false;

    let mut i = 1usize;
    while i < raw.len() {
        let arg = raw[i].as_str();
        let next_val = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            raw.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match arg {
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            "--prompt" => {
                let text = next_val(&mut i, "--prompt")?;
                mode = Some(RunMode::Prompt(text));
            }
            "--prompt-file" => {
                let path = next_val(&mut i, "--prompt-file")?;
                let text = std::fs::read_to_string(&path)
                    .map_err(|e| format!("failed to read --prompt-file {path}: {e}"))?;
                mode = Some(RunMode::Prompt(text));
            }
            "--diag" => {
                let text = next_val(&mut i, "--diag")?;
                mode = Some(RunMode::Diag(text));
            }
            "--chat" => {
                mode = Some(RunMode::Chat);
            }
            "--serve" => {
                let addr = next_val(&mut i, "--serve")?;
                mode = Some(RunMode::Serve(addr));
            }
            "--data-dir" => {
                data_dir = PathBuf::from(next_val(&mut i, "--data-dir")?);
            }
            "--gguf" => {
                gguf_path = PathBuf::from(next_val(&mut i, "--gguf")?);
            }
            "--gguf2" => {
                gguf2_path = Some(PathBuf::from(next_val(&mut i, "--gguf2")?));
            }
            "--keep-k" => {
                let s = next_val(&mut i, "--keep-k")?;
                keep_k = s.parse().map_err(|_| format!("invalid --keep-k: {s}"))?;
            }
            "--max-ctx" => {
                let s = next_val(&mut i, "--max-ctx")?;
                max_ctx = s.parse().map_err(|_| format!("invalid --max-ctx: {s}"))?;
            }
            "--kv" => {
                let s = next_val(&mut i, "--kv")?;
                kv_mode = KvCacheMode::parse(&s)?;
            }
            "--threads" => {
                let s = next_val(&mut i, "--threads")?;
                threads = s.parse().map_err(|_| format!("invalid --threads: {s}"))?;
            }
            "--temp" | "--temperature" => {
                let s = next_val(&mut i, arg)?;
                temp_opt = Some(s.parse().map_err(|_| format!("invalid {arg}: {s}"))?);
            }
            "--top-p" => {
                let s = next_val(&mut i, "--top-p")?;
                top_p = s.parse().map_err(|_| format!("invalid --top-p: {s}"))?;
            }
            "--top-k" => {
                let s = next_val(&mut i, "--top-k")?;
                top_k = s.parse().map_err(|_| format!("invalid --top-k: {s}"))?;
            }
            "--max-tokens" => {
                let s = next_val(&mut i, "--max-tokens")?;
                max_tokens = s.parse().map_err(|_| format!("invalid --max-tokens: {s}"))?;
            }
            "--seed" => {
                let s = next_val(&mut i, "--seed")?;
                seed = s.parse().map_err(|_| format!("invalid --seed: {s}"))?;
            }
            "--mtp" => enable_mtp = true,
            "--no-mtp" => enable_mtp = false,
            "--mtp-draft-k" => {
                let s = next_val(&mut i, "--mtp-draft-k")?;
                mtp_draft_k = s
                    .parse()
                    .map_err(|_| format!("invalid --mtp-draft-k: {s}"))?;
            }
            "--mtp-shortlist" => {
                let s = next_val(&mut i, "--mtp-shortlist")?;
                mtp_shortlist_k = s
                    .parse()
                    .map_err(|_| format!("invalid --mtp-shortlist: {s}"))?;
            }
            "--mtp-q2" => mtp_use_q3 = false,
            "--mtp-q3" => mtp_use_q3 = true,
            "--adaptive-mtp" => adaptive_mtp = true,
            "--no-adaptive-mtp" => adaptive_mtp = false,
            "--suffix" => enable_suffix_draft = true,
            "--no-suffix" => enable_suffix_draft = false,
            "--allow-q2" => allow_q2 = true,
            "--no-q2" => allow_q2 = false,
            "--max-q4" => {
                let s = next_val(&mut i, "--max-q4")?;
                max_vram_q4 = s.parse().map_err(|_| format!("invalid --max-q4: {s}"))?;
            }
            "--vram-experts" => {
                let s = next_val(&mut i, "--vram-experts")?;
                max_vram_experts = Some(
                    s.parse()
                        .map_err(|_| format!("invalid --vram-experts: {s}"))?,
                );
            }
            "--prefill-b1" => prefill_b1 = true,
            "--prefill-b4" => prefill_b4 = true,
            "--prefill-q2" => prefill_cold_q2 = true,
            "--expert-profile" => {
                expert_profile_path = Some(PathBuf::from(next_val(&mut i, "--expert-profile")?));
            }
            "--save-profile" => {
                save_profile_path = Some(PathBuf::from(next_val(&mut i, "--save-profile")?));
            }
            "--thinking" => enable_thinking = true,
            "--no-thinking" => enable_thinking = false,
            "--system" => {
                system_prompt = Some(next_val(&mut i, "--system")?);
            }
            "--raw" => raw_prompt = true,
            "--verify" => verify = true,
            other => {
                return Err(format!("unknown argument: {other} (run with --help)"));
            }
        }
        i += 1;
    }

    let final_mode = mode.unwrap_or(RunMode::Chat);
    let default_temp = match (&final_mode, verify) {
        (RunMode::Prompt(_), _) | (RunMode::Diag(_), _) | (_, true) => 0.0,
        (RunMode::Chat, false) | (RunMode::Serve(_), false) => 0.6,
    };

    Ok(CliArgs {
        mode: final_mode,
        data_dir,
        gguf_path,
        gguf2_path,
        keep_k,
        max_ctx,
        threads,
        temp: temp_opt.unwrap_or(default_temp),
        top_p,
        top_k,
        max_tokens,
        seed,
        enable_mtp,
        mtp_draft_k: mtp_draft_k.clamp(1, 3),
        mtp_shortlist_k,
        mtp_use_q3,
        adaptive_mtp,
        enable_suffix_draft,
        kv_mode,
        allow_q2,
        max_vram_q4,
        max_vram_experts,
        prefill_b1,
        prefill_b4,
        prefill_cold_q2,
        expert_profile_path,
        save_profile_path,
        enable_thinking,
        system_prompt,
        raw_prompt,
        verify,
    })
}

fn print_load_summary(s: &EngineLoadSummary) {
    eprintln!(
        "[flact-qwen4] Loaded {MODEL_ID} in {:.2}s | VRAM {:.2}/{:.2} GiB (free {:.0} MiB)",
        s.load_secs, s.vram_used_gib, s.vram_total_gib, s.vram_free_mib
    );
    let mtp_desc = if !s.mtp_enabled {
        "off".to_string()
    } else {
        let q = if s.mtp_q3 { "Q4+Q3" } else { "Q2" };
        if s.mtp_shortlist_k == 0 {
            format!("on ({q}, full 248k head)")
        } else {
            format!("on ({q}, {}k indexed shortlist)", s.mtp_shortlist_k / 1024)
        }
    };
    eprintln!(
        "[flact-qwen4] Hot VRAM pool: {}/256 experts/L ({} Q4 + {} Q3 + {} Q2){} | keep_k={}/512 | KV={} ({}/{}, mtp_ring={}) | PLE={} | MTP={}",
        s.vram_experts_per_layer,
        s.vram_q4_per_layer,
        s.vram_q3_per_layer,
        s.vram_q2_per_layer,
        if s.profile_loaded { " [profiled]" } else { "" },
        s.keep_k,
        s.kv_mode.as_str(),
        s.init_kv_cap,
        s.max_ctx,
        s.mtp_kv_ring_cap,
        if s.ple_enabled { "on" } else { "off" },
        mtp_desc,
    );
}

fn format_stats_line(st: &GenerationStats) -> String {
    let prefix_note = if st.cached_prefix_tokens > 0 {
        format!(" (+{} new, {} cached)", st.prefilled_tokens, st.cached_prefix_tokens)
    } else {
        String::new()
    };
    let mtp_note = if st.mtp_rounds > 0 {
        format!(
            " | MTP: {} rounds, {}/{} drafts accepted ({:.2} tok/step)",
            st.mtp_rounds, st.mtp_accepted_drafts, st.mtp_drafted, st.mtp_avg_emitted_per_round
        )
    } else {
        String::new()
    };
    format!(
        "[stats] prompt: {} tok{} @ {:.1} tok/s ({:.0} ms) | decode: {} tok @ {:.1} tok/s ({:.0} ms) | VRAM hit: {:.1}%{} | finish: {}",
        st.prompt_tokens,
        prefix_note,
        st.prefill_tps,
        st.prefill_secs * 1000.0,
        st.generated_tokens,
        st.decode_tps,
        st.decode_secs * 1000.0,
        st.vram_hit_pct,
        mtp_note,
        st.finish_reason,
    )
}

// ============================================================================
// Mode 1: One-Shot `--prompt` (+ `--verify` Top-10 Logit Harness)
// ============================================================================

fn run_prompt_mode(engine: &mut Qwen4LiveEngine, cli: &CliArgs, prompt: &str) -> Result<(), String> {
    let prompt_tokens = if cli.raw_prompt {
        engine.tokenizer().encode(prompt)
    } else {
        let mut msgs = Vec::new();
        if let Some(ref sys) = cli.system_prompt {
            msgs.push(ChatMessage {
                role: "system".to_string(),
                content: sys.clone(),
            });
        }
        msgs.push(ChatMessage {
            role: "user".to_string(),
            content: prompt.to_string(),
        });
        let formatted = engine.tokenizer().format_chat(&msgs, cli.enable_thinking);
        engine.tokenizer().encode(&formatted)
    };

    let params = SamplingParams {
        temperature: cli.temp,
        top_p: cli.top_p,
        top_k: cli.top_k,
        max_tokens: cli.max_tokens,
        seed: cli.seed,
        stop_strings: Vec::new(),
        enable_mtp: Some(cli.enable_mtp),
        mtp_draft_k: Some(cli.mtp_draft_k),
        capture_first_top10: cli.verify,
        skip_special_tokens: true,
    };

    let stdout = io::stdout();
    let (_reply, stats) =
        engine.generate_tokens_streaming(&prompt_tokens, &params, false, |piece| {
            let mut lock = stdout.lock();
            let _ = lock.write_all(piece.as_bytes());
            let _ = lock.flush();
        })?;
    println!();

    if cli.verify && !stats.first_token_top10.is_empty() {
        eprintln!("\n--- First-Token Top-10 Logits (prompt_tokens={}) ---", stats.prompt_tokens);
        for (rank, (id, text, logit)) in stats.first_token_top10.iter().enumerate() {
            eprintln!(
                "  #{:2}: id={:6} | logit={:9.4} | text={:?}",
                rank + 1,
                id,
                logit,
                text
            );
        }
    }
    eprintln!("{}", format_stats_line(&stats));
    Ok(())
}

// ============================================================================
// Mode 2: Interactive Multi-Turn `--chat` (With Prefix Cache Reuse!)
// ============================================================================

fn run_chat_mode(engine: &mut Qwen4LiveEngine, cli: &CliArgs) -> Result<(), String> {
    let mut messages: Vec<ChatMessage> = Vec::new();
    if let Some(ref sys) = cli.system_prompt {
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: sys.clone(),
        });
    }
    let mut enable_thinking = cli.enable_thinking;
    let mut enable_mtp = cli.enable_mtp && engine.has_mtp();
    let mut seed = cli.seed;

    let mut total_turns = 0usize;
    let mut total_gen_tokens = 0usize;
    let mut total_decode_secs = 0.0f64;
    let mut total_vram_hits = 0usize;
    let mut total_exp_slots = 0usize;
    let mut total_cached_prefix = 0usize;
    let mut total_mtp_rounds = 0usize;
    let mut total_mtp_accepted = 0usize;

    eprintln!(
        "\nInteractive Qwen4-35B-A3B chat ready. Commands: /reset, /stats, /thinking, /mtp, /quit\n"
    );

    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        print!("\n> ");
        let _ = io::stdout().flush();
        line.clear();
        let n = stdin
            .read_line(&mut line)
            .map_err(|e| format!("stdin read error: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed {
            "/quit" | "/exit" => break,
            "/reset" => {
                messages.clear();
                if let Some(ref sys) = cli.system_prompt {
                    messages.push(ChatMessage {
                        role: "system".to_string(),
                        content: sys.clone(),
                    });
                }
                engine.reset_state()?;
                eprintln!("[chat] Conversation and KV/DeltaNet/PLE state reset.");
                continue;
            }
            "/thinking" => {
                enable_thinking = !enable_thinking;
                eprintln!(
                    "[chat] Thinking mode: {}",
                    if enable_thinking { "ON" } else { "OFF" }
                );
                continue;
            }
            "/mtp" => {
                if !engine.has_mtp() {
                    eprintln!("[chat] Layer 40 MTP weights not available.");
                } else {
                    enable_mtp = !enable_mtp;
                    eprintln!(
                        "[chat] Layer 40 MTP speculative decoding: {}",
                        if enable_mtp { "ON" } else { "OFF" }
                    );
                }
                continue;
            }
            "/stats" => {
                let avg_tps = if total_decode_secs > 0.0 {
                    total_gen_tokens as f64 / total_decode_secs
                } else {
                    0.0
                };
                let hit_pct = if total_exp_slots > 0 {
                    100.0 * total_vram_hits as f64 / total_exp_slots as f64
                } else {
                    100.0
                };
                let mtp_avg = if total_mtp_rounds > 0 {
                    (total_mtp_rounds + total_mtp_accepted) as f64 / total_mtp_rounds as f64
                } else {
                    1.0
                };
                eprintln!(
                    "[session] turns={} | generated={} tok @ {:.1} avg tok/s | prefix reused={} tok | ctx={}/{} | VRAM hit={:.1}% | MTP={:.2} tok/step",
                    total_turns,
                    total_gen_tokens,
                    avg_tps,
                    total_cached_prefix,
                    engine.pos(),
                    engine.config().max_ctx,
                    hit_pct,
                    mtp_avg
                );
                continue;
            }
            _ => {}
        }

        messages.push(ChatMessage {
            role: "user".to_string(),
            content: trimmed.to_string(),
        });

        let params = SamplingParams {
            temperature: cli.temp,
            top_p: cli.top_p,
            top_k: cli.top_k,
            max_tokens: cli.max_tokens,
            seed,
            stop_strings: Vec::new(),
            enable_mtp: Some(enable_mtp),
            mtp_draft_k: Some(cli.mtp_draft_k),
            capture_first_top10: false,
            skip_special_tokens: true,
        };
        seed = seed.wrapping_add(1);

        let stdout = io::stdout();
        match engine.generate_chat_streaming(&messages, enable_thinking, &params, true, |piece| {
            let mut lock = stdout.lock();
            let _ = lock.write_all(piece.as_bytes());
            let _ = lock.flush();
        }) {
            Ok((reply, stats)) => {
                println!();
                messages.push(ChatMessage {
                    role: "assistant".to_string(),
                    content: reply,
                });
                total_turns += 1;
                total_gen_tokens += stats.generated_tokens.saturating_sub(1);
                total_decode_secs += stats.decode_secs;
                total_vram_hits += stats.total_vram_expert_hits;
                total_exp_slots += stats.total_expert_slots;
                total_cached_prefix += stats.cached_prefix_tokens;
                total_mtp_rounds += stats.mtp_rounds;
                total_mtp_accepted += stats.mtp_accepted_drafts;
                eprintln!("{}", format_stats_line(&stats));
            }
            Err(err) => {
                messages.pop();
                eprintln!("\n[error] {err}");
            }
        }
    }
    Ok(())
}

// ============================================================================
// Minimal Zero-Dependency JSON Parser & Serializer (RFC 8259)
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn as_obj(&self) -> Option<&[(String, JsonVal)]> {
        match self {
            Self::Obj(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&JsonVal> {
        self.as_obj()?
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) => Some(*n),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn parse(input: &'a str) -> Result<JsonVal, String> {
        let mut p = Self {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(format!("trailing JSON bytes at offset {}", p.pos));
        }
        Ok(val)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| "unexpected end of JSON".to_string())?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonVal::Str),
            b't' => self.expect_lit(b"true").map(|_| JsonVal::Bool(true)),
            b'f' => self.expect_lit(b"false").map(|_| JsonVal::Bool(false)),
            b'n' => self.expect_lit(b"null").map(|_| JsonVal::Null),
            b'-' | b'0'..=b'9' => self.parse_number().map(JsonVal::Num),
            other => Err(format!(
                "unexpected JSON char '{}' at offset {}",
                other as char, self.pos
            )),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("invalid JSON literal at offset {}", self.pos))
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!("expected JSON object key at offset {}", self.pos));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at offset {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(entries));
                }
                _ => return Err(format!("expected ',' or '}}' at offset {}", self.pos)),
            }
        }
    }

    fn parse_array(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            let val = self.parse_value()?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' at offset {}", self.pos)),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated \\uXXXX escape".to_string());
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "invalid utf8 in \\uXXXX".to_string())?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| format!("invalid hex escape \\u{s}"))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self
                    .peek()
                    .ok_or_else(|| "truncated JSON escape".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // UTF-16 high surrogate -> expect \uXXXX low surrogate
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err("unpaired high surrogate in JSON string".to_string());
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err("invalid low surrogate in JSON string".to_string());
                            }
                            let cp =
                                0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| "invalid unicode codepoint".to_string())?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| "invalid unicode escape".to_string())?;
                            out.push(ch);
                        }
                    }
                    other => return Err(format!("invalid JSON escape \\{}", other as char)),
                }
            } else if b < 0x20 {
                return Err(format!("unescaped control byte 0x{b:02X} in JSON string"));
            } else {
                // Copy maximal contiguous raw UTF-8 span until '"' or '\\' or control byte.
                let start = self.pos;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    if c == b'"' || c == b'\\' || c < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                let seg = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                out.push_str(seg);
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if matches!(b, b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid number utf8".to_string())?;
        s.parse::<f64>()
            .map_err(|_| format!("invalid JSON number '{s}'"))
    }
}

/// Escape a string as a JSON string literal (INCLUDING surrounding quotes).
fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// ============================================================================
// Mode 3: Zero-Dependency OpenAI-Compatible HTTP Server (`--serve <host:port>`)
// ============================================================================

struct HttpRequest {
    method: String,
    path: String,
    body: String,
}

const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;

fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>, String> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(stream);
    let mut req_line = String::new();
    let n = reader
        .read_line(&mut req_line)
        .map_err(|e| format!("read request line: {e}"))?;
    if n == 0 {
        return Ok(None);
    }
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| "missing HTTP method".to_string())?
        .to_string();
    let raw_target = parts
        .next()
        .ok_or_else(|| "missing HTTP path".to_string())?;
    let path = raw_target
        .split('?')
        .next()
        .unwrap_or(raw_target)
        .to_string();

    let mut content_length = 0usize;
    let mut header_line = String::new();
    loop {
        header_line.clear();
        let h_n = reader
            .read_line(&mut header_line)
            .map_err(|e| format!("read header: {e}"))?;
        if h_n == 0 || header_line == "\r\n" || header_line == "\n" {
            break;
        }
        if let Some((k, v)) = header_line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| "invalid Content-Length".to_string())?;
            }
        }
    }

    if content_length > MAX_HTTP_BODY_BYTES {
        return Err(format!("HTTP body exceeds limit ({content_length} bytes)"));
    }

    let mut body_bytes = vec![0u8; content_length];
    if content_length > 0 {
        reader
            .read_exact(&mut body_bytes)
            .map_err(|e| format!("read HTTP body: {e}"))?;
    }
    let body = String::from_utf8(body_bytes).map_err(|_| "request body is not UTF-8".to_string())?;

    Ok(Some(HttpRequest { method, path, body }))
}

fn write_http_json(stream: &mut TcpStream, status: &str, body: &str) -> io::Result<()> {
    let resp = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         \r\n\
         {body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn write_http_error(stream: &mut TcpStream, status: &str, msg: &str) {
    let body = format!(
        "{{\"error\":{{\"message\":{},\"type\":\"invalid_request_error\"}}}}",
        json_quote(msg)
    );
    let _ = write_http_json(stream, status, &body);
}

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(1_700_000_000)
}

fn extract_message_content(val: &JsonVal) -> Option<String> {
    if let Some(s) = val.as_str() {
        return Some(s.to_string());
    }
    // Support OpenAI multi-part content arrays: `[{"type":"text","text":"..."}]`
    if let Some(arr) = val.as_arr() {
        let mut out = String::new();
        for item in arr {
            if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                out.push_str(t);
            }
        }
        return Some(out);
    }
    None
}

struct ParsedChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    params: SamplingParams,
    stream: bool,
    enable_thinking: bool,
}

fn parse_chat_completion_request(
    body: &str,
    cli: &CliArgs,
    req_counter: u64,
) -> Result<ParsedChatRequest, String> {
    let root = JsonParser::parse(body)?;
    let model = root
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(MODEL_ID)
        .to_string();

    let msg_arr = root
        .get("messages")
        .and_then(|v| v.as_arr())
        .ok_or_else(|| "missing required 'messages' array".to_string())?;
    if msg_arr.is_empty() {
        return Err("'messages' array must not be empty".to_string());
    }

    let mut messages = Vec::with_capacity(msg_arr.len());
    for (idx, item) in msg_arr.iter().enumerate() {
        let role = item
            .get("role")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("messages[{idx}] missing 'role'"))?
            .to_string();
        let content = item
            .get("content")
            .and_then(extract_message_content)
            .unwrap_or_default();
        messages.push(ChatMessage { role, content });
    }

    let max_tokens = root
        .get("max_completion_tokens")
        .or_else(|| root.get("max_tokens"))
        .and_then(|v| v.as_f64())
        .map(|n| n.max(1.0) as usize)
        .unwrap_or(cli.max_tokens);
    let temperature = root
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|n| n.max(0.0) as f32)
        .unwrap_or(cli.temp);
    let top_p = root
        .get("top_p")
        .and_then(|v| v.as_f64())
        .map(|n| (n as f32).clamp(0.0, 1.0))
        .unwrap_or(cli.top_p);
    let top_k = root
        .get("top_k")
        .and_then(|v| v.as_f64())
        .map(|n| n.max(0.0) as usize)
        .unwrap_or(cli.top_k);
    let stream = root
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let seed = root
        .get("seed")
        .and_then(|v| v.as_f64())
        .map(|n| n.max(0.0) as u64)
        .unwrap_or_else(|| cli.seed.wrapping_add(req_counter));

    let enable_thinking = root
        .get("enable_thinking")
        .and_then(|v| v.as_bool())
        .or_else(|| {
            root.get("chat_template_kwargs")
                .and_then(|kw| kw.get("enable_thinking"))
                .and_then(|v| v.as_bool())
        })
        .unwrap_or(cli.enable_thinking);

    let mut stop_strings = Vec::new();
    if let Some(stop_val) = root.get("stop") {
        if let Some(s) = stop_val.as_str() {
            if !s.is_empty() {
                stop_strings.push(s.to_string());
            }
        } else if let Some(arr) = stop_val.as_arr() {
            for s in arr.iter().filter_map(|v| v.as_str()) {
                if !s.is_empty() {
                    stop_strings.push(s.to_string());
                }
            }
        }
    }

    let params = SamplingParams {
        temperature,
        top_p,
        top_k,
        max_tokens,
        seed,
        stop_strings,
        enable_mtp: Some(cli.enable_mtp),
        mtp_draft_k: Some(cli.mtp_draft_k),
        capture_first_top10: false,
        skip_special_tokens: true,
    };

    Ok(ParsedChatRequest {
        model,
        messages,
        params,
        stream,
        enable_thinking,
    })
}

fn handle_chat_completions(
    engine: &mut Qwen4LiveEngine,
    cli: &CliArgs,
    body: &str,
    req_counter: u64,
    stream: &mut TcpStream,
) {
    let req = match parse_chat_completion_request(body, cli, req_counter) {
        Ok(r) => r,
        Err(err) => {
            write_http_error(stream, "400 Bad Request", &err);
            return;
        }
    };

    let created = unix_timestamp_secs();
    let completion_id = format!("chatcmpl-flact-{created}-{req_counter}");
    let model_q = json_quote(&req.model);

    if req.stream {
        let headers = "HTTP/1.1 200 OK\r\n\
            Content-Type: text/event-stream\r\n\
            Cache-Control: no-cache\r\n\
            Connection: close\r\n\
            Access-Control-Allow-Origin: *\r\n\
            \r\n";
        if stream.write_all(headers.as_bytes()).is_err() {
            return;
        }
        let role_chunk = format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}\n\n",
            json_quote(&completion_id),
            created,
            model_q
        );
        if stream.write_all(role_chunk.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }

        let mut write_failed = false;
        let result = engine.generate_chat_streaming(
            &req.messages,
            req.enable_thinking,
            &req.params,
            true,
            |piece| {
                if write_failed || piece.is_empty() {
                    return;
                }
                let chunk = format!(
                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                    json_quote(&completion_id),
                    created,
                    model_q,
                    json_quote(piece)
                );
                if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
                    write_failed = true;
                }
            },
        );

        match result {
            Ok((_reply, stats)) => {
                if !write_failed {
                    let final_chunk = format!(
                        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\ndata: [DONE]\n\n",
                        json_quote(&completion_id),
                        created,
                        model_q,
                        json_quote(&stats.finish_reason),
                        stats.prompt_tokens,
                        stats.generated_tokens,
                        stats.prompt_tokens + stats.generated_tokens,
                    );
                    let _ = stream.write_all(final_chunk.as_bytes());
                    let _ = stream.flush();
                }
                eprintln!("[serve #{req_counter} SSE] {}", format_stats_line(&stats));
            }
            Err(err) => {
                eprintln!("[serve #{req_counter} SSE error] {err}");
                if !write_failed {
                    let err_chunk = format!(
                        "data: {{\"error\":{{\"message\":{}}}}}\n\ndata: [DONE]\n\n",
                        json_quote(&err)
                    );
                    let _ = stream.write_all(err_chunk.as_bytes());
                    let _ = stream.flush();
                }
            }
        }
    } else {
        match engine.generate_chat_streaming(
            &req.messages,
            req.enable_thinking,
            &req.params,
            true,
            |_| {},
        ) {
            Ok((reply, stats)) => {
                let json = format!(
                    "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"timings\":{{\"prefill_tps\":{:.2},\"decode_tps\":{:.2},\"vram_hit_pct\":{:.2},\"mtp_avg_emitted\":{:.2},\"cached_prefix_tokens\":{}}}}}",
                    json_quote(&completion_id),
                    created,
                    model_q,
                    json_quote(&reply),
                    json_quote(&stats.finish_reason),
                    stats.prompt_tokens,
                    stats.generated_tokens,
                    stats.prompt_tokens + stats.generated_tokens,
                    stats.prefill_tps,
                    stats.decode_tps,
                    stats.vram_hit_pct,
                    stats.mtp_avg_emitted_per_round,
                    stats.cached_prefix_tokens,
                );
                let _ = write_http_json(stream, "200 OK", &json);
                eprintln!("[serve #{req_counter} JSON] {}", format_stats_line(&stats));
            }
            Err(err) => {
                eprintln!("[serve #{req_counter} JSON error] {err}");
                write_http_error(stream, "500 Internal Server Error", &err);
            }
        }
    }
}

fn run_serve_mode(engine: &mut Qwen4LiveEngine, cli: &CliArgs, addr: &str) -> Result<(), String> {
    let listener =
        TcpListener::bind(addr).map_err(|e| format!("failed to bind {addr}: {e}"))?;
    eprintln!(
        "[flact-qwen4] OpenAI-compatible HTTP server listening on http://{addr} (GET /health, GET /v1/models, POST /v1/chat/completions)"
    );

    let mut req_counter = 0u64;
    for incoming in listener.incoming() {
        let mut stream = match incoming {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[serve] accept error: {e}");
                continue;
            }
        };
        let req = match read_http_request(&mut stream) {
            Ok(Some(r)) => r,
            Ok(None) => continue,
            Err(err) => {
                write_http_error(&mut stream, "400 Bad Request", &err);
                continue;
            }
        };

        if req.method == "OPTIONS" {
            let resp = "HTTP/1.1 204 No Content\r\n\
                Access-Control-Allow-Origin: *\r\n\
                Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
                Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
                Connection: close\r\n\
                \r\n";
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
            continue;
        }

        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/health") => {
                let s = engine.load_summary();
                let body = format!(
                    "{{\"status\":\"ok\",\"model\":{},\"pos\":{},\"max_ctx\":{},\"keep_k\":{},\"mtp\":{},\"vram_experts_per_layer\":{}}}",
                    json_quote(MODEL_ID),
                    engine.pos(),
                    s.max_ctx,
                    s.keep_k,
                    s.mtp_enabled,
                    s.vram_experts_per_layer,
                );
                let _ = write_http_json(&mut stream, "200 OK", &body);
            }
            ("GET", "/v1/models") => {
                let body = format!(
                    "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"flact\"}}]}}",
                    json_quote(MODEL_ID),
                );
                let _ = write_http_json(&mut stream, "200 OK", &body);
            }
            ("POST", "/v1/chat/completions") => {
                req_counter += 1;
                handle_chat_completions(engine, cli, &req.body, req_counter, &mut stream);
            }
            _ => {
                write_http_error(
                    &mut stream,
                    "404 Not Found",
                    &format!("unknown endpoint {} {}", req.method, req.path),
                );
            }
        }
    }
    Ok(())
}

// ============================================================================
// Main Entrypoint
// ============================================================================

fn main() {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(2);
        }
    };

    let mut gguf_paths = Vec::new();
    if let Some(ref g2) = cli.gguf2_path {
        gguf_paths.push(cli.gguf_path.clone());
        gguf_paths.push(g2.clone());
    }

    let cfg = Qwen4LiveConfig {
        data_dir: cli.data_dir.clone(),
        gguf_path: cli.gguf_path.clone(),
        gguf_paths,
        keep_k: cli.keep_k,
        max_ctx: cli.max_ctx,
        cpu_threads: cli.threads,
        enable_mtp: cli.enable_mtp,
        mtp_draft_k: cli.mtp_draft_k,
        allow_q2: cli.allow_q2,
        max_vram_q4: cli.max_vram_q4,
        max_vram_experts: cli.max_vram_experts,
        prefill_b1: cli.prefill_b1,
        prefill_b4: cli.prefill_b4,
        prefill_cold_q2: cli.prefill_cold_q2,
        mtp_shortlist_k: cli.mtp_shortlist_k,
        mtp_use_q3: cli.mtp_use_q3,
        adaptive_mtp: cli.adaptive_mtp,
        enable_suffix_draft: cli.enable_suffix_draft,
        kv_mode: cli.kv_mode,
        expert_profile_path: cli.expert_profile_path.clone(),
        save_profile_path: cli.save_profile_path.clone(),
        ..Qwen4LiveConfig::default()
    };

    let mut engine = match Qwen4LiveEngine::load(cfg) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("error: failed to load Qwen4-35B-A3B engine: {err}");
            std::process::exit(1);
        }
    };
    print_load_summary(engine.load_summary());

    let res = match cli.mode {
        RunMode::Prompt(ref prompt) => run_prompt_mode(&mut engine, &cli, prompt),
        RunMode::Diag(ref text) => {
            let ids = engine.tokenizer().encode(text);
            engine.run_diagnostic(&ids)
        }
        RunMode::Chat => run_chat_mode(&mut engine, &cli),
        RunMode::Serve(ref addr) => run_serve_mode(&mut engine, &cli, addr),
    };
    if let Err(err) = engine.flush_expert_profile() {
        eprintln!("[flact-qwen4] warning: failed to save expert profile: {err}");
    }
    if let Err(err) = res {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_json_parser_and_escaping() {
        let raw = r#"{"model":"Qwen4-35B-A3B","stream":true,"temperature":0.6,"max_tokens":128,"messages":[{"role":"user","content":"Hello \"world\"\nПривет \uD83D\uDE00"}]}"#;
        let val = JsonParser::parse(raw).unwrap();
        assert_eq!(val.get("model").and_then(|v| v.as_str()), Some("Qwen4-35B-A3B"));
        assert_eq!(val.get("stream").and_then(|v| v.as_bool()), Some(true));
        assert!((val.get("temperature").and_then(|v| v.as_f64()).unwrap() - 0.6).abs() < 1e-9);
        let msg = &val.get("messages").unwrap().as_arr().unwrap()[0];
        assert_eq!(
            msg.get("content").and_then(|v| v.as_str()),
            Some("Hello \"world\"\nПривет 😀")
        );
        assert_eq!(json_quote("a\"b\\c\nd"), "\"a\\\"b\\\\c\\nd\"");
    }

    #[test]
    fn test_parse_chat_completion_request() {
        let cli = CliArgs {
            mode: RunMode::Serve("127.0.0.1:18085".to_string()),
            data_dir: PathBuf::from(DEFAULT_DATA_DIR),
            gguf_path: PathBuf::from(flact_qwen4::live_engine::DEFAULT_GGUF_PATH),
            gguf2_path: None,
            keep_k: DEFAULT_LIVE_KEEP_K,
            max_ctx: DEFAULT_MAX_CTX,
            threads: DEFAULT_CPU_THREADS,
            temp: 0.6,
            top_p: 0.95,
            top_k: 20,
            max_tokens: 512,
            seed: 42,
            enable_mtp: true,
            mtp_draft_k: 3,
            mtp_shortlist_k: DEFAULT_MTP_SHORTLIST_K,
            mtp_use_q3: true,
            adaptive_mtp: true,
            enable_suffix_draft: true,
            kv_mode: KvCacheMode::default(),
            allow_q2: false,
            max_vram_q4: DEFAULT_MAX_VRAM_Q4,
            max_vram_experts: None,
            prefill_b1: false,
            prefill_b4: false,
            prefill_cold_q2: false,
            expert_profile_path: None,
            save_profile_path: None,
            enable_thinking: false,
            system_prompt: None,
            raw_prompt: false,
            verify: false,
        };
        let body = r#"{
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": [{"type": "text", "text": "2+2="}]}
            ],
            "max_tokens": 64,
            "temperature": 0.2,
            "top_p": 0.9,
            "stream": true,
            "stop": ["\n\n", "STOP"]
        }"#;
        let parsed = parse_chat_completion_request(body, &cli, 7).unwrap();
        assert_eq!(parsed.model, "Qwen4-35B-A3B");
        assert_eq!(parsed.messages.len(), 2);
        assert_eq!(parsed.messages[1].content, "2+2=");
        assert_eq!(parsed.params.max_tokens, 64);
        assert!((parsed.params.temperature - 0.2).abs() < 1e-6);
        assert!(parsed.stream);
        assert_eq!(parsed.params.stop_strings, vec!["\n\n", "STOP"]);
    }
}
