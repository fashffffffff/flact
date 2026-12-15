# FLACT

Zero-dependency Rust and CUDA inference engine and compiler for sparse Mixture-of-Experts (MoE) language models on consumer hardware (8 GB VRAM, 32 GB RAM, NVMe SSD).

The workspace compiles with Rust 2021 and `std` alone (zero third-party Rust crates in `Cargo.lock`) plus raw CUDA C++ kernels for NVIDIA SM 8.0+ GPUs and x86_64 VEX `AVX-VNNI` kernels with runtime scalar fallback.

## What is implemented today

| Crate | Scope | Status |
|---|---|---|
| `crates/flact-core` | Generic `.flact2` (`FLCT0002`) format, Zero-LUT Progressive `2+1 bit` (`Q2`/`Q3`) and `Q4` Lloyd-Max codecs, normalized RWHT, zero-copy multi-shard Safetensors loader | Reusable across MoE architectures (`hidden % 128 == 0`) |
| `crates/flact-qwen4` | End-to-end `Qwen4-35B-A3B` (`qwen4exp`) GGUF compiler (`.fqbb`/`.fqe`), CUDA Graph + cuBLAS prefill + CPU cold-RAM runtime, L1 Engram PLE, L40 native MTP, K8V4/Q8/Q4/BF16 KV cache up to 128K, interactive CLI and OpenAI-compatible HTTP server (`--serve` with `tools`/`tool_calls`, `reasoning_content`, SSE streaming, and prefix cache) | Architecture-specific to `qwen4exp` |
| `crates/flact-compile` + `crates/flact-engine` | End-to-end `GLM-5.3-Flash` (320B total / 18B active, `Glm5Next`) streaming compiler and 3-tier runtime (`VRAM || CPU RAM || NVMe O_DIRECT`), 4-stream `mHC Sinkhorn-20`, KDA with zero-clone WY speculative rollback, NoPE Sparse MLA, L45 native MTP, interactive CLI (`flact-run`) | Architecture-specific to `Glm5Next` |
| `crates/flact-guard` | Linux thermal and power watchdog (`coretemp`, `nvme`, `nvidia-smi`) that throttles (`SIGSTOP`/`SIGCONT`) or stops `flact-*` processes at configured temperature limits | Generic Linux helper |
| `crates/flact-autotune`, `crates/flact-bench`, `crates/flact-probe` | Hardware bandwidth probe, microbenchmarks, and quantization format probes | Research/benchmark tools (excluded from default Cargo members) |

## How it works

All expert quantization tiers (`Q4`, `Q3`, `Q2`, and optional `Sign1`) share one nibble-packed, 4096-byte-aligned neuron layout and one input/output Randomized Walsh-Hadamard Transform (RWHT) seed per layer. Each layer runs one forward and one inverse transform regardless of where individual experts execute. The CUDA SM 8.0+ kernels unpack weights with `__byte_perm` and `__dp4a`, and the x86_64 `AVX-VNNI` kernels unpack them with `vpshufb` and VEX `vpdpbusd`, without lookup tables in shared memory or L1 cache.

Execution splits across three memory tiers with zero PCIe expert weight transfers during decode. Hot experts stay in one contiguous VRAM slab (auto-packed to preserve 280 MiB of free VRAM), warm experts run directly on CPU DDR5 in parallel with GPU shared experts, and cold experts for 320B models stream from NVMe via asynchronous `O_DIRECT` overlapped with GPU backbone and CPU RAM compute.

Speculative drafts from the native Multi-Token Prediction (MTP) head are verified in one batched forward pass. Recurrent KDA / Gated DeltaNet layers update state in WY form so rejected draft tokens roll back in O(1) without cloning state matrices.

## Measured performance

Test machine: MSI Cyborg 15 A13VF laptop (RTX 4060 Laptop 8 GB GDDR6 / 45 W TGP, Intel Core i7-13620H 6P+4E with AVX-VNNI, 32 GB DDR5-5200, Samsung PM9C1a PCIe 4.0 x4 NVMe, Arch Linux).

### Qwen4-35B-A3B (`flact-qwen4`, 40L + L40 MTP, 128K context)

This is the practical daily-use engine in the workspace: all 35B weights fit inside 8 GB VRAM + 32 GB RAM with zero NVMe streaming, zero dropped experts, and an OpenAI-compatible HTTP server (`--serve`).

| Benchmark | Prefill | Decode | NIAH / Quality |
|---|---:|---:|---|
| Warm Rust LRU prompt (384 tok) | 192.2 tok/s | 117.5 tok/s | Exact match (2.47 tok/step MTP) |
| 16K context needle-in-a-haystack | 1,452.4 tok/s | 109.5 tok/s | EXACT |
| 32K context needle-in-a-haystack | 1,273.9 tok/s | 94.5 tok/s | EXACT |
| 64K context needle-in-a-haystack | 1,015.5 tok/s | 83.4 tok/s | EXACT |
| 118K context needle-in-a-haystack | 740.0 tok/s | 49.0 tok/s | EXACT |

### GLM-5.3-Flash 320B (`flact-run`, 45L + L45 MTP, 8 GB VRAM + 22.97 GiB RAM + NVMe)

`flact-run` mounts the full 45-layer 320B MoE + Layer 45 MTP (`90.55 GB` compiled `.flact2` + `.flact1`) in `~45.5 s` cold load, packing `498` `VramQ2` experts into one contiguous `3.00 GiB` VRAM slab (`280 MiB` free) and `86` `RamQ2` experts/layer (`22.97 GiB`, `0 B` swap).

| Mode (`max_ctx = 2048`) | Decode speed | NVMe / CPU split | Quality notes |
|---|---:|---|---|
| Default hybrid (`B=4`, `Pure-Q2` VRAM+RAM + `Sign1` cold SSD tail, CAP `B=1`) | `10.4..13.4 tok/s` (`11.8` mean, up to `14.7` cold SSD) | `60..97 ms` NVMe, `36..45 ms` CPU | Passes 4/5 Russian coding/reasoning prompts (`Factorial`, `Bulbs`, `LRU`, `LockFree` clean); constrained safe-Rust `RingBuffer<T>` still loops under hybrid tail approximation |
| Strict `--exact` (`Pure-Q2` Top-8, zero dropped experts, zero `Sign1`) | `2.9 tok/s` | `531 ms` NVMe, `80 ms` CPU | Full coherent safe-Rust `RingBuffer<T>` (`[const { None }; N]`, `Result<(), T>`, tests) |

### Practical limits of 320B on 8 GB VRAM + single NVMe

Three hardware ceilings keep 320B on a single-SSD 8 GB laptop suited for R&D and short interactive queries, while smaller RAM-resident models (`flact-qwen4`) or cloud endpoints work much better for long agentic coding sessions:
- Prompt prefill reads cold experts across all 42 MoE layers over the ~3 GB/s NVMe link (`7..16 s` for 30..60 tokens at `B=8`), so multi-thousand-token prompts take minutes even with larger prefill batches and quickly push a heatsink-less laptop NVMe past 85°C.
- Long contexts (`64K..128K`) consume ~2.2 GiB of VRAM for MLA latent KV and indexer caches, displacing ~350 of the 498 `VramQ2` experts back to RAM/NVMe and dropping decode speed to `~6..9 tok/s`.
- Dropping or 1-bit-approximating cold specialized experts restores interactive `11..15 tok/s` speed at a clear quality cost on strict coding constraints compared to `--exact` (`2.9 tok/s`) or cloud FP8.

## Requirements

- Linux x86_64 for full GPU + `O_DIRECT` + `AVX-VNNI` acceleration (macOS builds core and CPU targets; Windows is not supported).
- Rust 1.80+ toolchain (`cargo`, `rustc`, 2021 edition).
- NVIDIA GPU with Compute Capability SM 8.0+ (RTX 30xx, 40xx, 50xx) and CUDA Toolkit (`nvcc`, `cudart`, `cublas`). Set `CUDA_HOME` if CUDA is outside `/usr/local/cuda` or `/opt/cuda`, and set `FLACT_CUDA_ARCH` (for example `sm_86` or `sm_89`, default `sm_89`) to match your GPU.
- x86_64 CPU with `AVX-VNNI` recommended for fast cold-RAM MoE execution (CPUs without `AVX-VNNI` fall back to scalar automatically).
- Python 3.10+ for helper scripts (`urllib3` is only needed for live downloads in `scripts/stream_compile_glm53.py`).

## Quickstart

### 1. Build

```bash
# Default members: flact-core, flact-compile, flact-engine, flact-qwen4, flact-guard
FLACT_CUDA_ARCH=sm_89 cargo build --release
```

### 2. Run Qwen4-35B-A3B

Compile split GGUF v3 shards into `.fqbb` + `.fqe` files:

```bash
./target/release/flact-qwen4-compile \
  --gguf1 /path/to/Qwen4-35B-A3B-00001-of-00002.gguf \
  --gguf2 /path/to/Qwen4-35B-A3B-00002-of-00002.gguf \
  --out-dir ./qwen4-compiled --n-q4 48 --threads 8
```

Start interactive chat or an OpenAI-compatible HTTP server:

```bash
./target/release/flact-qwen4 \
  --data-dir ./qwen4-compiled \
  --gguf /path/to/Qwen4-35B-A3B-00001-of-00002.gguf \
  --chat

./target/release/flact-qwen4 \
  --data-dir ./qwen4-compiled \
  --gguf /path/to/Qwen4-35B-A3B-00001-of-00002.gguf \
  --serve 127.0.0.1:18085
```

### 3. Compile and run GLM-5.3-Flash (320B)

Stream-download and compile the 62 FP8 safetensors shards (holds at most 3 raw shards at once, drops the vision tower, ~88 GB compiled output):

```bash
# Dry-run schedule and disk estimate (no download):
python3 scripts/stream_compile_glm53.py \
  --model-dir ./glm53-raw --out-dir ./glm53-compiled --dry-run

# Stream download and compile:
python3 scripts/stream_compile_glm53.py \
  --model-dir ./glm53-raw --out-dir ./glm53-compiled --target-gb 88 --resume

# Optional: pack 1-bit .flact1 sidecar files for faster cold SSD tail reads:
./target/release/flact-pack-sign1 --compiled-dir ./glm53-compiled
```

Inspect compiled units and start interactive chat:

```bash
./target/release/flact-run --compiled-dir ./glm53-compiled --status

./target/release/flact-run \
  --compiled-dir ./glm53-compiled \
  --model-dir ./glm53-raw \
  --chat
```

Pass `--exact` to `flact-run` for strict Pure-Q2 Top-8 execution without hybrid tail trimming. Run `flact-run --help` or `flact-qwen4 --help` for the full option list.

## Limitations

- `flact-core` codecs and `.flact2` containers are model-agnostic, while full forward graphs (`Glm5Next` in `flact-engine` and `qwen4exp` in `flact-qwen4`) are written per model family. Supporting another MoE family requires adding its attention and layer graph on top of `flact-core`.
- On x86_64 CPUs without `AVX-VNNI`, cold-RAM MoE execution falls back to scalar code (an intermediate AVX2-only kernel is not implemented yet).
- See [ARCHITECTURE.md](ARCHITECTURE.md) for format details and layer-level design notes.

## License

MIT. See [LICENSE](LICENSE).
