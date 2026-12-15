<p align="center">
  <img src="docs/hero.webp" alt="FLACT: Zero-Dependency Rust, CUDA, and AVX-VNNI MoE Inference Engine" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-std%20only%20(0%20crates)-111315?style=flat-square&logo=rust&logoColor=white" alt="Rust std only"/>
  <img src="https://img.shields.io/badge/CUDA-SM%208.0%2B%20custom%20kernels-f04a1d?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA SM 8.0+"/>
  <img src="https://img.shields.io/badge/CPU-x86__64%20AVX--VNNI-111315?style=flat-square" alt="AVX-VNNI"/>
  <img src="https://img.shields.io/badge/LOC-92.7K%20Rust%20%2B%2028.6K%20CUDA-3a4046?style=flat-square" alt="LOC"/>
  <img src="https://img.shields.io/badge/License-MIT-525860?style=flat-square" alt="MIT License"/>
</p>

**FLACT** is a from-scratch inference engine and weight compiler for sparse Mixture-of-Experts (MoE) language models built for 8 GB consumer GPUs. It runs **Qwen4-35B-A3B** at **106-117.5 tok/s** with a full **128K context window** (`2.6x-3.8x` faster than standard CPU-offload runtimes on the same laptop) and mounts **GLM-5.3-Flash (320B)** on **8 GB VRAM + 32 GB RAM + NVMe** with **0 B OS swap**.

Everything in the workspace compiles with Rust 2021 `std` alone (zero third-party crates in [`Cargo.lock`](Cargo.lock)), custom CUDA C++ kernels (`nvcc`, SM 8.0+), and hand-written x86_64 VEX `AVX-VNNI` (`vpdpbusd`) kernels with automatic scalar fallback: GGUF and Safetensors loaders, BPE tokenizers, quantization codecs, KV cache, CUDA Graph execution, native Multi-Token Prediction (MTP) speculative decoding, OpenAI HTTP/SSE server with `tools`/`tool_calls` and `reasoning_content`, and a Linux thermal watchdog.

---

## Why This Breaks the Usual 8 GB Ceiling

A 35B MoE model with 3B active parameters in 4-bit quantization reads roughly `1.5-1.6 GB` of weights per generated token. On an 8 GB laptop GPU, standard CPU-offload runtimes push routed experts into host DDR5-5200 (`55.5 GB/s` sustained), which hard-caps decode at roughly `30-42 tok/s` once a 128K context window is allocated.

FLACT crosses `117 tok/s` on that exact same 45W laptop by combining four mechanisms:

1. **Contiguous Hot-Expert VRAM Slab + `K8V4` 128K KV Cache:** Quantizing the KV cache (`K8V4`) frees enough VRAM on an 8 GB card to keep the full backbone, attention, shared experts, and hot routed experts resident in `218.6 GB/s` GDDR6 (`51-79%` real hit rate on `Qwen4`).
2. **Zero PCIe Weight Transfers:** Cold experts stay in host DDR5 and execute directly on CPU `AVX-VNNI` (`55.5-71 GB/s`) in parallel with GPU hot/shared experts, avoiding the `12.7 GB/s` PCIe H2D bottleneck. Only kilobyte-sized activation vectors cross PCIe.
3. **One Bit-Exact Zero-LUT Codec Across GPU and CPU:** All tiers (`Q4`, `Q3`, `Q2`, optional `Sign1`) share one 4096-byte-aligned nibble layout and one per-layer Randomized Walsh-Hadamard Transform (RWHT) seed. CUDA unpacks via `__byte_perm` + `__dp4a` with zero shared-memory LUTs, and x86_64 unpacks via `vpshufb` + VEX `vpdpbusd` with zero L1 LUTs (`Cos = 0.9999995`).
4. **Native Batched MTP Speculative Decoding with `O(1)` Recurrent Rollback:** Native MTP heads (`L40` on Qwen4, `L45` on GLM-5.3) produce `2.5-3.4` accepted tokens per forward pass, amortizing cold DDR5 reads across batched verification. Recurrent Gated DeltaNet / KDA layers run in WY form so rejected draft tokens roll back in `O(1)` without cloning state matrices (`max_state_diff = 9.31e-10`).

---

## Measured Benchmarks

All numbers below were measured on one consumer laptop:
**MSI Cyborg 15 A13VF** (`RTX 4060 Laptop 8 GB GDDR6 / 45W TGP / 218.6 GB/s`, `Intel Core i7-13620H 6P+4E AVX-VNNI`, `32 GB DDR5-5200`, `Samsung PM9C1a PCIe 4.0 x4 NVMe`, `Arch Linux`).

<p align="center">
  <img src="docs/benchmarks.svg" alt="FLACT measured decode and prefill benchmarks on RTX 4060 Laptop 8 GB" width="100%"/>
</p>

### 1. Qwen4-35B-A3B (`flact-qwen4`, 40L + L40 MTP, 128K context)

All 35B weights fit inside 8 GB VRAM + 32 GB RAM (`17 GB` compiled `.fqbb` + `.fqe`, zero NVMe streaming, zero dropped experts). Tested on both regular `Qwen4-35B-A3B` and `Qwen4-35B-A3B-Uncensored` (`Heretic-v3`) in live multi-step coding sessions via the built-in OpenAI `--serve` endpoint.

| Workload (same laptop, 128K window) | Prefill | Decode | Notes / Verification |
|---|---:|---:|---|
| Prior CPU-offload baseline (`llama.cpp` / `Strata`, 13K-16K ctx) | ~600-1,200 tok/s | `29.4-42.0 tok/s` | Same `UD-IQ4_XS` model, measured across multi-turn agent logs (`29.4` avg over 146 steps) |
| **FLACT** warm Rust LRU prompt (`384` tok) | `192.2 tok/s` | **`117.5 tok/s`** | Exact match (`2.47 tok/step` MTP) |
| **FLACT** live 3-step agent run (`13.2K-14.8K` ctx) | **`1,472.9 tok/s`** | **`110.5-117.3 tok/s`** | `98.6-99.7%` KV prefix reuse, `2.91-3.37 tok/step` MTP, `51-79%` VRAM hit |
| **FLACT** live single-shot code gen (`13.2K` in, `3,564` out) | `647.3 tok/s` | **`106.1 tok/s`** | `3.02 tok/step` MTP (`2385/3255` drafts accepted) |
| **FLACT** 16K Needle-in-a-Haystack | **`1,452.4 tok/s`** | **`109.5 tok/s`** | `EXACT` |
| **FLACT** 32K Needle-in-a-Haystack | `1,273.9 tok/s` | **`94.5 tok/s`** | `EXACT` |
| **FLACT** 64K Needle-in-a-Haystack | `1,015.5 tok/s` | **`83.4 tok/s`** | `EXACT` |
| **FLACT** 118K Needle-in-a-Haystack | `740.0 tok/s` | **`49.0 tok/s`** | `EXACT` |

### 2. GLM-5.3-Flash 320B (`flact-run`, 45L + L45 MTP, 8 GB VRAM + 32 GB RAM + NVMe)

`flact-run` mounts the full 45-layer 320B MoE + Layer 45 MTP (`90.55 GB` compiled `.flact2` + `.flact1`) in `~45.5 s`, packing `498` `VramQ2` experts into a contiguous `3.00 GiB` VRAM slab (`280 MiB` free headroom) and `86` `RamQ2` experts per layer in `22.97 GiB` RAM with **`0 B` OS swap**.

| Mode (`max_ctx = 2048`) | Decode Speed | NVMe / CPU Split | Quality Notes |
|---|---:|---|---|
| Default hybrid (`B=4`, `Pure-Q2` VRAM+RAM + `Sign1` cold SSD tail, CAP `B=1`) | **`10.4-13.4 tok/s`** (`11.8` mean, `14.7` peak) | `60-97 ms` NVMe, `36-45 ms` CPU | Passes 4/5 coding/reasoning prompts cleanly; strict safe-Rust `RingBuffer<T>` still loops under hybrid tail approximation |
| Strict `--exact` (`Pure-Q2` Top-8, zero dropped experts, zero `Sign1`) | **`2.9 tok/s`** | `531 ms` NVMe, `80 ms` CPU | Full coherent safe-Rust `RingBuffer<T>` (`[const { None }; N]`, `Result<(), T>`, passing tests) |

---

## Architecture

<p align="center">
  <img src="docs/architecture.webp" alt="FLACT 3-Tier Zero-PCIe-Weight-Transfer Architecture" width="100%"/>
</p>

Deep format specifications, kernel timings (`mHC Sinkhorn-20`, `WY KDA`, `Absorbed MLA`), and quantization cosine tables are documented in [ARCHITECTURE.md](ARCHITECTURE.md).

### Workspace Map (`0` external crates)

| Crate | Lines | Scope |
|---|---:|---|
| [`crates/flact-core`](crates/flact-core) | Rust | `.flact2` (`FLCT0002`) zero-copy container, Zero-LUT Progressive `2+1 bit` (`Q2`/`Q3`) and `Q4` Lloyd-Max codecs, normalized RWHT, multi-shard Safetensors FP8 loader |
| [`crates/flact-qwen4`](crates/flact-qwen4) | ~24K Rust + 14.7K CUDA | End-to-end `Qwen4-35B-A3B` (`qwen4exp`) GGUF compiler (`.fqbb`/`.fqe`), CUDA Graph + cuBLAS prefill + AVX-VNNI cold-RAM runtime, L1 Engram PLE, L40 native MTP, `K8V4`/`Q8`/`Q4`/`BF16` KV cache up to 128K, interactive CLI + OpenAI HTTP/SSE server (`--serve` with `tools`/`tool_calls`, `reasoning_content`, `reasoning_effort`, prefix cache) |
| [`crates/flact-compile`](crates/flact-compile) + [`crates/flact-engine`](crates/flact-engine) | ~55K Rust + 13.9K CUDA | Streaming compiler and 3-tier runtime (`VRAM \|\| DDR5 \|\| NVMe O_DIRECT`) for `GLM-5.3-Flash` 320B (`Glm5Next`): 4-stream `mHC Sinkhorn-20`, `WY` KDA, NoPE Sparse MLA, L45 MTP, `flact-run` CLI |
| [`crates/flact-guard`](crates/flact-guard) | Rust | Linux thermal and power safety watchdog (`coretemp`, `nvme`, `nvidia-smi` -> warn / `SIGSTOP` / `SIGCONT` / stop) |
| [`crates/flact-autotune`](crates/flact-autotune), [`flact-bench`](crates/flact-bench), [`flact-probe`](crates/flact-probe) | Rust | Hardware bandwidth calibrator, VEX `AVX-VNNI` + CUDA SM 8.9 microbenchmarks, quantization geometry probes (excluded from default Cargo workspace members) |
| [`scripts/`](scripts) | 2.1K Python | Streaming 62-shard compiler (`stream_compile_glm53.py`, max 3 shards on disk at once, bandwidth cap, `--resume`, `--dry-run`) and benchmark suites |

Total verified codebase: **92,731 lines of Rust**, **28,628 lines of CUDA C++**, **2,072 lines of Python**, **0 third-party Rust dependencies**.

---

## Hardware Ceilings & Honest Limits

Keeping the tradeoffs explicit:

- **35B vs 320B on an 8 GB laptop:** `flact-qwen4` (35B MoE) is the daily-driver engine in this repo. All weights stay in VRAM + DDR5, prefill hits `1,473 tok/s`, and 128K coding sessions feel fast. `flact-run` (320B MoE) proves that a 320B model can mount and generate coherently with `0 B` swap on one 8 GB laptop, while hitting three hard hardware walls:
  1. Prefill must read cold experts across all 42 MoE layers over a single `~3 GB/s` NVMe link (`7-16 s` for `30-60` tokens), so multi-thousand-token prompts take minutes and push an uncooled laptop NVMe past `85°C`.
  2. Long `64K-128K` contexts consume `~2.2 GiB` of VRAM for MLA latent KV and indexer caches, evicting `~350` of the `498` `VramQ2` experts back to RAM/NVMe (`~6-9 tok/s`).
  3. 1-bit cold-tail approximation (`Sign1`) reaches `10.4-13.4 tok/s`, while strict `--exact` (`Pure-Q2` Top-8) drops to `2.9 tok/s`.
- **Architecture scope:** `flact-core` codecs and `.flact2` containers are model-agnostic (`hidden % 128 == 0`), while the full forward graphs (`qwen4exp` and `Glm5Next`) are written per model family.
- **CPU SIMD:** x86_64 CPUs without `AVX-VNNI` automatically fall back to scalar cold-RAM execution (an intermediate AVX2-only kernel is not yet implemented).

---

## Quickstart

### Requirements

- **OS:** Linux x86_64 for full CUDA + `O_DIRECT` + `AVX-VNNI` acceleration (macOS compiles core and host CPU targets; Windows is unsupported).
- **Toolchain:** Rust `1.80+` (2021 edition), NVIDIA CUDA Toolkit (`nvcc`, `cudart`, `cublas`, SM 8.0+ / RTX 30xx, 40xx, 50xx). Set `CUDA_HOME` if outside `/usr/local/cuda` or `/opt/cuda`, and `FLACT_CUDA_ARCH` (for example `sm_86` or `sm_89`, default `sm_89`).
- **Optional:** Python `3.10+` for `scripts/stream_compile_glm53.py` (`urllib3` only needed for live downloads).

### 1. Build & Test

```bash
# Build default members: flact-core, flact-compile, flact-engine, flact-qwen4, flact-guard
FLACT_CUDA_ARCH=sm_89 cargo build --release

# Run default workspace test suite with warnings treated as errors
RUSTFLAGS="-D warnings" FLACT_CUDA_ARCH=sm_89 cargo test --release
```

*(Verified clean: `110/110` tests pass on macOS host, `111/111` tests pass on Linux CUDA SM 8.9 + AVX-VNNI with zero compiler warnings.)*

### 2. Compile & Serve Qwen4-35B-A3B (`128K`, OpenAI API)

Compile split GGUF v3 shards into `.fqbb` (backbone) + `.fqe` (experts):

```bash
./target/release/flact-qwen4-compile \
  --gguf1 /path/to/Qwen4-35B-A3B-00001-of-00002.gguf \
  --gguf2 /path/to/Qwen4-35B-A3B-00002-of-00002.gguf \
  --out-dir ./qwen4-compiled --n-q4 48 --threads 8
```

Run interactive CLI chat or launch the OpenAI-compatible HTTP/SSE server (`tools`/`tool_calls`, `reasoning_content`, `reasoning_effort`, prefix caching):

```bash
./target/release/flact-qwen4 \
  --data-dir ./qwen4-compiled \
  --gguf /path/to/Qwen4-35B-A3B-00001-of-00002.gguf \
  --max-ctx 131072 --kv k8v4 --keep-k 512 --max-tokens 16384 \
  --serve 127.0.0.1:18085
```

### 3. Stream-Compile & Run GLM-5.3-Flash (320B)

Stream-download and compile the 62 FP8 Safetensors shards (holds at most 3 raw shards at once, drops the vision tower, `~88 GB` compiled output):

```bash
# Dry-run schedule and disk estimate (no download)
python3 scripts/stream_compile_glm53.py \
  --model-dir ./glm53-raw --out-dir ./glm53-compiled --dry-run

# Stream download and compile
python3 scripts/stream_compile_glm53.py \
  --model-dir ./glm53-raw --out-dir ./glm53-compiled --target-gb 88 --resume

# Optional: pack 1-bit .flact1 sidecar files for faster cold SSD tail reads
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

Pass `--exact` to `flact-run` for strict `Pure-Q2` Top-8 execution without hybrid cold-tail approximation.

---

## Roadmap

- Incremental token-by-token JSON argument streaming for `<tool_call>` SSE deltas in `flact-qwen4 --serve`.
- Hybrid MTP + prompt-lookup / suffix-tree speculative decoding for repetitive code-editing turns.
- Dynamic online hot-expert VRAM slab promotion to lift cold-prompt VRAM hit rates above `80%`.
- Mixed-precision quality upgrades exploiting the remaining `~15 GB` of free host RAM on 35B models.

## License

MIT. See [LICENSE](LICENSE).
