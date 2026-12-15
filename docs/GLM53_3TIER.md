# FLACT 3-Tier NVMe Edition (`flact-3tier` / `flact-run`)

This edition targets massive sparse MoE models (100B-320B+, specifically `zai-org/GLM-5.3-Flash` 320B total / 18B active) that exceed both VRAM and host RAM. It compiles 62 FP8 Safetensors shards incrementally with a strict disk ceiling and executes experts across **VRAM || DDR5 || NVMe `O_DIRECT`** with **0 B OS swap**.

If your model fits in RAM + VRAM (like `Qwen4-35B-A3B`), use [`docs/QWEN4.md`](QWEN4.md) instead.

## 1. Install Only `flact-3tier`

Using the installer:

```bash
curl -fsSL https://raw.githubusercontent.com/fashffffffff/flact/main/scripts/install.sh | bash -s -- --edition 3tier
```

Or build from a local clone:

```bash
make 3tier
# Equivalent Cargo command:
# FLACT_CUDA_ARCH=sm_89 cargo build --release -p flact-compile -p flact-engine -p flact-guard
```

Binaries installed:
- `flact-run`: 45-layer + L45 MTP 3-tier runtime CLI
- `flact-compile`: multi-threaded `.flact_bb` / `.flact2` / `.flact4` compiler
- `flact-pack-sign1`: packs optional 1-bit `.flact1` sidecars for faster cold SSD reads
- `flact-guard`: Linux thermal and power watchdog

## 2. Stream-Download and Compile `GLM-5.3-Flash` (320B)

Raw FP8 weights are ~320 GB across 62 shards. `scripts/stream_compile_glm53.py` compiles layer by layer while holding at most **3 raw shards (`16.09 GB`)** on disk at once, drops the 347-tensor vision tower, and outputs `~88 GB` of compiled files (`~99.98 GB` peak disk usage):

```bash
# 1. Inspect schedule and disk budget (no network download)
python3 scripts/stream_compile_glm53.py \
  --model-dir ./glm53-raw \
  --out-dir ./glm53-compiled \
  --dry-run

# 2. Stream download + compile (rate-limited for home routers, resumable)
python3 scripts/stream_compile_glm53.py \
  --model-dir ./glm53-raw \
  --out-dir ./glm53-compiled \
  --target-gb 88 \
  --max-rate-mbps 10 \
  --resume

# 3. Optional: pack 1-bit .flact1 sidecars for hybrid 10-13 tok/s mode
flact-pack-sign1 --compiled-dir ./glm53-compiled
```

## 3. Start Thermal Protection (`flact-guard`)

Sustained `O_DIRECT` NVMe reads on a thin laptop can push an uncooled SSD past `85°C`. Run `flact-guard` alongside `flact-run` so it pauses (`SIGSTOP`) and resumes (`SIGCONT`) inference automatically before hardware limits are hit:

```bash
flact-guard --watch
```

## 4. Inspect and Run `flact-run`

Verify compiled units and VRAM/RAM packing plan:

```bash
flact-run --compiled-dir ./glm53-compiled --status
```

Launch interactive chat in default hybrid mode (`10.4-13.4 tok/s`, `11.8` mean on RTX 4060 8 GB + 32 GB DDR5 + PCIe 4.0 NVMe):

```bash
flact-run \
  --compiled-dir ./glm53-compiled \
  --model-dir ./glm53-raw \
  --chat
```

For maximum coding accuracy without 1-bit cold tail approximation (`2.9 tok/s`, strict `Pure-Q2` Top-8, zero dropped experts):

```bash
flact-run \
  --compiled-dir ./glm53-compiled \
  --model-dir ./glm53-raw \
  --exact \
  --chat
```

## 5. Honest Hardware Limits

- **Short prompts work best:** Prefill touches cold experts across 42 MoE layers over the single ~3 GB/s NVMe drive (`7-16 s` for `30-60` tokens). Multi-thousand-token agent prompts take minutes on a single laptop SSD.
- **Context budget:** At `64K-128K`, MLA latent KV + indexer caches use `~2.2 GiB` of VRAM, pushing `~350` of `498` `VramQ2` experts out of VRAM and slowing decode to `~6-9 tok/s`.
- **When to switch:** Use `flact-3tier` for R&D, short interactive queries, and benchmarking 320B compression. Use `flact-qwen4` for long daily coding sessions.
