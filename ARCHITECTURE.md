# FLACT Architecture: Universal Zero-LUT 3-Tier MoE Engine

**Design Target:** Run sparse frontier MoE models (`Qwen4-35B-A3B` at 100+ tok/s in 128K context, and `zai-org/GLM-5.3-Flash` 320B total / 18B active across 45 layers + Layer 45 native MTP, 288 routed experts Top-8 + 1 shared expert, 4-stream `mHC Sinkhorn-20`, `34 x KDA` linear attention + `11 x NoPE Sparse MLA`) on an existing consumer laptop (**8 GB VRAM + 32 GB DDR5 RAM + NVMe SSD**) with zero per-device manual tuning. See [README.md](README.md) for current end-to-end measured throughput and hardware limits.

## Verified Hardware Envelope (MSI Cyborg 15 A13VF)
- **CPU:** Intel Core i7-13620H (6P + 4E = 10C/16T, `AVX2` + `FMA` + VEX `AVX-VNNI`, no AVX-512) — measured **`66.5–71.0 GB/s`** raw DDR5-5200 read.
- **GPU:** NVIDIA RTX 4060 Laptop (AD107M, SM 8.9, 24 SMs, `7.67 GiB GDDR6`, 45 W TGP) — measured **`218.6 GB/s`** raw `uint4` read.
- **PCIe:** Gen4 x8 — measured **`12.7 GB/s` H2D / `13.2 GB/s` D2H** -> CPU DDR5 beats PCIe by ~4× for cold RAM experts (**0 PCIe weight transfer**).
- **NVMe:** Samsung PM9C1a (PCIe 4.0 x4 ext4) — measured real `O_DIRECT` random read: **`3.07 GB/s` (`2.06 ms` per 6.03 MiB `.flact2`, `1.03 ms` per 3.03 MiB `.flact1`)**.

## Verified Format Stack (`.flact_bb` + `.flact2` + `.flact4`)
1. **`.flact_bb` (`FLCTBB01`) — Always-Active Backbone (`5.44 GB` text-only total; Vision Tower 347 tensors dropped):**
   - Large linears (`q/k/v/o_proj`, `q_a/q_b/kv_a`, `shared_experts`, Dense L0–L2, `eh_proj`, `lm_head`, `embed_tokens`) in Zero-LUT **4-bit Lloyd-Max (`Q4`, group 256, `W Cos = 0.993–0.995`)**; sensitive weights (`mHC`, norms, `A_log`, `dt_bias`, `conv1d`, `kv_b_proj`, `indexer`, `router`) exact `F32`/`BF16`.
2. **`.flact2` (`FLCT0002` + sparse `SLB1`) — Universal Zero-LUT Progressive `2+1 bit` MoE (`78.52 GB` Base-2b + `1.78–3.28 GB` Sparse Q3):**
   - Split 4096B-aligned `Base-2b` (`6.03 MiB/exp`, `2048 B` neuron bundles `j << 11`) + optional dense/sparse `LSB-1b` (`3.03 MiB/exp`, `1024 B` bundles `j << 10`).
   - Exact same nibble layout executes bit-exact (`Cos = 0.9999995`) on **CUDA SM 8.9** (`__byte_perm` + `__dp4a`, zero SMEM LUT) and **x86 VEX AVX-VNNI** (`vpshufb` + `{vex} vpdpbusd` + `i16 vpmullw`, zero L1 LUT).
3. **`.flact4` (`FLCT0004`) — Coding-Domain Tier-1 `Q4` Specialists (`2.17–3.26 GB`, `12.03 MiB/exp`):**
   - Zero-LUT 3-`PRMT` (`__byte_perm`) on CUDA SM 8.9 matching CPU `1-VPSHUFB` bit-exact (`Cos = 1.0000000`).
   - Shares the exact same `wht_seed_in`/`wht_seed_out` as `.flact2`, so ONE WHT serves `Q2`, `Q3`, and `Q4`.
4. **Full 320B Text-Only Streaming Compilation (`scripts/stream_compile_glm53.py`):**
   - All 48 units across 62 shards form a pure interval graph: **peak raw shard hold = strictly 3 shards (`16.09 GB`)**, zero re-downloads, surgical HTTP `Range` skip of Shard 62 Vision tensors.
   - **Default Coding-88GB preset (`4 Q4 + 13 Q3 + 271 Q2`):** **`87.91 GB` final**, **`99.98 GB` peak** (`< 105 GB` on 137 GiB partition), CPU compile **`~23 s/layer`** (`~17 min` total).

## Hardware-Verified Performance & Accuracy (Real `GLM-5.3-Flash` L3 & L4)
- **Stage 1 (`flact_4t_bench` — real 45L 3-tier `VRAM || RAM || NVMe O_DIRECT` wall-clock on `8 GB VRAM + 32 GB RAM + NVMe`):**
  - `B=1 --strict` (85% hit, 50 real `O_DIRECT` misses): `67.2 ms` (**`14.9 tok/s`**)
  - `B=1 --fast` (`<=1` miss/L, 28 misses): `49.9 ms` (**`20.0 tok/s`**, no speculation)
  - **`B=4 --strict` (100% Top-8, 88% hit, 72 misses, 2.5× MTP):** `99.8 ms` -> **`25.0 tok/s`**
  - **`B=4 --strict` (92% cache-aware draft, 42 misses, 2.5× MTP):** `83.7 ms` -> **`29.9 tok/s`**
  - **`B=4 --fast` (`<=1` miss/L, 30 misses, 2.5× MTP):** `82.1 ms` -> **`30.5 tok/s`**
  - **`CODING Q4+Q3+Q2` (`B=4 --fast`):** `90.2 ms` -> **`27.7 tok/s`**
- **Stage 2 (`flact-engine` — full 4-stream `mHC` Layer 3 MLA & Layer 4 KDA vs exact FP8):**
  - Real Layer 4 `KDA` `B=4` Zero-Clone WY Speculative Rollback: **`max_out_diff = 3.09e-9`, `max_state_diff = 9.31e-10`**.
  - Full 4-stream `mHC` Layer Output Cosine vs FP8:
    - Layer 3 (NoPE MLA): `Base-2b = 0.99105` | `Coding Mixed (2 Q4 + 4 Q3 + 2 Q2) = 0.99475` | `Full Q3 = 0.99548` | `Coding Q4 = 0.99677`
    - Layer 4 (KDA): `Base-2b = 0.99849` | `Coding Mixed = 0.99907` | `Full Q3 = 0.99914` | `Coding Q4 = 0.99941`
  - Coding-Domain Allocator (`flact-profile`, 32 GB RAM Balanced): `6 VRAM Q4 + 5 RAM Q4 + 29 RAM Q3 + 46 RAM Q2` -> expected coding MoE Cos **`0.8959`** (`+0.0809` over uniform Q2!).
- **Stage 3 (`backbone_gpu.cu`, `tokenizer.rs`, `mtp.rs`, `tier_dispatcher.rs`, `flact-run` — RTX 4060 verified):**
  - `mHC Sinkhorn-20`: diff `2.98e-8` | **`54.8 µs` (`B=1`) / `56.3 µs` (`B=4`)**
  - `KDA WY Core L4` (deferred verify + commit): diff `3.26e-9` | **`31.6 µs` (`B=1`) / `117.0 µs` (`B=4`)**
  - `MLA Absorbed L3` (FP32 diff `1.79e-7`, Q4 `cos = 0.9950`): **`78–88 µs` (`B=1`) / `257–300 µs` (`B=4`)**
  - `Shared Q4 + Router Top-8` (`cos = 0.9907`, Router IDs exact): **`65–70 µs` (`B=1`) / `94–98 µs` (`B=4`)**
  - Full Compiled Layer Backbone (`mHC × 2 + MLA/KDA + Shared Q4 + Router`): **`0.68 ms/L` (`B=1`) / `0.87 ms/L` (`B=4`)**
  - Pure-Rust 154,880-vocab `Glm5Tokenizer`: loads real `tokenizer.json` in **`110–134 ms`**, encodes at **`~5M tok/s`** (exact RU/EN/Rust/Python/Emoji round-trip).

## Workspace Crates
- [`crates/flact-guard`](crates/flact-guard): Always-on thermal & power watchdog (`coretemp`, `nvme`, `nvidia-smi` -> warn / SIGSTOP / kill).
- [`crates/flact-core`](crates/flact-core): `.flact2` (`FLCT0002`) zero-copy mmap format, `q23` Prog2+1 & `q4` Zero-LUT codecs, WHT, safetensors FP8 loader.
- [`crates/flact-compile`](crates/flact-compile): Multi-threaded dynamic index compiler (`backbone_compile.rs`: `.flact_bb` + `.flact2` + sparse `SLB1` + `.flact4` Coding Q4, `23 s/layer`).
- [`crates/flact-engine`](crates/flact-engine): Complete `GLM-5.3-Flash` runtime (`mhc.rs`, `kda.rs`, `mla.rs`, `coding_profile.rs`, `tokenizer.rs`, `mtp.rs`, `tier_dispatcher.rs`, `fast_overlap.rs`, `full_model.rs`, `gpu/backbone_gpu.cu`, `bin/flact-run.rs`).
- [`crates/flact-qwen4`](crates/flact-qwen4): Dedicated `Qwen4-35B-A3B` live inference runtime, CUDA Graph GPU engine, AVX-VNNI cold path, and GGUF compiler (`flact-qwen4`, `flact-qwen4-compile`, `flact-qwen4-bench`).
- [`crates/flact-bench`](crates/flact-bench): Real-hardware VEX AVX-VNNI + CUDA SM 8.9 micro-benchmarks & 45-layer 3-tier `flact_4t_bench`.
- [`crates/flact-autotune`](crates/flact-autotune): 1-second hardware calibrator (`device_profile.json`).
- [`crates/flact-probe`](crates/flact-probe): Empirical weight geometry & codec shootout suite (Exp 1–3).
- [`scripts/stream_compile_glm53.py`](scripts/stream_compile_glm53.py): Router-safe 62-shard streaming downloader & layer-by-layer compiler (`<= 4` sockets, `--max-rate-mbps 1.5`, `--skip-vision`, `--resume`, `--dry-run`).
