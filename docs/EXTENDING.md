# Extending FLACT to New MoE Architectures (`flact-core` + `flact-guard`)

FLACT intentionally separates **model-agnostic quantization and storage primitives** from **architecture-specific forward graphs**. You do not need to touch 320B NVMe streaming or `qwen4exp` internals to port a new sparse MoE model.

## Reusable Components (Zero External Dependencies)

### 1. `crates/flact-core`
Pure Rust 2021 (`std` only) library providing:
- **Zero-LUT Progressive `2+1 bit` (`Q2`/`Q3`) and `Q4` Lloyd-Max codecs:** 4096-byte-aligned neuron bundles that unpack identically on CUDA SM 8.0+ (`__byte_perm` + `__dp4a`) and x86_64 VEX `AVX-VNNI` (`vpshufb` + `vpdpbusd`) without shared-memory or L1 lookup tables (`Cos = 0.9999995`).
- **Normalized Randomized Walsh-Hadamard Transform (RWHT):** One per-layer seed shared across `Q4`, `Q3`, `Q2`, and `Sign1` tiers, so each layer executes one forward and one inverse WHT regardless of where experts live.
- **`.flact2` (`FLCT0002`) zero-copy mmap container:** Direct offset indexing into 4096B-aligned expert slices suitable for `O_DIRECT` reads or direct RAM/VRAM slabs.
- **Multi-shard Safetensors FP8 loader:** Reads sharded HuggingFace checkpoints with zero external JSON or serde crates.

### 2. `crates/flact-guard`
Standalone `~440 KB` Linux thermal and power watchdog (zero CUDA dependency). Works with any local inference engine (`FLACT`, `llama.cpp`, `vLLM`, `Ollama`):
- Polls Linux `coretemp`, `nvme`, and `nvidia-smi` sensors continuously.
- Sends `SIGSTOP` / `SIGCONT` duty-cycling or terminates tracked inference processes when CPU, GPU, or NVMe temperatures cross configured thresholds.

Install only `flact-guard`:

```bash
curl -fsSL https://raw.githubusercontent.com/fashffffffff/flact/main/scripts/install.sh | bash -s -- --edition guard
```

## Checklist to Port a New MoE Family

1. **Check hidden dimension alignment:** `flact-core` RWHT and 4096B Zero-LUT bundles assume `hidden % 128 == 0`.
2. **Choose your memory tier:**
   - Model fits in `VRAM + RAM` (15B-60B MoE): follow the `crates/flact-qwen4` blueprint (contiguous hot-expert VRAM slab + parallel CPU `AVX-VNNI` cold path + quantized KV cache, zero NVMe code).
   - Model exceeds `VRAM + RAM` (100B+ MoE): follow the `crates/flact-engine` blueprint (3-tier `VRAM || DDR5 || NVMe O_DIRECT` lookahead prefetcher + `Sign1` optional tail).
3. **Write a compiler crate/binary:** Emit one `.fqbb`/`.flact_bb` always-resident backbone file and per-layer aligned expert files using `flact-core` codecs.
4. **Add the attention + router forward graph:** Reuse the Zero-LUT CUDA and `AVX-VNNI` expert matvec kernels directly; only the attention mechanism (GQA, MLA, DeltaNet/KDA) and tokenizer template are model-specific.
5. **Verify numerically before optimizing:** Check layer cosine similarity (`> 0.99` on `Q4`, `> 0.99` on mixed `Q4/Q3/Q2`) and exact token round-trip against the reference checkpoint before adding CUDA Graphs or speculative decoding.
