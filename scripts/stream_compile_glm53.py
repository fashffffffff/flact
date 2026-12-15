#!/usr/bin/env python3
"""Streaming Layer-by-Layer Compiler & Gentle ModelScope Pipeline for GLM-5.3-Flash.

Compiles ALL 45 text layers + Layer 45 MTP of `ZhipuAI/GLM-5.3-Flash` (328.3 GB raw FP8
across 62 shards) into ~87-91 GB (strictly < 88 GB with default Coding-Specialized hotmap!)
while keeping peak disk usage < 105 GB on a 137 GiB free NVMe partition:

  1. Reads `model.safetensors.index.json` dynamically to build the exact 62-shard
     dependency graph across all 48 compilation units (Global Embed/LM-Head, L45 MTP,
     Dense L0..L2, 42 MoE layers L3..L44, and Global Final Norm).
  2. Computes the optimal interval topological schedule so every shard is downloaded
     AT MOST ONCE, peak simultaneous raw shards on disk is strictly <= 3 (~16.09 GB),
     and every shard is deleted immediately once its last dependent unit finishes.
  3. Drops all 347 Vision Tower tensors (`model.visual.*`, 1.127 GB in shard 62). With
     `--skip-vision` (default), uses surgical HTTP Range extraction on shard 62 to fetch
     ONLY the 4 text tensors (134.2 MB instead of 1.262 GB) into a valid safetensors shard.
  4. Reuses the exact router-safe, redirect-safe 4-socket Keep-Alive `urllib3` +
     `TokenBucket` downloader from `scripts/download_glm53_sample.py` (default cap
     `1.5 MB/s`, <= 4 sockets so home Wi-Fi is never saturated).
  5. Supports `--coding-hotmap <json>` (and `--write-hotmap <json>` / `--target-gb`)
     so Tier-1 coding-specialist experts compile at `Q4` (`12.03 MiB/exp`), Tier-2 warm
     coding experts store `Q3` (`+3.03 MiB/exp` sparse `LSB-1b`), and cold non-coding
     experts store only `Base-2b` (`6.03 MiB/exp`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

# ---------------------------------------------------------------------------
# Constants matching `flact-core`, `backbone_compile.rs`, and `coding_profile.rs`
# ---------------------------------------------------------------------------

BASE_URL = "https://modelscope.cn/models/ZhipuAI/GLM-5.3-Flash/resolve/master/"
DEFAULT_MODEL_DIR = os.environ.get("FLACT_GLM53_MODEL_DIR", "./models/GLM-5.3-Flash")
DEFAULT_OUT_DIR = os.environ.get("FLACT_COMPILED_DIR", "./compiled")
META_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
)

MAX_ALLOWED_WORKERS = 4
CHUNK_SIZE = 2 * 1024 * 1024  # 2 MiB
SMALL_FILE_THRESHOLD = 4 * 1024 * 1024
URL_REFRESH_SEC = 600.0

# Exact binary strides from `format_v2.rs` and `backbone_compile.rs` (4096 x 2048)
BASE2_STRIDE = 6_324_224     # 6.03125 MiB (Base-2b)
LSB1_STRIDE = 3_178_496      # 3.03125 MiB (LSB-1b refinement -> Base2+LSB1 = 9.0625 MiB Q3)
Q4_STRIDE = 12_615_680       # 12.03125 MiB (Tier-1 Coding Q4)
ROUTER_V2_BYTES = 4_722_688  # 4096B aligned (288*4096*4 + 288*4)
BB_Q4_GROUP = 256

# Empirically verified 2D-35% SwiGLU Out Cosines (matching `coding_profile.rs`)
COS_Q4_35 = 0.968
COS_Q3_35 = 0.930
COS_Q2_35 = 0.815
MB_Q4 = Q4_STRIDE / 1e6
MB_Q3 = (BASE2_STRIDE + LSB1_STRIDE) / 1e6
MB_Q2 = BASE2_STRIDE / 1e6

MLA_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43}
SHARD_NUM_RE = re.compile(r"model-(\d+)-of-(\d+)\.safetensors$")
LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.*)$")
EXPERT_RE = re.compile(r"^mlp\.experts\.(\d+)\.(.*)$")


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def q4_matrix_bytes(rows: int, cols: int, g: int = BB_Q4_GROUP) -> int:
    return align_up(rows * (cols // 2), 64) + align_up(rows * (cols // g) * 4, 64)


def is_vision_tensor(name: str) -> bool:
    return name.startswith("model.visual.") or name.startswith("visual.")


def shard_index(shard_name: str) -> int:
    m = SHARD_NUM_RE.search(shard_name)
    if not m:
        raise ValueError(f"Unrecognized shard filename: {shard_name}")
    return int(m.group(1))


# ---------------------------------------------------------------------------
# Exact Raw Tensor Size & Compiled `.flact_bb` Size Estimator
# ---------------------------------------------------------------------------

def estimate_raw_text_tensor_bytes(name: str) -> int | None:
    """Exact byte size of every GLM-5.3-Flash text tensor (verified to 0-byte error on real shards)."""
    if is_vision_tensor(name):
        return None
    if name in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
        return 154_880 * 4096 * 2
    if name == "model.language_model.norm.weight":
        return 4096 * 2
    m = LAYER_RE.match(name)
    if not m:
        return 0
    s = m.group(2)
    if s.startswith("mlp.experts."):
        return 2048 * 4096 if s.endswith(".weight") else 16 * 32 * 4
    if s in ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
        return 12_288 * 4096
    if s in (
        "mlp.gate_proj.weight_scale_inv",
        "mlp.up_proj.weight_scale_inv",
        "mlp.down_proj.weight_scale_inv",
    ):
        return 96 * 32 * 4
    if s.startswith("mlp.shared_experts."):
        return 2048 * 4096 if s.endswith(".weight") else 16 * 32 * 4
    if s == "mlp.gate.weight":
        return 288 * 4096 * 2
    if s == "mlp.gate.e_score_correction_bias":
        return 288 * 4
    if s in ("hc_attn_fn", "hc_ffn_fn"):
        return 24 * 16_384 * 2
    if s in ("hc_attn_base", "hc_ffn_base"):
        return 24 * 4
    if s in ("hc_attn_scale", "hc_ffn_scale"):
        return 3 * 4
    if s in (
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "enorm.weight",
        "hnorm.weight",
        "shared_head.norm.weight",
    ):
        return 4096 * 2
    if s == "eh_proj.weight":
        return 4096 * 8192 * 2
    if s in (
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
    ):
        # Note: MLA o_proj is [4096, 16384] FP8 (67,108,864 B), KDA o_proj is [4096, 8192] BF16 (67,108,864 B)!
        return 8192 * 4096 * 2
    if s == "self_attn.o_proj.weight_scale_inv":
        return 32 * 128 * 4
    if s.endswith("_conv1d.weight"):
        return 8192 * 4 * 2
    if s in ("self_attn.f_a_proj.weight", "self_attn.g_a_proj.weight"):
        return 128 * 4096 * 2
    if s in ("self_attn.f_b_proj.weight", "self_attn.g_b_proj.weight"):
        return 8192 * 128 * 2
    if s == "self_attn.b_proj.weight":
        return 64 * 4096 * 2
    if s == "self_attn.A_log":
        return 64 * 4
    if s == "self_attn.dt_bias":
        return 8192 * 4
    if s == "self_attn.o_norm.weight":
        return 128 * 2
    if s == "self_attn.q_a_proj.weight":
        return 1536 * 4096
    if s == "self_attn.q_a_proj.weight_scale_inv":
        return 12 * 32 * 4
    if s == "self_attn.q_a_layernorm.weight":
        return 1536 * 2
    if s == "self_attn.q_b_proj.weight":
        return 16_384 * 1536
    if s == "self_attn.q_b_proj.weight_scale_inv":
        return 128 * 12 * 4
    if s == "self_attn.kv_a_proj_with_mqa.weight":
        return 512 * 4096
    if s == "self_attn.kv_a_proj_with_mqa.weight_scale_inv":
        return 4 * 32 * 4
    if s == "self_attn.kv_a_layernorm.weight":
        return 512 * 2
    if s == "self_attn.kv_b_proj.weight":
        return 32_768 * 512 * 2
    if s == "self_attn.indexer.wq_b.weight":
        return 4096 * 1536 * 2
    if s == "self_attn.indexer.wk.weight":
        return 128 * 4096 * 2
    if s in ("self_attn.indexer.k_norm.weight", "self_attn.indexer.k_norm.bias"):
        return 128 * 2
    if s == "self_attn.indexer.weights_proj.weight":
        return 32 * 4096 * 2
    if s == "self_attn.indexer.index_kpool_compress_gate":
        return 128 * 4096 * 2
    if s == "self_attn.indexer.index_kpool_compress_ape":
        return 4 * 128 * 2
    return 0


def compiled_backbone_bytes(kind: str, quantize_embed_q4: bool = True) -> int:
    """Exact `.flact_bb` (`FLCTBB01`) byte size matching `backbone_compile.rs`."""
    hdr = 4096
    mhc_norm = (
        2 * align_up(24 * 16_384 * 2, 64)
        + 2 * align_up(24 * 4, 64)
        + 2 * align_up(3 * 4, 64)
        + 2 * align_up(4096 * 4, 64)
    )
    kda = (
        3 * q4_matrix_bytes(8192, 4096)
        + q4_matrix_bytes(4096, 8192)
        + 3 * align_up(8192 * 4 * 4, 64)
        + align_up(64 * 4, 64)
        + align_up(8192 * 4, 64)
        + align_up(128 * 4, 64)
        + 2 * align_up(128 * 4096 * 2, 64)
        + 2 * align_up(8192 * 128 * 2, 64)
        + align_up(64 * 4096 * 2, 64)
    )
    mla = (
        q4_matrix_bytes(1536, 4096)
        + q4_matrix_bytes(16_384, 1536)
        + q4_matrix_bytes(512, 4096)
        + q4_matrix_bytes(4096, 16_384)
        + align_up(1536 * 4, 64)
        + align_up(512 * 4, 64)
        + align_up(32_768 * 512 * 2, 64)
        + align_up(4096 * 1536 * 2, 64)
        + align_up(128 * 4096 * 2, 64)
        + 2 * align_up(128 * 4, 64)
        + align_up(32 * 4096 * 2, 64)
        + align_up(128 * 4096 * 2, 64)
        + align_up(4 * 128 * 4, 64)
    )
    dense_mlp = 2 * q4_matrix_bytes(12_288, 4096) + q4_matrix_bytes(4096, 12_288)
    shared = 2 * q4_matrix_bytes(2048, 4096) + q4_matrix_bytes(4096, 2048)
    router = align_up(288 * 4096 * 2, 64) + align_up(288 * 4, 64)

    if kind == "GLOBAL_EMBED_HEAD":
        emb = q4_matrix_bytes(154_880, 4096) if quantize_embed_q4 else align_up(154_880 * 4096 * 2, 64)
        return align_up(hdr + emb + q4_matrix_bytes(154_880, 4096), 4096)
    if kind == "GLOBAL_FINAL_NORM":
        return align_up(hdr + align_up(4096 * 4, 64), 4096)
    if kind == "DENSE_KDA":
        return align_up(hdr + mhc_norm + kda + dense_mlp, 4096)
    if kind == "MOE_KDA":
        return align_up(hdr + mhc_norm + kda + shared + router, 4096)
    if kind == "MOE_MLA":
        return align_up(hdr + mhc_norm + mla + shared + router, 4096)
    if kind == "MTP_MLA":
        # `eh_proj.weight` ([4096, 8192]) stays exact BF16 to preserve the 4096/4096 identity skip-connection diagonal.
        return align_up(hdr + align_up(4096 * 8192 * 2, 64) + 5 * align_up(4096 * 4, 64) + mla + shared + router, 4096)
    raise ValueError(f"Unknown unit kind {kind}")


# ---------------------------------------------------------------------------
# Coding-Domain Hotmap & Zipf Budget Optimizer (mirrors `coding_profile.rs`)
# ---------------------------------------------------------------------------

def synthetic_coding_zipf_freqs(n_experts: int = 288, alpha: float = 0.85) -> list[float]:
    raw = [1.0 / ((r + 1) ** alpha) for r in range(n_experts)]
    s = sum(raw)
    return [v / s for v in raw]


def optimize_layer_tiers_for_budget(
    extra_mb_per_layer: float,
    n_experts: int = 288,
    alpha: float = 0.85,
) -> tuple[int, int, float]:
    """Greedy marginal `freq * delta_cos / delta_MB` tier allocator within `extra_mb_per_layer`
    above universal `Base-2b` (`6.03 MiB/exp`).

    Note: In `.flact2` + `.flact4`, Base-2b stays dense across all 288 experts so `.flact2`
    remains O(1) indexed, while:
      - Upgrading an expert from Q2 -> Q3 (sparse LSB-1b in `.flact2`) costs `+3.178 MB` (+0.115 cos)
      - Upgrading an expert from Q2 -> Q4 (`.flact4`) costs `+12.616 MB` (+0.153 cos)
      - To balance VRAM Q4 pinning (for coding hot experts) and RAM Q3 warmth, we reserve
        at least the top Tier-1 Q4 experts when budget allows and allocate the remainder by
        greedy `freq * delta_cos / delta_mb`.
    """
    freqs = synthetic_coding_zipf_freqs(n_experts, alpha)
    if extra_mb_per_layer <= 0.0:
        return 0, 0, COS_Q2_35

    # Track per-expert tier: 2=Base2, 3=SparseQ3, 4=CodingQ4
    tiers = [2] * n_experts
    used = 0.0
    cost_q3 = LSB1_STRIDE / 1e6         # 3.1785 MB
    cost_q4 = Q4_STRIDE / 1e6           # 12.6157 MB
    # If upgrading Q3 -> Q4 without dropping Q3 fallback, incremental cost is cost_q4;
    # if upgrading Q2 -> Q4 directly (no duplicate LSB-1b), incremental cost is cost_q4.
    # First seed Tier-1 Q4 for top coding specialists (up to ~55% of extra budget), then fill Q3!
    q4_budget = extra_mb_per_layer * 0.56
    n_q4 = min(n_experts, int(q4_budget // cost_q4))
    for i in range(n_q4):
        tiers[i] = 4
        used += cost_q4

    # Fill remaining extra budget with Tier-2 Q3 experts (highest frequency remaining)
    n_q3 = 0
    for i in range(n_q4, n_experts):
        if used + cost_q3 <= extra_mb_per_layer + 1e-6:
            tiers[i] = 3
            used += cost_q3
            n_q3 += 1
        else:
            break

    exp_cos = 0.0
    for f, t in zip(freqs, tiers):
        if t == 4:
            exp_cos += f * COS_Q4_35
        elif t == 3:
            exp_cos += f * COS_Q3_35
        else:
            exp_cos += f * COS_Q2_35
    return n_q4, n_q3, exp_cos


def load_coding_hotmap(path: Path) -> dict[int, tuple[list[int], list[int]]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out: dict[int, tuple[list[int], list[int]]] = {}
    for k, v in data.get("layers", {}).items():
        lid = int(k)
        q4 = sorted({int(e) for e in v.get("q4", []) if 0 <= int(e) < 288})
        q3 = sorted({int(e) for e in v.get("q3", []) if 0 <= int(e) < 288})
        out[lid] = (q4, q3)
    return out


def generate_default_hotmap(
    moe_layers: list[int],
    n_q4: int,
    n_q3: int,
    profile_name: str,
    overlap_q3_for_q4: bool = False,
) -> dict[str, Any]:
    layers_map: dict[str, dict[str, list[int]]] = {}
    for l in moe_layers:
        q4_ids = list(range(0, n_q4))
        if overlap_q3_for_q4:
            q3_ids = list(range(0, min(288, n_q4 + n_q3)))
        else:
            q3_ids = list(range(n_q4, min(288, n_q4 + n_q3)))
        layers_map[str(l)] = {"q4": q4_ids, "q3": q3_ids}
    return {
        "version": 1,
        "profile": profile_name,
        "note": "Replace placeholder expert indices with calibrated coding corpus router IDs via flact-compile router calibrator.",
        "default_q4_per_layer": n_q4,
        "default_q3_per_layer": n_q3,
        "layers": layers_map,
    }


# ---------------------------------------------------------------------------
# Exact Topological Shard Dependency Graph & Streaming Schedule
# ---------------------------------------------------------------------------

@dataclass
class CompileUnit:
    unit_id: str                # "GLOBAL_EMBED_HEAD", "L00".."L45", "GLOBAL_FINAL_NORM"
    kind: str                   # GLOBAL_EMBED_HEAD, DENSE_KDA, MOE_KDA, MOE_MLA, MTP_MLA, GLOBAL_FINAL_NORM
    layer_idx: int | None       # None for global units, 0..45 for layers
    shards: list[str]           # Sorted shard filenames needed
    num_experts: int = 0
    q4_experts: list[int] = field(default_factory=list)
    q3_experts: list[int] = field(default_factory=list)
    compiled_bb_bytes: int = 0
    compiled_flact2_bytes: int = 0
    compiled_flact4_bytes: int = 0

    @property
    def total_compiled_bytes(self) -> int:
        return self.compiled_bb_bytes + self.compiled_flact2_bytes + self.compiled_flact4_bytes


@dataclass
class ScheduleStep:
    step_idx: int
    unit: CompileUnit
    shards_to_download: list[str]
    shards_to_delete: list[str]
    active_shards_during_step: list[str]
    raw_active_bytes: int
    cumulative_compiled_bytes: int
    total_disk_bytes: int
    skipped_by_resume: bool = False


@dataclass
class ShardGraphPlan:
    total_metadata_bytes: int
    total_text_raw_bytes: int
    total_vision_raw_bytes: int
    vision_tensor_count: int
    vision_shards: list[str]
    shard_raw_bytes: dict[str, int]
    shard_text_only_bytes: dict[str, int]
    shard_has_vision: dict[str, bool]
    shard_consumers: dict[str, list[str]]
    steps: list[ScheduleStep]
    peak_raw_shards: int
    peak_raw_bytes: int
    peak_disk_bytes: int
    peak_disk_step: int
    peak_disk_unit: str
    total_compiled_bb_bytes: int
    total_compiled_base2_bytes: int
    total_compiled_lsb1_bytes: int
    total_compiled_q4_bytes: int
    total_download_bytes: int
    remaining_download_bytes: int
    cached_shards: list[str]


def unit_output_paths(out_dir: Path, unit: CompileUnit) -> list[tuple[Path, bytes]]:
    """Return expected compiled output paths and required 8-byte magic headers for a unit."""
    if unit.kind == "GLOBAL_EMBED_HEAD":
        return [(out_dir / "embed_head.flact_bb", b"FLCTBB01")]
    if unit.kind == "GLOBAL_FINAL_NORM":
        return [(out_dir / "final_norm.flact_bb", b"FLCTBB01")]
    assert unit.layer_idx is not None
    l = unit.layer_idx
    files: list[tuple[Path, bytes]] = [(out_dir / f"layer_{l}.flact_bb", b"FLCTBB01")]
    if unit.num_experts > 0:
        files.append((out_dir / f"layer_{l}.flact2", b"FLCT0002"))
        if unit.q4_experts:
            files.append((out_dir / f"layer_{l}_coding_q4.flact4", b"FLCT0004"))
    return files


def is_unit_complete(out_dir: Path, unit: CompileUnit) -> bool:
    for path, magic in unit_output_paths(out_dir, unit):
        if not path.is_file() or path.stat().st_size < 128:
            return False
        try:
            with open(path, "rb") as f:
                if f.read(len(magic)) != magic:
                    return False
        except OSError:
            return False
    return True


def build_streaming_plan(
    index_path: Path,
    model_dir: Path,
    out_dir: Path,
    skip_vision: bool = True,
    skip_mtp: bool = False,
    quantize_embed_q4: bool = True,
    resume: bool = False,
    hotmap: dict[int, tuple[list[int], list[int]]] | None = None,
    default_q4: int = 4,
    default_q3: int = 12,
    full_q3: bool = False,
) -> ShardGraphPlan:
    with open(index_path, "r", encoding="utf-8") as f:
        idx = json.load(f)

    wm: dict[str, str] = idx["weight_map"]
    total_meta = int(idx.get("metadata", {}).get("total_size", 0))

    shard_text_bytes: dict[str, int] = defaultdict(int)
    shard_has_vision: dict[str, bool] = defaultdict(bool)
    vision_count = 0
    vision_shards_set: set[str] = set()

    unit_shards: dict[str, set[str]] = defaultdict(set)
    layer_experts: dict[int, set[int]] = defaultdict(set)
    layer_suffixes: dict[int, set[str]] = defaultdict(set)

    for tname, shard in wm.items():
        if is_vision_tensor(tname):
            vision_count += 1
            shard_has_vision[shard] = True
            vision_shards_set.add(shard)
            continue

        est_b = estimate_raw_text_tensor_bytes(tname)
        if est_b is not None:
            shard_text_bytes[shard] += est_b

        m = LAYER_RE.match(tname)
        if m:
            l = int(m.group(1))
            if skip_mtp and l >= 45:
                continue
            rest = m.group(2)
            uid = f"L{l:02d}"
            unit_shards[uid].add(shard)
            em = EXPERT_RE.match(rest)
            if em:
                layer_experts[l].add(int(em.group(1)))
            else:
                layer_suffixes[l].add(rest)
        elif tname in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
            unit_shards["GLOBAL_EMBED_HEAD"].add(shard)
        elif tname == "model.language_model.norm.weight":
            unit_shards["GLOBAL_FINAL_NORM"].add(shard)
        else:
            unit_shards[f"OTHER:{tname}"].add(shard)

    total_text_raw = sum(shard_text_bytes.values())
    total_vision_raw = max(0, total_meta - total_text_raw)

    all_shards = sorted(set(wm.values()), key=shard_index)
    # Estimate per-shard header overhead (~180 KB) + vision payload split evenly across vision shards (1 shard in GLM-5.3)
    vis_per_shard = total_vision_raw // max(1, len(vision_shards_set))
    shard_raw_bytes: dict[str, int] = {}
    shard_text_only_bytes: dict[str, int] = {}
    for sh in all_shards:
        hdr_pad = 180_000
        tb = shard_text_bytes[sh] + hdr_pad
        shard_text_only_bytes[sh] = tb
        shard_raw_bytes[sh] = tb + (vis_per_shard if shard_has_vision[sh] else 0)

    # Build CompileUnits with exact compiled byte accounting
    units: list[CompileUnit] = []
    for uid, shs_set in unit_shards.items():
        shs = sorted(shs_set, key=shard_index)
        if uid == "GLOBAL_EMBED_HEAD":
            kind = "GLOBAL_EMBED_HEAD"
            l_idx = None
            ne = 0
        elif uid == "GLOBAL_FINAL_NORM":
            kind = "GLOBAL_FINAL_NORM"
            l_idx = None
            ne = 0
        else:
            l_idx = int(uid[1:])
            ne = len(layer_experts[l_idx])
            sufs = layer_suffixes[l_idx]
            if "eh_proj.weight" in sufs:
                kind = "MTP_MLA"
            elif ne == 0:
                kind = "DENSE_KDA"
            elif "self_attn.kv_b_proj.weight" in sufs:
                kind = "MOE_MLA"
            else:
                kind = "MOE_KDA"

        bb_b = compiled_backbone_bytes(kind, quantize_embed_q4=quantize_embed_q4)
        f2_b = 0
        f4_b = 0
        q4_ids: list[int] = []
        q3_ids: list[int] = []
        if ne > 0 and l_idx is not None:
            if full_q3:
                q4_ids = []
                q3_ids = list(range(ne))
            elif hotmap is not None and l_idx in hotmap:
                q4_ids, q3_ids = hotmap[l_idx]
            else:
                q4_ids = list(range(0, min(default_q4, ne)))
                q3_ids = list(range(len(q4_ids), min(ne, len(q4_ids) + default_q3)))

            f2_b = ROUTER_V2_BYTES + ne * BASE2_STRIDE
            if len(q3_ids) == ne:
                f2_b += ne * LSB1_STRIDE
            elif len(q3_ids) > 0:
                f2_b += 4096 + len(q3_ids) * LSB1_STRIDE
            if len(q4_ids) > 0:
                f4_b = 8192 + len(q4_ids) * Q4_STRIDE

        units.append(
            CompileUnit(
                unit_id=uid,
                kind=kind,
                layer_idx=l_idx,
                shards=shs,
                num_experts=ne,
                q4_experts=q4_ids,
                q3_experts=q3_ids,
                compiled_bb_bytes=bb_b,
                compiled_flact2_bytes=f2_b,
                compiled_flact4_bytes=f4_b,
            )
        )

    # Optimal interval topological order: sort by (max_shard_idx, min_shard_idx, unit_id)
    # Guarantees ZERO shard re-downloads and strictly minimal simultaneous active shards (<= 3)!
    units.sort(key=lambda u: (shard_index(u.shards[-1]), shard_index(u.shards[0]), u.unit_id))

    # Determine which units are already complete if `--resume` is active
    unit_done = {u.unit_id: (resume and is_unit_complete(out_dir, u)) for u in units}

    # Build shard -> consumers map (only among pending units when deciding downloads!)
    shard_consumers: dict[str, list[str]] = defaultdict(list)
    last_use_step: dict[str, int] = {}
    pending_consumers: dict[str, int] = defaultdict(int)
    for step_idx, u in enumerate(units):
        for sh in u.shards:
            shard_consumers[sh].append(u.unit_id)
            if not unit_done[u.unit_id]:
                last_use_step[sh] = step_idx
                pending_consumers[sh] += 1

    # Detect already-cached shards on disk (exact or non-empty complete files)
    cached_shards: list[str] = []
    for sh in all_shards:
        p = model_dir / sh
        if p.is_file() and p.stat().st_size > 1_000_000:
            cached_shards.append(sh)
    cached_set = set(cached_shards)

    # Simulate exact step-by-step disk usage
    active: set[str] = set()
    downloaded_seen: set[str] = set()
    steps: list[ScheduleStep] = []
    cum_compiled = sum(u.total_compiled_bytes for u in units if unit_done[u.unit_id])
    peak_raw_shards = 0
    peak_raw_bytes = 0
    peak_disk_bytes = cum_compiled
    peak_disk_step = 0
    peak_disk_unit = units[0].unit_id if units else "-"

    total_dl_bytes = 0
    rem_dl_bytes = 0
    for sh in all_shards:
        if sh not in shard_consumers:
            continue  # Pure vision shard (never downloaded!)
        eff_size = shard_text_only_bytes[sh] if (skip_vision and shard_has_vision[sh]) else shard_raw_bytes[sh]
        total_dl_bytes += eff_size
        if pending_consumers[sh] > 0 and sh not in cached_set:
            rem_dl_bytes += eff_size

    def eff_shard_size(sh: str) -> int:
        if skip_vision and shard_has_vision[sh]:
            return shard_text_only_bytes[sh]
        return shard_raw_bytes[sh]

    for step_idx, u in enumerate(units):
        if unit_done[u.unit_id]:
            steps.append(
                ScheduleStep(
                    step_idx=step_idx,
                    unit=u,
                    shards_to_download=[],
                    shards_to_delete=[],
                    active_shards_during_step=sorted(active, key=shard_index),
                    raw_active_bytes=sum(eff_shard_size(s) for s in active),
                    cumulative_compiled_bytes=cum_compiled,
                    total_disk_bytes=cum_compiled + sum(eff_shard_size(s) for s in active),
                    skipped_by_resume=True,
                )
            )
            continue

        new_dl: list[str] = []
        for sh in u.shards:
            if sh not in active:
                assert sh not in downloaded_seen, f"Topological schedule bug: re-download of {sh}"
                active.add(sh)
                downloaded_seen.add(sh)
                new_dl.append(sh)

        active_sorted = sorted(active, key=shard_index)
        raw_now = sum(eff_shard_size(s) for s in active_sorted)
        cum_compiled += u.total_compiled_bytes
        tot_now = cum_compiled + raw_now

        if len(active_sorted) > peak_raw_shards:
            peak_raw_shards = len(active_sorted)
        if raw_now > peak_raw_bytes:
            peak_raw_bytes = raw_now
        if tot_now > peak_disk_bytes:
            peak_disk_bytes = tot_now
            peak_disk_step = step_idx
            peak_disk_unit = u.unit_id

        evict = [sh for sh in active_sorted if last_use_step.get(sh) == step_idx]
        for sh in evict:
            active.remove(sh)

        steps.append(
            ScheduleStep(
                step_idx=step_idx,
                unit=u,
                shards_to_download=new_dl,
                shards_to_delete=evict,
                active_shards_during_step=active_sorted,
                raw_active_bytes=raw_now,
                cumulative_compiled_bytes=cum_compiled,
                total_disk_bytes=tot_now,
                skipped_by_resume=False,
            )
        )

    tot_bb = sum(u.compiled_bb_bytes for u in units)
    tot_base2 = sum((ROUTER_V2_BYTES + u.num_experts * BASE2_STRIDE) for u in units if u.num_experts > 0)
    tot_lsb1 = sum(
        (
            u.num_experts * LSB1_STRIDE
            if len(u.q3_experts) == u.num_experts
            else (4096 + len(u.q3_experts) * LSB1_STRIDE if u.q3_experts else 0)
        )
        for u in units
        if u.num_experts > 0
    )
    tot_q4 = sum(u.compiled_flact4_bytes for u in units)

    return ShardGraphPlan(
        total_metadata_bytes=total_meta,
        total_text_raw_bytes=total_text_raw,
        total_vision_raw_bytes=total_vision_raw,
        vision_tensor_count=vision_count,
        vision_shards=sorted(vision_shards_set, key=shard_index),
        shard_raw_bytes=shard_raw_bytes,
        shard_text_only_bytes=shard_text_only_bytes,
        shard_has_vision=dict(shard_has_vision),
        shard_consumers=dict(shard_consumers),
        steps=steps,
        peak_raw_shards=peak_raw_shards,
        peak_raw_bytes=peak_raw_bytes,
        peak_disk_bytes=peak_disk_bytes,
        peak_disk_step=peak_disk_step,
        peak_disk_unit=peak_disk_unit,
        total_compiled_bb_bytes=tot_bb,
        total_compiled_base2_bytes=tot_base2,
        total_compiled_lsb1_bytes=tot_lsb1,
        total_compiled_q4_bytes=tot_q4,
        total_download_bytes=total_dl_bytes,
        remaining_download_bytes=rem_dl_bytes,
        cached_shards=cached_shards,
    )


# ---------------------------------------------------------------------------
# Router-Safe 4-Socket Keep-Alive ModelScope Downloader
# (reusing exact redirect-safe `urllib3` + `TokenBucket` logic from `download_glm53_sample.py`)
# ---------------------------------------------------------------------------

class TokenBucket:
    """Thread-safe global bandwidth cap across all keep-alive workers, with optional live rate-file reload."""

    def __init__(self, rate_bps: float, rate_file: Path | None = None) -> None:
        self.rate = max(rate_bps, 64_000.0)
        self.rate_file = rate_file
        self.last = time.monotonic()
        self.last_check = 0.0
        self.lock = threading.Lock()
        self.capacity = min(max(self.rate * 0.5, 256_000.0), 16.0 * 1024 * 1024)
        self.tokens = self.capacity * 0.25
        self._maybe_reload_rate_locked(self.last)

    def _maybe_reload_rate_locked(self, now: float) -> None:
        if self.rate_file is None or (now - self.last_check) < 5.0:
            return
        self.last_check = now
        try:
            if self.rate_file.is_file():
                txt = self.rate_file.read_text(encoding="utf-8").strip()
                mbps = float(txt)
                if 0.05 <= mbps <= 1000.0:
                    new_rate = mbps * 1_000_000.0
                    if abs(new_rate - self.rate) > 10_000.0:
                        self.rate = new_rate
                        self.capacity = min(max(self.rate * 0.5, 256_000.0), 16.0 * 1024 * 1024)
                        self.tokens = min(self.tokens, self.capacity)
                        print(f"[flact-stream] Live rate limit updated from {self.rate_file}: {mbps:.2f} MB/s", flush=True)
        except Exception:
            pass

    def consume(self, nbytes: int) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                self._maybe_reload_rate_locked(now)
                elapsed = max(0.0, now - self.last)
                self.last = now
                self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
                if self.tokens >= nbytes:
                    self.tokens -= nbytes
                    return
                need = (nbytes - self.tokens) / self.rate
            time.sleep(min(need, 0.25))


def build_pool(max_workers: int):
    import urllib3

    w = max(1, min(max_workers, MAX_ALLOWED_WORKERS))
    return urllib3.PoolManager(
        num_pools=4,
        maxsize=w,
        retries=urllib3.Retry(total=2, backoff_factor=0.5, status_forcelist=[500, 502, 503, 504]),
        timeout=urllib3.Timeout(connect=10.0, read=45.0),
    )


def resolve_file_info(http, base_url: str, filename: str) -> tuple[str, int]:
    """Resolve signed ModelScope CDN URL and exact file size via manual redirect hops + 1-byte Range GET."""
    cur_url = base_url + filename
    for _ in range(8):
        resp = http.request(
            "GET",
            cur_url,
            headers={"Range": "bytes=0-0"},
            redirect=False,
            preload_content=True,
        )
        if resp.status in (301, 302, 303, 307, 308):
            loc = resp.headers.get("Location")
            if not loc:
                raise RuntimeError(f"Redirect without Location for {filename}")
            cur_url = urljoin(cur_url, loc)
            continue
        if resp.status not in (200, 206):
            raise RuntimeError(f"Probe failed for {filename}: HTTP {resp.status}")
        cr = resp.headers.get("Content-Range", "")
        if "/" in cr:
            total_size = int(cr.split("/")[-1].strip())
        else:
            cl = resp.headers.get("Content-Length")
            if cl is not None and resp.status == 200:
                total_size = int(cl)
            else:
                head = http.request("HEAD", cur_url, redirect=True, preload_content=True)
                total_size = int(head.headers["Content-Length"])
        return cur_url, total_size
    raise RuntimeError(f"Too many redirects for {filename}")


def download_small(http, url: str, dest_path: Path, total_size: int) -> None:
    tmp_path = Path(str(dest_path) + ".part")
    resp = http.request("GET", url, redirect=True, preload_content=True)
    if resp.status not in (200, 206):
        raise RuntimeError(f"Small GET failed: HTTP {resp.status}")
    data = resp.data
    if total_size > 0 and len(data) != total_size:
        raise RuntimeError(f"Size mismatch: got {len(data)}, expected {total_size}")
    with open(tmp_path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, dest_path)


def fetch_range_throttled(
    http,
    bucket: TokenBucket,
    base_url: str,
    filename: str,
    url_state: dict[str, Any],
    state_lock: threading.Lock,
    total_size: int,
    start: int,
    end: int,
) -> bytes:
    expected = end - start + 1
    backoff = 2.0
    force_refresh = False

    def get_url(refresh: bool = False) -> str:
        with state_lock:
            age = time.monotonic() - url_state["ts"]
            if refresh or age >= URL_REFRESH_SEC:
                new_url, new_size = resolve_file_info(http, base_url, filename)
                if new_size != total_size:
                    raise RuntimeError(f"{filename} size changed: {new_size} != {total_size}")
                url_state["url"] = new_url
                url_state["ts"] = time.monotonic()
            return url_state["url"]

    while True:
        try:
            cur_url = get_url(force_refresh)
            force_refresh = False
            resp = http.request(
                "GET",
                cur_url,
                headers={"Range": f"bytes={start}-{end}"},
                redirect=True,
                preload_content=False,
            )
            if resp.status in (403, 410):
                resp.release_conn()
                force_refresh = True
                time.sleep(min(backoff, 30.0))
                backoff = min(backoff * 2.0, 30.0)
                continue
            if resp.status not in (200, 206):
                resp.release_conn()
                raise RuntimeError(f"HTTP {resp.status}")
            buf = bytearray()
            try:
                for piece in resp.stream(65536):
                    if not piece:
                        continue
                    bucket.consume(len(piece))
                    buf.extend(piece)
            finally:
                resp.release_conn()
            if len(buf) != expected:
                raise RuntimeError(f"Short range read [{start}..{end}]: {len(buf)} != {expected}")
            return bytes(buf)
        except Exception as exc:
            print(
                f"[flact-stream] {filename} range {start}-{end} retry in {backoff:.0f}s: {exc}",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(backoff)
            backoff = min(backoff * 2.0, 30.0)


def download_shard_stripped_text_only(
    http,
    bucket: TokenBucket,
    base_url: str,
    filename: str,
    dest_path: Path,
    initial_url: str,
    total_size: int,
    max_workers: int,
) -> int:
    """Surgical HTTP Range extractor for mixed text+vision shards (e.g. shard 62).

    Fetches ONLY the safetensors JSON header + byte ranges of non-vision tensors,
    skipping all 347 Vision Tower tensors (1.127 GB saved!) and writing a 100% valid
    stripped `.safetensors` shard readable directly by `ShardedModel::open`.
    """
    state_lock = threading.Lock()
    url_state = {"url": initial_url, "ts": time.monotonic()}

    len_bytes = fetch_range_throttled(http, bucket, base_url, filename, url_state, state_lock, total_size, 0, 7)
    hdr_len = struct.unpack("<Q", len_bytes)[0]
    hdr_raw = fetch_range_throttled(
        http, bucket, base_url, filename, url_state, state_lock, total_size, 8, 8 + hdr_len - 1
    )
    hdr = json.loads(hdr_raw.decode("utf-8"))
    remote_data_base = 8 + hdr_len

    kept: list[tuple[str, dict[str, Any], int, int]] = []
    skipped_vision = 0
    skipped_bytes = 0
    for tname, meta in hdr.items():
        if tname == "__metadata__":
            continue
        s0, s1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        if is_vision_tensor(tname):
            skipped_vision += 1
            skipped_bytes += s1 - s0
            continue
        kept.append((tname, meta, s0, s1))

    kept.sort(key=lambda x: x[2])
    new_hdr: dict[str, Any] = {}
    if "__metadata__" in hdr:
        new_hdr["__metadata__"] = hdr["__metadata__"]

    # Build contiguous local offsets for the stripped safetensors file
    local_cursor = 0
    jobs: list[tuple[int, int, int]] = []  # (remote_start, remote_end, local_data_offset)
    for tname, meta, s0, s1 in kept:
        tlen = s1 - s0
        new_hdr[tname] = {
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "data_offsets": [local_cursor, local_cursor + tlen],
        }
        # Split large kept tensors into 2 MiB chunks for smooth throttled progress
        off = 0
        while off < tlen:
            c = min(CHUNK_SIZE, tlen - off)
            jobs.append((remote_data_base + s0 + off, remote_data_base + s0 + off + c - 1, local_cursor + off))
            off += c
        local_cursor += tlen

    new_hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
    local_data_base = 8 + len(new_hdr_bytes)
    local_total = local_data_base + local_cursor

    print(
        f"[flact-stream] Surgical --skip-vision on {filename}: keeping {len(kept)} text tensors "
        f"({local_total / 1e6:.2f} MB), skipping {skipped_vision} vision tensors "
        f"({skipped_bytes / 1e9:.3f} GB saved!)",
        flush=True,
    )

    tmp_path = Path(str(dest_path) + ".part")
    with open(tmp_path, "wb") as f:
        f.truncate(local_total)
        f.seek(0)
        f.write(struct.pack("<Q", len(new_hdr_bytes)))
        f.write(new_hdr_bytes)

    fd = os.open(tmp_path, os.O_RDWR)
    try:
        workers = max(1, min(max_workers, MAX_ALLOWED_WORKERS))

        def run_job(job: tuple[int, int, int]) -> None:
            r0, r1, l_off = job
            data = fetch_range_throttled(http, bucket, base_url, filename, url_state, state_lock, total_size, r0, r1)
            os.pwrite(fd, data, local_data_base + l_off)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(run_job, j) for j in jobs]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
        os.fsync(fd)
    finally:
        os.close(fd)

    os.replace(tmp_path, dest_path)
    return local_total


def download_shard_chunked(
    http,
    bucket: TokenBucket,
    base_url: str,
    filename: str,
    dest_path: Path,
    initial_url: str,
    total_size: int,
    max_workers: int,
    limit_mbps: float,
) -> None:
    part_path = Path(str(dest_path) + ".part")
    done_path = Path(str(dest_path) + ".done")

    num_chunks = (total_size + CHUNK_SIZE - 1) // CHUNK_SIZE
    chunk_hdr = f"# chunk_size={CHUNK_SIZE}"
    done_set: set[int] = set()
    valid_resume = False
    if part_path.exists() and part_path.stat().st_size == total_size and done_path.exists():
        with open(done_path, "r", encoding="utf-8") as df:
            first = df.readline().strip()
            if first == chunk_hdr or (CHUNK_SIZE == 2 * 1024 * 1024 and first.isdigit()):
                valid_resume = True
                if first.isdigit():
                    idx = int(first)
                    if 0 <= idx < num_chunks:
                        done_set.add(idx)
                for line in df:
                    line = line.strip()
                    if line.isdigit():
                        idx = int(line)
                        if 0 <= idx < num_chunks:
                            done_set.add(idx)
    if not valid_resume:
        with open(part_path, "wb") as pf:
            pf.truncate(total_size)
        with open(done_path, "w", encoding="utf-8") as df:
            df.write(f"{chunk_hdr}\n")

    remaining = [i for i in range(num_chunks) if i not in done_set]
    if not remaining:
        os.replace(part_path, dest_path)
        if done_path.exists():
            done_path.unlink()
        return

    fd = os.open(part_path, os.O_RDWR)
    done_file = open(done_path, "a", encoding="utf-8", buffering=1)
    state_lock = threading.Lock()
    url_state = {"url": initial_url, "ts": time.monotonic()}
    progress = {
        "done_bytes": len(done_set) * CHUNK_SIZE if len(done_set) < num_chunks else total_size,
        "session_bytes": 0,
        "win_bytes": 0,
        "start_ts": time.monotonic(),
        "last_log": time.monotonic(),
    }

    def worker(idx: int) -> None:
        start = idx * CHUNK_SIZE
        end = min(total_size - 1, start + CHUNK_SIZE - 1)
        expected = end - start + 1
        data = fetch_range_throttled(http, bucket, base_url, filename, url_state, state_lock, total_size, start, end)
        os.pwrite(fd, data, start)
        with state_lock:
            done_file.write(f"{idx}\n")
            done_file.flush()
            progress["done_bytes"] = min(total_size, progress["done_bytes"] + expected)
            progress["session_bytes"] += expected
            progress["win_bytes"] += expected
            now = time.monotonic()
            win_dt = now - progress["last_log"]
            if win_dt >= 10.0:
                cur_mbs = progress["win_bytes"] / max(0.1, win_dt) / 1_000_000.0
                progress["win_bytes"] = 0
                progress["last_log"] = now
                dt = max(0.1, now - progress["start_ts"])
                avg_mbs = progress["session_bytes"] / dt / 1_000_000.0
                rem_b = max(0, total_size - progress["done_bytes"])
                eta_min = (rem_b / max(cur_mbs * 1_000_000.0, 1.0)) / 60.0
                pct = 100.0 * progress["done_bytes"] / total_size
                print(
                    f"[flact-stream] {filename}: {progress['done_bytes']/1e6:.1f}/{total_size/1e6:.1f} MB "
                    f"({pct:.1f}%), cur={cur_mbs:.2f} MB/s, avg={avg_mbs:.2f} MB/s, file_ETA={eta_min:.1f}m",
                    flush=True,
                )

    workers = max(1, min(max_workers, MAX_ALLOWED_WORKERS))
    try:
        print(
            f"[flact-stream] Downloading {filename}: {len(done_set)}/{num_chunks} chunks cached, "
            f"{len(remaining)} remaining (cap={limit_mbps:.2f} MB/s, sockets<={workers})",
            flush=True,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(worker, idx) for idx in remaining]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
        os.fsync(fd)
    finally:
        done_file.close()
        os.close(fd)

    if part_path.stat().st_size != total_size:
        raise RuntimeError(f"{filename} final size mismatch")
    os.replace(part_path, dest_path)
    if done_path.exists():
        done_path.unlink()
    print(f"[flact-stream] Downloaded {filename} ({total_size/1e9:.3f} GB)", flush=True)


def ensure_shard_downloaded(
    http,
    bucket: TokenBucket,
    base_url: str,
    model_dir: Path,
    filename: str,
    strip_vision: bool,
    max_workers: int,
    limit_mbps: float,
    min_free_gb: float,
) -> Path:
    dest_path = model_dir / filename
    # If a stripped text-only shard already exists and passes safetensors header validation, reuse it!
    if strip_vision and dest_path.is_file() and dest_path.stat().st_size > 1_000_000:
        try:
            with open(dest_path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
            if any(not is_vision_tensor(k) and k != "__metadata__" for k in hdr):
                print(f"[flact-stream] Reuse cached shard {filename} ({dest_path.stat().st_size/1e9:.3f} GB)", flush=True)
                return dest_path
        except Exception:
            pass

    backoff = 2.0
    while True:
        try:
            url, total_size = resolve_file_info(http, base_url, filename)
            break
        except Exception as exc:
            print(f"[flact-stream] probe {filename} failed ({exc}), retry in {backoff:.0f}s", file=sys.stderr, flush=True)
            time.sleep(backoff)
            backoff = min(backoff * 2.0, 30.0)

    if dest_path.is_file() and dest_path.stat().st_size == total_size:
        print(f"[flact-stream] Skip complete shard {filename} ({total_size/1e9:.3f} GB)", flush=True)
        return dest_path

    # Disk space safety guard before allocating shard!
    free_gb = shutil.disk_usage(model_dir).free / 1e9
    need_gb = (0.2 if strip_vision else total_size / 1e9) + min_free_gb
    if free_gb < need_gb:
        raise RuntimeError(
            f"Insufficient free disk space in {model_dir}: {free_gb:.2f} GB free, "
            f"need >= {need_gb:.2f} GB (shard + {min_free_gb:.1f} GB guard)"
        )

    if strip_vision:
        download_shard_stripped_text_only(
            http, bucket, base_url, filename, dest_path, url, total_size, max_workers
        )
    elif total_size <= SMALL_FILE_THRESHOLD:
        download_small(http, url, dest_path, total_size)
    else:
        download_shard_chunked(
            http, bucket, base_url, filename, dest_path, url, total_size, max_workers, limit_mbps
        )
    return dest_path


# ---------------------------------------------------------------------------
# Dry-Run Report Printer
# ---------------------------------------------------------------------------

def fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    hrs = seconds / 3600.0
    if hrs < 48:
        return f"{hrs:.1f} hr"
    return f"{hrs:.1f} hr ({hrs / 24:.2f} days)"


def print_dry_run_report(plan: ShardGraphPlan, args: argparse.Namespace) -> None:
    tot_comp = (
        plan.total_compiled_bb_bytes
        + plan.total_compiled_base2_bytes
        + plan.total_compiled_lsb1_bytes
        + plan.total_compiled_q4_bytes
    )
    n_moe = sum(1 for st in plan.steps if st.unit.num_experts > 0)
    n_dense = sum(1 for st in plan.steps if st.unit.kind == "DENSE_KDA")
    q4_counts = [len(st.unit.q4_experts) for st in plan.steps if st.unit.num_experts > 0]
    q3_counts = [len(st.unit.q3_experts) for st in plan.steps if st.unit.num_experts > 0]
    avg_q4 = sum(q4_counts) / max(1, len(q4_counts))
    avg_q3 = sum(q3_counts) / max(1, len(q3_counts))

    print("=" * 108)
    print("  FLACT STREAMING COMPILER DRY-RUN: ZhipuAI/GLM-5.3-Flash (62-Shard Exact Topological Plan)")
    print("=" * 108)
    print(f"  Index file           : {args.index}")
    print(f"  Model raw total      : {plan.total_metadata_bytes/1e9:.3f} GB (text={plan.total_text_raw_bytes/1e9:.3f} GB, vision={plan.total_vision_raw_bytes/1e9:.3f} GB)")
    print(f"  Vision tower         : {plan.vision_tensor_count} tensors in {plan.vision_shards} -> {'DROPPED (surgical Range skip!)' if args.skip_vision else 'downloaded (ignored in text compile)'}")
    print(f"  Compilation units    : {len(plan.steps)} total ({n_dense} Dense L0-2, {n_moe} MoE L3-44{'+L45 MTP' if not args.skip_mtp else ''}, 2 Global)")
    print(f"  Coding tiering       : avg {avg_q4:.1f} Q4 + {avg_q3:.1f} Q3 + {288 - avg_q4 - avg_q3:.1f} Base-2b per MoE layer | embed={'Q4' if not args.bf16_embed else 'BF16'}")
    print(f"  Peak raw shard hold  : {plan.peak_raw_shards} shards ({plan.peak_raw_bytes/1e9:.2f} GB / {plan.peak_raw_bytes/1024**3:.2f} GiB) — ZERO shard re-downloads!")
    print(f"  Final compiled size  : {tot_comp/1e9:.2f} GB ({tot_comp/1024**3:.2f} GiB)")
    print(f"    - Backbone (.flact_bb)    : {plan.total_compiled_bb_bytes/1e9:6.3f} GB")
    print(f"    - MoE Base-2b (.flact2)   : {plan.total_compiled_base2_bytes/1e9:6.3f} GB  ({n_moe}L x 288E x 6.03 MiB)")
    print(f"    - MoE Sparse Q3 (LSB-1b)  : {plan.total_compiled_lsb1_bytes/1e9:6.3f} GB  (avg {avg_q3:.1f}E/L x 3.03 MiB)")
    print(f"    - MoE Coding Q4 (.flact4) : {plan.total_compiled_q4_bytes/1e9:6.3f} GB  (avg {avg_q4:.1f}E/L x 12.03 MiB)")
    print(
        f"  Peak disk usage      : {plan.peak_disk_bytes/1e9:.2f} GB ({plan.peak_disk_bytes/1024**3:.2f} GiB) "
        f"at Step {plan.peak_disk_step:02d} ({plan.peak_disk_unit}) — {'OK < 105 GB!' if plan.peak_disk_bytes < 105e9 else 'WARNING >= 105 GB!'}"
    )
    print(f"  Cached raw shards    : {len(plan.cached_shards)} present in {args.model_dir}")
    print(f"  Download volume      : full={plan.total_download_bytes/1e9:.2f} GB | remaining={plan.remaining_download_bytes/1e9:.2f} GB")

    print("\n  --- ESTIMATED DOWNLOAD + COMPILE TIME (CPU compile ~14 min total across 43 MoE + 3 Dense layers) ---")
    rates = [
        (f"Configured cap ({args.max_rate_mbps:.2f} MB/s, <={args.workers} sockets)", args.max_rate_mbps),
        ("Home Wi-Fi gentle (1.50 MB/s)", 1.5),
        ("Home Wi-Fi medium (3.00 MB/s)", 3.0),
        ("Fast fiber (10.00 MB/s)", 10.0),
        ("Cloud / Datacenter (100.00 MB/s)", 100.0),
    ]
    seen_r: set[float] = set()
    compile_sec = n_moe * 18.0 + 90.0
    print(f"  {'Profile':<42s} | {'Full 62-Shard DL':>20s} | {'Remaining DL':>20s} | {'Remaining + Compile':>20s}")
    print(f"  {'-'*42}-+-{'-'*20}-+-{'-'*20}-+-{'-'*20}")
    for label, rate in rates:
        if rate in seen_r and not label.startswith("Configured"):
            continue
        seen_r.add(rate)
        bps = max(rate, 0.05) * 1_000_000.0
        t_full = plan.total_download_bytes / bps
        t_rem = plan.remaining_download_bytes / bps
        print(
            f"  {label:<42s} | {fmt_duration(t_full):>20s} | {fmt_duration(t_rem):>20s} | {fmt_duration(t_rem + compile_sec):>20s}"
        )

    print("\n  --- CODING TIERING PROFILES COMPARISON (All 45L + L45 MTP, Q4 Backbone) ---")
    bb_base = plan.total_compiled_bb_bytes
    base2_all = plan.total_compiled_base2_bytes
    print(f"  {'Preset':<42s} | {'Final GB':>9s} | {'Peak GB':>9s} | {'Coding MoE Cos':>14s}")
    print(f"  {'-'*42}-+-{'-'*9}-+-{'-'*9}-+-{'-'*14}")
    freqs = synthetic_coding_zipf_freqs(288, 0.85)
    kda_bb = compiled_backbone_bytes("MOE_KDA")
    final_norm_bb = compiled_backbone_bytes("GLOBAL_FINAL_NORM")
    for name, q4n, q3n in [
        ("Base-2b Only (0 Q4, 0 Q3, 288 Q2)", 0, 0),
        ("Coding-88GB  (4 Q4 + 13 Q3 + 271 Q2)", 4, 13),
        ("Coding-90GB  (6 Q4 + 20 Q3 + 262 Q2)", 6, 20),
        ("Coding-91GB  (6 Q4 + 24 Q3 + 258 Q2)", 6, 24),
        ("Full Q3      (0 Q4 + 288 Q3)", 0, 288),
    ]:
        per_l_l1 = 288 * LSB1_STRIDE if q3n == 288 else (4096 + q3n * LSB1_STRIDE if q3n > 0 else 0)
        per_l_q4 = 8192 + q4n * Q4_STRIDE if q4n > 0 else 0
        per_l_kda = kda_bb + ROUTER_V2_BYTES + 288 * BASE2_STRIDE + per_l_l1 + per_l_q4
        fin = bb_base + base2_all + n_moe * (per_l_l1 + per_l_q4)
        # Exact peak is max(Step 44 L07 [all except L08,L09,FinalNorm + 3 shards 16.09 GB], Step 46 L09 [all except FinalNorm + 10.80 GB])
        pk_l07 = (fin - 2 * per_l_kda - final_norm_bb) + plan.peak_raw_bytes
        pk_l09 = (fin - final_norm_bb) + (
            plan.shard_raw_bytes.get("model-00060-of-00062.safetensors", 5.36e9)
            + plan.shard_raw_bytes.get("model-00061-of-00062.safetensors", 5.30e9)
            + (
                plan.shard_text_only_bytes.get("model-00062-of-00062.safetensors", 0.134e9)
                if args.skip_vision
                else plan.shard_raw_bytes.get("model-00062-of-00062.safetensors", 1.262e9)
            )
        )
        pk = max(pk_l07, pk_l09)
        exp_cos = (
            sum(freqs[:q4n]) * COS_Q4_35
            + sum(freqs[q4n : q4n + q3n]) * COS_Q3_35
            + sum(freqs[q4n + q3n :]) * COS_Q2_35
        )
        print(f"  {name:<42s} | {fin/1e9:8.2f}G | {pk/1e9:8.2f}G | {exp_cos:14.4f}")

    print("\n  --- EXACT 48-STEP TOPOLOGICAL SHARD SCHEDULE ---")
    print(
        f"  {'St':>2s} | {'Unit':<17s} | {'Kind':<17s} | {'Shards Needed':<13s} | {'+Download':<10s} | "
        f"{'-Delete':<10s} | {'Comp GB':>7s} | {'Raw GB':>6s} | {'Tot GB':>7s}"
    )
    print(
        f"  {'-'*2}-+-{'-'*17}-+-{'-'*17}-+-{'-'*13}-+-{'-'*10}-+-{'-'*10}-+-{'-'*7}-+-{'-'*6}-+-{'-'*7}"
    )
    for st in plan.steps:
        sh_need = ",".join(f"{shard_index(s):02d}" for s in st.unit.shards)
        sh_dl = ",".join(f"{shard_index(s):02d}" for s in st.shards_to_download) or "-"
        sh_del = ",".join(f"{shard_index(s):02d}" for s in st.shards_to_delete) or "-"
        mark = " [SKIP]" if st.skipped_by_resume else (" *PEAK*" if st.step_idx == plan.peak_disk_step else "")
        print(
            f"  {st.step_idx:2d} | {st.unit.unit_id:<17s} | {st.unit.kind:<17s} | {sh_need:<13s} | {sh_dl:<10s} | "
            f"{sh_del:<10s} | {st.cumulative_compiled_bytes/1e9:7.2f} | {st.raw_active_bytes/1e9:6.2f} | "
            f"{st.total_disk_bytes/1e9:7.2f}{mark}"
        )
    print("=" * 108)


# ---------------------------------------------------------------------------
# Streaming Execution Loop
# ---------------------------------------------------------------------------

def invoke_compiler_for_unit(
    compiler_bin: Path,
    model_dir: Path,
    index_path: Path,
    out_dir: Path,
    unit: CompileUnit,
    args: argparse.Namespace,
) -> None:
    cmd = [
        str(compiler_bin),
        "--model-dir",
        str(model_dir),
        "--index",
        str(index_path),
        "--out-dir",
        str(out_dir),
        "--threads",
        str(args.compile_threads),
    ]
    if unit.kind == "GLOBAL_EMBED_HEAD":
        cmd.append("--global-embed-head")
        if args.bf16_embed:
            cmd.append("--bf16-embed")
    elif unit.kind == "GLOBAL_FINAL_NORM":
        cmd.append("--global-final-norm")
    else:
        assert unit.layer_idx is not None
        cmd.extend(["--layer", str(unit.layer_idx)])
        use_auto_prior = (args.coding_hotmap is None) and (not args.full_q3) and (unit.num_experts > 0)
        if use_auto_prior:
            if unit.q4_experts:
                cmd.extend(["--auto-coding-q4", str(len(unit.q4_experts))])
            if unit.q3_experts:
                cmd.extend(["--auto-coding-q3", str(len(unit.q3_experts))])
            elif not unit.q4_experts:
                cmd.append("--lsb1-none")
        else:
            if unit.q4_experts:
                cmd.extend(["--coding-q4", ",".join(str(e) for e in unit.q4_experts)])
            if len(unit.q3_experts) == unit.num_experts and unit.num_experts > 0:
                cmd.append("--lsb1-all")
            elif unit.q3_experts:
                cmd.extend(["--coding-q3", ",".join(str(e) for e in unit.q3_experts)])
            else:
                cmd.append("--lsb1-none")

    print(f"[flact-stream] Compiling {unit.unit_id} ({unit.kind}): {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Compiler failed for {unit.unit_id} with exit code {res.returncode}")

    if not is_unit_complete(out_dir, unit):
        raise RuntimeError(f"Compiler succeeded but expected artifacts missing/invalid for {unit.unit_id}")


def run_streaming_pipeline(plan: ShardGraphPlan, args: argparse.Namespace) -> None:
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    index_path = Path(args.index)
    model_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    compiler_bin = Path(args.compiler_bin)
    if not compiler_bin.is_file():
        raise FileNotFoundError(
            f"Compiler binary not found at {compiler_bin}. Build `flact-compile` first or pass --compiler-bin."
        )

    http = build_pool(args.workers)
    rate_file = Path(args.rate_file) if args.rate_file else None
    bucket = TokenBucket(args.max_rate_mbps * 1_000_000.0, rate_file=rate_file)
    manifest_path = out_dir / "compile_manifest.json"
    manifest: dict[str, Any] = {"completed_units": {}, "deleted_shards": []}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    for st in plan.steps:
        u = st.unit
        if st.skipped_by_resume:
            print(f"[flact-stream] [Step {st.step_idx:02d}] Skip completed {u.unit_id} (--resume)", flush=True)
            continue

        print(
            f"\n[flact-stream] === Step {st.step_idx:02d}/{len(plan.steps)-1}: {u.unit_id} ({u.kind}) "
            f"| need={u.shards} | evict_after={st.shards_to_delete} ===",
            flush=True,
        )

        # 1. Download any missing shards required by this unit
        for sh in st.shards_to_download:
            strip_vis = bool(args.skip_vision and plan.shard_has_vision.get(sh, False))
            ensure_shard_downloaded(
                http=http,
                bucket=bucket,
                base_url=args.base_url,
                model_dir=model_dir,
                filename=sh,
                strip_vision=strip_vis,
                max_workers=args.workers,
                limit_mbps=args.max_rate_mbps,
                min_free_gb=args.min_free_gb,
            )

        # Verify all shards for this unit are present before compiling
        for sh in u.shards:
            if not (model_dir / sh).is_file():
                strip_vis = bool(args.skip_vision and plan.shard_has_vision.get(sh, False))
                ensure_shard_downloaded(
                    http=http,
                    bucket=bucket,
                    base_url=args.base_url,
                    model_dir=model_dir,
                    filename=sh,
                    strip_vision=strip_vis,
                    max_workers=args.workers,
                    limit_mbps=args.max_rate_mbps,
                    min_free_gb=args.min_free_gb,
                )

        # 2. Compile this unit (`layer_{l}.flact_bb` + `layer_{l}.flact2` + optional `layer_{l}_coding_q4.flact4`)
        t0 = time.monotonic()
        invoke_compiler_for_unit(compiler_bin, model_dir, index_path, out_dir, u, args)
        dt = time.monotonic() - t0

        out_sizes = {p.name: p.stat().st_size for p, _ in unit_output_paths(out_dir, u)}
        manifest.setdefault("completed_units", {})[u.unit_id] = {
            "kind": u.kind,
            "files": out_sizes,
            "elapsed_sec": round(dt, 2),
        }

        # 3. Safely delete shards whose LAST dependent unit just finished!
        if not args.keep_raw:
            for sh in st.shards_to_delete:
                sh_path = model_dir / sh
                if sh_path.is_file():
                    sz_gb = sh_path.stat().st_size / 1e9
                    sh_path.unlink()
                    manifest.setdefault("deleted_shards", []).append(sh)
                    print(f"[flact-stream] Deleted retired shard {sh} (freed {sz_gb:.2f} GB)", flush=True)

        tmp_m = Path(str(manifest_path) + ".tmp")
        tmp_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(tmp_m, manifest_path)

        if args.cooldown_sec > 0:
            time.sleep(args.cooldown_sec)

    print("\n[flact-stream] ALL UNITS COMPILED CLEANLY! Manifest ->", manifest_path, flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Streaming layer-by-layer compiler & gentle ModelScope downloader for GLM-5.3-Flash."
    )
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="Directory holding raw shards & index.json")
    p.add_argument("--index", default=None, help="Path to model.safetensors.index.json (defaults to <model-dir>/model.safetensors.index.json)")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory for compiled .flact_bb/.flact2/.flact4")
    p.add_argument("--base-url", default=BASE_URL, help="ModelScope resolve base URL")
    p.add_argument("--compiler-bin", default="target/release/flact-compile", help="Path to flact-compile binary")
    p.add_argument("--dry-run", action="store_true", help="Analyze index.json and print exact schedule, footprint & ETAs without downloading/compiling")
    p.add_argument("--max-rate-mbps", type=float, default=float(os.environ.get("FLACT_DL_LIMIT_MBPS", "1.5")), help="Global download cap in MB/s (default: 1.5)")
    p.add_argument("--rate-file", default=None, help="Optional live rate-limit file polled every 5s (write e.g. '15' to adjust MB/s without restarting)")
    p.add_argument("--workers", type=int, default=4, help="Keep-alive HTTP sockets (strictly capped to <= 4)")
    p.add_argument("--chunk-mb", type=int, default=2, help="HTTP Range chunk size in MiB (default: 2; use 16-32 on Ethernet)")
    p.add_argument("--compile-threads", type=int, default=8, help="CPU threads passed to flact-compile")
    p.add_argument("--skip-vision", dest="skip_vision", action="store_true", default=True, help="Drop all 347 Vision Tower tensors (default: True)")
    p.add_argument("--include-vision", dest="skip_vision", action="store_false", help="Download full shard 62 without surgical Range skipping")
    p.add_argument("--skip-mtp", action="store_true", help="Skip Layer 45 MTP (compile only L0..L44)")
    p.add_argument("--bf16-embed", action="store_true", help="Keep embed_tokens.weight in exact BF16 (+0.95 GB) instead of Q4")
    p.add_argument("--resume", action="store_true", help="Skip units whose valid .flact_bb/.flact2/.flact4 artifacts already exist")
    p.add_argument("--keep-raw", action="store_true", help="Do not delete retired raw shards after compilation")
    p.add_argument("--min-free-gb", type=float, default=10.0, help="Abort before downloading if free space falls below this GB margin")
    p.add_argument("--cooldown-sec", type=float, default=0.0, help="Optional thermal cooldown pause between layers")
    p.add_argument("--coding-hotmap", default=None, help="JSON file specifying per-layer Tier-1 Q4 and Tier-2 Q3 coding expert IDs")
    p.add_argument("--target-gb", type=float, default=88.0, help="Target compiled footprint in GB when --coding-hotmap is omitted (default: 88.0)")
    p.add_argument("--q4-per-layer", type=int, default=None, help="Override Tier-1 Q4 experts per MoE layer when --coding-hotmap is omitted")
    p.add_argument("--q3-per-layer", type=int, default=None, help="Override Tier-2 Q3 (LSB-1b) experts per MoE layer when --coding-hotmap is omitted")
    p.add_argument("--full-q3", action="store_true", help="Store LSB-1b for ALL 288 experts (~123 GB total, ignores --target-gb)")
    p.add_argument("--write-hotmap", default=None, help="Write computed Coding-Specialized hotmap JSON to this path and exit")
    args = p.parse_args()
    if args.workers > MAX_ALLOWED_WORKERS:
        print(f"[flact-stream] Clamping --workers {args.workers} -> {MAX_ALLOWED_WORKERS} (Wi-Fi safety cap)", file=sys.stderr)
        args.workers = MAX_ALLOWED_WORKERS
    if args.index is None:
        args.index = str(Path(args.model_dir) / "model.safetensors.index.json")
    return args


def main() -> None:
    global CHUNK_SIZE
    args = parse_args()
    CHUNK_SIZE = max(1, int(args.chunk_mb)) * 1024 * 1024
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    index_path = Path(args.index)

    # In live mode, auto-fetch lightweight metadata files (including index.json) if missing!
    if not index_path.is_file():
        if args.dry_run:
            raise FileNotFoundError(
                f"Index file not found: {index_path}. Pass --index /path/to/model.safetensors.index.json"
            )
        model_dir.mkdir(parents=True, exist_ok=True)
        http = build_pool(args.workers)
        bucket = TokenBucket(args.max_rate_mbps * 1_000_000.0)
        for mf in META_FILES:
            ensure_shard_downloaded(
                http, bucket, args.base_url, model_dir, mf, False, args.workers, args.max_rate_mbps, args.min_free_gb
            )

    hotmap = load_coding_hotmap(Path(args.coding_hotmap)) if args.coding_hotmap else None

    # Compute default per-layer Q4/Q3 counts from `--target-gb` if neither hotmap nor explicit counts given
    n_moe = 42 if args.skip_mtp else 43
    bb_est = (
        compiled_backbone_bytes("GLOBAL_EMBED_HEAD", not args.bf16_embed)
        + compiled_backbone_bytes("GLOBAL_FINAL_NORM", not args.bf16_embed)
        + 3 * compiled_backbone_bytes("DENSE_KDA")
        + 31 * compiled_backbone_bytes("MOE_KDA")
        + 11 * compiled_backbone_bytes("MOE_MLA")
        + (0 if args.skip_mtp else compiled_backbone_bytes("MTP_MLA"))
    )
    base2_est = n_moe * (ROUTER_V2_BYTES + 288 * BASE2_STRIDE)
    extra_mb_per_layer = max(0.0, (args.target_gb * 1e9 - bb_est - base2_est) / max(1, n_moe) / 1e6)
    auto_q4, auto_q3, _ = optimize_layer_tiers_for_budget(extra_mb_per_layer)

    default_q4 = args.q4_per_layer if args.q4_per_layer is not None else auto_q4
    default_q3 = args.q3_per_layer if args.q3_per_layer is not None else auto_q3

    if args.write_hotmap:
        moe_layers = list(range(3, 45)) + ([] if args.skip_mtp else [45])
        hm = generate_default_hotmap(moe_layers, default_q4, default_q3, f"coding-{args.target_gb:.0f}gb")
        out_hm = Path(args.write_hotmap)
        out_hm.parent.mkdir(parents=True, exist_ok=True)
        out_hm.write_text(json.dumps(hm, indent=2), encoding="utf-8")
        print(
            f"[flact-stream] Wrote coding hotmap ({default_q4} Q4 + {default_q3} Q3 per layer across {len(moe_layers)} MoE layers) -> {out_hm}"
        )
        return

    plan = build_streaming_plan(
        index_path=index_path,
        model_dir=model_dir,
        out_dir=out_dir,
        skip_vision=args.skip_vision,
        skip_mtp=args.skip_mtp,
        quantize_embed_q4=not args.bf16_embed,
        resume=args.resume,
        hotmap=hotmap,
        default_q4=default_q4,
        default_q3=default_q3,
        full_q3=args.full_q3,
    )

    if args.dry_run:
        print_dry_run_report(plan, args)
        return

    print_dry_run_report(plan, args)
    run_streaming_pipeline(plan, args)


if __name__ == "__main__":
    main()
