#!/usr/bin/env python3
"""Multi-prompt Speed & Intelligence Verification Suite for GLM-5.3-Flash (320B) via flact-run."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

BIN_DEFAULT = str(Path(__file__).resolve().parent.parent / "target/release/flact-run")

EVAL_PROMPTS = [
    {
        "name": "RU_Rust_Factorial",
        "prompt": "Сколько будет 2+2? Напиши короткую функцию на Rust для вычисления факториала.",
        "checks": ["4", "fn ", "factorial"],
    },
    {
        "name": "RU_Rust_RingBuf",
        "prompt": "Напиши на Rust структуру RingBuffer<T> фиксированного размера с методами push и pop без unsafe. Кратко и по делу.",
        "checks": ["struct RingBuffer", "fn push", "fn pop"],
    },
    {
        "name": "RU_Logic_Bulbs",
        "prompt": "В комнате 3 лампочки, а снаружи 3 выключателя. Зайти в комнату можно только один раз. Как определить, какой выключатель к какой лампочке подключён? Ответь коротко.",
        "checks": ["т[её]пл|нагре|горяч", "включ", "выключ"],
    },
    {
        "name": "RU_Python_LRU",
        "prompt": "Напиши на Python быстрый LRU-кэш за O(1) без OrderedDict (на двусвязном списке и dict) и кратко укажи сложность.",
        "checks": ["class ", "def get", "def put", r"O\(1\)"],
    },
    {
        "name": "RU_Systems_LockFree",
        "prompt": "Кратко объясни простыми словами, чем отличается lock-free очередь от мьютекса в многопоточном коде и когда что лучше выбирать.",
        "checks": ["CAS|атомар|atomic|compare", "мьютекс|mutex|блокиров"],
    },
]

STATS_RE = re.compile(
    r"\[Stats\]\s+(\d+)\s+tok\s+in\s+([\d.]+)s\s+=\s+([\d.]+)\s+tok/s\s+\|\s+prefill\s+([\d.]+)\s+ms\s+\|\s+MTP accept=([\d.]+)\s+\|\s+VRAM=([\d.]+)%\s+RAM=([\d.]+)%\s+SSD=([\d.]+)%"
)


def has_repetition_loop(text: str) -> bool:
    """Detect degenerate short-phrase repetition loops."""
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) < 80:
        return False
    # Check if any 12..30-char window repeats >= 5 times consecutively
    for span in (12, 18, 24):
        for i in range(0, max(0, len(clean) - span * 5), 4):
            pat = clean[i : i + span]
            if pat.strip() and clean[i : i + span * 5].count(pat) >= 5:
                return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=BIN_DEFAULT)
    ap.add_argument("--compiled-dir", default="/mnt/flact/glm53_compiled")
    ap.add_argument("--model-dir", default="/mnt/flact/models/GLM-5.3-Flash")
    ap.add_argument("--max-tokens", type=int, default=480)
    ap.add_argument("--max-ctx", type=int, default=2048)
    ap.add_argument("--spec-batch", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--prompts", default="", help="Optional comma-separated prompt indices (e.g. 0,1)")
    ap.add_argument("--show-full", action="store_true", help="Print full visible assistant output for every prompt")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()

    selected = (
        [EVAL_PROMPTS[int(i)] for i in args.prompts.split(",") if i.strip()]
        if args.prompts.strip()
        else EVAL_PROMPTS
    )

    cmd = [
        args.bin,
        "--compiled-dir", args.compiled_dir,
        "--model-dir", args.model_dir,
        "--chat",
        "--max-tokens", str(args.max_tokens),
        "--max-ctx", str(args.max_ctx),
    ]
    if args.spec_batch is not None:
        cmd.extend(["--spec-batch", str(args.spec_batch)])
    if args.temperature is not None:
        cmd.extend(["--temperature", str(args.temperature)])
    if args.effort is not None:
        cmd.extend(["--effort", args.effort])
    cmd.extend(args.extra)
    print("CMD:", " ".join(cmd), flush=True)
    stdin_payload = "\n".join(item["prompt"] for item in selected) + "\n\n"

    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(stdin_payload)
    proc.stdin.close()
    chunks: list[str] = []
    for line in proc.stdout:
        chunks.append(line)
        ls = line.strip()
        if ls.startswith("[FullModel] Ready") or ls.startswith("[Stats]") or ls.startswith("[Profile]"):
            print(f"  .. {ls}", flush=True)
    rc = proc.wait(timeout=900)
    wall = time.monotonic() - t0
    out = "".join(chunks)
    if rc != 0:
        print(out)
        return rc
    # Print header lines before first Assistant>
    first_idx = out.find("Assistant>")
    if first_idx > 0:
        print(out[:first_idx].strip())

    blocks = out.split("Assistant>")[1:]
    tps_list: list[float] = []
    warm_tps: list[float] = []
    passed = 0

    print("\n================ EVAL RESULTS ================")
    for idx, item in enumerate(selected):
        blk = blocks[idx] if idx < len(blocks) else ""
        m = STATS_RE.search(blk)
        answer = blk[: m.start()].strip() if m else blk.strip()
        # Strip reasoning block for quality check if </think> is present
        visible = answer.split("</think>", 1)[1].strip() if "</think>" in answer else answer

        hits = []
        ok = True
        for pat in item["checks"]:
            matched = re.search(pat, visible, re.IGNORECASE) is not None
            hits.append(f"{pat}={'OK' if matched else 'MISS'}")
            if not matched:
                ok = False
        looped = has_repetition_loop(answer)
        if looped:
            ok = False
        if ok:
            passed += 1

        if m:
            toks, sec, tps, prefill, acc, vram, ram, ssd = (
                int(m.group(1)),
                float(m.group(2)),
                float(m.group(3)),
                float(m.group(4)),
                float(m.group(5)),
                float(m.group(6)),
                float(m.group(7)),
                float(m.group(8)),
            )
            tps_list.append(tps)
            if idx >= 1:
                warm_tps.append(tps)
            stat_s = (
                f"{toks} tok | {tps:5.1f} tok/s | prefill={prefill:5.0f}ms | "
                f"MTP={acc:.2f} | V={vram:.0f}% R={ram:.0f}% S={ssd:.0f}%"
            )
        else:
            stat_s = "NO_STATS"

        status = "PASS" if ok else ("LOOP" if looped else "FAIL")
        print(f"[{status:4s}] {item['name']:20s} | {stat_s} | {', '.join(hits)}")
        if args.show_full:
            print("       --- FULL OUTPUT ---")
            for ol in visible.splitlines():
                print(f"       | {ol}")
            print("       -------------------")
        else:
            lim = 260 if ok else 720
            preview = visible.replace("\n", " ")[:lim]
            print(f"       > {preview}")
        for line in blk.splitlines():
            ls = line.strip()
            if ls.startswith("[Profile]") or ls.startswith("[DynCache]"):
                print(f"       {ls}")

    mean_all = sum(tps_list) / len(tps_list) if tps_list else 0.0
    mean_warm = sum(warm_tps) / len(warm_tps) if warm_tps else 0.0
    print("==============================================")
    print(
        f"SUMMARY: passed={passed}/{len(selected)} | "
        f"mean_all={mean_all:.2f} tok/s | mean_warm(turns 2-5)={mean_warm:.2f} tok/s | wall={wall:.1f}s"
    )
    return 0 if passed == len(selected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
