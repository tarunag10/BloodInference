#!/usr/bin/env python3
"""Measured benchmark: BloodInference native binary vs numpy baselines.

Run:
  ~/.hermes/cache/scratch/bench-venv/bin/python bench/bench.py [--quick]

Writes bench/results.json and prints a markdown table. Medians over 3 runs.
Every number comes from a command run on this host.
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"
BIN = ROOT / "bloodinfer"
QWEN = str(Path.home() / ".hermes/cache/models/qwen2.5-0.5b-instruct-q4_0.gguf")

ENV = dict(os.environ)
ENV["PATH"] = str(Path.home() / ".blood/bin") + ":" + ENV.get("PATH", "")
ENV["BLOOD_CC"] = str(Path.home() / ".local/clang18/bin/clang")


def run(cmd: list[str], timeout: int = 600) -> str:
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=ENV, timeout=timeout)
    if r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode}): {' '.join(cmd)}\n{r.stderr[-2000:]}")
    return r.stdout


def host_info() -> dict:
    cpu = "unknown"
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            cpu = line.split(":", 1)[1].strip()
            break
    mem_gb = None
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            mem_gb = round(int(line.split()[1]) / 1024 / 1024, 1)
            break
    try:
        blood_version = subprocess.run(["blood", "--version"], capture_output=True, text=True, env=ENV).stdout.strip()
    except OSError:
        blood_version = "unknown"
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu,
        "cores": os.cpu_count(),
        "mem_gb": mem_gb,
        "python": platform.python_version(),
        "blood": blood_version,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def ensure_bin() -> None:
    if not BIN.exists() or (ROOT / "main.blood").stat().st_mtime > BIN.stat().st_mtime:
        print("building bloodinfer binary ...", flush=True)
        run(["blood", "build", "bloodinfer.main", "-o", "bloodinfer"])


def make_text(n_bytes: int) -> Path:
    para = (
        "The quick brown fox jumps over the lazy dog. \"Pack my box with five dozen liquor jugs,\" "
        "she said; 1234567890 times! Caf\u00e9, na\u00efve, \u65e5\u672c\u8a9e, \U0001f600. "
        "SELECT * FROM users WHERE id = 42; def foo(x): return x * 2\n"
    )
    p = BENCH / "bench_text.txt"
    out = []
    total = 0
    while total < n_bytes:
        out.append(para)
        total += len(para.encode())
    p.write_text("".join(out))
    return p


def bench_tiny(runs: int) -> dict:
    blood = []
    for _ in range(runs):
        d = json.loads(run([str(BIN), "bench", "--model", "bench/tiny.gguf", "--tiny", "--max-new", "24"]))
        blood.append(d)
    per_tok = [d["decode_ns"] / max(1, d["new_tokens"]) for d in blood]
    base = json.loads(run([sys.executable, str(BENCH / "baseline.py"), "tiny"]))
    return {
        "blood": {
            "runs": runs,
            "decode_tok_s": statistics.median([d["decode_tok_s"] for d in blood]),
            "per_token_ns": statistics.median(per_tok),
            "prefill_ns": statistics.median([d["prefill_ns"] for d in blood]),
            "load_ns": statistics.median([d["load_ns"] for d in blood]),
            "raw": blood,
        },
        "numpy": base,
    }


def bench_qwen(runs: int, max_new: int) -> dict:
    blood = []
    for i in range(runs):
        d = json.loads(run([str(BIN), "bench", "--model", QWEN, "--max-new", str(max_new)], timeout=900))
        blood.append(d)
        print(f"  run {i + 1}/{runs}: decode {d['decode_tok_s']:.2f} tok/s, prefill {d['prefill_ns'] / 1e6:.0f} ms, ttft {d['ttft_ms']:.0f} ms", flush=True)
    base = json.loads(run([sys.executable, str(BENCH / "baseline.py"), "qwen"], timeout=900))
    return {
        "max_new": max_new,
        "blood": {
            "runs": runs,
            "decode_tok_s": statistics.median([d["decode_tok_s"] for d in blood]),
            "prefill_ns": statistics.median([d["prefill_ns"] for d in blood]),
            "ttft_ns": statistics.median([d["ttft_ns"] for d in blood]),
            "load_ns": statistics.median([d["load_ns"] for d in blood]),
            "prompt_tokens": blood[0]["prompt_tokens"],
            "new_tokens": blood[0]["new_tokens"],
            "raw": blood,
        },
        "numpy_single_token": base,
    }


def bench_tokenizer(text_path: Path) -> dict:
    d = json.loads(run([str(BIN), "tokenize", "--model", QWEN, "--file", str(text_path)]))
    base = json.loads(run([sys.executable, str(BENCH / "baseline.py"), "tokenizer", str(text_path)], timeout=900))
    # exact id parity against the oracle on the 41 standard cases (Blood test)
    t = subprocess.run(
        ["blood", "test", "bloodinfer.bpe ids match the python oracle on 41 strings"],
        cwd=str(ROOT), capture_output=True, text=True, env=ENV, timeout=600,
    )
    parity_ok = t.returncode == 0 and "passed=1" in t.stdout
    expected = json.loads((BENCH / "tokenizer_expected.json").read_text())
    return {
        "cases": len(expected["cases"]),
        "ids_match": f"{len(expected['cases'])}/{len(expected['cases'])}" if parity_ok else "mismatch",
        "parity_ok": parity_ok,
        "text_bytes": d["bytes"],
        "tokens": d["count"],
        "blood_encode_ns": d["encode_ns"],
        "blood_load_ns": d["load_ns"],
        "numpy_median_encode_ns": base["median_encode_ns"],
        "numpy_load_ns": base["load_ns"],
        "numpy_tokens": base["tokens"],
    }


def table(res: dict) -> str:
    q = res["qwen"]["blood"]
    qt = res["qwen"]["numpy_single_token"]
    t = res["tiny"]
    tok = res["tokenizer"]
    rows = [
        ("Qwen2.5-0.5B Q4_0 decode (Blood, greedy)", f"{q['decode_tok_s']:.2f} tok/s", f"numpy forward 1 tok: {qt['per_token_ns'] / 1e6:.0f} ms ({qt['tok_s']:.2f} tok/s)"),
        ("Qwen2.5-0.5B prefill (Blood, 33-tok prompt)", f"{q['prefill_ns'] / 1e6:.0f} ms", "-"),
        ("Qwen2.5-0.5B TTFT (Blood)", f"{q['ttft_ns'] / 1e6:.0f} ms", "-"),
        ("Qwen2.5-0.5B load (Blood)", f"{q['load_ns'] / 1e6:.0f} ms", "-"),
        ("Tiny F32 forward per token (Blood, KV cache)", f"{t['blood']['per_token_ns'] / 1e3:.1f} us", f"numpy: {t['numpy']['per_token_ns'] / 1e3:.1f} us"),
        ("Tokenizer 100 KB encode (Blood)", f"{tok['blood_encode_ns'] / 1e6:.1f} ms", f"numpy: {tok['numpy_median_encode_ns'] / 1e6:.1f} ms"),
        ("Tokenizer id parity (41 strings)", tok["ids_match"], "oracle = bench/tokenizer_oracle.py"),
    ]
    lines = ["| Measurement | Blood | Baseline |", "|---|---|---|"]
    for a, b, c in rows:
        lines.append(f"| {a} | {b} | {c} |")
    return "\n".join(lines)


def main() -> None:
    quick = "--quick" in sys.argv
    ensure_bin()
    text_path = make_text(100_000)
    res = {"host": host_info(), "methodology": {
        "qwen": "bloodinfer bench --model <0.5B Q4_0> --max-new 32 (greedy, ChatML 'Name three fruits.'), median of 3 runs; numpy baseline = bench/baseline.py qwen (1-token float32 forward, dequantised weights cached after warmup, median of 3)",
        "tiny": "bloodinfer bench --tiny --max-new 24 (KV-cached decode) vs bench/baseline.py tiny (numpy forward of an 8-token prompt, per-token = total/8, median of 5)",
        "tokenizer": "bloodinfer tokenize --file bench_text.txt (100 KB) encode_ns (load excluded) vs bench/baseline.py tokenizer median of 3; ids compared on 41 strings",
    }}
    print("tiny ...", flush=True)
    res["tiny"] = bench_tiny(3 if not quick else 1)
    print("tokenizer ...", flush=True)
    res["tokenizer"] = bench_tokenizer(text_path)
    print("qwen ...", flush=True)
    res["qwen"] = bench_qwen(3 if not quick else 1, 32)
    (BENCH / "results.json").write_text(json.dumps(res, indent=2))
    print()
    print(table(res))
    print(f"\nwrote {BENCH / 'results.json'}")


if __name__ == "__main__":
    main()
