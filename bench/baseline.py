#!/usr/bin/env python3
"""Python baselines for BloodInference (same math, numpy float32).

  python bench/baseline.py tiny       -> time per single-token forward on bench/tiny.gguf
  python bench/baseline.py qwen       -> time per single-token forward on the 0.5B Q4_0 model
  python bench/baseline.py tokenizer  -> encode time for 100 KB of text (file path arg)
Prints JSON on stdout.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import tiny_oracle  # noqa: E402
import tokenizer_oracle  # noqa: E402

QWEN = str(Path.home() / ".hermes/cache/models/qwen2.5-0.5b-instruct-q4_0.gguf")
TINY = str(HERE / "tiny.gguf")


def forward_times(path: str, prompt: list[int], runs: int) -> dict:
    m = tiny_oracle.Model(path)
    m.forward(prompt)  # warm (dequantise / cache weights)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        m.forward(prompt)
        ts.append(time.perf_counter_ns() - t0)
    med = statistics.median(ts)
    return {
        "model": path,
        "prompt_len": len(prompt),
        "runs": runs,
        "median_ns": med,
        "per_token_ns": med / len(prompt),
        "tok_s": 1e9 / (med / len(prompt)),
    }


def tokenizer_bench(text_path: str) -> dict:
    text = Path(text_path).read_text()
    t0 = time.perf_counter_ns()
    tok = tokenizer_oracle.load(QWEN)
    load_ns = time.perf_counter_ns() - t0
    ts = []
    ids = []
    for _ in range(3):
        t0 = time.perf_counter_ns()
        ids = tok.encode(text)
        ts.append(time.perf_counter_ns() - t0)
    return {
        "bytes": len(text.encode()),
        "tokens": len(ids),
        "load_ns": load_ns,
        "median_encode_ns": statistics.median(ts),
        "runs": 3,
    }


def main() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else "tiny"
    if what == "tiny":
        # 8-token prompt forward; per-token = total / 8 (numpy reference, no KV cache)
        print(json.dumps(forward_times(TINY, [1, 5, 9, 3, 1, 5, 9, 3], 5)))
    elif what == "qwen":
        # 1-token forward of the 0.5B model (dequantised weights cached after warmup)
        print(json.dumps(forward_times(QWEN, [9707], 3)))
    elif what == "tokenizer":
        print(json.dumps(tokenizer_bench(sys.argv[2])))
    else:
        raise SystemExit(f"unknown baseline {what}")


if __name__ == "__main__":
    main()
