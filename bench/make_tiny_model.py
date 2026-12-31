#!/usr/bin/env python3
"""Write a deterministic tiny qwen2-style F32 GGUF for BloodInference parity tests.

Usage: python bench/make_tiny_model.py [out.gguf]
Defaults to bench/tiny.gguf. Fixed seed, fixed shapes (2 layers, embd 16, 2 heads,
1 kv head, ffn 32, vocab 32, rms eps 1e-5, rope base 10000). Also writes the
expected logits for the fixed prompt via tiny_oracle.py when --oracle is passed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

try:
    import gguf
except ImportError as e:  # pragma: no cover
    raise SystemExit("gguf python package required (bench-venv)") from e

VOCAB = 32
EMBD = 16
HEADS = 2
KV_HEADS = 1
HEAD_DIM = EMBD // HEADS
FFN = 32
LAYERS = 2
RMS_EPS = 1e-5
ROPE_BASE = 10000.0
CONTEXT = 64


def build(out_path: Path) -> None:
    rng = np.random.default_rng(1234)

    def w(shape, scale=0.15):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    writer = gguf.GGUFWriter(str(out_path), "qwen2")
    writer.add_name("bloodinfer-tiny")
    writer.add_file_type(gguf.GGMLQuantizationType.F32)
    writer.add_uint32("qwen2.context_length", CONTEXT)
    writer.add_uint32("qwen2.embedding_length", EMBD)
    writer.add_uint32("qwen2.block_count", LAYERS)
    writer.add_uint32("qwen2.feed_forward_length", FFN)
    writer.add_uint32("qwen2.attention.head_count", HEADS)
    writer.add_uint32("qwen2.attention.head_count_kv", KV_HEADS)
    writer.add_float32("qwen2.rope.freq_base", ROPE_BASE)
    writer.add_float32("qwen2.attention.layer_norm_rms_epsilon", RMS_EPS)
    writer.add_uint32("tokenizer.ggml.bos_token_id", 1)
    writer.add_uint32("tokenizer.ggml.eos_token_id", 2)
    # tiny vocab: 32 ASCII-ish tokens (byte-level single chars for a..z, ' ', ., '!', '?', 0)
    toks = [chr(ord('a') + i) for i in range(26)] + [" ", ".", "!", "?", "0", "<|im_start|>"]
    while len(toks) < VOCAB:
        toks.append(f"<t{len(toks)}>")
    writer.add_token_list(toks)
    writer.add_token_types([1] * (VOCAB - 1) + [3])

    writer.add_tensor("token_embd.weight", w((VOCAB, EMBD)))
    writer.add_tensor("output_norm.weight", (1.0 + rng.standard_normal(EMBD) * 0.05).astype(np.float32))
    writer.add_tensor("output.weight", w((VOCAB, EMBD)))
    for l in range(LAYERS):
        p = f"blk.{l}"
        writer.add_tensor(f"{p}.attn_norm.weight", (1.0 + rng.standard_normal(EMBD) * 0.05).astype(np.float32))
        writer.add_tensor(f"{p}.attn_q.weight", w((EMBD, EMBD)))
        writer.add_tensor(f"{p}.attn_q.bias", w((EMBD,), 0.05))
        writer.add_tensor(f"{p}.attn_k.weight", w((KV_HEADS * HEAD_DIM, EMBD)))
        writer.add_tensor(f"{p}.attn_k.bias", w((KV_HEADS * HEAD_DIM,), 0.05))
        writer.add_tensor(f"{p}.attn_v.weight", w((KV_HEADS * HEAD_DIM, EMBD)))
        writer.add_tensor(f"{p}.attn_v.bias", w((KV_HEADS * HEAD_DIM,), 0.05))
        writer.add_tensor(f"{p}.attn_output.weight", w((EMBD, EMBD)))
        writer.add_tensor(f"{p}.ffn_norm.weight", (1.0 + rng.standard_normal(EMBD) * 0.05).astype(np.float32))
        writer.add_tensor(f"{p}.ffn_gate.weight", w((FFN, EMBD)))
        writer.add_tensor(f"{p}.ffn_up.weight", w((FFN, EMBD)))
        writer.add_tensor(f"{p}.ffn_down.weight", w((EMBD, FFN)))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main() -> None:
    here = Path(__file__).resolve().parent
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "tiny.gguf"
    build(out)
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
