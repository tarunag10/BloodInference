#!/usr/bin/env python3
"""numpy reference forward pass for a qwen2-style GGUF (F32 tiny model or Q4_0/Q8_0 real model).

Usage:
  python bench/tiny_oracle.py [model.gguf] [--prompt 1,5,9,3] [--json out.json]

Default prompt [1,5,9,3] for the tiny model; prints JSON with logits for every
prompt position: {"prompt":[..],"logits":[[...],...],"next":[argmax,...]}.
The Blood binary must match these logits within 1e-4.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import gguf

F16 = np.float16


def dequant_rows(t, n_rows: int, n_cols: int) -> np.ndarray:
    """Return float32 [n_rows, n_cols] dequantised tensor."""
    typ = t.tensor_type
    data = np.asarray(t.data)
    if typ == gguf.GGMLQuantizationType.F32:
        return data.reshape(n_rows, n_cols).astype(np.float32)
    if typ == gguf.GGMLQuantizationType.Q4_0:
        blocks = data.reshape(n_rows, n_cols // 32, 18)
        d = blocks[:, :, :2].copy().view(F16).reshape(n_rows, -1, 1).astype(np.float32)
        qs = blocks[:, :, 2:]
        lo = (qs & 0x0F).astype(np.int8).astype(np.float32) - 8.0
        hi = ((qs >> 4) & 0x0F).astype(np.int8).astype(np.float32) - 8.0
        out = np.concatenate([lo, hi], axis=2) * d
        return out.reshape(n_rows, n_cols)
    if typ == gguf.GGMLQuantizationType.Q8_0:
        blocks = data.reshape(n_rows, n_cols // 32, 34)
        d = blocks[:, :, :2].copy().view(F16).reshape(n_rows, -1, 1).astype(np.float32)
        qs = blocks[:, :, 2:].view(np.int8).astype(np.float32)
        return (qs * d).reshape(n_rows, n_cols)
    raise SystemExit(f"unsupported tensor type {typ}")


class Model:
    def __init__(self, path: str) -> None:
        r = gguf.GGUFReader(path)
        self.r = r
        arch_raw = r.fields["general.architecture"].parts[r.fields["general.architecture"].data[0]]
        arch = np.asarray(arch_raw).reshape(-1).tobytes().decode() if not isinstance(arch_raw, (bytes, str)) else (
            arch_raw.decode() if isinstance(arch_raw, bytes) else arch_raw)
        self.arch = arch

        def meta_u32(key: str) -> int:
            f = r.fields[f"{arch}.{key}"]
            return int(np.asarray(f.parts[f.data[0]]).reshape(-1)[0])

        def meta_f32(key: str) -> float:
            f = r.fields[f"{arch}.{key}"]
            v = f.parts[f.data[0]]
            return float(v.item() if hasattr(v, "item") else v)

        self.n_layer = meta_u32("block_count")
        self.n_embd = meta_u32("embedding_length")
        self.n_head = meta_u32("attention.head_count")
        self.n_head_kv = meta_u32("attention.head_count_kv")
        self.head_dim = self.n_embd // self.n_head
        self.n_ff = meta_u32("feed_forward_length")
        self.rms_eps = meta_f32("attention.layer_norm_rms_epsilon")
        self.rope_base = meta_f32("rope.freq_base") if f"{arch}.rope.freq_base" in r.fields else 10000.0
        self.tensors = {t.name: t for t in r.tensors}
        self._cache: dict[str, np.ndarray] = {}

    def w(self, name: str) -> np.ndarray:
        if name not in self._cache:
            t = self.tensors[name]
            n_cols = int(t.shape[0])
            n_rows = int(t.shape[1]) if len(t.shape) > 1 else 1
            self._cache[name] = dequant_rows(t, n_rows, n_cols)
        return self._cache[name]

    def f32(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        return np.asarray(t.data, dtype=np.float32).reshape(-1)

    def rmsnorm(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        # x: [n, embd]
        ms = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
        return (x / np.sqrt(ms + self.rms_eps).astype(np.float32)) * w

    def forward(self, ids: list[int]) -> np.ndarray:
        """Return logits [len(ids), vocab] for the whole prompt (causal)."""
        eps = self.rms_eps
        n = len(ids)
        x = self.w("token_embd.weight")[ids].astype(np.float32)  # [n, embd]
        hd = self.head_dim
        cos = np.zeros((n, hd // 2), dtype=np.float32)
        sin = np.zeros((n, hd // 2), dtype=np.float32)
        for p in range(n):
            for i in range(hd // 2):
                th = p * (self.rope_base ** (-2.0 * i / hd))
                cos[p, i] = np.cos(th)
                sin[p, i] = np.sin(th)
        for l in range(self.n_layer):
            pre = f"blk.{l}"
            h = self.rmsnorm(x, self.w(f"{pre}.attn_norm.weight"))
            q = h @ self.w(f"{pre}.attn_q.weight").T + self.f32(f"{pre}.attn_q.bias")
            k = h @ self.w(f"{pre}.attn_k.weight").T + self.f32(f"{pre}.attn_k.bias")
            v = h @ self.w(f"{pre}.attn_v.weight").T + self.f32(f"{pre}.attn_v.bias")
            q = q.reshape(n, self.n_head, hd)
            k = k.reshape(n, self.n_head_kv, hd)
            v = v.reshape(n, self.n_head_kv, hd)
            # NeoX rope half-split
            def rope(t):
                first = t[..., : hd // 2]
                second = t[..., hd // 2 :]
                c = cos[:, None, :]
                s = sin[:, None, :]
                return np.concatenate([first * c - second * s, first * s + second * c], axis=-1)
            q = rope(q)
            k = rope(k)
            # GQA repeat kv
            rep = self.n_head // self.n_head_kv
            kk = np.repeat(k, rep, axis=1)
            vv = np.repeat(v, rep, axis=1)
            attn = np.zeros((n, self.n_head, hd), dtype=np.float32)
            for p in range(n):
                for hh in range(self.n_head):
                    scores = np.array(
                        [np.dot(q[p, hh], kk[j, hh]) / np.sqrt(float(hd)) for j in range(p + 1)],
                        dtype=np.float32,
                    )
                    m = scores.max()
                    e = np.exp(scores - m).astype(np.float32)
                    wgt = e / e.sum()
                    attn[p, hh] = sum(wgt[j] * vv[j, hh] for j in range(p + 1))
            attn = attn.reshape(n, self.n_embd)
            x = x + attn @ self.w(f"{pre}.attn_output.weight").T
            h = self.rmsnorm(x, self.w(f"{pre}.ffn_norm.weight"))
            gate = h @ self.w(f"{pre}.ffn_gate.weight").T
            up = h @ self.w(f"{pre}.ffn_up.weight").T
            silu = gate / (1.0 + np.exp(-gate))
            x = x + (silu * up) @ self.w(f"{pre}.ffn_down.weight").T
        x = self.rmsnorm(x, self.w("output_norm.weight"))
        logits = x @ self.w("output.weight").T
        return logits.astype(np.float32)


def main() -> None:
    args = sys.argv[1:]
    model_path = args[0] if args and not args[0].startswith("--") else "bench/tiny.gguf"
    prompt = [1, 5, 9, 3]
    out_json = None
    i = 0
    while i < len(args):
        if args[i] == "--prompt":
            prompt = [int(v) for v in args[i + 1].split(",")]
            i += 2
        elif args[i] == "--json":
            out_json = Path(args[i + 1])
            i += 2
        elif i == 0:
            i += 1
        else:
            i += 1
    m = Model(model_path)
    logits = m.forward(prompt)
    res = {
        "model": str(model_path),
        "prompt": prompt,
        "logits": [[float(v) for v in row] for row in logits],
        "next": [int(np.argmax(row)) for row in logits],
    }
    if out_json is not None:
        out_json.write_text(json.dumps(res))
        print(f"wrote {out_json}")
    else:
        print(json.dumps(res))


if __name__ == "__main__":
    main()
