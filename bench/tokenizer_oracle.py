#!/usr/bin/env python3
"""Reference GPT-2 byte-level BPE tokenizer for a GGUF vocab (oracle for bpe.blood).

Reads tokenizer.ggml.tokens / tokenizer.ggml.merges from the GGUF metadata with the
python `gguf` package and implements the same pre-tokenization/merge algorithm as
bpe.blood, so token ids can be compared exactly.

Usage:
  python bench/tokenizer_oracle.py [--model PATH] [--json out.json] [--cases file]
Prints one JSON line: {"model":..., "tokens":N, "merges":M, "cases":[{text,ids}]}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gguf

DEFAULT_MODEL = str(Path.home() / ".hermes/cache/models/qwen2.5-0.5b-instruct-q4_0.gguf")

STANDARD_CASES = [
    "Hello, world!",
    "Name three fruits.",
    "The quick brown fox jumps over the lazy dog.",
    "Hello",
    " hello",
    "  multiple   spaces",
    "tabs\tand\nnewlines\r\n",
    "I'm don't we'll they've you're it's",
    "don't",
    "1234567890",
    "3.14159 and 42 apples",
    "special: !@#$%^&*()_+-=[]{}|;:',.<>/?",
    "email@example.com and https://example.com/path?q=1",
    "café naïve résumé",
    "日本語のテキスト",
    "中文测试：你好世界",
    "emoji 😀🎉🚀 test",
    "mixed αβγδε 123 !!!",
    "def foo(x: int) -> str:\n    return f\"{x}\"",
    "SELECT * FROM users WHERE id = 1;",
    "a",
    " ",
    "",
    "\n",
    "  leading and trailing  ",
    "ALL CAPS SENTENCE!",
    "CamelCaseIdentifier",
    "snake_case_identifier",
    "0",
    "1 2 3 4 5 6 7 8 9 0",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
    "The capital of France is Paris, and its population is about 2.1 million.",
    "Write a haiku about autumn leaves.",
    "1 + 1 = 2",
    "Ça va? Très bien, merci.",
    "Привет, мир!",
    "한국어 테스트",
    "tab\there",
    "quote ' and \" double",
    "hyphen-ated word and en—dash",
    "end.",
]


def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


B2U = bytes_to_unicode()
U2B = {v: k for k, v in B2U.items()}


def is_ws(c: str) -> bool:
    return c in " \t\n\r\f\v"


def is_letter(c: str) -> bool:
    return ("a" <= c <= "z") or ("A" <= c <= "Z") or ord(c) >= 128


def is_digit(c: str) -> bool:
    return "0" <= c <= "9"


def other(c: str) -> bool:
    return not is_ws(c) and not is_letter(c) and not is_digit(c)


CONTRACTIONS = ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"]


def pretokenize(text: str) -> list[str]:
    """Simplified GPT-2 pre-tokenizer, byte-for-byte mirrored in bpe.blood."""
    pieces: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        c = text[i]
        # 1. contractions
        if c == "'" and i + 1 < n:
            low = text[i : i + 3].lower()
            matched = ""
            for con in CONTRACTIONS:
                if low.startswith(con) and i + len(con) <= n:
                    matched = con
                    break
            if matched:
                pieces.append(text[i : i + len(matched)])
                i += len(matched)
                continue
        # 2. optional single leading space + content run
        j = i
        if c == " " and i + 1 < n and not is_ws(text[i + 1]):
            j = i + 1
            nc = text[j]
            if is_letter(nc):
                j += 1
                while j < n and is_letter(text[j]):
                    j += 1
                pieces.append(text[i:j])
                i = j
                continue
            if is_digit(nc):
                j += 1
                while j < n and is_digit(text[j]):
                    j += 1
                pieces.append(text[i:j])
                i = j
                continue
            j += 1
            while j < n and other(text[j]):
                j += 1
            pieces.append(text[i:j])
            i = j
            continue
        if is_letter(c):
            j = i + 1
            while j < n and is_letter(text[j]):
                j += 1
            pieces.append(text[i:j])
            i = j
            continue
        if is_digit(c):
            j = i + 1
            while j < n and is_digit(text[j]):
                j += 1
            pieces.append(text[i:j])
            i = j
            continue
        if other(c):
            j = i + 1
            while j < n and other(text[j]):
                j += 1
            pieces.append(text[i:j])
            i = j
            continue
        # whitespace run; leave a trailing space to attach to the next piece
        j = i
        while j < n and is_ws(text[j]):
            j += 1
        if j < n and text[j - 1] == " ":
            j -= 1
        if j == i:
            j = i + 1
        pieces.append(text[i:j])
        i = j
    return pieces


class Tokenizer:
    def __init__(self, tokens: list[str], merges: list[str]) -> None:
        self.tokens = tokens
        self.vocab = {t: i for i, t in enumerate(tokens)}
        self.ranks: dict[tuple[int, int], tuple[int, int]] = {}
        for rank, m in enumerate(merges):
            a, b = m.split(" ", 1) if " " in m else (m, "")
            ia = self.vocab.get(a)
            ib = self.vocab.get(b)
            if ia is None or ib is None:
                continue
            res = self.vocab.get(a + b)
            if res is None:
                continue
            self.ranks[(ia, ib)] = (rank, res)
        self.specials: list[tuple[str, int]] = []
        for s in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
            if s in self.vocab:
                self.specials.append((s, self.vocab[s]))

    def bpe_piece(self, piece: str) -> list[int]:
        ids = [self.vocab[B2U[b]] for b in piece.encode("utf-8")]
        while True:
            best = None
            best_rank = 1 << 60
            best_res = 0
            for k in range(len(ids) - 1):
                r = self.ranks.get((ids[k], ids[k + 1]))
                if r is not None and r[0] < best_rank:
                    best_rank, best_res = r
                    best = (ids[k], ids[k + 1])
            if best is None:
                break
            out: list[int] = []
            k = 0
            while k < len(ids):
                if k + 1 < len(ids) and ids[k] == best[0] and ids[k + 1] == best[1]:
                    out.append(best_res)
                    k += 2
                else:
                    out.append(ids[k])
                    k += 1
            ids = out
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        i = 0
        n = len(text)
        seg_start = 0
        while i < n:
            matched = None
            for s, sid in self.specials:
                if text.startswith(s, i):
                    matched = (s, sid)
                    break
            if matched is not None:
                if i > seg_start:
                    for piece in pretokenize(text[seg_start:i]):
                        out.extend(self.bpe_piece(piece))
                out.append(matched[1])
                i += len(matched[0])
                seg_start = i
                continue
            i += 1
        if seg_start < n:
            for piece in pretokenize(text[seg_start:n]):
                out.extend(self.bpe_piece(piece))
        return out

    def decode(self, ids: list[int]) -> str:
        buf = bytearray()
        for tid in ids:
            if tid >= len(self.tokens):
                continue
            t = self.tokens[tid]
            if t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
                buf.extend(t.encode("utf-8"))
            else:
                for ch in t:
                    if ch in U2B:
                        buf.append(U2B[ch])
        return buf.decode("utf-8", errors="replace")


def load(path: str) -> Tokenizer:
    r = gguf.GGUFReader(path)
    toks_f = r.fields["tokenizer.ggml.tokens"]
    n_tok = len(toks_f.data)
    toks = []
    for i in range(n_tok):
        p = toks_f.parts[toks_f.data[i]]
        toks.append(p if isinstance(p, str) else bytes(p).decode("utf-8", errors="replace"))
    merges_f = r.fields["tokenizer.ggml.merges"]
    merges = []
    for i in range(len(merges_f.data)):
        p = merges_f.parts[merges_f.data[i]]
        merges.append(p if isinstance(p, str) else bytes(p).decode("utf-8", errors="replace"))
    return Tokenizer(toks, merges)


def main() -> None:
    args = sys.argv[1:]
    model = DEFAULT_MODEL
    out_json = None
    i = 0
    while i < len(args):
        if args[i] == "--model":
            model = args[i + 1]
            i += 2
        elif args[i] == "--json":
            out_json = args[i + 1]
            i += 2
        else:
            i += 1
    tok = load(model)
    cases = []
    for s in STANDARD_CASES:
        ids = tok.encode(s)
        dec = tok.decode(ids)
        cases.append({"text": s, "ids": ids, "roundtrip_ok": dec == s})
    res = {"model": model, "tokens": len(tok.tokens), "merges": sum(1 for _ in tok.ranks), "cases": cases}
    if out_json:
        Path(out_json).write_text(json.dumps(res, ensure_ascii=False))
        print(f"wrote {out_json}: {len(cases)} cases, roundtrip {sum(1 for c in cases if c['roundtrip_ok'])}/{len(cases)}")
    else:
        print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
