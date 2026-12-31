"""Single-token Qwen2 reference with persistent float32 weights and KV."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tiny_oracle import Model


class Cached(Model):
    def __init__(self, path):
        super().__init__(path)
        shape = (self.n_layer, 2048, self.n_head_kv, self.head_dim)
        self.k = np.empty(shape, np.float32)
        self.v = np.empty_like(self.k)
        self.freq = self.rope_base ** (-2 * np.arange(self.head_dim // 2) / self.head_dim)
        self.group = self.n_head // self.n_head_kv

    def step(self, token, pos):
        x = self.w("token_embd.weight")[token]
        c = np.cos(pos * self.freq).astype(np.float32)
        s = np.sin(pos * self.freq).astype(np.float32)
        hd = self.head_dim

        def rope(t):
            a, b = t[:, :hd//2], t[:, hd//2:]
            return np.concatenate((a*c - b*s, a*s + b*c), axis=1)

        for i in range(self.n_layer):
            prefix = f"blk.{i}."
            h = self.rmsnorm(x, self.w(prefix+"attn_norm.weight")[0])

            def proj(which):
                base = prefix + "attn_" + which
                y = self.w(base+".weight") @ h
                if base+".bias" in self.tensors:
                    y += self.f32(base+".bias")
                return y.reshape(-1, hd)

            q = rope(proj("q")).reshape(self.n_head_kv, self.group, hd)
            self.k[i, pos] = rope(proj("k"))
            self.v[i, pos] = proj("v")
            scores = (q @ self.k[i, :pos+1].transpose(1, 2, 0)) / np.float32(hd**0.5)
            prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
            prob /= prob.sum(axis=-1, keepdims=True)
            att = prob @ self.v[i, :pos+1].transpose(1, 0, 2)
            x = x + self.w(prefix+"attn_output.weight") @ att.ravel()
            h = self.rmsnorm(x, self.w(prefix+"ffn_norm.weight")[0])
            gate = self.w(prefix+"ffn_gate.weight") @ h
            up = self.w(prefix+"ffn_up.weight") @ h
            x = x + self.w(prefix+"ffn_down.weight") @ ((gate / (1 + np.exp(-gate))) * up)
        h = self.rmsnorm(x, self.w("output_norm.weight")[0])
        return self.w("output.weight" if "output.weight" in self.tensors else "token_embd.weight") @ h


def run(m, prompt, trace):
    m.step(prompt[0], 0)
    start = time.perf_counter_ns()
    for i, token in enumerate(prompt):
        logits = m.step(token, i)
    pp = time.perf_counter_ns() - start
    top = [int(logits.argmax())]
    times = []
    for i, token in enumerate(trace, len(prompt)):
        start = time.perf_counter_ns()
        logits = m.step(token, i)
        times.append(time.perf_counter_ns() - start)
        top.append(int(logits.argmax()))
    return dict(prefill_ns=pp, steps_ns=times, top=top, bits=logits.view(np.uint32).tolist(),
                blas=[(b["internal_api"], b["num_threads"]) for b in threadpool_info()])


if __name__ == "__main__":
    print(json.dumps(run(Cached(sys.argv[1]), json.loads(sys.argv[2]), json.loads(sys.argv[3]))))
