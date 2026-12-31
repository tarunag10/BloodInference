# Changelog

## Unreleased

- Vectorise Q4_0, Q8_0 and F32 projections with ordered accumulation and parallel rows.
- Reuse scratch space and skip intermediate prompt vocabulary projections.
- Add generation with a read-only mapping, incremental HTTP chat and opt-in prefix reuse.
- Count actual post-prompt forwards and add the fixed-ID CPU comparison under `bench/cpu`.

## 2.0.0

- Rebuilt as a real local LLM inference engine in Blood 0.0.28: GGUF loader via `pkg/gguf`
  (`inspect_strict`, typed tensor views, shape validation), GPT-2 byte-level BPE tokenizer with a
  Python oracle (41/41 exact ids), qwen2 forward pass (RMSNorm, NeoX RoPE, GQA attention with KV
  cache, SwiGLU, Q4_0/Q8_0/F32 dequantising matvec), sampler, ChatML chat loop, CLI
  (info/tokenize/gen/bench/serve), HTTP API with SSE-formatted chat and dark chat UI, tests, and a
  measured benchmark. Verified on Qwen2.5-0.5B-Instruct Q4_0.
- `workflow.blood`, `desktop/`, `evals/`, `tests/` from the admission-planner demo were removed.
