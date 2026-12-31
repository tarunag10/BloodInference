# BloodInference

A local LLM inference engine written in [Blood](https://github.com/anomalyco/blood) 0.0.28: it reads
GGUF files with the zero-copy `pkg/gguf` reader, tokenizes with a GPT-2 byte-level BPE tokenizer
built from the model's own `tokens`/`merges` metadata, and runs a qwen2 transformer forward pass
(token embedding, RMSNorm, NeoX RoPE, causal GQA attention with a KV cache, SwiGLU MLP, final norm,
logits) over Q4_0 / Q8_0 / F32 weights, dequantising inside `matvec`. On top of that it ships
sampling (greedy / temperature / top-k / top-p / repetition penalty), a ChatML chat loop, a CLI, an
HTTP API with an SSE-formatted chat endpoint and a dark browser chat UI, tests, and a measured
benchmark. On this host it generates coherent English from **Qwen2.5-0.5B-Instruct Q4_0** (428 MB)
at **1.31 tok/s** single-threaded, with tiny-model logits matching a numpy oracle to **≤ 1e-4**.

- Status: **working end-to-end; 0.5B generation verified** (see "Status" for the partial items)
- Toolchain: Blood `0.0.28` (pinned), `package.lock` committed
- Entry point: `bloodinfer.main`

## Status

Works (verified on this host):

- **GGUF loader** (`model.blood`): `std.sys.Fs.read_regular_bounded` → `gguf.inspect_strict` → typed
  metadata accessors → tensor lookup by name → typed `TensorRef {off, rows, cols, qtype, row_bytes}`
  views; shape validation against the architecture (`embedding_length`, `head_count`,
  `head_count_kv`, `feed_forward_length`); Qwen2 `attn_{q,k,v}.bias` tensors are loaded when
  present. `info --model` on the 0.5B file reports 24 layers / 896 embd / 14 heads / 2 kv heads /
  4864 ffn / 151936 vocab / 291 tensors.
- **BPE tokenizer** (`bpe.blood`): GPT-2 `bytes_to_unicode` alphabet, merge ranks from
  `tokenizer.ggml.merges`, vocab from `tokenizer.ggml.tokens`, special tokens
  (`<|im_start|>` 151644, `<|im_end|>` 151645, `<|endoftext|>` 151643) as literal single ids;
  sorted-vocab binary search for every lookup. **41/41 strings have exact id equality with
  `bench/tokenizer_oracle.py`** (ASCII, punctuation, contractions, digits, café, 日本語, 中文, emoji,
  em dash, Cyrillic, Korean, code, ChatML) and decode round-trips exactly.
- **Forward pass** (`infer.blood`) with KV cache: **all 4 prompt positions match
  `bench/tiny_oracle.py` within 1e-4** on the deterministic tiny F32 GGUF; KV-cache reuse equals a
  fresh forward to 1e-5; `Qwen2.5-0.5B-Instruct` produces coherent English (see below).
- **Sampling** (`sample.blood`): greedy, temperature, top-k, top-p (nucleus), repetition penalty,
  seeded xorshift64 RNG, eos stopping; deterministic unit tests.
- **Chat** (`chat.blood`): ChatML template (Qwen2.5-Instruct default system prompt when none given),
  incremental `Gen.begin` / `Gen.next` loop, context trimming to `ctx = 2048`, KV-cache reuse across
  generated tokens.
- **CLI** (`main.blood`): `info`, `tokenize` (text or `--file`), `gen`, `bench`, `serve`, `help`.
- **HTTP API + UI** (`server.blood`, `web_ui.blood`): `GET /`, `/api/health`, `/api/models`,
  `/api/stats`; `POST /api/generate` (JSON); `POST /api/chat` (`text/event-stream`). Dark chat UI
  with streaming reader, temperature / max-token controls, tok/s and prompt-debug line, no CDN.
- **Tests**: 20 native tests green (BPE, GGUF loader, tiny-model parity, KV cache, sampler, ChatML,
  server via `http.call`). 10 pure tests pass under `--engine vm` (the other 10 need file I/O).
- **Benchmark**: `bench/bench.py` → `bench/results.json` + table below.

Partial / caveats (stated honestly):

- **SSE is buffered, not chunk-flushed.** `http.App` handlers return one `http.Response`; the handler
  generates all tokens, then returns one `text/event-stream` body (per-token `data:` events + final
  `done` event, `Content-Length` set). The UI parses it with a `ReadableStream` reader and does get
  the `done` event, but bytes arrive in one flush, not token-by-token. True incremental streaming
  needs the lower-level `http.Exchange` `Outcome.Pull`/`Sse` path. A JSON fallback was not needed.
- **Speed:** 1.31 tok/s decode vs **6.91 tok/s** for the numpy float32 single-token baseline
  (`bench/baseline.py qwen`, dequantised weights cached, BLAS matmul). Blood's scalar `matvec`
  dequantises every weight on every token and has no SIMD/threading, so it **loses to numpy on the
  0.5B model** while winning on the tiny model and the tokenizer. See benchmark.
- **Greedy benchmark stops early:** `bench --max-new 32` with `rep_penalty = 1.0` emits 10 tokens
  then `<|im_end|>`; the measured decode throughput is over those 10 tokens (32-token runs with
  `--rep 1.1` in `gen` do not hit eos).
- **Pre-tokenizer is the simplified GPT-2 approximation** (contractions, ` ?\p{L}+`, ` ?\p{N}+`,
  ` ?[^\s\p{L}\p{N}]+`, whitespace with trailing-space attach, non-ASCII treated as letters), mirrored
  exactly in the oracle; it is not Qwen2's exact regex. Ids match the oracle by construction and the
  common English cases match the real Qwen tokenizer, but exotic punctuation/emoji boundaries may
  differ from upstream Qwen.
- **Per-token SSE text** decodes each token alone; a UTF-8 character split across tokens can show a
  replacement char mid-stream. The final `done` event carries `text` decoded from the whole byte
  stream, and the UI replaces the message with it.
- **No mmap:** the whole file is read into a `std.bytes.Bytes` (428 MB for the 0.5B model); load
  takes ~1.1 s warm. Prompt prefill recomputes from position 0 per request (KV cache is per-request,
  not reused across requests).
- **Context trimming** keeps the last `ctx-1` token ids of the prompt, which can cut the system
  message for very long chats.
- **Sampling randomness** is xorshift64, not a cryptographic RNG; `--temp 0` / `--top-k 1` are
  deterministic.

Not done yet:

- True incremental SSE streaming (chunked, per-token flush) — UI works with the buffered body.
- SIMD / blocked / multi-threaded matvec (the measured speed gap vs numpy).
- KV-cache reuse across requests / prompt prefix caching.
- Sampling tests for exact stochastic outcomes beyond determinism, RNG id range and penalty.
- `stop` strings beyond `<|im_end|>`/eos, logprobs, function calling, model download.

## Quickstart

```sh
export PATH="$HOME/.blood/bin:$PATH"
export BLOOD_CC=$HOME/.local/clang18/bin/clang
export MODEL=$HOME/.hermes/cache/models/qwen2.5-0.5b-instruct-q4_0.gguf

blood pkg lock
blood check
blood test                      # 20/20 native tests
blood build bloodinfer.main -o bloodinfer
```

CLI (numbers below are real output on this host):

```sh
$ ./bloodinfer info --model $MODEL
{"engine":"bloodinfer","arch":"qwen2","layers":24,"embd":896,"heads":14,"kv_heads":2,"head_dim":64,"ffn":4864,"vocab":151936,"bos":151643,"eos":151645,"rope_base":1000000.0,"rms_eps":1e-6,"tensors":291,"bytes":428730208,"tokenizer":{"tokens":151936,"merges":151387,"specials":3}}

$ ./bloodinfer tokenize --model $MODEL "Hello, world!"
{"ids":[9707,11,1879,0],"count":4,"bytes":13,"encode_ns":79829934,"load_ns":983665739}

$ ./bloodinfer gen --model $MODEL --prompt "Name three fruits." --max-new 32 --temp 0
Three common fruits include apples, oranges and bananas.
The answer is three apples, oranges and bananas.
Is there anything else you would like to know about these fruits
tokens=32 tok_s=1.233908877738853 decode_ms=25933.84372 prefill_ms=25575.676534 ttft_ms=26315.723698 load_ms=1122.390714
```

The same run with `--json` (truncated ids):

```json
{"text":"Three common fruits include apples, oranges and bananas.\nThe answer is three apples, oranges and bananas.\nIs there anything else you would like to know about these fruits","ids":[19641,4185,25322,2924,40676,11,84038,323,67342,624,...],"tokens":32,"prompt_tokens":33,"tok_s":1.233908877738853,"ms":25933.84372,"load_ms":1122.390714,"prefill_ms":25575.676534,"ttft_ms":26315.723698}
```

Tiny model (deterministic F32, 2 layers, embd 16):

```sh
python3 bench/make_tiny_model.py                    # writes bench/tiny.gguf
$ ./bloodinfer bench --model bench/tiny.gguf --tiny --max-new 16
{"model":"bench/tiny.gguf","arch":"qwen2","layers":2,"embd":16,"vocab":32,"prompt_tokens":3,"new_tokens":16,"load_ns":339059,"prefill_ns":48501,"decode_ns":230317,"ttft_ns":62172,"ttft_ms":0.062172,"decode_tok_s":69469.4}
```

Serve (port 8116; default `--port 8116`, `BLOOD_PORT` also honoured):

```sh
$ ./bloodinfer serve --port 8116 --model $MODEL
bloodinfer: loaded .../qwen2.5-0.5b-instruct-q4_0.gguf in 1088.0 ms (24 layers, 151936 vocab)
bloodinfer: serving http://127.0.0.1:8116  (UI at /, API at /api/*)
```

Open `http://127.0.0.1:8116/` for the chat UI.

## API reference

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/` | – | dark chat UI (`text/html`) |
| GET | `/api/health` | – | `{"ok":true,"model":...,"arch":...,"layers":24,"embd":896,"vocab":151936,"requests":n,"tokens_generated":n}` |
| GET | `/api/models` | – | `{"models":[{"id":...,"arch":"qwen2","layers":24,"embd":896,"vocab":151936,"tokens":151936}]}` |
| GET | `/api/stats` | – | `{"requests":n,"tokens_generated":n,"total_gen_ns":n,"avg_tok_s":x}` |
| POST | `/api/generate` | `{"messages":[{"role":"user","content":"..."}],"max_tokens":64,"temperature":0.0}` | JSON `{"text":...,"tokens":n,"tok_s":x,"ms":x,"prompt_tokens":n,"prefill_ms":x,"ttft_ms":x}` |
| POST | `/api/chat` | same as `/api/generate` | `text/event-stream`: `data: {"token":"...","id":n}\n\n` per token then `data: {"done":true,"tokens":n,"tok_s":x,"ms":x,"prompt_tokens":n,"ctx":2048,"prefill_ms":x,"ttft_ms":x,"text":"..."}\n\n` |

`max_tokens` is clamped to 1..512 (default 64 for `/api/chat`), `temperature` default 0.7 for chat
and 0 for generate; optional `top_k`, `top_p`, `seed`, `repetition_penalty` are accepted. Errors are
`{"code":"...","message":"..."}` with 400 for bad JSON / empty messages / >64 messages, 404 unknown
route, 405 wrong method.

Curl transcript (real server on :8116):

```sh
$ curl -s http://127.0.0.1:8116/api/health
{"ok":true,"model":"qwen2.5-0.5b-instruct-q4_0.gguf","arch":"qwen2","layers":24,"embd":896,"vocab":151936,"requests":0,"tokens_generated":0}

$ curl -s -X POST http://127.0.0.1:8116/api/generate -H 'content-type: application/json' \
    -d '{"messages":[{"role":"user","content":"Name three fruits."}],"max_tokens":8,"temperature":0}'
{"text":"Three common fruits include apples, oranges and","tokens":8,"tok_s":1.584044613057827,"ms":5050.362808,"prompt_tokens":33,"prefill_ms":26871.060577,"ttft_ms":27584.940641}

$ curl -s -X POST http://127.0.0.1:8116/api/chat -H 'content-type: application/json' \
    -d '{"messages":[{"role":"user","content":"Say hello in one word."}],"max_tokens":4,"temperature":0}'
data: {"token":"Hello","id":9707}

data: {"token":"!","id":0}

data: {"done":true,"tokens":2,"tok_s":1.4022847800331115,"ms":1426.243819,"prompt_tokens":35,"ctx":2048,"prefill_ms":25690.146013,"ttft_ms":26392.363894,"text":"Hello!"}
```

```
HTTP/1.1 200 OK
Cache-Control: no-cache
X-Accel-Buffering: no
Content-Type: text/event-stream
Content-Length: 234
```

## Architecture

```
                      bloodinfer (one native binary, package blood_inference)
┌────────────────────────────────────────────────────────────────────────────────┐
│ main.blood   CLI: info | tokenize | gen | bench | serve | help                 │
│   │ reads model path/flags, formats JSON, times load/prefill/decode            │
├────────────────────────────────────────────────────────────────────────────────┤
│ chat.blood   ChatML template + Gen (begin prefill / next sample+step loop)     │
│ sample.blood greedy | temperature | top-k | top-p | repetition penalty | RNG   │
├────────────────────────────────────────────────────────────────────────────────┤
│ infer.blood  Session: f32 activations, KV cache, RoPE tables, GQA attention    │
│   matvec(Q4_0 18B/32, Q8_0 34B/32, F32) → dequantise on the fly                │
│   dequant_row (embedding/norms/bias), rmsnorm, apply_rope, SwiGLU              │
├────────────────────────────────────────────────────────────────────────────────┤
│ model.blood  Model: Bytes buffer + gguf.Info + TensorRef/Layer views + checks  │
│ bpe.blood    Tokenizer: sorted vocab binary search, merge table, pre-tokenizer │
├────────────────────────────────────────────────────────────────────────────────┤
│ pkg/gguf     inspect_strict, KvIter, find_tensor, block_layout, tensor spans   │
│ std.bytes / std.f32 / std.f16 / std.text / std.sync / std.perf                 │
└────────────────────────────────────────────────────────────────────────────────┘
          │ server.blood: http.App layer over Shared<Mutex<ServerState>>         │
          ▼                                                                       ▼
   POST /api/chat (SSE body)   POST /api/generate   GET /api/{health,models,stats}
          │
          ▼
   web_ui.blood: inline dark chat UI (fetch ReadableStream + SSE parser, no CDN)
```

The engine modules (`bpe.blood`, `model.blood`, `infer.blood`, `sample.blood`, `chat.blood`) are
effect-free except `load` (`std.sys.Fs`); the CLI and HTTP layer own the effects.
`docs/ARCHITECTURE.md` has the full design (GGUF layout, dequant formulas, RoPE/GQA math, tokenizer
pipeline, server state, performance notes, limitations).

## Tests

```
$ blood test
ok listed=0 picked=20 executed=20 passed=20 failed=0 skipped=0 refused=0

$ blood test --engine vm
listed=0 picked=20 executed=10 passed=10 failed=0 skipped=0 refused=10   # 10 need file I/O / host effects

$ blood check
ok: check

$ blood lint
42 warnings (advisory, exit 1)
```

Coverage: `bpe.blood` (byte table round-trip, tiny-vocab merge/decode, empty string),
`model.blood` (loader metadata/shape validation on the tiny GGUF), `parity_tests.blood` (all 4
tiny-model positions ≤ 1e-4 vs numpy oracle; KV-cache reuse equals fresh forward),
`tokenizer_tests.blood` (41/41 ids vs Python oracle on the 0.5B model; specials/empty/unicode),
`sample.blood` (greedy, top-k 1, seeded reproducibility, repetition penalty, RNG range),
`chat.blood` (ChatML exact strings), `server_tests.blood` (UI, health/models/stats, generate,
SSE chat, 400s, 404/405) using `provide { App(...) } { http.call(...) }` with the tiny model.

## Benchmark

Measured on this host: **AMD EPYC Processor (with IBPB), 8 cores, 23.5 GB RAM**, Linux
6.8.0-163-generic x86_64, Python 3.14.9 (numpy 2.6.0), Blood 0.0.28, single-threaded. Reproduce with
`~/.hermes/cache/scratch/bench-venv/bin/python bench/bench.py` (medians over 3 runs; raw runs and
methodology in `bench/results.json`).

| Measurement | Blood | Baseline |
|---|---|---|
| Qwen2.5-0.5B Q4_0 decode (greedy, 33-tok prompt, 10 new tokens) | **1.31 tok/s** | numpy 1-token forward: 145 ms (6.91 tok/s) |
| Qwen2.5-0.5B prefill (33-token ChatML prompt) | 25230 ms | – |
| Qwen2.5-0.5B TTFT | 26051 ms | – |
| Qwen2.5-0.5B load (warm page cache) | 1088 ms | – |
| Tiny F32 forward per token (Blood KV-cached decode) | 17.7 µs | 229.1 µs (numpy 8-token forward / 8) |
| Tokenizer 100 KB encode (33 670 tokens) | 116.7 ms | 224.2 ms (Python oracle, load excluded) |
| Tokenizer ids match on 41 strings | 41/41 | oracle = `bench/tokenizer_oracle.py` |

Where Blood loses: on the real model per-token math numpy's cached-weight BLAS matmul is **5.3x
faster** than Blood's scalar dequantising `matvec` (145 ms vs ~765 ms/token); prefill is worse still
because the 33 prompt tokens are processed one at a time (~25 s). Blood wins on tiny-model per-token
(13x faster than numpy's Python/einsum overhead) and on tokenizer encode (1.9x faster). The 100 KB
tokenizer encode is dominated by binary searches per merge in `bpe_piece`.
Both sides run the same algorithms; the numpy baseline dequantises the Q4_0/Q8_0 weights once per
process (cached in memory) while Blood dequantises inside every `matvec` (no extra 428 MB copy).

## Roadmap

- Chunked SSE via `http.Exchange` `Outcome.Pull`/`Sse` (per-token flush) and abort handling.
- Faster matvec: 4-row blocking, unrolled Q4_0/Q8_0 inner loops, `std.simd` f32x8, optional
  multi-threaded rows; target ≥ numpy's 6.9 tok/s.
- KV-cache reuse for shared prompt prefixes across requests; batch prompt prefill.
- Exact Qwen2 pre-tokenizer regex; byte-fallback tokens; incremental UTF-8 SSE decoding.
- More samplers (min-p, typical), seed from Clock for non-reproducible UIs, stop strings.
- Benchmark harness hooking a second model (e.g. a larger quant) and `mmap` loading.
