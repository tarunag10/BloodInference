# BloodInference Architecture

BloodInference is a single-binary LLM inference engine in Blood 0.0.28 (`package blood_inference`,
entry `bloodinfer.main`). File bytes stay in one owned buffer; weight matrices are typed *views* into
that buffer; the tokenizer and forward pass borrow it. The engine modules are pure (only `load`
reads the file); the CLI and `http.App` layer own I/O, time and state.

## Module map

| File | LOC | Role |
|---|---|---|
| `model.blood` | 236 | GGUF load/validate, metadata, tensor views (`TensorRef`, `Layer`), tokenizer construction |
| `bpe.blood` | 507 | GPT-2 byte-level BPE tokenizer: byte table, pre-tokenizer, merge table, encode/decode, tests |
| `infer.blood` | 353 | `Session`: f32 activations, KV cache, dequantising `matvec`, RMSNorm, RoPE, GQA attention, SwiGLU, logits |
| `sample.blood` | 178 | xorshift64 RNG, repetition penalty, temperature, top-k, top-p sampling + tests |
| `chat.blood` | 103 | ChatML template, incremental `Gen` loop + tests |
| `main.blood` | 291 | CLI `info`/`tokenize`/`gen`/`bench`/`serve`/`help`, JSON escaping, timing |
| `server.blood` | 355 | `http.App` layer, routes, request decoding, generation under mutex, SSE body, `serve_cmd` |
| `web_ui.blood` | 169 | inline dark chat UI (`INDEX_HTML`) |
| `parity_tests.blood` | 63 | tiny-model logits ≤ 1e-4 vs numpy oracle; KV-cache parity |
| `tokenizer_tests.blood` | 69 | 41/41 ids vs Python oracle on the 0.5B vocab; specials/unicode |
| `server_tests.blood` | 85 | HTTP tests via `http.call` with the tiny model injected |
| `bench/make_tiny_model.py` | 90 | deterministic tiny F32 qwen2 GGUF (2 layers, embd 16, vocab 32) |
| `bench/tiny_oracle.py` | 183 | numpy forward (F32/Q4_0/Q8_0 dequant) → expected logits JSON |
| `bench/tokenizer_oracle.py` | 310 | Python reference tokenizer from GGUF tokens/merges → expected ids JSON |
| `bench/baseline.py` | 81 | numpy per-token forward timing + tokenizer encode timing |
| `bench/bench.py` | 197 | runs the binary + baselines, median of 3, writes `bench/results.json`, prints table |

## Loader (`model.blood`)

`load(path)`:

1. `std.sys.Fs.read_regular_bounded(path, 3_000_000_000)` → `std.bytes.Bytes` (428 MB for Qwen2.5-0.5B).
2. `gguf.inspect_strict(buf, len)` validates magic/version, every KV, the tensor table, alignment,
   unique names and contiguous offsets. Any non-`Ok` status → `std.Malformed`.
3. Metadata via `gguf.get_u32`/`get_u64`/`get_f32` on `${arch}.block_count`, `embedding_length`,
   `attention.head_count`, `attention.head_count_kv`, `feed_forward_length`,
   `attention.layer_norm_rms_epsilon`, `rope.freq_base`, plus `tokenizer.ggml.{bos,eos}_token_id`.
   Invariants checked: non-zero layers/embd/heads/ffn, `embd % heads == 0`, `heads % kv_heads == 0`.
4. `gguf.find_tensor` + `gguf.block_layout` + `gguf.tensor_data_span` produce `TensorRef { off, rows,
   cols, qtype, row_bytes }` where `dims[0] = cols` (GGML ne0 = input features), `dims[1] = rows`
   (output features), and `row_bytes = cols / layout.elements * layout.bytes`. Every matrix is shape-
   checked against the architecture; `output.weight` falls back to `token_embd.weight` when absent
   (tied embeddings). `attn_{q,k,v}.bias` are optional (`Option<TensorRef>`) because Qwen2 has them
   and the tiny fixture also exercises them.
5. Tokenizer strings: `gguf.get_array_info` + `gguf.read_str_span` stream the 151 936 tokens and
   151 387 merges out of the KV arrays without trusting intermediate counts.

No mmap: one read into `Bytes`. Load time ~1.1 s warm (page cache), ~12 s in the Python gguf oracle
because `gguf` python builds objects per token.

## Tokenizer (`bpe.blood`)

**Byte alphabet.** GPT-2 `bytes_to_unicode`: bytes `!..~`, `¡..¬`, `®..ÿ` map to themselves; the 68
remaining bytes map to code points `256..` in increasing byte order. `b2u_scalar` and `u2b_scalar`
compute this in closed form (no 256-entry table), with a property test over all 256 bytes.

**Data structures.** All owned strings (`Vec<str> tokens`), a byte-sorted index `sorted: Vec<u32>`
(binary search), and `merges: Vec<Merge{key: (a<<32)|b, rank, result}>` sorted by key. Building the
merge table resolves each `"left right"` merge to ids through the vocab at load. Each `find` is a
binary search; merge lookup is a binary search on the pair key.

**Pre-tokenizer.** Simplified GPT-2 regex mirrored byte-for-byte in `bench/tokenizer_oracle.py`:
contractions (`'s 't 're 've 'm 'll 'd`), optional single leading space attached to a letter run,
digit run or punctuation/symbol run, whitespace runs with one trailing space left to attach to the
next piece. Character classes: ASCII space/tab/newline/CR/VT/FF = whitespace; ASCII letters or any
non-ASCII scalar = letter; ASCII digits = digit. Every non-ASCII scalar counts as a letter.

**Encode.** Scan for special literals (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`) first; the
segments between them are pre-tokenized and BPE-merged. Each piece's bytes map through `b2u` into a
byte-level unicode string; every scalar is looked up as a vocab token; then standard BPE: repeatedly
find the adjacent pair with the lowest merge rank, merge all its left-to-right occurrences (result
id from the merge table), until no pair has a rule. Unknown bytes are skipped.

**Decode.** Each token id maps back through the inverse alphabet to raw bytes; specials emit their
literal text; bytes from all tokens are concatenated and converted with
`std.text.from_utf8_lossy` (invalid sequences → U+FFFD). This makes multi-token UTF-8 characters
correct. `decode([id])` for a single token is what the SSE per-token events use.

**Verification.** `bench/tokenizer_expected.json` holds oracle ids for 41 strings; the test
`bpe ids match the python oracle on 41 strings` asserts exact length and element equality for all
41 and exact decode round-trip. On `"Hello, world!"` both produce `[9707, 11, 1879, 0]`, which is the
documented Qwen2.5 segmentation (`Hello`, `,`, `␣world`, `!`).

## Forward pass (`infer.blood`)

All activations are f32. `Session` owns the KV cache (`k[v]`, `v[v]`: `n_layer` × `ctx*kv_dim` f32)
and every scratch buffer (`x, h, q, kcur, vcur, att, o, gate, up, scores, acc, cos_t, sin_t,
logits`), sized once at construction. `Session.step(m, token)` processes position `pos = s.pos`:

1. **RoPE table** for `pos`: for `i < head_dim/2`, `θ = pos · rope_base^(-2i/head_dim)`,
   `(sin, cos)` from `std.f32.sin_cos` (returns `(sin, cos)`).
2. **Embedding:** `dequant_row(embd, token)` into `x`.
3. Per layer `l`:
   - `rmsnorm(x, attn_norm, eps)` → `h`; `rms = sqrt(mean(x²) + eps)`, f32.
   - `q = Wq·h + bq`, `k = Wk·h + bk`, `v = Wv·h + bv` (bias optional, F32).
   - **RoPE (NeoX half-split)** on each head: `(x0, x1) → (x0·c − x1·s, x0·s + x1·c)` for the first
     and second halves of the head.
   - Append `k`, `v` at `pos*kv_dim` in layer `l`'s cache.
   - **GQA attention:** query head `h` uses KV head `h/reps` (`reps = n_head/n_head_kv` = 7 on the
     0.5B). Causal scores over `j = 0..=pos`, `dot / sqrt(head_dim)`, softmax (max-subtracted), then
     weighted sum of cached `v` → `att`.
   - `o = Wo·att`; `x += o`.
   - `rmsnorm(x, ffn_norm, eps)`; `gate = Wgate·h`, `up = Wup·h`, `gate = silu(gate)·up`
     (`silu(g) = g/(1+exp(−g))`); `x += Wdown·gate`.
4. Final `rmsnorm(x, output_norm)`, `logits = Wout·h`, `pos += 1`.

**Dequantisation** happens inside `matvec` per row:
- **Q4_0** (18 B / 32 elems): `d` = f16 LE scale; 16 bytes `qs`; element `j` = `(qs[j] & 0xF) − 8`,
  element `j+16` = `(qs[j] >> 4) − 8`; row = `Σ_blocks d · Σ_{j<16} q_j·x_j`. 896 cols = 28 blocks.
- **Q8_0** (34 B / 32 elems): f16 scale + 32 i8; `Σ d · q_j · x_j`. Used by `output.weight`
  (151 936 × 896 → 136 M MACs per token).
- **F32**: direct load (tiny model, norms, biases).
- `dequant_row` is the same code for one row, used for embedding gather, F32 bias/norm vectors.

On the 0.5B model one token is ~493 M MACs: 24 layers × (q/k/v/o + gate/up/down = ~14.9 M) plus the
output projection 136 M. The scalar loop measures ~0.76 s/token (1.31 tok/s).

**Oracle parity.** `bench/make_tiny_model.py` writes a deterministic (seed 1234) F32 qwen2 GGUF with
2 layers, embd 16, 2 heads, 1 KV head, ffn 32, vocab 32, rms eps 1e-5, rope base 10000, including
q/k/v biases. `bench/tiny_oracle.py` computes numpy f32 logits for prompt `[1,5,9,3]` at every
position. Having the same qwen2 structure (including biases) means the tested code path is the one
the real model uses. `parity_tests.blood` asserts max |Blood − numpy| ≤ 1e-4 at all 4 positions and
that greedy next = 28; the KV-cache test asserts `step`-incremental logits equal a fresh forward
for a 3-token prompt to 1e-5 and after one more token.

## Sampling (`sample.blood`)

`sample(params, logits, recent, rng)` copies logits, applies `rep_penalty` to ids in `recent`
(divide positive / multiply negative), returns `argmax` when `temperature == 0`, otherwise scales by
`1/T`, sorts ids by logit descending (`std.slice.sort_by`), keeps `top_k`, finds the smallest prefix
with cumulative probability ≥ `top_p`, softmaxes and draws `uniform() * total`. `Rng` is xorshift64
with a nonzero seed; `uniform = (next >> 40) / 2^24`. Tie order follows the stable id order.

## Chat loop (`chat.blood`)

`chatml(messages)` builds
`<|im_start|>system\n{DEFAULT_SYSTEM}<|im_end|>\n<|im_start|>{role}\n{content}<|im_end|>\n…<|im_start|>assistant\n`
and prepends the Qwen2.5 default system prompt only when the first message is not a system message.
`Gen.begin` creates a `Session(m, ctx)`, prefills the last `ctx-1` prompt ids (truncating from the
front) and seeds the repetition context with the prompt tail (≤32 ids). `Gen.next` samples from the
current logits, returns `None` at `max_new` or eos, records the id in `recent` and steps the model
with it (KV cache reused for every generated token).

## HTTP server (`server.blood`)

`layer App(move model: Model, move model_id: str): http.App` holds
`Shared<Mutex<ServerState>>` where `ServerState { model, model_id, requests, tokens_generated,
gen_ns }`; the layer is created with `provide { App(move m, move id) }` after `serve_cmd` loads the
model (and prints load time). Routes: ids 0..5 → `/`, `/api/health`, `/api/models`, `/api/stats`,
`POST /api/chat`, `POST /api/generate`. `handle` calls `http.unmatched_response` first (404/405),
then `dispatch`.

Each generation request decodes `ChatRequest` (`messages`, optional `max_tokens`, `temperature`,
`top_k`, `top_p`, `seed`, `repetition_penalty`), takes the mutex, runs `run_chat` (ChatML encode →
`Gen` loop → decode), updates counters and releases. `/api/generate` returns `GenResponse` JSON;
`/api/chat` builds an SSE body: one `data: {"token":...,"id":n}` event per token and a final
`data: {"done":true,"tokens":n,"tok_s":...,"ms":...,"prompt_tokens":...,"ctx":2048,
"prefill_ms":...,"ttft_ms":...,"text":"..."}`, returned as `text/event-stream` with
`Cache-Control: no-cache`, `X-Accel-Buffering: no`. The body is generated before returning, so the
response is one buffered body (Content-Length) rather than chunked streaming; `http.App`'s
`Response` cannot be flushed incrementally. Generation is CPU-bound and single-threaded; the model
mutex serialises requests.

`web_ui.blood` is the entire UI: header, model select, message log, textarea, Send, temperature and
max-token inputs, status and prompt-debug lines. JS POSTs to `/api/chat`, reads the body with a
`ReadableStream` reader, parses `\n\n`-separated `data:` lines, appends tokens, and on `done`
shows tokens / tok/s / ms and replaces the text with the exact final `text`. All text uses
`textContent` (no innerHTML injection); no CDN.

## CLI (`main.blood`)

Manual argv parsing (`std.os.args()`): `flag_value`, `flag_u64`, `flag_f32`, `has_flag`,
`positionals`. `info` prints metadata JSON; `tokenize` prints ids plus `bytes/encode_ns/load_ns`
and accepts `--file`; `gen` builds a ChatML prompt (or `--raw`), runs `Gen`, prints text + tok/s or
`--json`; `bench` prints load/prefill/decode/ttft JSON; `serve` delegates to `serve_cmd`.

## Performance notes and losses

- Reference results: `bench/results.json` (AMD EPYC, 8 cores, 23.5 GB RAM, Blood 0.0.28).
- 0.5B decode 1.31 tok/s vs numpy 6.91 tok/s (145 ms/token). Loss sources: scalar unrolled-by-nothing
  `matvec` with bounds-checked indexing and no SIMD; dequantisation redone on every token (no
  converted f32 weight cache); single thread; 151 936-row output projection dominates.
- Prefill processes prompt tokens one `step` each, so a 33-token prompt costs ~33 × ~0.76 s ≈ 25 s;
  a batched prefill was not implemented.
- Tiny-model decode is 17.7 µs/token vs numpy 229 µs (numpy recomputes 8-token forward per call).
- Tokenizer encode of 100 KB (33 670 tokens) is 116.7 ms vs Python 224.2 ms; merge application is
  O(symbols × merges) with binary-searched pair ranks.
- Per-token scratch buffers `wnorm` / `wfn` / `wout` are reallocated in `step` (2 per layer per
  token) — small but visible; preallocating them in `Session` is an easy win.
- CLI/JSON escaping copies per byte; SSE body building is pre-sized.

## Limitations

See README "Status": buffered SSE, simplified pre-tokenizer, per-token lossy SSE text, whole-file
load (no mmap), per-request KV cache, prompt truncation from the front, xorshift RNG, scalar math.
