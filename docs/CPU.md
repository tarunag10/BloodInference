# CPU inference and verification

Apply against [53793ba](https://github.com/tarunag10/BloodInference/commit/53793ba893ca399ae56749899d674c384e4a6484).
Use a private checkout for experiments. The model must be the exact 428,730,208-byte
Qwen2.5-0.5B-Instruct Q4_0 GGUF from CI. All commands below run from the checkout root.

## Quick test

```bash
export PATH="$HOME/.blood/bin:$PATH"
export BLOOD_CC="$HOME/.local/clang18/bin/clang"  # or an installed clang
export MODEL="$HOME/.hermes/cache/models/qwen2.5-0.5b-instruct-q4_0.gguf"
export BLOODINFER_MODEL="$MODEL" BLOOD_CPU=native BLOOD_THREADS=4 BLOOD_JOBS=2
echo "7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed  $MODEL" | sha256sum -c -
blood pkg fetch
blood check
blood lint
BLOOD_NO_VERDICT_CACHE=1 blood test --engine native --release
blood build bloodinfer.main --release --opt 3 -o bloodinfer
./bloodinfer gen --model "$MODEL" --prompt 'Name three fruits.' --rep 1 --temp 0 --max-new 32 --json
./bloodinfer gen --model "$MODEL" --prompt 'Name three fruits.' --rep 1 --temp 0 --max-new 32 --json --mmap
python3 bench/cpu/http_edges.py ./bloodinfer bench/tiny.gguf
python3 bench/cpu/stream_check.py ./bloodinfer "$MODEL" --qwen
```

Both generation commands should return ten IDs and “Three fruits are apples, oranges, and bananas.”
The first output follows directly from prompt logits. `decode_steps` counts the actual forwards
after prefill, including a forward that predicts EOS. Stopping on a one-token cap has zero
decode steps and reports zero decode throughput. The CLI excludes load and tokenisation from
TTFT. The HTTP test independently measures client elapsed time from sending the request.

## Reproduce the comparison

Use 64-bit Linux with taskset, Git, tar, g++, Python 3.11+ with venv, Blood 0.0.28
and Clang. The project CI pins the compiler archive and model URL and checksum.
The setup downloads dependencies, builds under a unique temporary directory and leaves
the executable, versions, streams, logs and results there. Choose an executable filesystem
with several GiB free for TMPDIR. Reserve several GiB of RAM for NumPy's conversion.
No root privileges, deployment, remote writes, service restarts or system-wide installs.
The two socket tests bind temporary IPv4 loopback ports, then terminate their own children.
It can fully occupy the specified CPUs and use substantial memory bandwidth. Run when idle.

```bash
MODEL="$HOME/.hermes/cache/models/qwen2.5-0.5b-instruct-q4_0.gguf" \
  BLOOD_JOBS=2 BLOOD_THREADS=4 COUNTS="1 4 8" RUNS=3 bash bench/cpu/run.sh
```

For a short run select `COUNTS=1 RUNS=1`. For a longer VPS study try `COUNTS="1 2 4 6 8" RUNS=7`.
The script reads the pinned base commit with `git archive`. Do not use an unrelated shallow checkout.
The built executables target the CPU that compiled them. Rebuild on a different host.

## What each measurement includes

- The previous comparison used Blood generation and NumPy's one-token forward at position zero.
  Preserve `bench/results.json` as historical data. The new runner writes to a separate location.
- Use the same GGUF digest, 2,048-position float32 KV cache, one sequence, batch one,
  33 ChatML prompt IDs and 10 continuation IDs from `bench/cpu/trace.json`. Each engine
  runs one warm-up forward, resets logical position and then consumes the trace. No sampling,
  tokenisation, model loading, printing or prefix reuse is timed in the ten steps.
- Old and new Blood use the same temporary main driver. Only the new prefill skips 32
  unnecessary vocabulary projections. Every timed decode evaluates all logits.
  The benchmark uses the owned loader. Both Blood builds use the same native compiler flags.
- NumPy uses the repository's dequantiser, cached F32 matrices, a new incremental KV loop
  and BLAS with thread counts checked at runtime. Its storage and math differ from
  compressed inference. The llama.cpp b6500 harness uses the CPU library, zero GPU
  layers, F32 KV, no mmap or flash attention and a synchronisation after every step.
  Its quantised kernels can produce different logits. The C++ file is only a benchmark client.
- The Python runner rotates process order, binds to the first N available logical CPUs and
  saves each duration, greedy prediction, final-logit digest, error and run throughput.
  A run rate is 10 divided by the sum of ten step times in seconds. Summaries use
  medians of run rates. Fail on nonfinite results or any Blood bit difference.
  Inspect per-run spread before selecting a worker count. This is a short-context test.
  It does not measure sustained chat throughput or batched prompt ingestion.

## Runtime choices

The Blood kernels load eight float lanes at a time. Q4_0 pairs low and high nibbles
with activations 16 apart. Q8_0 sign-extends the bytes. Scales apply once per block.
Scalar-order additions preserve the reference summation. F32 handles partial vectors.
Weights stay compressed and are unpacked per forward. Avoiding a second full-size F32
model is useful on a shared CPU host, though ordered reductions still limit speed.
Above the 128-row and 256-column thresholds (inclusive), disjoint output chunks
share read-only weights and activations. Small projections and one-worker runs use a
direct loop. Native tests include odd row counts and unaligned tensor offsets.

`gen --mmap` borrows a read-only map until generation exits. Use only an immutable regular
local file. Truncating a live mapping can fault. First-touch costs can shift into prefill.
The regular loader is the default, including for serving. A load-time result alone cannot
establish an end-to-end speed or RSS improvement.

`serve --prefix-cache` is suitable for one trusted local user. The single cache holds
the most recent completed streaming chat for this model. It retains token IDs and key/value
vectors in memory. Timing and the reused count may disclose shared prefixes.
Keep this flag off for shared clients. It never caches the JSON generation endpoint.
A second chat can receive 503 while one is active. The reactor yields between generated IDs.
It still blocks during a forward pass and cannot interrupt a running prefill immediately.
The old in-memory App adapter remains buffered. Test the live socket when evaluating streaming.

## Source references

- [Blood performance guide](https://github.com/anomalyco/blood/blob/v0.0.28/docs/guide/perf.md)
- [Vector operations](https://github.com/anomalyco/blood/blob/v0.0.28/std/simd.blood)
- [Parallel chunk semantics](https://github.com/anomalyco/blood/blob/v0.0.28/std/tasks.blood#L2985-L3050)
- [ReadMap ownership and close](https://github.com/anomalyco/blood/blob/v0.0.28/std/mem/mmap_table.blood#L26-L110)
- [Exchange pull handling](https://github.com/anomalyco/blood/blob/v0.0.28/pkg/http/server/exchange.blood#L811-L860)
- [Pinned llama.cpp API](https://github.com/ggml-org/llama.cpp/blob/a7a98e0fffed794396b3fbad4dcdbbc184963645/include/llama.h)
