# BloodInference Evaluation

Held-out cases for the `blood_inference` domain. The evaluator builds a native binary, runs `process_json` on each case, structurally compares the full `Response` against `expected`, and prints a JSON report:

```json
{ "total": 16, "passed": 16, "failed": 0, "pass_rate_bps": 10000, "failed_ids": [] }
```

The process exits `0` iff `pass_rate_bps >= 9000` (at least 90% of cases), `1` otherwise.

## Files

- `cases.json` — held-out cases: `{ "id": str, "input": "<JSON request string>", "expected": Response }`.
- `eval.blood` — namespace `blood_inference`: `EvalCase`, `EvalReport`, `score_bps`, `threshold_ok`, `responses_equal`, `eval_main`, and `eval_app.main` (the buildable entry).
- `eval_tests.blood` — unit tests for `score_bps`, `threshold_ok`, and `responses_equal`.
- `run.py` — builds `blood_inference.eval_app.main` to `evals/eval_app`, runs it on `evals/cases.json` (or an alternate path argument), asserts threshold and counts, and prints the report line.

## Usage

```bash
python3 evals/run.py
python3 evals/run.py path/to/alternate_cases.json
```

`run.py` uses the local Blood toolchain (`$HOME/.local/clang18/bin`, `$HOME/.blood/bin`, `BLOOD_TOOLCHAIN=local` when a local toolchain directory exists) and runs with the repository root as working directory so `evals/cases.json` resolves.

## Adding cases

Append an entry with a unique `id`, a JSON-encoded request string as `input`, and the exact `Response` object as `expected` (all 13 fields). Keep `cases.json` under 8 MiB (the binary's read bound).
