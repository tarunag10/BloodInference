# BloodInference Architecture

## Overview

BloodInference is a single-request, stdin/stdout JSON service written in Blood. It plans bounded inference request admission: given a token budget and an ordered list of items with prompt and output token counts, it decides which items fit greedily in input order. It performs no inference and makes no network calls.

```
stdin (JSON)
  -> main.blood: Stdio.read_all_bytes -> process_json
      -> workflow.blood: std.json.decode<Request>
      -> workflow.blood: plan(Request) -> Response
      -> workflow.blood: std.json.encode(Response)
  -> stdout (JSON), exit 0
```

Failures during decode or read map to exit `2` (`std.Malformed`, `std.json.Bad`) or `1` (`std.sys.IoError`). Domain validation failures are not process errors: they encode an `ok=false` response and exit `0`.

## Files

| Path | Role |
| --- | --- |
| `package.blood` | Package metadata: name `blood_inference`, version `1.0.0`, entry `blood_inference.main`, caps `Stdio`, `Fs`, `Env`; dependency on `bloodworks` core. |
| `main.blood` | Thin stdio shell: bounded read (`MAX_INPUT_BYTES + 1`), calls `process_json`, maps errors to exit codes. |
| `workflow.blood` | Pure domain: `Item`, `Request`, `Response`, limits, `bad`, `plan`, `process_json`, `bench_workflow`, `bench_admission`. |
| `workflow_tests.blood` | 19 unit tests for admission semantics, validation, limits, determinism, and budget math. |
| `tests/cases.json` | 10 integration fixtures: input objects and exact expected responses. |
| `tests/integration.py` | Builds nothing itself; runs `./app` per fixture, asserts exact JSON equality and exit `2` on malformed JSON. |
| `evals/eval.blood` | Held-out evaluator: `EvalCase`, `EvalReport`, `score_bps`, `threshold_ok`, `responses_equal`, `eval_main`, `eval_app.main`. |
| `evals/eval_tests.blood` | Scorer helper tests. |
| `evals/cases.json` | 16 held-out cases; `input` is a JSON-encoded request string. |
| `evals/run.py` | Builds `blood_inference.eval_app.main` to `evals/eval_app`, runs it on `evals/cases.json`, requires `pass_rate_bps >= 9000`. |
| `desktop/kernel.blood` | Mirror of the `workflow.blood` domain for the UI package (namespace `inference_desktop`). |
| `desktop/main.blood` | App state (`State`, `Summary`, `Msg`), `analyze_summary`, `analyze`, `draw`, `on`, `main`, benchmark. |
| `desktop/desktop_tests.blood` | 9 headless UI/state tests using `ui.Scene`, `FakeShell`, and direct `on` calls. |

## Domain model

`Item { id: str, prompt_tokens: u64, output_tokens: u64 }`

`Request { budget: u64, items: Vec<Item> }`

`Response`:
- `ok: bool`, `error: str`
- `admitted`, `deferred`, `rejected_ids`: id lists preserving input order
- `used`, `admitted_count`, `deferred_count`, `deferred_tokens`, `requested_tokens`, `remaining_budget`, `utilization_pct`, `min_cost`

## Validation and admission order

`plan` executes the following in order:

1. `items.len() > 4096` -> `bad("item limit")`.
2. `budget > 1_000_000_000_000` -> `bad("budget out of range")`.
3. For each item in input order:
   1. Blank (after trim) or duplicate id -> `bad("invalid or duplicate request")` immediately; ids are checked before cost so structural errors always dominate.
   2. Cost validity: `prompt_tokens > 1_000_000_000` or `output_tokens > 1_000_000_000`, or `!bloodworks.fits(prompt_tokens, output_tokens, MAX_COST)` with `MAX_COST = 2_000_000_000`, or `cost == 0` -> item id appended to `rejected_ids`; excluded from totals.
   3. Valid item: `cost = prompt_tokens + output_tokens`; `requested_tokens += cost` (guarded with `fits`); `min_cost` tracks the smallest valid cost.
   4. Admission: if `bloodworks.fits(used, cost, budget)` the item is admitted and `used += cost`; otherwise `deferred_tokens += cost` and the id is deferred.
4. Derived fields: `admitted_count`, `deferred_count`, `remaining_budget = budget - used` (safe since `used <= budget`), `utilization_pct = (used * 100 + budget / 2) / budget` for `budget > 0`, else `0` (nearest integer percent, half up).

Invariants: `used <= budget`; `remaining_budget = budget - used`; `admitted_count = admitted.len()`; `deferred_count = deferred.len()`; `requested_tokens = used + deferred_tokens`; rejected ids never appear in `admitted` or `deferred`; all numeric fields in a `bad` response are zero and all lists empty.

## JSON and size limits

`process_json` rejects encoded inputs longer than `1 MiB` by returning `bad("input too large")` encoded as a normal response. `main.blood` reads at most `MAX_INPUT_BYTES + 1` bytes so oversized stdin still produces that response. Missing or wrongly typed JSON fields fail `std.json.decode<Request>` and map to exit `2`.

## Desktop app

The desktop package (`inference_desktop`) compiles `desktop/kernel.blood` plus `desktop/main.blood`. The kernel is generated from `workflow.blood` up to (not including) `pub fn bench_workflow`, with only the namespace line changed; desktop CI asserts equality. The UI holds an editable JSON field, Analyze / Load sample / Clear buttons, and a summary panel with admitted, deferred, used, remaining budget, utilization, requested tokens, rejected count, minimum cost, and a status line. `analyze_summary` maps oversized input, malformed JSON, domain errors, and successful plans to status strings and summary lines. Tests drive the app headlessly with `ui.Scene`/`FakeShell` and direct `on` calls.

## Evaluation and benchmarks

`evals/eval.blood` decodes `Vec<EvalCase>`, runs `process_json` per case, structurally compares all response fields via `responses_equal`, and reports `{total, passed, failed, pass_rate_bps, failed_ids}`. `pass_rate_bps` is `passed * 10000 / total` rounded half up; the process exits `0` iff `>= 9000`. `blood bench` runs `bench_workflow` (JSON round-trip on a two-item request) and `bench_admission` (a 4096-item plan) without changing domain behavior.
