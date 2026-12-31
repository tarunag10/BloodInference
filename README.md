# BloodInference

Native Blood JSON CLI that plans bounded inference request admission in input order from supplied prompt and output token budgets. It does **not** perform inference, call a model, or join a network: it validates a request, computes each item's token cost, greedily admits items while the running budget allows, and reports what was admitted, deferred, or rejected.

- Status: **complete, v1.0.0**
- Toolchain: Blood `0.0.28` (pinned)
- Entry point: `blood_inference.main` (stdin JSON -> stdout JSON)

## Capabilities

- Deterministic greedy admission in input order: an item is admitted while `used + cost <= budget`, otherwise deferred. Later smaller items can still be admitted after an earlier item is deferred.
- Cost model: `cost = prompt_tokens + output_tokens` for each item.
- Per-item cost validation: items with zero cost, tokens above the documented bound (`1_000_000_000` per field), or a cost that overflows the safe sum are reported in `rejected_ids` instead of being admitted or deferred.
- Budget accounting: `requested_tokens` (sum of valid item costs), `deferred_tokens` (cost of deferred items), `remaining_budget`, `utilization_pct` (nearest integer percent of the budget used, `0` when the budget is `0`), and `min_cost` (smallest valid item cost).
- Strict request validation: at most `4096` items, unique non-blank ids, budget bounded by `1_000_000_000_000`, and a `1 MiB` encoded input cap.
- Stable error contract: `ok=false` responses carry one of `item limit`, `invalid or duplicate request`, `budget out of range`, or `input too large`.
- Native benchmarks (`blood bench`) and a held-out evaluation suite (`evals/`).

## JSON contract

Input (`Request`):

```json
{
  "budget": 10,
  "items": [
    { "id": "a", "prompt_tokens": 3, "output_tokens": 4 },
    { "id": "b", "prompt_tokens": 4, "output_tokens": 4 }
  ]
}
```

Output (`Response`):

```json
{
  "ok": true,
  "error": "",
  "admitted": ["a"],
  "deferred": ["b"],
  "used": 7,
  "admitted_count": 1,
  "deferred_count": 1,
  "deferred_tokens": 8,
  "requested_tokens": 15,
  "remaining_budget": 3,
  "utilization_pct": 70,
  "rejected_ids": [],
  "min_cost": 7
}
```

Field notes:

- `admitted` / `deferred` / `rejected_ids` preserve input order and contain item ids.
- `rejected_ids` lists items whose cost is invalid (zero cost, token above bound, or overflowing sum). Rejected items appear in neither `admitted` nor `deferred` and are excluded from `requested_tokens`.
- On any `ok=false` response every list is empty and every numeric field is `0`.
- Exit codes: `0` success (including `ok=false` domain responses), `1` I/O failure, `2` malformed JSON or unreadable input.

## Limits

| Limit | Value |
| --- | --- |
| Items per request | `4096` |
| Token bound per field (`prompt_tokens`, `output_tokens`) | `1_000_000_000` |
| Cost bound per item (`prompt_tokens + output_tokens`) | `2_000_000_000` |
| Budget bound | `1_000_000_000_000` |
| Encoded input bytes | `1_048_576` (1 MiB) |

## Commands

```bash
blood pkg lock
blood pkg fetch
blood check
blood lint
blood test
blood test --engine native
blood build blood_inference.main -o app
python3 tests/integration.py
blood bench
python3 evals/run.py

cd desktop && blood pkg lock && blood check && blood lint && blood test
```

Try it directly:

```bash
echo '{"budget":10,"items":[{"id":"a","prompt_tokens":3,"output_tokens":4},{"id":"b","prompt_tokens":4,"output_tokens":4}]}' | ./app
```

## Desktop app

`desktop/` contains a native Blood UI (`inference_desktop`) that embeds a mirror of the domain kernel (`desktop/kernel.blood`, checked against `workflow.blood` in CI). It has a header, description, editable JSON input, **Analyze**, **Load sample**, and **Clear** buttons, and a summary panel showing admitted, deferred, used tokens, remaining budget, utilization percent, requested tokens, rejected count, minimum cost, and a status line.

## Evaluation and benchmarks

- `evals/` holds 16 held-out cases (`evals/cases.json`), the native evaluator (`evals/eval.blood`, entry `blood_inference.eval_app.main`), and `evals/run.py` which builds the evaluator and exits non-zero unless `pass_rate_bps >= 9000`.
- `blood bench` runs `bench_workflow` (JSON decode/encode path) and `bench_admission` (4096-item admission plan).

## Architecture

`workflow.blood` holds the pure domain (`Item`, `Request`, `Response`, `plan`, `process_json`) and benchmarks. `main.blood` is a thin stdio shell mapping failures to exit codes. `desktop/kernel.blood` is the same domain namespace-renamed for the UI package; `desktop/main.blood` contains the app state machine. See `docs/ARCHITECTURE.md` for details.

## Honest limitations

- Admission is strictly greedy in input order; it does not optimize for maximum admitted items or prioritize by value.
- All costs and budgets are unsigned 64-bit integers in token units; there is no fractional cost, latency, or priority modeling.
- `min_cost` covers valid (non-rejected) items whether admitted or deferred.
- The CLI processes one request per invocation and does not persist state, history, or configuration.
- The desktop app mirrors the domain kernel by copy (enforced by a CI equality check) rather than sharing a package.
- The UI is verified headlessly through the `ui.Scene`/`FakeShell` test harness; interactive rendering is not covered by automated tests.
