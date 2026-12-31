# BloodInference Desktop

Native Blood UI (`inference_desktop`) for planning bounded inference request admission. It embeds a copy of the CLI domain kernel (`kernel.blood`) and never performs inference.

## What it shows

- Header and short description.
- Editable JSON field preloaded with a sample request (one admitted, one deferred).
- Buttons: **Analyze**, **Load sample**, **Clear**.
- Summary panel: admitted count, deferred count, used tokens, remaining budget, utilization percent, requested tokens, rejected count, minimum cost, and a status line (`Ready`, `Sample loaded`, `Plan complete: N admitted, M deferred`, `Invalid JSON`, `Input exceeds 1 MiB`, or a domain error such as `invalid or duplicate request` / `budget out of range`).

## Files

- `main.blood` — `State`, `Summary`, `Msg { Edit, Analyze, LoadSample, Clear }`, `analyze_summary`, `analyze`, `draw`, `on`, `main`, and `bench_desktop_action`.
- `kernel.blood` — the `workflow.blood` domain (namespace renamed to `inference_desktop`). CI verifies it matches `workflow.blood` up to `pub fn bench_workflow`.
- `desktop_tests.blood` — 9 headless tests covering initial state, editing, analysis via a scene activation, malformed input, invalid request, budget cap error, loading the sample, clearing, and exact-fit summaries.

## Commands

```bash
cd desktop
blood pkg lock
blood check
blood lint
blood test
blood test --engine native
blood build inference_desktop.main -o desktop-app
blood bench
```
