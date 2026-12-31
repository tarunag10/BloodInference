# Contributing to BloodInference

## Prerequisites

- Blood toolchain `0.0.28` on `PATH` (the pinned version is declared in `package.blood`).
- `clang` for native builds and tests.
- Python 3 for `tests/integration.py` and `evals/run.py`.

## Local workflow

Run from the repository root:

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
```

For the desktop package:

```bash
cd desktop
blood pkg lock
blood check
blood lint
blood test
```

## Rules

- Keep the domain pure in `workflow.blood`. `main.blood` only handles stdio and exit codes.
- Keep `desktop/kernel.blood` byte-identical to the `workflow.blood` prefix before `pub fn bench_workflow`, with only the namespace line changed (`blood_inference` -> `inference_desktop`). CI enforces this.
- Preserve the existing error strings (`item limit`, `invalid or duplicate request`, `budget out of range`, `input too large`) and exit codes (`0`/`1`/`2`).
- Any response contract change requires updating `workflow_tests.blood`, `desktop/desktop_tests.blood`, `desktop/main.blood`, `tests/cases.json`, `evals/cases.json`, `evals/eval.blood`, `README.md`, and `CHANGELOG.md`.
- `blood lint` must report zero findings.
- New behavior must be covered by tests: unit tests in `workflow_tests.blood`, desktop state tests in `desktop/desktop_tests.blood`, integration fixtures in `tests/cases.json`, and held-out cases in `evals/cases.json`.
- Document new limits or validation rules in the README limit table and in `docs/ARCHITECTURE.md`.

## Submitting changes

1. Run every command above and confirm they pass.
2. Update `CHANGELOG.md`.
3. Commit with a descriptive message and open a pull request against `main`.
