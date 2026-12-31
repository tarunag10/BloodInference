# Changelog

All notable changes to BloodInference are documented here. The project follows a simple semantic version: breaking contract changes bump the major version.

## 1.0.0 - 2026-12-31

### Added

- Expanded `Response` with `admitted_count`, `deferred_count`, `deferred_tokens`, `requested_tokens`, `remaining_budget`, `utilization_pct`, `rejected_ids`, and `min_cost`.
- Per-item cost validation: zero-cost items, tokens above `1_000_000_000`, and overflowing token sums are reported in `rejected_ids` and excluded from admission and budget totals.
- Bounded budget validation (`budget <= 1_000_000_000_000`) with the `budget out of range` error.
- Encoded input size guard (`1 MiB`) returning `input too large` as a domain response.
- Expanded desktop app: header, description, editable input, Analyze / Load sample / Clear actions, and a summary panel covering admitted, deferred, used, remaining budget, utilization, requested tokens, rejected count, minimum cost, and status.
- `LoadSample` message variant in the desktop state machine.
- Held-out evaluation suite (`evals/`) with a native evaluator, `evals/run.py`, 16 cases, and scorer unit tests.
- Second benchmark `bench_admission` covering a 4096-item admission plan.
- Documentation: `docs/ARCHITECTURE.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `LICENSE`, `examples/`, `evals/README.md`, `desktop/README.md`.
- CI workflows for native verification and the desktop app.

### Changed

- Package version set to `1.0.0`.
- `workflow_tests.blood` expanded to 19 tests covering admission, limits, rejection, ordering, determinism, and budget math.
- `desktop/desktop_tests.blood` expanded to 9 tests covering initial state, editing, analysis, malformed input, domain errors, budget cap, sample loading, clearing, and exact-fit summaries.
- `tests/cases.json` expanded to 10 integration fixtures using the expanded response shape.

### Preserved

- Existing admission semantics: greedy admission in input order while `used + cost <= budget`, otherwise deferral.
- Existing error strings for the pre-existing validation rules: `item limit` and `invalid or duplicate request`.
- Exit code contract: `0` success, `1` I/O failure, `2` malformed input.

## 0.1.0

- Initial CLI: JSON request in, admission plan out, with `admitted`, `deferred`, and `used` fields.
