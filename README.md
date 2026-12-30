# BloodInference

Experimental native Blood JSON CLI. Plan bounded inference request admission in input order using supplied prompt and output token budgets. Does not perform model inference.

Part of [BloodWorks](https://github.com/tarunag10/BloodWorks); consumes pinned core 0.1.1. Requires Blood 0.0.26 and Clang. Not a completed desktop application.

```sh
blood pkg lock
blood check
blood lint
blood test
blood test --engine native
blood build blood_inference.main -o app
python3 tests/integration.py
blood bench
```

See tests/cases.json for request and response examples. Input is capped at 1 MiB and 4096 items. Malformed input exits 2, domain rejection returns ok=false. Benchmark measures a small sample workflow only.
