"""Run each engine in a new Linux process on the same CPU set, sequentially."""
import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SHA = "7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("build", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8])
    p.add_argument("--runs", type=int, default=3)
    args = p.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    if args.runs < 1 or any(n < 1 or n > len(cpus) for n in args.threads):
        p.error("check run count and available CPUs")
    with open(args.model, "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if sha != SHA:
        p.error("wrong GGUF for trace")
    trace = json.loads((HERE / "trace.json").read_text())
    cpu = next(x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
               if x.startswith("model name"))
    data = dict(cpu=cpu, system=platform.platform(), affinity=cpus, model_sha256=sha,
                python=platform.python_version(), numpy=np.__version__, **trace,
                context=2048, kv="f32", batch=1, warmup=1, runs=[], medians={})
    jobs = [("old", 1)]
    for n in args.threads:
        jobs.extend((engine, n) for engine in ("new", "numpy", "llama_trace"))
    ref = None
    for r in range(args.runs):
        for engine, n in jobs[r % len(jobs):] + jobs[:r % len(jobs)]:
            env = os.environ.copy()
            for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                      "BLOOD_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                env[k] = str(n)
            cmd = [sys.executable, HERE/"numpy_trace.py"] if engine == "numpy" else [args.build/engine]
            cmd += [args.model, json.dumps(trace["prompt"]), json.dumps(trace["trace"])]
            if engine == "llama_trace":
                cmd.append(str(n))
            cmd = ["taskset", "-c", ",".join(map(str, cpus[:n])), *cmd]
            raw = json.loads(subprocess.check_output(cmd, env=env, timeout=900))
            if engine == "numpy" and not any(x[1] == n for x in raw["blas"]):
                raise ValueError(raw["blas"])
            logits = np.asarray(raw.pop("bits"), dtype=np.uint32).view(np.float32)
            if logits.size != 151936 or not np.isfinite(logits).all() or len(raw["steps_ns"]) != len(trace["trace"]):
                raise ValueError("invalid result")
            if ref is None:
                ref = logits
            exact = logits.tobytes() == ref.tobytes()
            if engine in ("old", "new") and (not exact or raw["top"] != trace["trace"]+[151645]):
                raise ValueError("Blood output changed")
            speed = 1e9 * len(raw["steps_ns"]) / sum(raw["steps_ns"])
            row = dict(engine=engine, threads=n, run=r+1, tok_s=speed, **raw,
                       final_logits_sha256=hashlib.sha256(logits.tobytes()).hexdigest(),
                       bit_exact=exact, max_abs=float(np.max(abs(logits-ref))),
                       rms=float(np.sqrt(np.mean((logits-ref)**2))))
            data["runs"].append(row)
            group = [v for v in data["runs"] if v["engine"]==engine and v["threads"]==n]
            data["medians"][f"{engine}-{n}"] = {
                k: statistics.median(v[k] for v in group) for k in ("tok_s", "prefill_ns")}
            args.output.write_text(json.dumps(data, indent=2)+"\n")
            print(r+1, engine, n, round(speed, 3), row["max_abs"], flush=True)


if __name__ == "__main__":
    main()
