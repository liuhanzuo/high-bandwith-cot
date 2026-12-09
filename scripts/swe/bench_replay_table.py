"""Table of scripts/swe/bench_replay.py reports: reply tokens per second per load and arm, relative to the AR arm,
and (last columns) the same-GPU AR reference each job ran at the end (speed-up within one GPU).
Usage: bench_replay_table.py DIR [ARM ...]      (DIR/<arm>.json; the arm named "ar" is the baseline)"""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
arms = sys.argv[2:] or sorted(p.stem for p in d.glob("*.json"))
reports = {a: json.loads((d / f"{a}.json").read_text()) for a in arms if (d / f"{a}.json").exists()}
base = {(l["concurrency"], l["conversations"]): l for l in reports["ar"]["loads"]} if "ar" in reports else {}
for a, r in reports.items():
    for l in r["loads"]:
        key = (l["concurrency"], l["conversations"])
        b = base.get(key)
        ctx = round(l["fed_tokens"] / l["flat_tokens"], 3) if l.get("flat_tokens") else 1.0
        print(json.dumps({
            "arm": a, "load": f"{key[0]}x{key[1]}", "tok_s": l["tokens_per_second"],
            "vs_ar": round(l["tokens_per_second"] / b["tokens_per_second"], 2) if b else None,
            "seconds": l["seconds"], "admit_s": l["admit_seconds"], "step_s": l["step_seconds"], "step_ms": l["step_ms"],
            "steps": l["engine_steps"], "fwd_per_tok": round(l["forward_steps"] / l["generated_tokens"], 3),
            "prefill_tok": l["prefill_tokens"], "ctx": ctx, "req_mean_s": l["request_seconds"]["mean"],
            "req_p90_s": l["request_seconds"]["p90"], "peak_gib": l["peak_gib"], "wrong": l["wrong_replies"],
            "errors": l["errors"]}))
    c = r.get("ar_same_gpu")
    if c:
        own = next(l for l in r["loads"] if (l["concurrency"], l["conversations"]) == (c["concurrency"], c["conversations"]))
        print(json.dumps({"arm": a, "load": f"{c['concurrency']}x{c['conversations']}", "same_gpu_ar_tok_s": c["tokens_per_second"],
                          "own_tok_s": own["tokens_per_second"],
                          "speedup_same_gpu": round(own["tokens_per_second"] / c["tokens_per_second"], 3),
                          "same_gpu_ar_step_ms": c["step_ms"], "gpu": r.get("gpu")}))
