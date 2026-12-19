#!/usr/bin/env python3
"""Score tau2-bench result dirs (2026-12-13).

Usage: score.py RESULTS_DIR_OR_GLOB [...]
Each dir must hold tau2's results.json. Reports tasks, mean reward, pass^1 (reward == 1), and the
termination-reason mix, plus per-task rewards so paired arms can be diffed.
"""
import glob
import json
import os
import sys


def load(dirs):
    out = {}
    for d in dirs:
        p = os.path.join(d, "results.json")
        if not os.path.exists(p):
            print(f"skip (no results.json): {d}", file=sys.stderr)
            continue
        r = json.load(open(p))
        for s in r.get("simulations") or []:
            tid = str(s.get("task_id"))
            trials = out.setdefault(tid, [])
            trials.append(s)
    return out


def main():
    dirs = []
    for a in sys.argv[1:]:
        dirs.extend(sorted(glob.glob(a)) if any(c in a for c in "*?[") else [a])
    sims = load(dirs)
    if not sims:
        sys.exit("no simulations")
    rows = []
    for tid, trials in sorted(sims.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else kv[0]):
        rew = [(t.get("reward_info") or {}).get("reward") for t in trials]
        rew = [r for r in rew if r is not None]
        rows.append((tid, sum(rew) / len(rew) if rew else 0.0, len(trials),
                     trials[-1].get("termination_reason"), trials[-1].get("duration") or 0.0))
    n = len(rows)
    mean = sum(r[1] for r in rows) / n
    p1 = sum(1 for r in rows if r[1] == 1.0) / n
    tot = sum(r[4] for r in rows)
    terms = {}
    for r in rows:
        terms[r[3]] = terms.get(r[3], 0) + 1
    print(f"tasks {n}  mean reward {mean:.4f}  pass^1 {p1:.3f}  total {tot / 60:.1f} min")
    print("termination:", ", ".join(f"{k} {v}" for k, v in sorted(terms.items(), key=lambda kv: -kv[1])))
    print("per task:", " ".join(f"{r[0]}:{r[1]:.2f}" for r in rows if r[1] < 1.0) or "(all 1.0)")
    json.dump({r[0]: {"reward": r[1], "trials": r[2]} for r in rows},
              open(os.path.join(dirs[0].rsplit("/", 1)[0], f"score_{os.path.basename(dirs[0]).split('-c')[0]}.json"), "w"),
              indent=0, sort_keys=True)


if __name__ == "__main__":
    main()
