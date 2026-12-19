"""Resolve rate, loop streaks and paired differences over tasks for the antiloop rollouts (2026-12-10), CPU only.

scripts/swe/compare_loops.py does this for the swe/results tree (one rollout per task); the antiloop rollouts have G
rollouts per task under rollouts/<run>/g<k>/<instance>/, so a task's value is the mean over its rollouts and the
paired bootstrap runs over tasks (a task both runs did). Loop streak = the longest run of consecutive tool calls with
the same command AND the same output (compare_loops.max_streak); a rollout "looped" at a streak of >= 3.
Usage: antiloop_compare.py RUN [RUN ...]   (first RUN is the base: every other is printed as run - base)
"""
import glob
import importlib.util
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location('cl', HERE / 'compare_loops.py')
CL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CL)
R = Path('/jfs/liuhanzuo/cot-research/antiloop/rollouts')


def load(run):
    out = {}
    for f in glob.glob(str(R / run / 'g*' / '*' / 'RESULT.json')):
        p = Path(f)
        r = json.loads(p.read_text())
        msgs = json.loads((p.parent / 'messages.json').read_text())
        out.setdefault(r['instance_id'], []).append(
            dict(resolved=bool(r['resolved']), submitted=bool(r.get('submitted')),
                 calls=r.get('n_calls') or len(r.get('calls', [])), err=r.get('error') or '',
                 streak=CL.max_streak(msgs), gen=r.get('generated_tokens', 0)))
    return out


def ci(d, n=10000):
    """mean and 95% bootstrap CI of d, in percentage points"""
    rng = random.Random(0)
    bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return round(100 * sum(d) / len(d), 1), round(100 * bs[int(.025 * n)], 1), round(100 * bs[int(.975 * n)], 1)


def main(runs):
    loaded = {r: load(r) for r in runs}
    for name, rs in loaded.items():
        v = [x for xs in rs.values() for x in xs]
        n = max(1, len(v))
        print(json.dumps(dict(run=name, n=len(v), tasks=len(rs), solved=sum(x['resolved'] for x in v),
                              rate=round(100 * sum(x['resolved'] for x in v) / n, 1),
                              submitted=round(100 * sum(x['submitted'] for x in v) / n, 1),
                              maxcalls=round(100 * sum(x['err'].startswith('max calls') for x in v) / n, 1),
                              mean_calls=round(sum(x['calls'] for x in v) / n, 1),
                              mean_gen=round(sum(x['gen'] for x in v) / n),
                              looped=round(100 * sum(x['streak'] >= 3 for x in v) / n, 1),
                              looped10=round(100 * sum(x['streak'] >= 10 for x in v) / n, 1))), flush=True)

    def agg(d):
        return {t: (sum(x['resolved'] for x in xs) / len(xs), sum(x['streak'] >= 3 for x in xs) / len(xs))
                for t, xs in d.items()}

    base = runs[0]
    A = agg(loaded[base])
    for name in runs[1:]:
        B = agg(loaded[name])
        ids = sorted(set(A) & set(B))
        if not ids:
            continue
        dres = [B[i][0] - A[i][0] for i in ids]
        dloop = [B[i][1] - A[i][1] for i in ids]
        print(json.dumps({f'{name} - {base}': dict(tasks=len(ids), solve=ci(dres), looped=ci(dloop))}), flush=True)


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1:])
