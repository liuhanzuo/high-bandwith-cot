"""Compare SWE-bench Verified runs on resolve rate and looping (2026-12-05).

Per run (/jfs/liuhanzuo/cot-research/swe/results/<run>/): resolved, submitted, mean calls, tasks that hit the call
limit, and loop statistics recomputed from messages.json the same way as the anti-loop rollouts: a streak counts
consecutive tool calls with the same command AND the same output; a task "looped" if its max streak is >= 3.
Paired differences (resolved, looped) against --base with a bootstrap 95% CI over the tasks both runs finished.
Usage: compare_loops.py --runs swe-ar swe-ar-v2 swe-ar-dpo-r1 [--base swe-ar-base-r1] [--json out.json]
"""
import argparse, hashlib, json, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_swe_agent as A  # noqa: E402

RES = Path('/jfs/liuhanzuo/cot-research/swe/results')
NOTE = '\n\n[harness note]'


def h(s):
    return hashlib.sha1(s.encode(errors='replace')).hexdigest()[:12]


def max_streak(msgs):
    best, run, prev = 0, 0, None
    for i, m in enumerate(msgs):
        if m['role'] != 'assistant':
            continue
        before, sep, after = m['content'].rpartition('</think>')
        visible = after.strip() if sep else m['content'].strip()
        outs = [x['content'] for x in msgs[i + 1:i + 1 + len(A.TOOL_CALL.findall(visible))] if x['role'] == 'tool']
        for blob, out in zip(A.TOOL_CALL.findall(visible), outs):
            try:
                cmd = A.parse_call(blob).strip()
            except Exception:
                cmd = None
            o = out.split(NOTE)[0]
            key = (h(cmd or ''), h(o))
            run = run + 1 if key == prev else 1
            prev = key
            best = max(best, run)
    return best


def load(run):
    out = {}
    for f in (RES / run).glob('*/RESULT.json'):
        r = json.loads(f.read_text())
        msgs = json.loads((f.parent / 'messages.json').read_text())
        out[r['instance_id']] = dict(resolved=bool(r['resolved']), submitted=bool(r.get('submitted')),
                                     calls=r.get('n_calls') or len(r.get('calls', [])), err=r.get('error') or '',
                                     streak=max_streak(msgs), gen=r.get('generated_tokens', 0))
    return out


def ci(d, n=10000):
    rng = random.Random(0)
    bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return round(100 * sum(d) / len(d), 1), round(100 * bs[int(.025 * n)], 1), round(100 * bs[int(.975 * n)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--base'); ap.add_argument('--json')
    args = ap.parse_args()
    runs = {r: load(r) for r in args.runs + ([args.base] if args.base and args.base not in args.runs else [])}
    report = dict(runs={}, vs_base={})
    for name, rs in runs.items():
        v = list(rs.values())
        if not v:
            continue
        report['runs'][name] = dict(n=len(v), resolved=sum(x['resolved'] for x in v), submitted=sum(x['submitted'] for x in v),
                                    mean_calls=round(sum(x['calls'] for x in v) / len(v), 1),
                                    max_calls=sum(x['err'].startswith('max calls') for x in v),
                                    looped=sum(x['streak'] >= 3 for x in v), looped_10=sum(x['streak'] >= 10 for x in v),
                                    resolved_if_looped=sum(x['resolved'] for x in v if x['streak'] >= 3),
                                    mean_gen=round(sum(x['gen'] for x in v) / len(v)))
        print(json.dumps({name: report['runs'][name]}))
    if args.base:
        b = runs[args.base]
        for name, rs in runs.items():
            if name == args.base:
                continue
            ids = sorted(set(rs) & set(b))
            if not ids:
                continue
            dres = [int(rs[i]['resolved']) - int(b[i]['resolved']) for i in ids]
            dloop = [int(rs[i]['streak'] >= 3) - int(b[i]['streak'] >= 3) for i in ids]
            report['vs_base'][name] = dict(n=len(ids), resolved_diff=ci(dres), looped_diff=ci(dloop),
                                           only_run=dres.count(1), only_base=dres.count(-1))
            print(json.dumps({f'{name} vs {args.base}': report['vs_base'][name]}))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
