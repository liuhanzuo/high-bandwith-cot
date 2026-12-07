"""Per-batch comparison for block-decoding GRPO (2026-12-07): every trained batch (and the batch in progress) of a run,
against other policies on the same SWE-Gym tasks.

For each batch: solve rate, mean calls, share of rollouts that hit the 100-call limit, submit rate, for this run and
for DPO r1 (three samples per task: rollouts/gym-dpo1{,-s2,-s3}), K=1 GRPO (grpo-r3 sync + async) and the other block
runs given by --others. Also the same numbers grouped by the policy version that finished each rollout (the largest
lora_version over its calls).
Usage: grpo_block_report.py --run r3k2 [--others r3k2,r3k4b]
"""
import argparse, collections, glob, json
from pathlib import Path

A = Path('/jfs/liuhanzuo/cot-research/antiloop')
R = A/'rollouts'


def load(pats):
    out = []
    for p in pats:
        for f in glob.glob(str(R/p)):
            try:
                out.append(json.loads(Path(f).read_text()))
            except (OSError, ValueError):
                pass
    return out


def summary(rs):
    n = len(rs)
    if not n:
        return '-'
    solved = sum(bool(r['resolved']) for r in rs)
    calls = sum(r['n_calls'] for r in rs) / n
    full = sum(str(r.get('error') or '').startswith('max calls') for r in rs) / n
    sub = sum(bool(r.get('submitted')) for r in rs) / n
    return f'{solved}/{n} {solved / n:.0%} calls {calls:.1f} full {full:.0%} submit {sub:.0%}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True); ap.add_argument('--others', default='r3k2,r3k4b')
    args = ap.parse_args()
    st = json.loads((A/'grpo'/args.run/'async'/'TRAIN_STATE.json').read_text())
    done = {g for s in st['steps'] for g in s['groups']}
    cur = [Path(p).stem for p in glob.glob(str(R/f'grpo-{args.run}-async'/'groups'/'*.json')) if Path(p).stem not in done]
    batches = [(f"v{s['version']}", s['groups']) for s in st['steps']] + [('next', cur)]
    srcs = {args.run: lambda i: [f'grpo-{args.run}-async/g*/{i}/RESULT.json'],
            'DPO r1': lambda i: [f'gym-dpo1/{i}/RESULT.json', f'gym-dpo1-s2/{i}/RESULT.json', f'gym-dpo1-s3/{i}/RESULT.json'],
            'K=1': lambda i: [f'grpo-r3/s00*/g*/{i}/RESULT.json', f'grpo-r3-async/g*/{i}/RESULT.json']}
    for o in args.others.split(','):
        if o and o != args.run:
            srcs[o] = (lambda o: lambda i: [f'grpo-{o}-async/g*/{i}/RESULT.json'])(o)
    for name, gs in batches:
        if not gs:
            continue
        mixed = sum(1 for i in gs if len({bool(r['resolved']) for r in load(srcs[args.run](i))}) == 2)
        print(f'{name} ({len(gs)} tasks, {mixed} mixed)')
        for k, f in srcs.items():
            print(f'  {k:8s} {summary([r for i in gs for r in load(f(i))])}')
    by = collections.defaultdict(list)
    for r in load([f'grpo-{args.run}-async/g*/*/RESULT.json']):
        vs = [(c.get('hbcot') or {}).get('lora_version') for c in r.get('calls', [])]
        vs = [v for v in vs if v is not None]
        if vs:
            by[max(vs)].append(r)
    print('by the policy version that finished the rollout:')
    for v in sorted(by):
        print(f'  v{v}: {summary(by[v])}')


if __name__ == '__main__':
    main()
