"""Paired resolve-rate difference between two groups of SWE-bench Verified runs (2026-12-06).
Per instance, each group's score is the share of its runs that resolved it (instances every run finished);
bootstrap 95% CI over instances. Usage: pooled_diff.py --a swe-ar-dpo-r1 swe-ar-dpo-r1b --b swe-ar-base-r1
"""
import argparse, json, random
from pathlib import Path

RES = Path('/jfs/liuhanzuo/cot-research/swe/results')


def load(run):
    return {json.loads(f.read_text())['instance_id']: bool(json.loads(f.read_text())['resolved'])
            for f in (RES / run).glob('*/RESULT.json')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', nargs='+', required=True); ap.add_argument('--b', nargs='+', required=True)
    args = ap.parse_args()
    runs = {r: load(r) for r in args.a + args.b}
    ids = sorted(set.intersection(*(set(v) for v in runs.values())))
    score = lambda group, i: sum(runs[r][i] for r in group) / len(group)
    d = [score(args.a, i) - score(args.b, i) for i in ids]
    rng = random.Random(0)
    bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(10000))
    print(json.dumps(dict(a=args.a, b=args.b, n=len(ids),
                          rate_a=round(100 * sum(score(args.a, i) for i in ids) / len(ids), 1),
                          rate_b=round(100 * sum(score(args.b, i) for i in ids) / len(ids), 1),
                          diff=[round(100 * sum(d) / len(d), 1), round(100 * bs[250], 1), round(100 * bs[9750], 1)])))


if __name__ == '__main__':
    main()
