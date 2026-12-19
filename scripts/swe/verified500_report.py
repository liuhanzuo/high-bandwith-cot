"""500-instance SWE-bench Verified, two arms: resolved counts, the per-task paired difference and its 95% bootstrap CI
(2026-12-14). Reads the four shard result dirs of each arm (results/swe-v500-<arm>-s<0..3>), pools them into one record
per instance, and reports the same statistics for the 100-instance subset the project used before, so the new numbers
line up with the old ones. Same bootstrap as pooled_diff.py (10000 resamples, random.Random(0), 2.5/97.5 percentiles).
Infra-broken or missing instances are listed by id, never silently dropped: the paired statistics run on the instances
both arms graded, and the count of those is printed next to n.
Usage: verified500_report.py [--arms hyb2 ar] [--dirs /jfs/liuhanzuo/cot-research/swe/results] [--subset scripts/swe/ids_100.json]
"""
import argparse, glob, json, random, statistics
from pathlib import Path

RES = Path('/jfs/liuhanzuo/cot-research/swe/results')


def load_arm(dirs, base):
    got, infra, runs = {}, {}, []
    for d in dirs:
        p = base / d
        runs.append(d)
        for f in (p).glob('*/INFRA_ERROR.json'):
            infra[f.parent.name] = json.loads(f.read_text())
        for f in (p).glob('*/RESULT.json'):
            r = json.loads(f.read_text())
            # an instance whose image would not load never ran the agent: swe_box.Box raised before the first call,
            # the empty patch was graded, and RESULT.json says resolved=False. That is infra, not a model failure.
            if r.get('eval_error') or 'pull ' in (r.get('error') or '') and 'failed' in (r.get('error') or ''):
                infra[r.get('instance_id') or f.parent.name] = dict(error=r.get('error'), eval_error=r.get('eval_error'),
                                                                    infra_error=True)
                continue
            got[r['instance_id']] = r
    return got, infra, runs


def boot(d, rng, n=10000):
    if not d:
        return None
    bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return round(100 * sum(d) / len(d), 1), round(100 * bs[250], 1), round(100 * bs[9750], 1)


def stats(got, ids):
    rs = [got[i] for i in ids]
    if not rs:
        return dict(n=0, resolved=0, rate=None, submitted=0, maxcalls=0, mean_calls=None, mean_gen=None,
                    mean_patch=None, mean_wall=None)
    calls = [r['n_calls'] for r in rs]
    return dict(n=len(rs), resolved=sum(r['resolved'] for r in rs), rate=round(100 * sum(r['resolved'] for r in rs) / len(rs), 1),
                submitted=sum(bool(r['submitted']) for r in rs), maxcalls=sum((r.get('error') or '') == 'max calls 100' for r in rs),
                mean_calls=round(statistics.mean(calls), 1),
                mean_gen=round(statistics.mean(r['generated_tokens'] for r in rs)),
                mean_patch=round(statistics.mean(r['patch_lines'] for r in rs), 1),
                mean_wall=round(statistics.mean(r['wall_seconds'] for r in rs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs=2, default=['hyb2', 'ar'])
    ap.add_argument('--dirs', default=str(RES))
    ap.add_argument('--subset', default='/home/high-bandwith-cot/scripts/swe/ids_100.json')
    a = ap.parse_args()
    base = Path(a.dirs)
    allids = json.load(open('/home/high-bandwith-cot/scripts/swe/ids_500.json'))
    sub = json.load(open(a.subset))
    out = dict(arms={}, subsets={})
    arms = {}
    for arm in a.arms:
        dirs = [f'swe-v500-{arm}-s{i}' for i in range(4)]
        got, infra, runs = load_arm(dirs, base)
        arms[arm] = got
        missing = [i for i in allids if i not in got and i not in infra]
        out['arms'][arm] = dict(dirs=runs, graded=len(got), infra=len(infra), missing=len(missing),
                                infra_ids=sorted(infra)[:20], missing_ids=missing[:20],
                                **stats(got, [i for i in allids if i in got]))
    both = [i for i in allids if i in arms[a.arms[0]] and i in arms[a.arms[1]]]
    d = [int(arms[a.arms[0]][i]['resolved']) - int(arms[a.arms[1]][i]['resolved']) for i in both]
    rng = random.Random(0)
    point, lo, hi = boot(d, rng) or (None, None, None)
    out['paired'] = dict(n=len(both), diff=point, ci95=[lo, hi], a_only=sum(x > 0 for x in d), b_only=sum(x < 0 for x in d))
    for name, ids in (('all500', allids), ('ids100', sub)):
        ids = [i for i in ids if i in arms[a.arms[0]] and i in arms[a.arms[1]]]
        d = [int(arms[a.arms[0]][i]['resolved']) - int(arms[a.arms[1]][i]['resolved']) for i in ids]
        out['subsets'][name] = dict(n=len(ids),
                                    a=dict(resolved=sum(arms[a.arms[0]][i]['resolved'] for i in ids)),
                                    b=dict(resolved=sum(arms[a.arms[1]][i]['resolved'] for i in ids)),
                                    diff=boot(d, rng))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
