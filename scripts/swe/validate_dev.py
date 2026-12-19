"""Dev-set validation (2026-12-19, experiments/THINK_PIPELINE.md P5): for each candidate of the dev pool (SWE-bench
test minus Verified, /jfs/liuhanzuo/cot-research/swe/dev_pool.json), pull the instance image (swe_box.pull, with the
manual_pull.py fallback of prefetch_images.py) and grade the gold patch and the empty patch in fresh sandboxes
(swe_box.evaluate). valid = gold resolves and the unpatched repo does not. One json per task in OUT (kept; reruns skip
finished tasks). When every candidate is done, ids_dev100.json = the first `quota` valid ids of each repository in the
pool's shuffled order (dev_pool.json "order", seed fixed), so a failed candidate is replaced by the next one of its repo.
Usage (hbcot-eval): validate_dev.py [--workers 4] [--extra]   (--extra: validate further candidates of short repos)
"""
import argparse, json, os, shutil, subprocess, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import swe_box  # noqa: E402

SWE = Path('/jfs/liuhanzuo/cot-research/swe')
POOL, OUT, DATA = SWE/'dev_pool.json', SWE/'dev_validation', Path('/jfs/liuhanzuo/datasets/swebench_test/test.jsonl')
IDS_OUT = SWE/'ids_dev100.json'


def pull(iid):
    try:
        swe_box.pull(iid)
        return 'pulled'
    except Exception as e:
        r = subprocess.run(['sudo', '-n', sys.executable, '-u', str(HERE/'manual_pull.py'), iid, f'{os.getuid()}:{os.getgid()}'],
                           capture_output=True, text=True)
        if r.returncode == 0 and (swe_box.IMG/iid/'.ok').exists():
            return f'manual_pull ({str(e)[-120:]})'
        raise RuntimeError(f'{str(e)[-300:]} | manual: {(r.stdout + r.stderr)[-300:]}')


def short(rep):
    return dict(resolved=bool(rep.get('resolved')), patch_applied=rep.get('patch_applied'),
                f2p_fail=len((rep.get('FAIL_TO_PASS') or {}).get('failure', [])),
                p2p_fail=len((rep.get('PASS_TO_PASS') or {}).get('failure', [])))


def one(inst):
    iid = inst['instance_id']
    f = OUT/f'{iid}.json'
    if f.exists():
        return json.loads(f.read_text())
    t0 = time.time()
    res = dict(instance_id=iid, repo=inst['repo'])
    try:
        res['pull'] = pull(iid)
        run = swe_box.ROOT/'runs'/'dev_validation'
        res['gold'] = short(swe_box.evaluate(inst, inst['patch'], run/(iid + '__gold')))
        res['empty'] = short(swe_box.evaluate(inst, '', run/(iid + '__empty')))
        res['valid'] = res['gold']['resolved'] and not res['empty']['resolved']
        for k in ('__gold', '__empty'):
            shutil.rmtree(run/(iid + k), ignore_errors=True)   # the overlay work/work dir is mode 000: leaves a few empty dirs
    except Exception as e:
        res['valid'] = False
        res['error'] = f'{type(e).__name__}: {str(e)[-500:]}'
        res['trace'] = traceback.format_exc()[-1500:]
    res['seconds'] = round(time.time() - t0, 1)
    f.write_text(json.dumps(res, indent=1))
    print(f"{iid} valid={res['valid']} {res.get('error', '')[:120]} {res['seconds']}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--extra', action='store_true', help='also validate the next candidates of repos that are short of valid tasks')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pool = json.loads(POOL.read_text())
    quota, order, cand = pool['quota'], pool['order'], pool['candidates']
    byid = {json.loads(l)['instance_id']: json.loads(l) for l in open(DATA)}
    todo = [i for r in sorted(cand) if quota[r] > 0 for i in cand[r]]
    if args.extra:
        for r in sorted(order):
            if quota[r] == 0:
                continue
            done = [json.loads((OUT/f'{i}.json').read_text()) for i in order[r] if (OUT/f'{i}.json').exists()]
            short_by = quota[r] - sum(d['valid'] for d in done)
            if short_by > 0:
                nxt = [i for i in order[r] if not (OUT/f'{i}.json').exists()][:short_by + 2]
                todo += nxt
                print(f'{r}: {short_by} short, adding {len(nxt)}', flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(lambda i: one(byid[i]), todo))
    # first `quota` valid ids per repo, in pool order (only tasks that were validated count)
    ids, short_repos = [], {}
    for r in sorted(order):
        if quota[r] == 0:
            continue
        got = [i for i in order[r] if (OUT/f'{i}.json').exists() and json.loads((OUT/f'{i}.json').read_text())['valid']][:quota[r]]
        ids += got
        if len(got) < quota[r]:
            short_repos[r] = quota[r] - len(got)
    if short_repos:
        print(f'short of valid tasks: {short_repos}; rerun with --extra', flush=True)
    else:
        IDS_OUT.write_text(json.dumps(ids))
        print(f'wrote {IDS_OUT}: {len(ids)} tasks', flush=True)


if __name__ == '__main__':
    main()
