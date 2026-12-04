"""Image prefetch + task validation for the SWE-Gym anti-loop rollouts (2026-12-04).

validate(iid): grade the gold patch and the empty patch in fresh sandboxes (gym_box.evaluate). valid = gold resolves
and the unpatched repo does not. Result: VALID_DIR/<iid>.json (kept; later phases reuse it).

Pipeline mode (default): walk the task list in order; for each task without a RESULT.json in --run-dir, pull its image
(local -> /jfs SIF -> Docker Hub), validate it if needed, and drop the local image again if invalid. At most --ahead
pulled-but-unfinished images are kept on /scratch (run_gym_agent.py drops an image when its task is finished); pulling
pauses when /scratch has less than --min-free-gib free and backs off 5 min on a Docker Hub rate limit (HTTP 429).
Exits when every task is finished, invalid or failed to pull (PREFETCH_DONE.json in --run-dir).

Usage: prefetch_gym.py --tasks list.json --run-dir ROLLOUT_DIR [--ahead 48] [--workers 6]
       prefetch_gym.py --verify id1 id2 ...      (pull + validate only, print a table)
"""
import argparse, json, shutil, subprocess, sys, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gym_box  # noqa: E402

VALID_DIR = Path('/jfs/liuhanzuo/cot-research/antiloop/validation')


def summary(rep):
    return dict(resolved=bool(rep.get('resolved')), patch_applied=rep.get('patch_applied'), tests_found=rep.get('tests_found'),
                f2p_fail=len((rep.get('FAIL_TO_PASS') or {}).get('failure', [])), p2p_fail=len((rep.get('PASS_TO_PASS') or {}).get('failure', [])),
                f2p_fail_ids=(rep.get('FAIL_TO_PASS') or {}).get('failure', [])[:5], p2p_fail_ids=(rep.get('PASS_TO_PASS') or {}).get('failure', [])[:5],
                eval_seconds=rep.get('eval_seconds'))


def validate(inst):
    iid = inst['instance_id']
    f = VALID_DIR/(iid+'.json')
    if f.exists():
        return json.loads(f.read_text())
    t0 = time.time()
    runs = gym_box.ROOT/'runs'/'_validate'
    res = {}
    with ThreadPoolExecutor(2) as ex:
        futs = {k: ex.submit(gym_box.evaluate, inst, p, runs/f'{iid}__{k}') for k, p in (('gold', inst['patch']), ('empty', ''))}
        for k, fu in futs.items():
            try:
                res[k] = summary(fu.result())
            except Exception as exc:
                res[k] = dict(error=f'{type(exc).__name__}: {str(exc)[:300]}')
    for k in ('gold', 'empty'):
        subprocess.run(['chmod', '-R', 'u+rwX', str(runs/f'{iid}__{k}')], capture_output=True)   # overlay dirs can lose user bits
        shutil.rmtree(runs/f'{iid}__{k}', ignore_errors=True)
    errs = [k for k in res if 'error' in res[k]]
    out = dict(instance_id=iid, repo=inst['repo'], version=inst['version'], gold=res['gold'], empty=res['empty'],
               valid=not errs and res['gold']['resolved'] and not res['empty']['resolved'],
               seconds=round(time.time()-t0, 1), time=time.time())
    if errs:        # sandbox failure, not a property of the task: do not cache
        return dict(out, infra_error=errs)
    VALID_DIR.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    return out


def free_gib(path=gym_box.ROOT):
    return shutil.disk_usage(path).free / 2**30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks'); ap.add_argument('--run-dir')
    ap.add_argument('--verify', nargs='*')
    ap.add_argument('--ahead', type=int, default=48)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--min-free-gib', type=float, default=120)
    ap.add_argument('--done-file', help='marker written when done (default <run-dir>/PREFETCH_DONE.json); per-shard jobs give their own')
    args = ap.parse_args()
    insts = gym_box.load_instances()
    if args.verify:
        with ThreadPoolExecutor(len(args.verify)) as ex:
            def one(i):
                gym_box.pull(i)
                return validate(insts[i])
            for r in ex.map(one, args.verify):
                print(json.dumps(r), flush=True)
        return
    ids = json.load(open(args.tasks))
    run = Path(args.run_dir); run.mkdir(parents=True, exist_ok=True)
    lock, backoff = threading.Lock(), [0.]
    state = {}                      # iid -> pulling | ready | invalid | pull_failed | finished
    t0 = time.time()

    def finished(i):
        return (run/i/'RESULT.json').exists()

    def in_flight():
        return sum(1 for i, s in state.items() if s in ('pulling', 'ready') and not finished(i))

    def log(*a):
        print(time.strftime('%H:%M:%S'), *a, flush=True)

    queue = list(ids)

    def worker():
        while True:
            with lock:
                while queue and (finished(queue[0]) or (VALID_DIR/(queue[0]+'.json')).exists()
                                 and not json.loads((VALID_DIR/(queue[0]+'.json')).read_text())['valid']):
                    i = queue.pop(0); state[i] = 'finished' if finished(i) else 'invalid'
                if not queue:
                    return
                if in_flight() >= args.ahead or free_gib() < args.min_free_gib or time.time() < backoff[0]:
                    i = None
                else:
                    i = queue.pop(0); state[i] = 'pulling'
            if i is None:
                time.sleep(15); continue
            try:
                ts = time.time()
                src = 'local' if (gym_box.IMG/i/'.ok').exists() else 'sif' if (gym_box.SIF_DIR/(i+'.sif')).exists() else 'hub'
                gym_box.pull(i)
                tp = time.time()-ts
                v = validate(insts[i])
                if v.get('infra_error'):
                    raise RuntimeError(f'validation sandbox error {v["infra_error"]}: {v}')
                with lock:
                    state[i] = 'ready' if v['valid'] else 'invalid'
                if not v['valid']:
                    gym_box.drop(i)
                log(f"{i} {state[i]} src={src} pull={tp:.0f}s validate={v['seconds']}s gold={v['gold'].get('resolved')} "
                    f"empty={v['empty'].get('resolved')} in_flight={in_flight()} free={free_gib():.0f}GiB")
            except gym_box.RateLimited as e:
                with lock:
                    queue.insert(0, i); state.pop(i, None); backoff[0] = time.time() + 300
                log(f'{i} Docker Hub rate limit; backing off 5 min')
            except Exception as e:
                with lock:
                    state[i] = 'pull_failed'
                gym_box.drop(i)
                (run/'_prefetch_errors').mkdir(exist_ok=True)
                (run/'_prefetch_errors'/(i+'.txt')).write_text(traceback.format_exc())
                log(f'{i} FAILED {type(e).__name__}: {str(e)[:200]}')

    with ThreadPoolExecutor(args.workers) as ex:
        for _ in range(args.workers):
            ex.submit(worker)
    counts = {}
    for s in state.values():
        counts[s] = counts.get(s, 0) + 1
    Path(args.done_file or run/'PREFETCH_DONE.json').write_text(json.dumps(dict(counts=counts, seconds=round(time.time()-t0),
                                                          failed=[i for i, s in state.items() if s == 'pull_failed']), indent=1))
    log('prefetch done', counts)


if __name__ == '__main__':
    main()
