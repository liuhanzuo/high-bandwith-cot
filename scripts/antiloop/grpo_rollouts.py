"""Rollout side of GRPO (2026-12-07): one controller per sandbox dev box (--part i of --parts n).

For each step k of PLAN.json: pull the images of this part's tasks (every n-th task of the step, from i), wait until the
GPU job (grpo_job.py) serves policy v(k) -- STATE.json {step: k, phase: rollout, lora} and this part's servers'
READY.json carrying that same --lora -- then run G rollouts of each task with run_gym_agent.run_task (same agent,
prompts, sandbox and grading as the DPO rounds; loop nudges off), --concurrency in flight per server, in task order so
a task's image is dropped as soon as its G samples are graded. Samples go to rollouts/<PLAN.rollout_dir>/sNNN/g<j>/<iid>/
with session prefix <run>:s<k>:g<j>: (each sample its own server session). A sample cut by a server or sandbox
failure (no RESULT.json) is retried, at most 3 attempts. Then sNNN/ROLLOUTS_DONE.<part>.json. The next step's images
are pulled while this step runs. Rerun-safe: graded samples are kept.
Usage: grpo_rollouts.py --plan PLAN.json --part 0 --parts 2 [--concurrency 16] [--task-hours 1.5]
"""
import argparse, collections, json, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent/'swe'))
import gym_box  # noqa: E402
import run_gym_agent as R  # noqa: E402
from grpo_train import reward  # noqa: E402

SERVE = R.SERVE


def log(*a):
    print(time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime()), *a, flush=True)


def mem_high(frac):
    try:
        stat = dict(l.split() for l in open('/sys/fs/cgroup/memory.stat').read().splitlines())
        raw = open('/sys/fs/cgroup/memory.max').read().strip()
        return raw != 'max' and (int(stat.get('anon', 0)) + int(stat.get('shmem', 0))) > frac * int(raw)
    except (OSError, ValueError):
        return False


def pull_all(iids):
    def one(i):
        for attempt in range(3):
            try:
                gym_box.pull(i); return True
            except Exception as exc:
                log(f'pull {i} failed ({attempt + 1}/3): {str(exc)[-200:]}')
                time.sleep(60)
        return False
    with ThreadPoolExecutor(6) as ex:
        ok = list(ex.map(one, iids))
    return {i for i, o in zip(iids, ok) if o}


def server_url(name, lora):
    """URL of server `name` if it serves `lora` and is up, else None"""
    d = SERVE/name
    try:
        if (d/'STOP').exists() or (d/'FATAL.json').exists():
            return None
        info = json.loads((d/'READY.json').read_text())
        return info['url'] if info['args'].get('lora') == lora else None
    except (OSError, ValueError, KeyError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True); ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=2); ap.add_argument('--concurrency', type=int, default=16)
    ap.add_argument('--task-hours', type=float, default=1.5); ap.add_argument('--pause-frac', type=float, default=0.6)
    args = ap.parse_args()
    plan = json.load(open(args.plan))
    gd = Path(plan['grpo_dir'])
    names = plan['servers'][args.part::args.parts]
    insts = gym_box.load_instances()
    G = plan['G']
    mine = lambda k: plan['steps'][k][args.part::args.parts]
    log(f"GRPO rollouts {plan['run']} part {args.part}/{args.parts}: servers {names}, G={G}, concurrency {args.concurrency}")
    prefetch = None
    for k in range(len(plan['steps'])):
        sd = gd/f's{k:03d}'
        flag = sd/f'ROLLOUTS_DONE.{args.part}.json'
        if flag.exists():
            continue
        tasks = mine(k)
        if prefetch is not None:
            prefetch.join()
        have = pull_all(tasks)
        log(f'step {k}: {len(have)}/{len(tasks)} images ready')
        while True:                                     # wait for v(k) to be served
            try:
                st = json.loads((gd/'STATE.json').read_text())
            except (OSError, ValueError):
                st = {}
            if st.get('step', -1) > k or (gd/'FAILED.json').exists():
                break
            if st.get('step') == k and st.get('phase') == 'rollout':
                break
            time.sleep(30)
        if st.get('step') != k or st.get('phase') != 'rollout':
            log(f'step {k}: job is at {st}; not rolling out'); continue
        lora = st['lora']
        if k + 1 < len(plan['steps']):
            prefetch = threading.Thread(target=pull_all, args=(mine(k + 1),), daemon=True); prefetch.start()
        t0 = time.time()
        out = lambda j: R.OUT/plan['rollout_dir']/f's{k:03d}'/f'g{j}'
        queue = collections.deque((i, j) for i in tasks if i in have for j in range(G) if not (out(j)/i/'RESULT.json').exists())
        left = collections.Counter(i for i, _ in queue)
        attempts, lock, results = collections.Counter(), threading.Lock(), []
        for i in tasks:
            if i in have and not left[i]:
                gym_box.drop(i)

        def worker(name):
            while True:
                with lock:
                    if not queue:
                        return
                url = server_url(name, lora)
                if url is None or (args.pause_frac > 0 and mem_high(args.pause_frac)):
                    time.sleep(20); continue
                with lock:
                    if not queue:
                        return
                    i, j = queue.popleft()
                    attempts[(i, j)] += 1
                a = SimpleNamespace(output=f"{plan['rollout_dir']}/s{k:03d}/g{j}", session_prefix=f"{plan['run']}:s{k}:g{j}:",
                                    max_calls=plan['max_calls'], task_hours=args.task_hours, request_timeout=3600,
                                    cmd_timeout=180, loop_nudge=0, loop_stop=0)
                try:
                    r = R.run_task(insts[i], a, url, out(j))
                except Exception as exc:
                    r = dict(instance_id=i, resolved=False, n_calls=0, error=f'runner: {exc}')
                ok = (out(j)/i/'RESULT.json').exists()
                with lock:
                    if not ok and attempts[(i, j)] < 3:
                        queue.append((i, j))
                    else:
                        left[i] -= 1
                        results.append(dict(iid=i, j=j, ok=ok, resolved=bool(r.get('resolved')), submitted=bool(r.get('submitted')),
                                            calls=r.get('n_calls'), error=r.get('error'), reward=reward(r, plan) if ok else None))
                        if left[i] == 0:
                            gym_box.drop(i)
                    log(f"s{k} {i} g{j} {'RESOLVED' if r.get('resolved') else 'no'} calls={r.get('n_calls')} "
                        f"err={r.get('error')} ok={ok} {name}  [{len(results)} done, {len(queue)} queued]")
                if not ok:
                    time.sleep(30)

        threads = [threading.Thread(target=worker, args=(n,), daemon=True) for n in names for _ in range(args.concurrency)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        graded = [x for x in results if x['ok']]
        summ = dict(step=k, part=args.part, tasks=len(tasks), images=len(have), samples=len(results), graded=len(graded),
                    resolved=sum(x['resolved'] for x in graded), wall_seconds=round(time.time() - t0), results=results)
        sd.mkdir(parents=True, exist_ok=True)
        flag.write_text(json.dumps(summ, indent=1) + '\n')
        log(f"step {k} done: {summ['resolved']}/{summ['graded']} resolved, {summ['wall_seconds']}s")
    log('plan finished')


if __name__ == '__main__':
    main()
