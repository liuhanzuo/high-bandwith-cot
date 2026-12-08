"""Rollout controller for asynchronous GRPO (2026-12-07), one per sandbox dev box.

Servers (block_server.py --lora-watch <grpo dir>/async/LATEST.json) always serve the newest policy; this controller
never waits for a version. Tasks: PLAN steps --from-step.. flattened in order; this controller takes those with
index % --of in --take. Work is task-major (the G samples of a task run side by side, so its group completes as soon
as possible), --concurrency rollouts in flight per server, same agent / sandbox / grading as the synchronous rounds
(run_gym_agent.run_task, loop nudges off). Samples: rollouts/<rollout_dir>-async/g<j>/<iid>/; a sample cut by a server
or sandbox failure is retried (3 attempts). When a task's G samples are done: groups/<iid>.json (the trainer picks it
up) and the image is dropped. Images are pulled --ahead tasks in advance. New tasks are held back while the trainer
is more than --max-ahead groups behind (async/PROGRESS.json). At the end: async/ROLLOUTS_DONE.<--name>.json.
Rerun-safe (graded samples and written groups are kept). Stops taking rollouts once the trainer wrote
async/GUARD_STOP.json (rollouts in flight finish).
Usage: grpo_async_rollouts.py --plan PLAN.json --from-step 3 --servers a,b --take 0,1 --of 3 --name p0 [--concurrency 20]
"""
import argparse, collections, json, threading, time, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent/'swe'))
import gym_box  # noqa: E402
import run_gym_agent as R  # noqa: E402
from grpo_rollouts import mem_high  # noqa: E402
from grpo_train import reward  # noqa: E402

SERVE = R.SERVE


def log(*a):
    print(time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime()), *a, flush=True)


def write_json(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1) + '\n')
    tmp.replace(path)


def server_url(name):
    d = SERVE/name
    try:
        if (d/'STOP').exists() or (d/'FATAL.json').exists():
            return None
        return json.loads((d/'READY.json').read_text())['url']
    except (OSError, ValueError, KeyError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True); ap.add_argument('--from-step', type=int, required=True)
    ap.add_argument('--servers', required=True); ap.add_argument('--take', required=True); ap.add_argument('--of', type=int, required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--concurrency', type=int, default=20); ap.add_argument('--task-hours', type=float, default=1.5)
    ap.add_argument('--ahead', type=int, default=12); ap.add_argument('--max-ahead', type=int, default=10)
    ap.add_argument('--pause-frac', type=float, default=0.6)
    args = ap.parse_args()
    plan = json.load(open(args.plan))
    gd = Path(plan['grpo_dir']); ad = gd/'async'
    run = plan['rollout_dir'] + '-async'
    root = R.OUT/run
    groups_dir = root/'groups'; groups_dir.mkdir(parents=True, exist_ok=True)
    take = {int(x) for x in args.take.split(',')}
    allt = [t for k in range(args.from_step, len(plan['steps'])) for t in plan['steps'][k]]
    tasks = [t for i, t in enumerate(allt) if i % args.of in take]
    names = [n for n in args.servers.split(',') if n]
    G = plan['G']
    insts = gym_box.load_instances()
    log(f"async GRPO rollouts {plan['run']} {args.name}: {len(tasks)} of {len(allt)} tasks, servers {names}, G={G}, "
        f"concurrency {args.concurrency}")

    lock = threading.Lock()
    todo = [t for t in tasks if not (groups_dir/f'{t}.json').exists()]
    ready, failed = set(), set()                  # images pulled / failed to pull
    left = {t: G for t in todo}                   # samples of a task not finished yet
    queue = collections.deque((t, j) for t in todo for j in range(G))
    attempts = collections.Counter()
    out = lambda j: root/f'g{j}'

    def pull(t):
        for attempt in range(3):
            try:
                gym_box.pull(t); return True
            except Exception as exc:
                log(f'pull {t} failed ({attempt + 1}/3): {str(exc)[-200:]}')
                time.sleep(60)
        return False

    def prefetcher():
        with ThreadPoolExecutor(4) as ex:
            futs = {}
            for t in todo:
                while True:
                    with lock:
                        active = sum(1 for x in futs if x not in failed and left.get(x, 0) > 0)
                    if active < args.ahead:
                        break
                    time.sleep(10)
                futs[t] = ex.submit(pull, t)
                futs[t].add_done_callback(lambda f, t=t: (ready if f.result() else failed).add(t))

    def behind():
        try:
            prog = json.loads((ad/'PROGRESS.json').read_text())['processed']
        except (OSError, ValueError, KeyError):
            prog = 0
        return sum(1 for _ in groups_dir.glob('*.json')) - prog > args.max_ahead

    def finish_group(t):
        samples = [dict(j=j, dir=str(out(j)/t), ok=(out(j)/t/'RESULT.json').exists()) for j in range(G)]
        write_json(groups_dir/f'{t}.json', dict(iid=t, samples=samples, time=time.time()))

    def next_item():
        """next (task, j) whose image is ready; None when nothing is left; 'WAIT' otherwise"""
        with lock:
            while queue and queue[0][0] in failed:
                t, _ = queue.popleft()
                left[t] -= 1
            if not queue:
                return None
            t, j = queue[0]
            if t not in ready:
                return 'WAIT'
            if j == 0 and attempts[(t, j)] == 0 and behind():
                return 'WAIT'
            queue.popleft()
            attempts[(t, j)] += 1
            return t, j

    results = []

    def worker(name):
        while True:
            if (ad/'GUARD_STOP.json').exists():          # the trainer stopped on its guard: take no new rollouts
                return
            url = server_url(name)
            if url is None or (args.pause_frac > 0 and mem_high(args.pause_frac)):
                with lock:
                    if not queue:
                        return
                time.sleep(20); continue
            item = next_item()
            if item is None:
                return
            if item == 'WAIT':
                time.sleep(15); continue
            t, j = item
            a = SimpleNamespace(output=f'{run}/g{j}', session_prefix=f"{plan['run']}a:g{j}:", max_calls=plan['max_calls'],
                                task_hours=args.task_hours, request_timeout=3600, cmd_timeout=180, loop_nudge=0, loop_stop=0)
            try:
                r = R.run_task(insts[t], a, url, out(j))
            except Exception as exc:
                r = dict(instance_id=t, resolved=False, n_calls=0, error=f'runner: {exc}')
            ok = (out(j)/t/'RESULT.json').exists()
            vers = sorted({(c.get('hbcot') or {}).get('lora_version') for c in r.get('calls', [])} - {None})
            group_done = False
            with lock:
                if not ok and attempts[(t, j)] < 3:
                    queue.appendleft((t, j))
                else:
                    left[t] -= 1
                    results.append(dict(iid=t, j=j, ok=ok, resolved=bool(r.get('resolved')), calls=r.get('n_calls'),
                                        reward=reward(r, plan) if ok else None, versions=vers))
                    if left[t] == 0:
                        finish_group(t); group_done = True
                log(f"{t} g{j} {'RESOLVED' if r.get('resolved') else 'no'} calls={r.get('n_calls')} err={r.get('error')} "
                    f"ok={ok} versions={vers} {name}  [{len(results)} done, {len(queue)} queued]")
            if group_done:
                gym_box.drop(t)                 # outside the lock: removing an image tree takes a while
            if not ok:
                time.sleep(30)

    threading.Thread(target=prefetcher, daemon=True).start()
    t0 = time.time()
    threads = [threading.Thread(target=worker, args=(n,), daemon=True) for n in names for _ in range(args.concurrency)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    graded = [x for x in results if x['ok']]
    write_json(ad/f'ROLLOUTS_DONE.{args.name}.json',
               dict(name=args.name, tasks=len(tasks), samples=len(results), graded=len(graded), pull_failed=sorted(failed),
                    resolved=sum(x['resolved'] for x in graded), wall_seconds=round(time.time() - t0), results=results))
    log(f"done: {sum(x['resolved'] for x in graded)}/{len(graded)} resolved, {round(time.time() - t0)}s")


if __name__ == '__main__':
    main()
