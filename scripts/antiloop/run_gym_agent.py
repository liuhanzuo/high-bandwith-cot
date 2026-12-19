"""SWE-Gym rollouts of the bash-tool agent for anti-loop training data (2026-12-04).

Same agent as scripts/swe/run_swe_agent.py (imported, not modified: system prompt, task prompt, native XML bash tool,
call parsing, --loop-nudge / --loop-stop guard, output clipping, per-call seeds, session_id prefix cache, release),
but on SWE-Gym tasks (gym_box sandboxes and grading) and with
  - several servers: --servers NAME1,NAME2 (each joins when its READY.json appears, so queued cluster jobs can join
    later) and/or --urls u1,u2; --concurrency tasks in flight per server; a task stays on one server;
  - tasks taken in list order once prefetch_gym.py has pulled and validated their image (gold resolves, unpatched
    does not); invalid tasks are skipped; the local image is dropped when the task is finished;
  - per-call loop records in RESULT.json (command hash, output hash, streak of identical command+output, nudged).
Results: /jfs/liuhanzuo/cot-research/antiloop/rollouts/<output>/<iid>/{RESULT.json,messages.json,patch.diff,test_output.txt}.
Rerun-safe: finished tasks are skipped; tasks cut by a server failure (INFRA_ERROR.json) are retried.
Thinking runs (2026-12-18): --thinking-history keep|drop, same message handling as run_swe_agent.py; per-call
reasoning_chars is recorded.
Usage: run_gym_agent.py --servers antiloop-s1,antiloop-s2 --tasks list.json --output RUN [--loop-nudge 3]
"""
import argparse, hashlib, itertools, json, shutil, subprocess, sys, threading, time, traceback, urllib.error, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent/'swe'))
import gym_box  # noqa: E402
import run_swe_agent as A  # noqa: E402   (agent prompt/tool/parsing/loop guard; its swe_box import is unused here)
from prefetch_gym import VALID_DIR  # noqa: E402

OUT = Path('/jfs/liuhanzuo/cot-research/antiloop/rollouts')
SERVE = Path('/jfs/liuhanzuo/cot-research/swe/serve')        # scripts/jobs/swe_server.sh writes READY.json here


def h(s):
    return hashlib.sha1(s.encode(errors='replace')).hexdigest()[:12]


def run_task(inst, args, url, out_root):
    iid = inst['instance_id']
    out = out_root/iid
    if (out/'RESULT.json').exists():
        return json.loads((out/'RESULT.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    (out/'INFRA_ERROR.json').unlink(missing_ok=True)
    run_dir = gym_box.ROOT/'runs'/args.output/iid
    shutil.rmtree(run_dir, ignore_errors=True)
    sid = args.session_prefix + f'gym:{iid}'
    model = 'dense-qwen38-27b'
    msgs = [dict(role='system', content=A.SYSTEM_BASE), dict(role='user', content=A.TASK.format(problem=inst['problem_statement']))]
    calls, t0, err, done, infra = [], time.time(), None, False, False
    loop, nudges, stop = [None, 0], 0, False
    strip = None
    try:
        box = gym_box.Box(iid, run_dir, offline=args.offline)
        strip = box.git_strip
        for n in (itertools.count() if args.max_calls <= 0 else range(args.max_calls)):
            if args.task_hours > 0 and time.time()-t0 > args.task_hours*3600:
                err = f'task time limit {args.task_hours} h'; break
            seed = (20261126+int(hashlib.sha256(f'{sid}:{n}'.encode()).hexdigest()[:8], 16)) % 2**31
            body = dict(model=model, messages=msgs, temperature=1., top_k=20, top_p=.95, seed=seed, stream=False, session_id=sid,
                        tools=A.TOOLS)
            try:
                v = A.post(url+'/v1/chat/completions', body, timeout=args.request_timeout or None)
            except urllib.error.HTTPError as e:
                err = f'HTTP {e.code}: {e.read()[:300].decode(errors="replace")}'
                infra = e.code >= 500
                break
            except (urllib.error.URLError, OSError) as e:
                err = f'connection: {type(e).__name__}: {str(e)[:200]}'; infra = True; break
            ch = v['choices'][0]; raw = ch['message']['content'] or ''
            before, sep, after = raw.rpartition('</think>')
            visible = after.strip() if sep else raw.strip()
            tool_calls = A.TOOL_CALL.findall(visible)
            rec = dict(index=n, finish=ch['finish_reason'], usage=v.get('usage'), tool_calls=len(tool_calls), hbcot=v.get('hbcot_metrics'),
                       reasoning_chars=len(before), cmds=[])
            calls.append(rec)
            th = getattr(args, 'thinking_history', 'raw')
            if th != 'raw' and sep:
                # thinking runs: same split as run_swe_agent.py (the template renders history thinking only from
                # reasoning_content); keep sends it back, drop keeps it in messages.json under a key the template ignores
                key = 'reasoning_content' if th == 'keep' else 'dropped_reasoning'
                msgs.append({'role': 'assistant', 'content': after.lstrip('\n'), key: before.strip()})
            else:
                msgs.append(dict(role='assistant', content=raw))
            if ch['finish_reason'] != 'stop':
                err = f"finish_reason={ch['finish_reason']}"; break
            if not tool_calls:
                done = True; break
            for blob in tool_calls:
                cmd = None
                try:
                    cmd = A.parse_call(blob)
                    code, text = box.run(cmd, timeout=args.cmd_timeout or None)
                    res = f'exit_code: {code}\n{A.clip(text)}'
                except Exception as exc:
                    res = f'error: invalid tool call ({type(exc).__name__}: {exc})'
                note = ''
                if cmd is not None and (args.loop_nudge > 0 or args.loop_stop > 0):
                    note, stop = A.loop_step(loop, cmd, res, args.loop_nudge, args.loop_stop)
                    nudges += bool(note)
                rec['cmds'].append(dict(cmd=h(cmd.strip()) if cmd is not None else None, out=h(res), streak=loop[1] if cmd is not None else 0,
                                        nudged=bool(note)))
                msgs.append(dict(role='tool', content=res + note))
            if stop:
                err = f'loop stop: same command and output {loop[1]} times'; break
        else:
            err = f'max calls {args.max_calls}'
        patch = box.diff()
    except Exception as exc:
        err = f'{type(exc).__name__}: {str(exc)[:300]}'
        patch = ''
        infra = True                                    # sandbox failure: retry on rerun
        (out/'traceback.txt').write_text(traceback.format_exc())
    finally:
        try:
            A.post(url+'/release', dict(model=model, session_id=sid), timeout=60)
        except Exception:
            pass
    (out/'messages.json').write_text(json.dumps(msgs, ensure_ascii=False))
    (out/'patch.diff').write_text(patch)
    if infra:
        info = dict(instance_id=iid, repo=inst['repo'], error=err, n_calls=len(calls), infra_error=True, url=url,
                    wall_seconds=round(time.time()-t0, 1))
        (out/'INFRA_ERROR.json').write_text(json.dumps(info, indent=1))
        shutil.rmtree(run_dir, ignore_errors=True)
        return dict(info, resolved=False, eval_error='infra', generated_tokens=0, patch_lines=0)
    ev = gym_box.ROOT/'runs'/args.output/(iid+'__eval')
    try:
        rep = gym_box.evaluate(inst, patch, ev)
        shutil.copy(ev/'test_output.txt', out/'test_output.txt')
        eval_err = None
    except Exception as exc:
        rep, eval_err = {}, f'{type(exc).__name__}: {str(exc)[:300]}'
    streaks = [c['streak'] for r in calls for c in r['cmds']]
    res = dict(instance_id=iid, repo=inst['repo'], version=inst['version'], arm='dense', url=url,
               resolved=bool(rep.get('resolved')), patch_applied=rep.get('patch_applied'), patch_lines=len(patch.splitlines()),
               submitted=done, error=err, eval_error=eval_err, calls=calls, n_calls=len(calls), wall_seconds=round(time.time()-t0, 1),
               loop_nudges=nudges, max_streak=max(streaks, default=0), loop_nudge=args.loop_nudge, loop_stop=args.loop_stop,
               offline=args.offline, git_strip=strip,
               generated_tokens=sum((c['usage'] or {}).get('completion_tokens', 0) for c in calls),
               final_prompt_tokens=(calls[-1]['usage'] or {}).get('prompt_tokens') if calls else None,
               report={k: v for k, v in rep.items() if k != 'tests_status'})
    if eval_err is None:
        (out/'RESULT.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    subprocess.run(['chmod', '-R', 'u+rwX', str(run_dir), str(ev)], capture_output=True)   # overlay dirs can lose user bits
    shutil.rmtree(run_dir, ignore_errors=True)
    shutil.rmtree(ev, ignore_errors=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--urls', default='', help='comma-separated server base URLs (used as given)')
    ap.add_argument('--servers', default='', help='comma-separated server NAMEs (scripts/jobs/swe_server.sh); each joins '
                    'when its READY.json appears and leaves on STOP/FATAL or repeated connection failures')
    ap.add_argument('--tasks', required=True); ap.add_argument('--output', required=True)
    ap.add_argument('--concurrency', type=int, default=24, help='tasks in flight per server')
    ap.add_argument('--max-calls', type=int, default=100)
    ap.add_argument('--loop-nudge', type=int, default=0); ap.add_argument('--loop-stop', type=int, default=0)
    ap.add_argument('--cmd-timeout', type=int, default=180); ap.add_argument('--task-hours', type=float, default=4.0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--session-prefix', default='')
    ap.add_argument('--request-timeout', type=float, default=3600)
    ap.add_argument('--keep-images', action='store_true', help='do not drop the local image after a task')
    ap.add_argument('--thinking-history', choices=['raw', 'keep', 'drop'], default='raw',
                    help="as in run_swe_agent.py (2026-12-18): raw = store replies as returned (thinking-off runs, unchanged); "
                         "with a thinking server, keep = earlier thinking goes back as reasoning_content, drop = not sent back")
    ap.add_argument('--prefetch-done', help='prefetcher done marker (default <output dir>/PREFETCH_DONE.json)')
    ap.add_argument('--pause-frac', type=float, default=0.6, help='take no new task while anon+shmem memory is above this share of memory.max (0 = off)')
    ap.add_argument('--offline', action='store_true',
                    help='12-19: agent sandboxes without network and with git history cut back to the base commit '
                         '(gym_box.Box offline=True, swe_box.STRIP_FUTURE_GIT); grading stays online')
    args = ap.parse_args()
    urls = [u.strip().rstrip('/') for u in args.urls.split(',') if u.strip()]
    names = [n.strip() for n in args.servers.split(',') if n.strip()]
    assert urls or names, 'give --urls or --servers'
    insts = gym_box.load_instances()
    ids = json.load(open(args.tasks))[:args.limit or None]
    out_root = OUT/args.output
    out_root.mkdir(parents=True, exist_ok=True)
    run_path = out_root/'RUN.json'
    run_info = dict(vars(args), n=len(ids), started=time.time())
    if run_path.exists():
        run_info['started'] = min(json.loads(run_path.read_text())['started'], run_info['started'])
        run_info['resumed_at'] = time.time()
    run_path.write_text(json.dumps(run_info, indent=1))
    lock, taken, rows, skipped, infra_n = threading.Lock(), set(), [], set(), {}
    finished = {i for i in ids if (out_root/i/'RESULT.json').exists()}
    valid = {}                       # iid -> bool, once its validation file exists
    t0, last_ready = time.time(), [time.time()]

    def is_valid(i):
        if i not in valid:
            vf = VALID_DIR/(i+'.json')
            if not vf.exists():
                return None
            valid[i] = bool(json.loads(vf.read_text())['valid'])
        return valid[i]

    def mem_high():
        """non-reclaimable memory of this container above --pause-frac of its limit: take no new task for now"""
        try:
            stat = dict(l.split() for l in open('/sys/fs/cgroup/memory.stat').read().splitlines())
            raw = open('/sys/fs/cgroup/memory.max').read().strip()
            return raw != 'max' and (int(stat.get('anon', 0)) + int(stat.get('shmem', 0))) > args.pause_frac * int(raw)
        except (OSError, ValueError):
            return False

    def next_task():
        """First task in list order that is not finished/taken and whose image is validated and present.
        Returns an iid, 'WAIT' (something may still become ready) or None (nothing left)."""
        if args.pause_frac > 0 and mem_high():
            return 'WAIT'
        with lock:
            waiting = 0
            for i in ids:
                if i in taken or i in skipped or i in finished:
                    continue
                v = is_valid(i)
                if v is False:
                    skipped.add(i); continue
                if v is None or not (gym_box.IMG/i/'.ok').exists():
                    waiting += 1
                    if waiting >= 150:       # the prefetcher works in list order; no need to scan further
                        break
                    continue
                taken.add(i); last_ready[0] = time.time()
                return i
            return 'WAIT' if waiting else None

    def stalled():
        """prefetcher finished and nothing became ready for 10 min (remaining tasks failed to pull)"""
        return Path(args.prefetch_done or out_root/'PREFETCH_DONE.json').exists() and time.time()-last_ready[0] > 600

    servers = {}                     # url -> dict(name, alive threads, mtime)

    def worker(url, name):
        fails = 0
        try:
            while True:
                if name and ((SERVE/name/'STOP').exists() or (SERVE/name/'FATAL.json').exists()):
                    return
                i = next_task()
                if i is None or (i == 'WAIT' and stalled()):
                    return
                if i == 'WAIT':
                    time.sleep(20); continue
                try:
                    r = run_task(insts[i], args, url, out_root)
                except Exception as exc:
                    r = dict(instance_id=i, resolved=False, n_calls=0, generated_tokens=0, patch_lines=0, error=f'runner: {exc}',
                             eval_error='runner', wall_seconds=0)
                ok = (out_root/i/'RESULT.json').exists()
                if ok and not args.keep_images:
                    gym_box.drop(i)
                with lock:
                    rows.append(r)
                    if ok:
                        finished.add(i)
                    print(f"[{len(rows)}] {i} {'RESOLVED' if r['resolved'] else 'no'} calls={r['n_calls']} nudges={r.get('loop_nudges')} "
                          f"max_streak={r.get('max_streak')} gen={r['generated_tokens']} patch={r['patch_lines']} err={r['error']} "
                          f"eval_err={r['eval_error']} {r['wall_seconds']}s {name or url}", flush=True)
                    taken.discard(i)
                    if not ok:
                        infra_n[i] = infra_n.get(i, 0) + 1
                        if infra_n[i] >= 3:
                            skipped.add(i)  # give up in this process; a rerun retries it
                conn = str(r.get('error') or '').startswith(('connection', 'HTTP 5'))
                fails = fails + 1 if conn else 0
                if fails >= 3:
                    print(f'server {name or url}: 3 connection failures in a row; worker leaves', flush=True)
                    return
                if not ok:
                    time.sleep(60)
        finally:
            with lock:
                servers[url]['alive'] -= 1

    def add_server(url, name, mtime=None):
        with lock:
            s = servers.setdefault(url, dict(name=name, alive=0, mtime=None))
            if s['alive'] > 0:
                return
            s['alive'], s['mtime'] = args.concurrency, mtime
        print(f'server {name or url} joins at {url} with {args.concurrency} workers', flush=True)
        for _ in range(args.concurrency):
            threading.Thread(target=worker, args=(url, name), daemon=True).start()

    for u in urls:
        add_server(u, None)
    while True:
        for n in names:
            rf = SERVE/n/'READY.json'
            if not rf.exists() or (SERVE/n/'STOP').exists() or (SERVE/n/'FATAL.json').exists():
                continue
            try:
                u = json.loads(rf.read_text())['url']
                s = servers.get(u)
                if s and (s['alive'] > 0 or s['mtime'] == rf.stat().st_mtime):
                    continue            # running, or the same server instance already failed
                urllib.request.urlopen(u, timeout=10).read()
                add_server(u, n, rf.stat().st_mtime)
            except Exception:
                pass
        with lock:
            alive = sum(s['alive'] for s in servers.values())
            left = [i for i in ids if i not in finished and i not in skipped]
        if not left or (stalled() and not taken):
            break
        if not alive and not names:
            break
        time.sleep(30)
    while True:                         # let in-flight tasks finish
        with lock:
            if not taken:
                break
        time.sleep(30)
    done = [json.loads((out_root/i/'RESULT.json').read_text()) for i in ids if (out_root/i/'RESULT.json').exists()]
    summ = dict(n_tasks=len(ids), graded=len(done), resolved=sum(r['resolved'] for r in done),
                resolved_rate=round(sum(r['resolved'] for r in done)/max(1, len(done)), 4),
                invalid_skipped=sum(1 for i in ids if valid.get(i) is False), not_finished=len(ids)-len(done),
                wall_seconds=round(time.time()-t0))
    (out_root/'SUMMARY.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)


if __name__ == '__main__':
    main()
