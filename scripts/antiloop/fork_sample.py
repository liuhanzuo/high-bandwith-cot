"""Branch sampling at loop states of SWE-Gym rollouts: anti-loop DPO data (2026-12-04).

A loop state is the first call of a run of identical (command, output) calls (streak 2 in RESULT.json: the call
repeats the previous command and gets the same output). At each loop state:
  1. replay the commands of all earlier calls in a fresh sandbox (records how many outputs match the rollout);
  2. sample K next assistant turns for the same context (the server is started with a high temperature);
     the context is the rollout's messages before the repeated turn, with harness nudge notes removed;
  3. every alternative whose command differs from the repeated one runs in its own copy of the replayed sandbox and
     continues for up to H calls (no nudges); a reply without a tool call ends it and its patch is graded;
  4. score = 3*resolved + 1*finished + distinct share of (command, output) pairs - 2*looped (streak >= 3 again).
The rejected turn is the rollout's repeated turn; build_dpo_pairs.py turns the best alternatives into pairs.

Output: /jfs/liuhanzuo/cot-research/antiloop/forks/<run>/<iid>__c<call>.json (rerun-safe: existing states skipped).
Usage: fork_sample.py --rollouts gym1000-ar-nudge3 --run RUN --url http://127.0.0.1:8720 [--k 8] [--horizon 15]
                      [--shard S --num-shards N] [--states-parallel 3] [--max-states-per-task 2]
"""
import argparse, hashlib, json, re, shutil, subprocess, sys, threading, time, traceback, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent/'swe'))
import gym_box  # noqa: E402
import run_swe_agent as A  # noqa: E402

ROLL = Path('/jfs/liuhanzuo/cot-research/antiloop/rollouts')
FORK = Path('/jfs/liuhanzuo/cot-research/antiloop/forks')
NOTE = '\n\n[harness note]'
MODEL = 'dense-qwen38-27b'


def h(s):
    return hashlib.sha1(s.encode(errors='replace')).hexdigest()[:12]


def strip_note(text):
    i = text.find(NOTE)
    return text if i < 0 else text[:i]


def commands(raw):
    """bash commands of one assistant turn (None for a call that does not parse)."""
    before, sep, after = raw.rpartition('</think>')
    visible = after.strip() if sep else raw.strip()
    out = []
    for blob in A.TOOL_CALL.findall(visible):
        try:
            out.append(A.parse_call(blob))
        except Exception:
            out.append(None)
    return out


def loop_states(res, max_states, gap=10):
    """call indices with streak == 2 (first repeat), at least `gap` calls apart."""
    states = []
    for rec in res['calls']:
        if any(c.get('streak') == 2 for c in rec.get('cmds', [])):
            if not states or rec['index'] - states[-1] >= gap:
                states.append(rec['index'])
    return states[:max_states]


def tool_result(box, cmd, timeout):
    if cmd is None:
        return 'error: invalid tool call'
    code, text = box.run(cmd, timeout=timeout)
    return f'exit_code: {code}\n{A.clip(text)}'


def copy_overlay(src, dst):
    subprocess.run(['chmod', '-R', 'u+rwX', str(src/'ov')], capture_output=True)
    (dst/'ov').mkdir(parents=True, exist_ok=True)
    r = subprocess.run(['cp', '-a', str(src/'ov')+'/.', str(dst/'ov')], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f'overlay copy failed: {r.stderr[-300:]}')


def ask(url, msgs, sid, timeout):
    body = dict(model=MODEL, messages=msgs, stream=False, session_id=sid, tools=A.TOOLS)
    v = A.post(url+'/v1/chat/completions', body, timeout=timeout)
    ch = v['choices'][0]
    return ch['message']['content'] or '', ch['finish_reason']


def continue_alt(inst, args, url, base_dir, alt_dir, ctx, raw, prev_key, sid):
    """Run alternative turn `raw` in a copy of the replayed sandbox and continue up to args.horizon calls."""
    copy_overlay(base_dir, alt_dir)
    box = gym_box.Box(inst['instance_id'], alt_dir)
    msgs = list(ctx)
    loop = [prev_key, 1 if prev_key else 0]
    keys, max_streak, finished, finish_reason, n = [], 0, False, 'stop', 0
    turn = raw
    try:
        while True:
            msgs.append(dict(role='assistant', content=turn))
            cmds = commands(turn)
            if not cmds:
                finished = True; break
            for cmd in cmds:
                res = tool_result(box, cmd, args.cmd_timeout)
                A.loop_step(loop, cmd if cmd is not None else '', res, 0, 0)
                keys.append((h((cmd or '').strip()), h(res)))
                max_streak = max(max_streak, loop[1])
                msgs.append(dict(role='tool', content=res))
            n += 1
            if n >= args.horizon or max_streak >= 3:
                break
            turn, finish_reason = ask(url, msgs, sid, args.request_timeout)
            if finish_reason != 'stop':
                break
        patch = box.diff()
    finally:
        try:
            A.post(url+'/release', dict(model=MODEL, session_id=sid), timeout=60)
        except Exception:
            pass
    resolved = None
    if finished:
        ev = alt_dir.parent/(alt_dir.name+'__eval')
        try:
            resolved = bool(gym_box.evaluate(inst, patch, ev).get('resolved'))
        except Exception as exc:
            resolved = None
            print(f'eval error {inst["instance_id"]}: {exc}', flush=True)
        shutil.rmtree(ev, ignore_errors=True)
    distinct = len(set(keys)) / max(1, len(keys))
    score = 3*bool(resolved) + 1*finished + distinct - 2*(max_streak >= 3)
    return dict(calls=n, max_streak=max_streak, finished=finished, resolved=resolved, distinct=round(distinct, 3),
                patch_lines=len(patch.splitlines()), finish_reason=finish_reason, score=round(score, 3),
                continuation=msgs[len(ctx)+1:])


def fork_state(inst, args, url, res, msgs, call, out_path):
    iid = inst['instance_id']
    asst = [i for i, m in enumerate(msgs) if m['role'] == 'assistant']
    if call >= len(asst):
        return None
    cut = asst[call]
    ctx = [dict(m, content=strip_note(m['content'])) if m['role'] == 'tool' else m for m in msgs[:cut]]
    rejected = msgs[cut]['content']
    rej_cmds = [c.strip() if c else None for c in commands(rejected)]
    root = gym_box.ROOT/'forks'/args.run/f'{iid}__c{call}'
    shutil.rmtree(root, ignore_errors=True)
    base = root/'base'
    t0 = time.time()
    try:
        box = gym_box.Box(iid, base)
        recs = {r['index']: r for r in res['calls']}
        matched = total = 0
        prev_key = None
        for j in range(call):
            for k, cmd in enumerate(commands(msgs[asst[j]]['content'])):
                out = tool_result(box, cmd, args.cmd_timeout)
                want = (recs.get(j, {}).get('cmds') or [{}]*(k+1))
                want = want[k].get('out') if k < len(want) else None
                total += 1; matched += (h(out) == want)
                prev_key = (cmd or '').strip() + '\x00' + out
        replay = dict(matched=matched, total=total, seconds=round(time.time()-t0))
        alts = []
        lock = threading.Lock()

        def one(k):
            sid = f'fork:{args.run}:{iid}:{call}:{k}'
            try:
                raw, fr = ask(url, ctx, sid, args.request_timeout)
            except Exception as exc:
                return dict(k=k, error=f'{type(exc).__name__}: {str(exc)[:200]}')
            cmds = [c.strip() if c else None for c in commands(raw)]
            entry = dict(k=k, raw=raw, finish_reason=fr, same_as_rejected=(cmds == rej_cmds and bool(cmds)))
            if fr != 'stop' or entry['same_as_rejected']:
                return entry
            # prev key in loop_step's format: (command, output) of the last replayed call
            pk = None
            if prev_key is not None:
                c, _, o = prev_key.partition('\x00')
                pk = (c, o)
            try:
                entry.update(continue_alt(inst, args, url, base, root/f'alt{k}', ctx, raw, pk, sid+':c'))
            except Exception as exc:
                entry['error'] = f'{type(exc).__name__}: {str(exc)[:200]}'
            return entry

        with ThreadPoolExecutor(args.k) as ex:
            alts = list(ex.map(one, range(args.k)))
        good = [a for a in alts if 'score' in a and a['max_streak'] < 3]
        chosen = max(good, key=lambda a: a['score'])['k'] if good else None
        rec = dict(instance_id=iid, run=args.rollouts, call=call, rollout_resolved=res.get('resolved'),
                   rollout_calls=res.get('n_calls'), replay=replay, context=ctx, rejected=rejected,
                   alternatives=alts, chosen=chosen, seconds=round(time.time()-t0), k=args.k, horizon=args.horizon)
        out_path.write_text(json.dumps(rec, ensure_ascii=False))
        return rec
    finally:
        subprocess.run(['chmod', '-R', 'u+rwX', str(root)], capture_output=True)
        shutil.rmtree(root, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rollouts', required=True); ap.add_argument('--run', required=True); ap.add_argument('--url', required=True)
    ap.add_argument('--k', type=int, default=8); ap.add_argument('--horizon', type=int, default=15)
    ap.add_argument('--max-states-per-task', type=int, default=2); ap.add_argument('--states-parallel', type=int, default=3)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--cmd-timeout', type=int, default=180); ap.add_argument('--request-timeout', type=float, default=3600)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--ids', help='json list of instance ids to use')
    args = ap.parse_args()
    insts = gym_box.load_instances()
    out_dir = FORK/args.run; out_dir.mkdir(parents=True, exist_ok=True)
    roll = ROLL/args.rollouts
    ids = json.load(open(args.ids)) if args.ids else sorted(p.parent.name for p in roll.glob('*/RESULT.json'))
    ids = [i for j, i in enumerate(ids) if j % args.num_shards == args.shard]
    jobs = []
    for iid in ids:
        res = json.loads((roll/iid/'RESULT.json').read_text())
        if res.get('max_streak', 0) < 2:
            continue
        for call in loop_states(res, args.max_states_per_task):
            p = out_dir/f'{iid}__c{call}.json'
            if not p.exists():
                jobs.append((iid, call, p))
    jobs = jobs[:args.limit or None]
    print(json.dumps(dict(states=len(jobs), tasks=len({j[0] for j in jobs}))), flush=True)
    done = [0]
    lock = threading.Lock()

    def run(job):
        iid, call, p = job
        try:
            msgs = json.loads((roll/iid/'messages.json').read_text())
            res = json.loads((roll/iid/'RESULT.json').read_text())
            gym_box.pull(iid)
            rec = fork_state(insts[iid], args, args.url, res, msgs, call, p)
        except Exception as exc:
            print(f'{iid} c{call} FAILED {type(exc).__name__}: {str(exc)[:300]}\n{traceback.format_exc()[-1500:]}', flush=True)
            return
        with lock:
            done[0] += 1
            if rec:
                alts = rec['alternatives']
                same = sum(bool(a.get('same_as_rejected')) for a in alts)
                cont = [a for a in alts if 'score' in a]
                print(f"[{done[0]}/{len(jobs)}] {iid} c{call} replay {rec['replay']['matched']}/{rec['replay']['total']} "
                      f"same_as_rejected {same}/{len(alts)} continued {len(cont)} looped_again "
                      f"{sum(a['max_streak'] >= 3 for a in cont)} finished {sum(a['finished'] for a in cont)} "
                      f"resolved {sum(bool(a['resolved']) for a in cont)} chosen {rec['chosen']} {rec['seconds']}s", flush=True)

    with ThreadPoolExecutor(args.states_parallel) as ex:
        list(ex.map(run, jobs))


if __name__ == '__main__':
    main()
