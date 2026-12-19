"""SWE-bench Verified with a bash-tool agent (copied from the CoAgent harness, 2026-11-26; used here to drive
scripts/swe/block_server.py — results go to /jfs/liuhanzuo/cot-research/swe/results/<output>).

Agent (mini-swe-agent style): the model sees the issue and works in the task's official environment
(swe_box.Box: rootless singularity, /testbed, per-run overlay) through one `bash` tool; every call is a fresh shell
(files persist, shell state does not). It stops when it replies without a tool call, after --max-calls model calls,
or when the service refuses (context full). Whatever the run leaves in /testbed (git diff against HEAD) is the
submitted patch and is graded with the official SWE-bench eval script and grader in a fresh sandbox (swe_box.evaluate).
Sampling as in the other agent runs: temperature 1, top_p .95, top_k 20, thinking on, no max_tokens.
hbcot (2026-12-02): --tool-format native (default here) passes `tools` to the server, which renders them with the
model's own chat template (Qwen3.8 native XML calls: <function=bash><parameter=command>...); the CoAgent JSON
prompt (--tool-format json) made the non-thinking model emit unescaped quotes / mixed formats (smoke: 1 of 3 runs
had 100/100 invalid calls). Both formats are parsed in either mode. Per-call server metrics (hbcot_metrics) are kept.
K12V: --arm coagent --tag v6top12 | v6top24 | ... (session tag picks the selector policy; coagent_boundary multi_tool).
Results: C/bench_results/<output>/<instance_id>/RESULT.json (+ messages.json, patch.diff, test_output.txt),
<output>/SUMMARY.json. Rerun-safe (finished tasks are skipped).
Usage: run_swe_agent.py --arm dense|coagent --url URL --output swe1126_dense --ids ids.json [--tag v6top12] [--concurrency 64] [--data tasks.jsonl]
"""
import argparse, hashlib, itertools, json, os, re, shutil, subprocess, sys, threading, time, traceback, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
C = HERE.parent
sys.path.insert(0, str(HERE))
import swe_box  # noqa: E402

DATA = Path('/jfs/liuhanzuo/datasets/swebench_verified/test.jsonl')
OUT_CHARS = 10000
TOOLS = [dict(type='function', function=dict(
    name='bash', description='Run a bash command in /testbed and return its exit code and output (stdout and stderr together). '
                             'Each call starts a fresh shell: files you write persist, but cd, variables and activated environments do not.',
    parameters=dict(type='object', properties=dict(command=dict(type='string', description='The bash command to run.')), required=['command'])))]
TOOL_BLOCK = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>"""
SYSTEM_BASE = "You are an expert software engineer who fixes bugs in real code repositories by working in a shell."
SYSTEM = SYSTEM_BASE+"\n\n"+TOOL_BLOCK
TASK = """<issue>
{problem}
</issue>

The repository with this issue is checked out at /testbed, which is the working directory of every command. Change non-test source files in /testbed so that the issue is resolved.

Recommended workflow:
1. Find and read the relevant code.
2. Write a small script that reproduces the issue and run it.
3. Edit the source code to fix the issue.
4. Run your script again to confirm the fix, and think about edge cases.

Rules:
- Do not modify, add or delete test files; hidden tests will check your change.
- Commands must not be interactive (no vim, nano, less, or anything waiting for input). Edit files with sed, python, or cat <<'EOF' > file.
- Each command runs in a fresh shell in /testbed; the project's Python environment is already active.
- When you are done, reply with a short summary of the change and no tool call."""
TOOL_CALL = re.compile(r'<tool_call>\s*(.*?)\s*</tool_call>', re.S)
XML_FUNCTION = re.compile(r'<function=([^>\s]+)>\s*(.*?)\s*</function>', re.S)
XML_PARAMETER = re.compile(r'<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>', re.S)


def parse_call(blob):
    """Return the bash command of one <tool_call> body (native XML or JSON); raise ValueError otherwise."""
    m = XML_FUNCTION.search(blob)
    if m:
        name, params = m.group(1), dict(XML_PARAMETER.findall(m.group(2)))
    else:
        call = json.loads(blob)
        name, params = call.get('name'), call.get('arguments') or {}
        if isinstance(params, str):
            params = json.loads(params)
    if name != 'bash':
        raise ValueError(f'unknown tool {name!r}; the only tool is bash')
    if not isinstance(params.get('command'), str):
        raise ValueError('missing string parameter "command"')
    return params['command']
lock = threading.Lock()


def post(url, body, timeout=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def clip(s):
    return s if len(s) <= OUT_CHARS else s[:OUT_CHARS//2]+f'\n...[{len(s)-OUT_CHARS} characters cut]...\n'+s[-OUT_CHARS//2:]


LOOP_NOTE = ("\n\n[harness note] You have run this exact command {n} times in a row and got the same output each time. "
             "Repeating it will not change anything. Try a different approach (read other code, change your fix, or "
             "run a different check); if your fix is complete, reply without a tool call to finish.")


def loop_step(state, cmd, res, nudge_every, stop_at):
    """Repetition guard. state = [last (cmd, output), streak]. Returns (text to append to the tool output, stop?).
    A streak counts consecutive tool calls with the same command AND the same output (no progress at all)."""
    key = (cmd.strip(), res)
    state[1] = state[1] + 1 if key == state[0] else 1
    state[0] = key
    note = LOOP_NOTE.format(n=state[1]) if nudge_every > 0 and state[1] % nudge_every == 0 else ''
    return note, stop_at > 0 and state[1] >= stop_at


def run_task(inst, args, out_root):
    iid = inst['instance_id']
    out = out_root/iid
    if (out/'RESULT.json').exists():
        return json.loads((out/'RESULT.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    (out/'INFRA_ERROR.json').unlink(missing_ok=True)
    run_dir = swe_box.ROOT/'runs'/args.output/iid
    shutil.rmtree(run_dir, ignore_errors=True)
    sid = args.session_prefix + (f'swe:{iid}' if args.arm == 'dense' else f'swe-{args.tag}:{iid}')
    model = 'dense-qwen38-27b' if args.arm == 'dense' else 'comem-k12v'
    system = SYSTEM_BASE if args.tool_format == 'native' else SYSTEM.format(tools=json.dumps(TOOLS[0], ensure_ascii=False))
    msgs = [dict(role='system', content=system),
            dict(role='user', content=TASK.format(problem=inst['problem_statement']))]
    calls, t0, err, done, infra = [], time.time(), None, False, False
    loop, nudges, stop = [None, 0], 0, False
    strip = None
    try:
        box = swe_box.Box(iid, run_dir, offline=args.offline)
        strip = box.git_strip
        for n in (itertools.count() if args.max_calls <= 0 else range(args.max_calls)):
            if args.task_hours > 0 and time.time()-t0 > args.task_hours*3600:
                err = f'task time limit {args.task_hours} h'; break
            seed = (20261126+int(hashlib.sha256(f'{sid}:{n}'.encode()).hexdigest()[:8], 16)) % 2**31
            body = dict(model=model, messages=msgs, temperature=1., top_k=20, top_p=.95, seed=seed, stream=False, session_id=sid)
            if args.arm == 'coagent':
                body['coagent_boundary'] = 'multi_tool'
            if args.tool_format == 'native':
                body['tools'] = TOOLS
            try:
                v = post(args.url+'/v1/chat/completions', body, timeout=args.request_timeout or None)
            except urllib.error.HTTPError as e:
                err = f'HTTP {e.code}: {e.read()[:300].decode(errors="replace")}'
                infra = e.code >= 500                 # server failure, not the model's: retry on rerun
                break
            except (urllib.error.URLError, OSError) as e:  # connection refused / timeout: server gone
                err = f'connection: {type(e).__name__}: {str(e)[:200]}'; infra = True; break
            ch = v['choices'][0]; raw = ch['message']['content'] or ''
            before, sep, after = raw.rpartition('</think>')
            visible = after.strip() if sep else raw.strip()
            tool_calls = TOOL_CALL.findall(visible)
            mt = v.get('coagent_metrics') or {}
            calls.append(dict(index=n, finish=ch['finish_reason'], usage=v.get('usage'), reasoning_chars=len(before), tool_calls=len(tool_calls),
                              chunks=mt.get('candidate_history_chunks'), picked=mt.get('selected_chunks'),
                              prompt_tokens_read=mt.get('prompt_tokens'), request_s=mt.get('request_wall_seconds'),
                              full_history_tokens=mt.get('full_history_tokens'), selected_history_tokens=mt.get('selected_history_tokens'),
                              selector=mt.get('selector'), selector_policy=mt.get('selector_policy'),
                              hbcot=v.get('hbcot_metrics')))
            if args.thinking_history != 'raw' and sep:
                # thinking runs (2026-12-16): the Qwen3.8 template renders history thinking only from
                # message.reasoning_content, as '<think>\n' + reasoning|trim + '\n</think>\n\n' + content, so the raw
                # '...</think>\n\n<tool_call>' must be split or the history renders as an empty think block followed by
                # the reasoning and a stray '</think>'. keep: send it back (the template keeps every turn after the
                # issue). drop: the model sees only its earlier calls; the text stays in messages.json under a key the
                # template ignores.
                key = 'reasoning_content' if args.thinking_history == 'keep' else 'dropped_reasoning'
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
                    cmd = parse_call(blob)
                    code, text = box.run(cmd, timeout=args.cmd_timeout or None)
                    res = f'exit_code: {code}\n{clip(text)}'
                except Exception as exc:
                    res = f'error: invalid tool call ({type(exc).__name__}: {exc})'
                if cmd is not None and (args.loop_nudge > 0 or args.loop_stop > 0):
                    note, stop = loop_step(loop, cmd, res, args.loop_nudge, args.loop_stop)
                    nudges += bool(note)
                    res += note
                msgs.append(dict(role='tool', content=res))
            if stop:
                err = f'loop stop: same command and output {loop[1]} times'; break
        else:
            err = f'max calls {args.max_calls}'
        patch = box.diff()
    except Exception as exc:
        err = f'{type(exc).__name__}: {str(exc)[:300]}'
        patch = ''
        infra = infra or isinstance(exc, swe_box.SetupError)    # offline box not prepared: retry on rerun
        (out/'traceback.txt').write_text(traceback.format_exc())
    finally:
        try:
            post(args.url+'/release', dict(model=model, session_id=sid), timeout=60)
        except Exception:
            pass
    (out/'messages.json').write_text(json.dumps(msgs, ensure_ascii=False))
    (out/'patch.diff').write_text(patch)
    if infra:   # not graded and no RESULT.json: a rerun with the same --output retries this task from scratch
        info = dict(instance_id=iid, repo=inst['repo'], arm=args.arm, error=err, n_calls=len(calls), infra_error=True,
                    wall_seconds=round(time.time()-t0, 1))
        (out/'INFRA_ERROR.json').write_text(json.dumps(info, indent=1))
        subprocess.run(['chmod', '-R', 'u+rwX', str(run_dir)], capture_output=True)
        shutil.rmtree(run_dir, ignore_errors=True)
        return dict(info, resolved=False, eval_error='infra', generated_tokens=0, patch_lines=0)
    try:
        rep = swe_box.evaluate(inst, patch, swe_box.ROOT/'runs'/args.output/(iid+'__eval'))
        shutil.copy(swe_box.ROOT/'runs'/args.output/(iid+'__eval')/'test_output.txt', out/'test_output.txt')
        eval_err = None
    except Exception as exc:
        rep, eval_err = {}, f'{type(exc).__name__}: {str(exc)[:300]}'
    res = dict(instance_id=iid, repo=inst['repo'], difficulty=inst.get('difficulty'), arm=args.arm, tag=args.tag,
               resolved=bool(rep.get('resolved')), patch_applied=rep.get('patch_applied'), patch_lines=len(patch.splitlines()),
               submitted=done, error=err, eval_error=eval_err, calls=calls, n_calls=len(calls), wall_seconds=round(time.time()-t0, 1),
               loop_nudges=nudges, offline=args.offline, git_strip=strip,
               generated_tokens=sum((c['usage'] or {}).get('completion_tokens', 0) for c in calls),
               final_prompt_tokens=(calls[-1]['usage'] or {}).get('prompt_tokens') if calls else None,
               report={k: v for k, v in rep.items() if k != 'tests_status'})
    if eval_err is None:
        (out/'RESULT.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    # 12-19: the overlay's work/work directory comes back without user bits, so rmtree left every run dir behind
    # (128 on /scratch/swe/runs for the first 64 dev tasks); restore them first, as run_gym_agent.py does
    subprocess.run(['chmod', '-R', 'u+rwX', str(run_dir), str(swe_box.ROOT/'runs'/args.output/(iid+'__eval'))], capture_output=True)
    shutil.rmtree(run_dir, ignore_errors=True)
    shutil.rmtree(swe_box.ROOT/'runs'/args.output/(iid+'__eval'), ignore_errors=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['dense', 'coagent'], required=True); ap.add_argument('--url', required=True)
    ap.add_argument('--output', required=True); ap.add_argument('--ids', required=True); ap.add_argument('--tag', default='')
    ap.add_argument('--concurrency', type=int, default=64); ap.add_argument('--max-calls', type=int, default=100)
    ap.add_argument('--loop-nudge', type=int, default=0,
                    help='append a note to the tool output every N consecutive identical calls (same command + output); 0 = off')
    ap.add_argument('--loop-stop', type=int, default=0,
                    help='end the task (grade the current diff) after N consecutive identical calls; 0 = off')
    ap.add_argument('--cmd-timeout', type=int, default=180); ap.add_argument('--task-hours', type=float, default=4.0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--session-prefix', default='')
    ap.add_argument('--tool-format', choices=['native', 'json'], default='native')
    ap.add_argument('--request-timeout', type=float, default=3600, help='seconds per model call (0 = none)')
    ap.add_argument('--thinking-history', choices=['raw', 'keep', 'drop'], default='raw',
                    help="raw: store each reply as returned (thinking-off runs, unchanged); with a thinking server, "
                         "keep: earlier turns' thinking goes back as reasoning_content; drop: it is not sent back")
    ap.add_argument('--data', default=str(DATA),
                    help='task jsonl (default: SWE-bench Verified); 12-19: the dev set (SWE-bench test minus Verified) reads '
                         '/jfs/liuhanzuo/datasets/swebench_test/test.jsonl with --ids /jfs/liuhanzuo/cot-research/swe/ids_dev100.json')
    ap.add_argument('--offline', action='store_true',
                    help='12-19: agent sandboxes without network and with git history cut back to the base commit '
                         '(swe_box.Box offline=True, swe_box.STRIP_FUTURE_GIT); grading stays online')
    args = ap.parse_args()
    assert args.arm == 'dense' or args.tag, '--tag needed for the coagent arm'
    want = json.load(open(args.ids))
    byid = {json.loads(l)['instance_id']: json.loads(l) for l in open(args.data)}
    insts = [byid[i] for i in want][:args.limit or None]
    out_root = Path('/jfs/liuhanzuo/cot-research/swe/results')/args.output   # this project's results, not CoAgent's
    out_root.mkdir(parents=True, exist_ok=True)
    run_path = out_root/'RUN.json'
    run_info = dict(vars(args), n=len(insts), started=time.time())
    if run_path.exists():
        run_info['started'] = min(json.loads(run_path.read_text())['started'], run_info['started'])
        run_info['resumed_at'] = time.time()
    run_path.write_text(json.dumps(run_info, indent=1))
    t0, rows = time.time(), []

    def one(inst):
        r = run_task(inst, args, out_root)
        with lock:
            rows.append(r)
            print(f"[{len(rows)}/{len(insts)}] {r['instance_id']} {'RESOLVED' if r['resolved'] else 'no'} calls={r['n_calls']} "
                  f"gen={r['generated_tokens']} patch={r['patch_lines']} err={r['error']} eval_err={r['eval_error']} {r['wall_seconds']}s", flush=True)
        return r
    with ThreadPoolExecutor(args.concurrency) as ex:
        list(ex.map(one, insts))
    ok = [r for r in rows if r['eval_error'] is None]
    infra = [r['instance_id'] for r in rows if r.get('infra_error')]
    summ = dict(arm=args.arm, tag=args.tag, n=len(insts), graded=len(ok), resolved=sum(r['resolved'] for r in ok),
                resolved_rate=round(sum(r['resolved'] for r in ok)/max(1, len(ok)), 4), submitted=sum(r['submitted'] for r in ok),
                errors=dict(sorted({e: sum(1 for r in ok if (r['error'] or '').split(':')[0] == e) for e in {(r['error'] or '').split(':')[0] for r in ok}}.items())),
                eval_errors=len(rows)-len(ok)-len(infra), infra_errors=len(infra), infra_ids=infra,
                wall_seconds=round(time.time()-t0))
    (out_root/'SUMMARY.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == '__main__':
    main()
