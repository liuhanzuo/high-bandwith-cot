"""Loop statistics of agent rollouts (2026-12-04). Reads <run>/<iid>/{RESULT.json,messages.json} (run_gym_agent.py; the
format of scripts/swe/run_swe_agent.py works too). A step = one bash call with its output (harness nudge note removed).
  loop          >= --loop-len consecutive steps with the same command (stripped) AND the same output
  nudge reply   the assistant turn right after a tool output carrying the harness nudge: changed command / finished
                (no tool call) / same command again
  DeLoop pair   per repeat episode (>= 2 identical consecutive steps): context = messages up to the first step's output,
                rejected = the assistant turn that repeated it, chosen = the first later assistant turn whose command
                differs from the repeated one (or that finishes without a tool call), from the same rollout
Usage: analyze_rollouts.py RUN_DIR [--dump-pairs pairs.jsonl] [--json out.json]
"""
import argparse, collections, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'swe'))
import run_swe_agent as A  # noqa: E402

NOTE = '\n\n[harness note]'


def turns(msgs):
    """[(msg_index, [cmd or None per call], [output per call], nudged)] for every assistant message."""
    out = []
    for k, m in enumerate(msgs):
        if m['role'] != 'assistant':
            continue
        raw = m['content'] or ''
        before, sep, after = raw.rpartition('</think>')
        blobs = A.TOOL_CALL.findall(after.strip() if sep else raw.strip())
        cmds = []
        for b in blobs:
            try:
                cmds.append(A.parse_call(b).strip())
            except Exception:
                cmds.append(None)
        outs, nudged, j = [], False, k+1
        while j < len(msgs) and msgs[j]['role'] == 'tool' and len(outs) < len(blobs):
            c = msgs[j]['content']
            nudged |= NOTE in c
            outs.append(c.split(NOTE, 1)[0]); j += 1
        out.append((k, cmds, outs, nudged))
    return out


def analyze(msgs, loop_len):
    ts = turns(msgs)
    steps = [(ti, c, o) for ti, (_, cmds, outs, _) in enumerate(ts) for c, o in zip(cmds, outs)]
    # repeat episodes over steps (command must parse)
    eps, i = [], 0
    while i < len(steps):
        j = i
        while j+1 < len(steps) and steps[i][1] is not None and steps[j+1][1:] == steps[i][1:]:
            j += 1
        if j > i:
            eps.append((i, j))
        i = j+1
    max_streak = max([j-i+1 for i, j in eps], default=1 if steps else 0)
    loops = [(i, j) for i, j in eps if j-i+1 >= loop_len]
    # nudge replies
    replies = collections.Counter()
    for ti, (_, cmds, outs, nudged) in enumerate(ts):
        if not nudged:
            continue
        rep_cmd = cmds[-1]
        if ti+1 >= len(ts):
            replies['end_of_run'] += 1; continue
        nxt = ts[ti+1][1]
        replies['finished' if not nxt else 'same_cmd' if nxt[0] == rep_cmd else 'changed_cmd'] += 1
    # DeLoop pairs: one per repeat episode with a later non-repeating action
    pairs = []
    for i, j in eps:
        t_first, t_rep = steps[i][0], steps[i+1][0]
        if t_rep == t_first:            # repeat inside one assistant turn (parallel calls): no clean rejected turn
            continue
        cmd = steps[i][1]
        chosen = None
        for tj in range(steps[j][0]+1, len(ts)):
            cm = ts[tj][1]
            if not cm or (cm[0] is not None and cm[0] != cmd):
                chosen = tj; break
        if chosen is None:
            continue
        k_first = ts[t_first][0]
        ctx_end = k_first + 1 + len(ts[t_first][1])          # through the first step's tool output(s)
        pairs.append(dict(context_end=ctx_end, rejected_msg=ts[t_rep][0], chosen_msg=ts[chosen][0], episode_len=j-i+1,
                          chosen_kind='finish' if not ts[chosen][1] else 'tool_call', gap_turns=chosen-t_rep))
    return dict(n_steps=len(steps), n_turns=len(ts), max_streak=max_streak, n_loops=len(loops),
                loop_steps=sum(j-i+1 for i, j in loops), n_repeat_episodes=len(eps), replies=replies, pairs=pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run'); ap.add_argument('--loop-len', type=int, default=3)
    ap.add_argument('--dump-pairs'); ap.add_argument('--json')
    args = ap.parse_args()
    run = Path(args.run)
    rows = []
    for d in sorted(p for p in run.iterdir() if (p/'RESULT.json').exists() and (p/'messages.json').exists()):
        r = json.loads((d/'RESULT.json').read_text())
        msgs = json.loads((d/'messages.json').read_text())
        a = analyze(msgs, args.loop_len)
        rows.append((r, a, msgs))
    n = len(rows)
    if not n:
        print('no finished tasks'); return
    res = [r for r, _, _ in rows]
    replies = collections.Counter()
    for _, a, _ in rows:
        replies.update(a['replies'])
    nreply = sum(v for k, v in replies.items() if k != 'end_of_run')
    pairs = [(r, a, p) for r, a, _ in rows for p in a['pairs']]
    looped = [(r, a) for r, a, _ in rows if a['n_loops']]
    err = collections.Counter((r.get('error') or 'submitted').split(':')[0].split(' ')[0] if not r.get('submitted') else 'submitted' for r in res)
    out = dict(
        run=str(run), tasks=n, resolved=sum(r['resolved'] for r in res), resolve_rate=round(sum(r['resolved'] for r in res)/n, 4),
        submitted=sum(bool(r.get('submitted')) for r in res), end_reason=dict(err.most_common()),
        mean_calls=round(sum(r['n_calls'] for r in res)/n, 1),
        tasks_with_loop=len(looped), loop_share=round(len(looped)/n, 4),
        resolve_rate_looped=round(sum(r['resolved'] for r, _ in looped)/max(1, len(looped)), 4),
        resolve_rate_not_looped=round(sum(r['resolved'] for r in res if r not in [x for x, _ in looped])/max(1, n-len(looped)), 4),
        hit_max_calls_in_loop=sum(1 for r, a in looped if (r.get('error') or '').startswith('max calls')),
        share_of_calls_in_loops=round(sum(a['loop_steps'] for _, a, _ in rows)/max(1, sum(a['n_steps'] for _, a, _ in rows)), 4),
        nudges=sum(replies.values()), nudge_replies=dict(replies),
        changed_after_nudge=round((replies['changed_cmd']+replies['finished'])/max(1, nreply), 4),
        deloop_pairs=len(pairs), deloop_pairs_from_loops=sum(1 for _, _, p in pairs if p['episode_len'] >= args.loop_len),
        deloop_pairs_tasks=len({r['instance_id'] for r, _, _ in pairs}),
        deloop_pairs_resolved_rollouts=sum(1 for r, _, _ in pairs if r['resolved']),
        deloop_chosen_kind=dict(collections.Counter(p['chosen_kind'] for _, _, p in pairs)),
        by_repo={repo: dict(n=len(v), resolved=sum(r['resolved'] for r in v),
                            looped=sum(1 for r in v if any(r is x for x, _ in looped)))
                 for repo, v in sorted(collections.defaultdict(list, {k: [r for r in res if r['repo'] == k] for k in {r['repo'] for r in res}}).items())},
    )
    print(json.dumps(out, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))
    if args.dump_pairs:
        with open(args.dump_pairs, 'w') as f:
            for r, a, msgs in rows:
                for p in a['pairs']:
                    f.write(json.dumps(dict(instance_id=r['instance_id'], repo=r['repo'], resolved=r['resolved'], **p,
                                            context=msgs[:p['context_end']], rejected=msgs[p['rejected_msg']]['content'],
                                            chosen=msgs[p['chosen_msg']]['content']), ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
