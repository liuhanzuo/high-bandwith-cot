"""Trajectory-level DPO pairs from repeated rollouts of the same policy (round 2, 2026-12-06).

Round 2 targets what is left after the anti-loop round: rollouts that explore until the call limit without finishing
and rollouts that submit a wrong patch. Several rollouts of the same SWE-Gym task by the same model (different
per-call seeds via --session-prefix) are compared:
  chosen   = submitted (a final reply without a tool call) AND resolved
  rejected = not resolved: the call limit hit, a wrong submission, or a loop stop
  skipped  = resolved without submitting (the patch was right but the agent never stopped: neither clearly good nor
             clearly bad), infrastructure / evaluation errors, server errors (e.g. context too long), the per-task time
             limit, generation cut at the token limit
Pairs: every (chosen, rejected) combination of a task, at most --per-task, preferring distinct trajectories.
Output jsonl rows: {id, source: 'traj', instance_id, context: [system, user], chosen_msgs: [...], rejected_msgs: [...],
meta}; *_msgs are the assistant / tool messages after the task prompt (harness notes removed).
Usage: build_traj_pairs.py --runs gym-dpo1 gym-dpo1-s2 gym-dpo1-s3 --output /jfs/.../antiloop/dpo/r2/pairs.jsonl
"""
import argparse, collections, itertools, json, random
from pathlib import Path

ROLL = Path('/jfs/liuhanzuo/cot-research/antiloop/rollouts')
NOTE = '\n\n[harness note]'


def strip_note(text):
    i = (text or '').find(NOTE)
    return text if i < 0 else text[:i]


def label(res):
    if res.get('eval_error') or res.get('infra_error'):
        return None
    err = res.get('error') or ''
    if err.startswith(('task time limit', 'HTTP', 'connection', 'finish_reason')):
        return None                                     # server / harness limits, not the agent's choice
    if res.get('resolved'):
        return 'good' if res.get('submitted') else None
    return 'bad'


def load(run, iid):
    d = ROLL / run / iid
    res = json.loads((d / 'RESULT.json').read_text())
    msgs = json.loads((d / 'messages.json').read_text())
    msgs = [dict(m, content=strip_note(m['content'])) if m['role'] == 'tool' else m for m in msgs]
    return res, msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--output', required=True)
    ap.add_argument('--per-task', type=int, default=2); ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    by_task = collections.defaultdict(list)
    for run in args.runs:
        for p in sorted((ROLL / run).glob('*/RESULT.json')):
            res = json.loads(p.read_text())
            lab = label(res)
            if lab:
                by_task[p.parent.name].append((run, lab, res))
    rows, kinds = [], collections.Counter()
    for iid, trajs in sorted(by_task.items()):
        good = [t for t in trajs if t[1] == 'good']; bad = [t for t in trajs if t[1] == 'bad']
        combos = list(itertools.product(good, bad))
        rng.shuffle(combos)
        picked, used = [], collections.Counter()
        while combos and len(picked) < args.per_task:    # greedy: spread pairs over distinct trajectories
            g, b = min(combos, key=lambda c: used[c[0][0]] + used[c[1][0]])
            combos.remove((g, b))
            picked.append((g, b)); used[g[0]] += 1; used[b[0]] += 1
        for g, b in picked:
            gres, gmsgs = load(g[0], iid); bres, bmsgs = load(b[0], iid)
            assert gmsgs[:2] == bmsgs[:2], iid
            kind = 'max_calls' if (b[2].get('error') or '').startswith('max calls') else \
                   'wrong_submission' if b[2].get('submitted') else (b[2].get('error') or 'other')[:20]
            kinds[kind] += 1
            rows.append(dict(id=f'traj:{iid}:{g[0]}>{b[0]}', source='traj', instance_id=iid, context=gmsgs[:2],
                             chosen_msgs=gmsgs[2:], rejected_msgs=bmsgs[2:],
                             meta=dict(chosen_run=g[0], rejected_run=b[0], rejected_kind=kind,
                                       chosen_calls=gres['n_calls'], rejected_calls=bres['n_calls'],
                                       chosen_tokens=gres.get('final_prompt_tokens'), rejected_tokens=bres.get('final_prompt_tokens'))))
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    labels = collections.Counter(t[1] for ts in by_task.values() for t in ts)
    mixed = sum(1 for ts in by_task.values() if {'good', 'bad'} <= {t[1] for t in ts})
    print(json.dumps(dict(runs=args.runs, tasks=len(by_task), trajectories=dict(labels), mixed_tasks=mixed,
                          pairs=len(rows), rejected_kinds=dict(kinds), output=str(out))))


if __name__ == '__main__':
    main()
