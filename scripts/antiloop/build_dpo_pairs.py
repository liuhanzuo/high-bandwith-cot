"""Build anti-loop DPO pairs (2026-12-04).

Sources:
  --forks RUN...   fork_sample.py states: context = rollout messages before the repeated turn (nudge notes removed),
                   rejected = the repeated turn, chosen = every alternative that did not loop again and scored at least
                   --min-score (best first; at most --per-state pairs per state).
  --deloop RUN...  natural pairs from rollouts: at the first repeat of a loop, chosen = the first later turn in the same
                   rollout whose command differs and that is not itself repeated (DeLoop, arXiv 2610.19376). Its
                   context is the rollout up to the repeat (later turns saw extra repeats; we keep the earliest context).
Output jsonl rows: {id, source, instance_id, context: [messages], chosen: str, rejected: str, meta}.
Usage: build_dpo_pairs.py --forks smoke --deloop gym1000-ar-nudge3 --output /jfs/.../antiloop/dpo/pairs-v1.jsonl
"""
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent/'swe'))
import fork_sample as F  # noqa: E402


def from_forks(run, min_score, per_state, min_replay=0.5):
    """skips states whose replay reproduced less than `min_replay` of the rollout's outputs: their alternatives were
    continued in a different environment state than the context the model saw (12-05: 6 of 154 states, dask/dvc)."""
    rows = []
    for p in sorted((F.FORK/run).glob('*.json')):
        rec = json.loads(p.read_text())
        rp = rec.get('replay') or {}
        if rp.get('total') and rp['matched'] / rp['total'] < min_replay:
            continue
        good = [a for a in rec['alternatives'] if 'score' in a and a['max_streak'] < 3 and a['score'] >= min_score]
        for a in sorted(good, key=lambda a: -a['score'])[:per_state]:
            rows.append(dict(id=f"fork:{run}:{rec['instance_id']}:c{rec['call']}:k{a['k']}", source='fork',
                             instance_id=rec['instance_id'], context=rec['context'], chosen=a['raw'], rejected=rec['rejected'],
                             meta=dict(score=a['score'], resolved=a['resolved'], finished=a['finished'], distinct=a['distinct'],
                                       replay=rec['replay'], call=rec['call'])))
    return rows


def from_deloop(run, max_per_task):
    rows = []
    roll = F.ROLL/run
    for p in sorted(roll.glob('*/RESULT.json')):
        res = json.loads(p.read_text())
        if res.get('max_streak', 0) < 2:
            continue
        msgs = json.loads((p.parent/'messages.json').read_text())
        asst = [i for i, m in enumerate(msgs) if m['role'] == 'assistant']
        cmds = [[(c or '').strip() for c in F.commands(msgs[i]['content'])] for i in asst]
        made = 0
        for call in F.loop_states(res, max_per_task):
            rej = cmds[call]
            j = next((j for j in range(call+1, len(cmds)) if cmds[j] and cmds[j] != rej
                      and (j+1 >= len(cmds) or cmds[j+1] != cmds[j])), None)
            if j is None:
                continue
            cut = asst[call]
            ctx = [dict(m, content=F.strip_note(m['content'])) if m['role'] == 'tool' else m for m in msgs[:cut]]
            rows.append(dict(id=f"deloop:{run}:{p.parent.name}:c{call}", source='deloop', instance_id=p.parent.name,
                             context=ctx, chosen=msgs[asst[j]]['content'], rejected=msgs[cut]['content'],
                             meta=dict(call=call, chosen_call=j, rollout_resolved=res.get('resolved'))))
            made += 1
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--forks', nargs='*', default=[]); ap.add_argument('--deloop', nargs='*', default=[])
    ap.add_argument('--min-score', type=float, default=0.5); ap.add_argument('--per-state', type=int, default=2)
    ap.add_argument('--deloop-per-task', type=int, default=2)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    rows = []
    for r in args.forks:
        rows += from_forks(r, args.min_score, args.per_state)
    for r in args.deloop:
        rows += from_deloop(r, args.deloop_per_task)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    by = {}
    for r in rows:
        by[r['source']] = by.get(r['source'], 0) + 1
    print(json.dumps(dict(pairs=len(rows), by_source=by, tasks=len({r['instance_id'] for r in rows}), output=args.output)))


if __name__ == '__main__':
    main()
