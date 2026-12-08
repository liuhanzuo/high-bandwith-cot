"""Check the rollouts of a compressed-history block run (2026-12-08), CPU only.

For every graded rollout of rollouts/<run>/g*/<iid>/: can the trainer rebuild the context the server built
(grpo_async_train.backward_comp: served history kinds, recorded tokens, comp_history.rollout_segments), and how much
shorter is that context than the ordinary token sequence (backbone positions fed vs tokens; the KV cache of the
full-attention layers scales with it). Also the outcome table (solved / submitted / full / cut) of this run and of
DPO r1 on the same tasks.
Usage: comp_rollout_check.py --run grpo-c2g0-async [--k 2]
"""
import argparse, collections, glob, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parent/'swe'))

R = Path('/jfs/liuhanzuo/cot-research/antiloop/rollouts')


def outcome(rs):
    n = len(rs)
    if not n:
        return '-'
    f = lambda key: sum(map(key, rs)) / n
    err = lambda r: str(r.get('error') or '')
    return (f"n={n} solved {f(lambda r: bool(r['resolved'])):.0%} submitted {f(lambda r: bool(r.get('submitted'))):.0%} "
            f"solved+submitted {f(lambda r: bool(r['resolved']) and bool(r.get('submitted'))):.0%} "
            f"full {f(lambda r: err(r).startswith('max calls')):.0%} cut {f(lambda r: err(r).startswith('finish_reason')):.1%} "
            f"calls {sum(r['n_calls'] for r in rs) / n:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True); ap.add_argument('--k', type=int, default=2)
    ap.add_argument('--model', default='/jfs/hf/Qwen/Qwen3.8-27B')
    args = ap.parse_args()
    from transformers import AutoTokenizer
    import run_swe_agent as A
    from neural.comp_history import flatten, rollout_segments, score_targets
    tok = AutoTokenizer.from_pretrained(args.model)
    eos = tok.convert_tokens_to_ids('<|im_end|>')
    render = lambda m: tok.apply_chat_template(m, tools=A.TOOLS, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
    dirs = sorted(Path(p).parent for p in glob.glob(str(R/args.run/'g*'/'*'/'RESULT.json')))
    reasons, kinds_all = collections.Counter(), collections.Counter()
    results, fed, flat, scored, gen = [], 0, 0, 0, 0
    for d in dirs:
        res = json.loads((d/'RESULT.json').read_text())
        results.append(res)
        hb = [c.get('hbcot') or {} for c in res.get('calls', [])]
        kinds = [h.get('history') for h in hb]
        kinds_all.update(kinds)
        if not kinds:
            reasons['no calls'] += 1; continue
        if kinds[0] != 'fresh' or any(x not in ('hit', 'rebuilt') for x in kinds[1:]):
            reasons['history not kept'] += 1; continue
        if any(h.get('tokens') is None for h in hb):
            reasons['no recorded tokens'] += 1; continue
        msgs = json.loads((d/'messages.json').read_text())
        try:
            segs = rollout_segments(tok, msgs, [(h['tokens'], c.get('finish') == 'stop') for h, c in zip(hb, res['calls'])],
                                    args.k, eos, render)
        except ValueError as exc:
            reasons[str(exc).split(' at ')[0][:60]] += 1; continue
        fl = flatten(segs, args.k)
        reasons['ok'] += 1
        fed += len(fl.flat); flat += len(fl.tokens); scored += len(score_targets(fl, args.k))
        gen += sum(len(h['tokens']) for h in hb)
    tasks = sorted({d.name for d in dirs})
    r1 = [json.loads(p.read_text()) for t in tasks for run in ('gym-dpo1', 'gym-dpo1-s2', 'gym-dpo1-s3')
          for p in [R/run/t/'RESULT.json'] if p.exists()]
    ok = max(1, reasons['ok'])
    print(json.dumps(dict(run=args.run, rollouts=len(dirs), tasks=len(tasks), trainer_can_score=dict(reasons),
                          served_history=dict(kinds_all),
                          per_rollout=dict(tokens=round(flat / ok), backbone_positions=round(fed / ok),
                                           generated_tokens=round(gen / ok), scored_slots=round(scored / ok)),
                          positions_vs_tokens=round(fed / max(1, flat), 4)), indent=1))
    print('this run:', outcome(results))
    print('DPO r1  :', outcome(r1))


if __name__ == '__main__':
    main()
