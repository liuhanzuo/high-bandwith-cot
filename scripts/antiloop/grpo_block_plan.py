"""Plans for block-decoding GRPO (2026-12-07): same tasks, task order, G, reward and LoRA lr as the K=1 run
(grpo/r3/PLAN.json), with PLAN.k = K (block_server.py --mode mtp-noverify), PLAN.mtp_weights (None = the pretrained
MTP head) and PLAN.mtp_lr (the MTP head is trained in full). Writes grpo/<run>/PLAN.json.
Usage: grpo_block_plan.py --run r3k2 --k 2 [--mtp-weights FILE] [--mtp-lr 1e-5] [--from-plan .../r3/PLAN.json]
       [--unsubmitted-credit 0]
"""
import argparse, json, time
from pathlib import Path

A = Path('/jfs/liuhanzuo/cot-research/antiloop')
ap = argparse.ArgumentParser()
ap.add_argument('--run', required=True); ap.add_argument('--k', type=int, required=True)
ap.add_argument('--mtp-weights'); ap.add_argument('--mtp-lr', type=float, default=1e-5)
ap.add_argument('--from-plan', default=str(A/'grpo/r3/PLAN.json'))
ap.add_argument('--unsubmitted-credit', type=float, help='reward factor for a resolved rollout that never submitted '
                '(grpo_train.reward; default: keep the source plan, i.e. 1.0)')
args = ap.parse_args()
plan = json.load(open(args.from_plan))
out = A/'grpo'/args.run/'PLAN.json'
if out.exists():
    raise SystemExit(f'{out} exists')
plan.update(run=args.run, created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), grpo_dir=str(A/'grpo'/args.run),
            rollout_dir=f'grpo-{args.run}', servers=[], k=args.k, mtp_weights=args.mtp_weights, mtp_lr=args.mtp_lr,
            note=f'block-decoding GRPO K={args.k} (mtp-noverify), tasks as in {args.from_plan}')
if args.unsubmitted_credit is not None:
    plan['unsubmitted_credit'] = args.unsubmitted_credit
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(plan, indent=1) + '\n')
print(json.dumps(dict(plan=str(out), k=args.k, mtp_weights=args.mtp_weights, steps=len(plan['steps']), G=plan['G'])))
