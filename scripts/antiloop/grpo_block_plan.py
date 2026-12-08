"""Plans for block-decoding GRPO (2026-12-07): same tasks, task order, G, reward and LoRA lr as the K=1 run
(grpo/r3/PLAN.json), with PLAN.k = K (block_server.py --mode mtp-noverify), PLAN.mtp_weights (None = the pretrained
MTP head) and PLAN.mtp_lr (the MTP head is trained in full). Writes grpo/<run>/PLAN.json.
Restart from a checkpoint of another run (12-08): --init RUN:VERSION records grpo/RUN/ckpt/vVERSION as the start
(PLAN.init; its mtp_head.pt becomes PLAN.mtp_weights) and drops the tasks whose groups that run trained on in
versions <= VERSION; the rest keep their order and are re-chunked into steps of PLAN.tasks_per_step.
--guard '{"min_submit": 0.6, "max_cut": 0.1, "batches": 2}': grpo_async_train.py stops (no further step) after that
many consecutive batches with a submit rate below min_submit or a cut rate above max_cut; with "rel_submit": 0.15 the
submit rate must also stay within 0.15 of DPO r1's on the same tasks (then min_submit is only an absolute floor).
--exclude-tasks FILE (JSON list): these tasks are dropped from the plan (e.g. the held-out check tasks).
--length-norm / --kl-coef BETA (12-08): PLAN.length_norm and PLAN.kl_coef of grpo_async_train.py (per-rollout mean
log-prob; KL penalty to the policy the run started from), added after four block runs drifted into runaway outputs.
Compressed history (12-08): --block-mode compressed (servers: block_server.py --mode compressed --keep-blocks; the
trainer also trains the block reader, PLAN.reader_weights / PLAN.reader_lr) and --init-dir DIR (a start checkpoint
that is not a GRPO version, e.g. comp_distill_swe.py output: lora/, mtp_head.pt, reader.pt; no tasks dropped).
Usage: grpo_block_plan.py --run r3k2 --k 2 [--mtp-weights FILE] [--mtp-lr 1e-5] [--from-plan .../r3/PLAN.json]
       [--unsubmitted-credit 0] [--cut-reward -0.5] [--init r3k2:3] [--guard JSON] [--length-norm] [--kl-coef 0.1] [--lr 1e-5] [--fresh-optimizer]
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
ap.add_argument('--cut-reward', type=float, help='reward of a rollout cut by the output token cap (grpo_train.reward)')
ap.add_argument('--init', help='RUN:VERSION: start from grpo/RUN/ckpt/vVERSION, drop the tasks it trained on')
ap.add_argument('--guard', help='JSON {min_submit, max_cut, batches} for grpo_async_train.py')
ap.add_argument('--length-norm', action='store_true', help='PLAN.length_norm: per-rollout mean log-prob (grpo_async_train.py)')
ap.add_argument('--kl-coef', type=float, help='PLAN.kl_coef: KL(start policy || policy) penalty (grpo_async_train.py)')
ap.add_argument('--lr', type=float, help='PLAN.lr (LoRA learning rate; default: the K=1 plan, 2e-5)')
ap.add_argument('--fresh-optimizer', action='store_true', help='PLAN.fresh_optimizer: do not load the init checkpoint optimizer state')
ap.add_argument('--block-mode', choices=('chain', 'compressed'), default='chain')
ap.add_argument('--reader-weights'); ap.add_argument('--reader-lr', type=float, default=1e-5)
ap.add_argument('--exclude-tasks', help='JSON list of task ids to drop from the plan')
ap.add_argument('--init-dir', help='start checkpoint directory (lora/ [+ mtp_head.pt, reader.pt]); no tasks dropped')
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
if args.cut_reward is not None:
    plan['cut_reward'] = args.cut_reward
if args.guard:
    plan['guard'] = json.loads(args.guard)
if args.length_norm:
    plan['length_norm'] = True
if args.kl_coef:
    plan['kl_coef'] = args.kl_coef
if args.lr:
    plan['lr'] = args.lr
if args.fresh_optimizer:
    plan['fresh_optimizer'] = True
if args.exclude_tasks:
    drop = set(json.load(open(args.exclude_tasks)))
    tasks = [t for step in plan['steps'] for t in step if t not in drop]
    n = plan['tasks_per_step']
    plan['steps'] = [tasks[i:i + n] for i in range(0, len(tasks), n)]
    plan['excluded_tasks'] = args.exclude_tasks
    plan['note'] += f'; without the tasks of {args.exclude_tasks}'
if args.block_mode == 'compressed':
    plan.update(block_mode='compressed', reader_weights=args.reader_weights, reader_lr=args.reader_lr)
    plan['note'] = plan['note'].replace('(mtp-noverify)', '(compressed, history kept compressed)')
if args.init_dir:
    ck = Path(args.init_dir)
    if not (ck/'lora').exists():
        raise SystemExit(f'{ck}/lora missing')
    plan['init'] = dict(run=None, version=0, ckpt=str(ck), dropped_tasks=0)
    if (ck/'mtp_head.pt').exists() and not args.mtp_weights:
        plan['mtp_weights'] = str(ck/'mtp_head.pt')
    if (ck/'reader.pt').exists() and not args.reader_weights:
        plan['reader_weights'] = str(ck/'reader.pt')
    plan['note'] += f'; starts from {ck}'
elif args.init:
    src, ver = args.init.split(':'); ver = int(ver)
    ck = A/'grpo'/src/'ckpt'/f'v{ver}'
    if not (ck/'lora').exists():
        raise SystemExit(f'{ck}/lora missing')
    st = json.loads((A/'grpo'/src/'async'/'TRAIN_STATE.json').read_text())
    seen = {g for x in st['steps'] if x['version'] <= ver for g in x['groups']}
    tasks = [t for step in plan['steps'] for t in step if t not in seen]
    n = plan['tasks_per_step']
    plan['steps'] = [tasks[i:i + n] for i in range(0, len(tasks), n)]
    plan['init'] = dict(run=src, version=ver, ckpt=str(ck), dropped_tasks=len(seen))
    if (ck/'mtp_head.pt').exists() and not args.mtp_weights:
        plan['mtp_weights'] = str(ck/'mtp_head.pt')
    plan['note'] += f'; restarted from {src} v{ver} (its {len(seen)} trained tasks dropped)'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(plan, indent=1) + '\n')
print(json.dumps(dict(plan=str(out), k=args.k, mtp_weights=plan.get('mtp_weights'), steps=len(plan['steps']),
                 tasks=sum(map(len, plan['steps'])), G=plan['G'], init=plan.get('init'), cut_reward=plan.get('cut_reward'),
                 unsubmitted_credit=plan.get('unsubmitted_credit'), guard=plan.get('guard'),
                 length_norm=plan.get('length_norm'), kl_coef=plan.get('kl_coef'), lr=plan['lr'], fresh_optimizer=plan.get('fresh_optimizer'),
                 block_mode=plan.get('block_mode', 'chain'), reader_weights=plan.get('reader_weights'))))
