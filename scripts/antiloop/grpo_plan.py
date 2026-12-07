"""Task plan for GRPO on the 27B SWE agent (2026-12-07): writes /jfs/.../antiloop/grpo/<run>/PLAN.json.

Pool: the 394 solvable SWE-Gym tasks of the DPO rounds (tasks/gym_r2x_solvable.json, valid images, never SWE-bench
Verified). A group gives a learning signal only when its samples differ, so the pool keeps every task the round-1
model did not resolve in all three of its runs (gym-dpo1, -s2, -s3) and a random --easy share of the always-resolved
ones (those still teach fewer calls, weakly). Shuffled, then cut into steps of --tasks-per-step tasks.
Everything the job, the rollout controllers and the trainer share lives in the plan (policy, G, reward, lr, servers).
Usage: grpo_plan.py --run r3 [--g 6] [--tasks-per-step 20] [--easy 61] [--lr 2e-5]
"""
import argparse, json, random, time
from pathlib import Path

A = Path('/jfs/liuhanzuo/cot-research/antiloop')
DPO = A/'dpo'


def r1_counts(ids):
    out = {}
    for iid in ids:
        k = n = 0
        for run in ('gym-dpo1', 'gym-dpo1-s2', 'gym-dpo1-s3'):
            p = A/'rollouts'/run/iid/'RESULT.json'
            if p.exists():
                x = json.loads(p.read_text())
                if not (x.get('eval_error') or x.get('infra_error')):
                    n += 1; k += bool(x['resolved'])
        out[iid] = (k, n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--tasks', default=str(A/'tasks/gym_r2x_solvable.json'))
    ap.add_argument('--g', type=int, default=6); ap.add_argument('--tasks-per-step', type=int, default=20)
    ap.add_argument('--easy', type=int, default=61, help='always-resolved tasks to keep')
    ap.add_argument('--lr', type=float, default=2e-5); ap.add_argument('--call-penalty', type=float, default=0.2)
    ap.add_argument('--gpus', type=int, default=4); ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    out = A/'grpo'/args.run/'PLAN.json'
    if out.exists():
        raise SystemExit(f'{out} exists')
    ids = json.load(open(args.tasks))
    cnt = r1_counts(ids)
    rng = random.Random(args.seed)
    hard = [i for i in ids if cnt[i][0] < cnt[i][1] or cnt[i][1] == 0]
    easy = [i for i in ids if i not in set(hard)]
    pool = hard + rng.sample(easy, min(args.easy, len(easy)))
    rng.shuffle(pool)
    steps = [pool[i:i + args.tasks_per_step] for i in range(0, len(pool), args.tasks_per_step)]
    plan = dict(run=args.run, created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                model='/jfs/hf/Qwen/Qwen3.8-27B', base_lora=[str(DPO/'r1/lora'), str(DPO/'r2/lora')],
                grpo_dir=str(A/'grpo'/args.run), rollout_dir=f'grpo-{args.run}',
                servers=[f'grpo-{args.run}-g{i}' for i in range(args.gpus)],
                G=args.g, tasks_per_step=args.tasks_per_step, max_calls=100, call_penalty=args.call_penalty,
                temperature=0.7, lr=args.lr, lora_rank=64, max_tokens=98304, seed=args.seed,
                pool=dict(n=len(pool), hard=len(hard), easy=len(pool) - len(hard),
                          r1_counts={i: cnt[i] for i in pool}),
                steps=steps)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=1) + '\n')
    print(json.dumps(dict(plan=str(out), pool=plan['pool']['n'], hard=len(hard), steps=len(steps),
                          rollouts_per_step=args.g * args.tasks_per_step)))


if __name__ == '__main__':
    main()
