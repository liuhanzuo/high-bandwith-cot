"""One GRPO update of the 27B SWE agent from one batch of SWE-Gym rollouts (2026-12-07).

Policy v(k) = Qwen3.8-27B with the DPO adapters PLAN.base_lora (r1, r2) merged in, plus a new LoRA (rank 64, the DPO
targets) trained here; v0 is the merged DPO model itself (no new LoRA). This script turns the rollouts of v(k) (PLAN
step k: G samples of each of its tasks, grpo_rollouts.py -> rollouts/<rollout_dir>/sNNN/g<j>/<iid>/) into v(k+1).
  reward     resolved * (1 - call_penalty * n_calls / max_calls): a resolved patch counts even if the agent never
             submitted (times PLAN.unsubmitted_credit, default 1), fewer calls is a little better; a rollout cut
             by the output token cap gets PLAN.cut_reward if set. Samples without RESULT.json (sandbox / grading errors) are
             left out of their group.
  advantage  reward - group mean, not divided by the group std (Dr. GRPO): an all-resolved group only carries its
             small call-count differences instead of a full-size signal. Groups with < 2 samples are skipped.
  loss       -sum_i A_i * sum_t log pi(token_t) / (total scored tokens of the batch), over every assistant token of a
             rollout (raw text + <|im_end|>, rendered as in dpo_train.render_rollout: each turn's prefix is exactly the
             prompt the server saw), log pi at the server's sampling temperature (logits / T; its top-k / top-p cut is
             ignored). Rollouts longer than max_tokens are cut there (turns after the cut are not scored). No KL, no
             ratio clipping: one optimizer step per batch, so the batch is exactly on-policy.
Data parallel over the ranks of torchrun (trajectories spread by length, LoRA gradients all-reduced, clip 1.0, AdamW
with the state carried over from the previous step).
Writes <out>/lora (PEFT), <out>/optim.pt, <out>/report.json, then <out>/DONE.
Usage: torchrun --standalone --nproc_per_node 4 grpo_train.py --plan PLAN.json --step K --out DIR [--prev DIR]
       grpo_train.py --plan PLAN.json --step K --dry-run      (groups and advantages only, no GPU)
"""
import argparse, datetime, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parent/'swe')); sys.path.insert(0, str(HERE))

ROLL = Path('/jfs/liuhanzuo/cot-research/antiloop/rollouts')


def reward(res, plan):
    """PLAN.unsubmitted_credit (default 1.0, the original rule) scales the reward of a resolved rollout whose agent
    never submitted (its final working tree is graded anyway). 12-07: with full credit, block GRPO (K=2 from v4, K=4
    from v2) drifted to not submitting at all (resolved-but-unsubmitted 7% -> 26%, submitted 87% -> 13%), since
    submitting early only saves part of the 0.2 call penalty and risks a wrong patch.
    PLAN.cut_reward (default None = no special case): the reward of a rollout that ended because one model output hit
    the token cap (error 'finish_reason=length'). 12-08: the drifted K=2 policy ended 75-97% of its rollouts in one
    runaway 8k-token tool call (a long list of sed -n / grep commands); a cut that scores the same 0 as an honest
    failure is no deterrent when nobody in the group solves the task."""
    if plan.get('cut_reward') is not None and str(res.get('error') or '').startswith('finish_reason'):
        return float(plan['cut_reward'])
    if not res.get('resolved'):
        return 0.
    r = 1. - plan['call_penalty'] * min(res['n_calls'], plan['max_calls']) / plan['max_calls']
    return r if res.get('submitted') else r * plan.get('unsubmitted_credit', 1.0)


def collect(plan, step):
    """per task: the usable samples {dir, reward, ...} and their advantages"""
    base = ROLL/plan['rollout_dir']/f's{step:03d}'
    groups = {}
    for iid in plan['steps'][step]:
        g = []
        for j in range(plan['G']):
            d = base/f'g{j}'/iid
            if (d/'RESULT.json').exists():
                res = json.loads((d/'RESULT.json').read_text())
                g.append(dict(dir=str(d), j=j, reward=reward(res, plan), resolved=bool(res['resolved']),
                              submitted=bool(res.get('submitted')), calls=res['n_calls'],
                              cut=str(res.get('error') or '').startswith('finish_reason')))
        mean = sum(s['reward'] for s in g) / max(1, len(g))
        for s in g:
            s['adv'] = s['reward'] - mean if len(g) >= 2 else 0.
        groups[iid] = g
    return groups


def batch_stats(groups):
    samples = [s for g in groups.values() for s in g]
    used = [s for s in samples if abs(s['adv']) > 1e-9]
    return dict(tasks=len(groups), samples=len(samples), resolved=sum(s['resolved'] for s in samples),
                resolve_rate=round(sum(s['resolved'] for s in samples) / max(1, len(samples)), 4),
                submitted=sum(s['submitted'] for s in samples), mean_calls=round(sum(s['calls'] for s in samples) / max(1, len(samples)), 1),
                mean_reward=round(sum(s['reward'] for s in samples) / max(1, len(samples)), 4),
                tasks_mixed=sum(1 for g in groups.values() if len({s['resolved'] for s in g}) == 2),
                tasks_all_resolved=sum(1 for g in groups.values() if g and all(s['resolved'] for s in g)),
                tasks_none_resolved=sum(1 for g in groups.values() if g and not any(s['resolved'] for s in g)),
                used=len(used), mean_abs_adv=round(sum(abs(s['adv']) for s in used) / max(1, len(used)), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True); ap.add_argument('--step', type=int, required=True)
    ap.add_argument('--out'); ap.add_argument('--prev', help='output dir of the previous step (its lora + optim.pt)')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    plan = json.load(open(args.plan))
    groups = collect(plan, args.step)
    stats = batch_stats(groups)
    if args.dry_run:
        print(json.dumps(stats)); return

    import torch
    import torch.distributed as dist
    import torch.utils.checkpoint
    from transformers import AutoTokenizer
    from dpo_train import render_rollout            # (also switches cuDNN SDPA off, as for DPO)
    from neural.model_loading import LORA_TARGETS, load_causal_lm
    from peft import LoraConfig, PeftModel, get_peft_model

    t0 = time.time()
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    if world > 1:
        dist.init_process_group('nccl', timeout=datetime.timedelta(hours=3), device_id=device)
    log = (lambda d: print(json.dumps(d), flush=True)) if rank == 0 else (lambda d: None)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log(dict(stage='batch', step=args.step, **stats))

    # trajectories with a non-zero advantage; every rank tokenizes all (0.4 s for a 90k-token rollout) so the split
    # by length and the global token count agree without communication
    tok = AutoTokenizer.from_pretrained(plan['model'])
    items = []
    for iid, g in groups.items():
        for s in g:
            if abs(s['adv']) <= 1e-9:
                continue
            msgs = json.loads((Path(s['dir'])/'messages.json').read_text())
            try:
                ids, pos = render_rollout(tok, msgs[:2], msgs[2:])
            except ValueError as exc:
                log(dict(skip=s['dir'], reason=str(exc))); continue
            if s['cut'] and pos and pos[-1] == len(ids) - 1:     # generation hit max_new_tokens: no <|im_end|> was produced
                ids, pos = ids[:-1], pos[:-1]
            ids = ids[:plan['max_tokens']]
            pos = [p for p in pos if p < len(ids)]
            if pos:
                items.append(dict(id=f"{iid}/g{s['j']}", adv=s['adv'], ids=ids, pos=pos))
    n_tok = sum(len(e['pos']) for e in items)
    loads = [0] * world
    mine = []
    for k, e in enumerate(sorted(items, key=lambda e: -len(e['ids']))):   # longest first to the least-loaded rank
        r = min(range(world), key=lambda r: loads[r])
        loads[r] += len(e['ids'])
        if r == rank:
            mine.append(e)
    log(dict(stage='items', n=len(items), scored_tokens=n_tok, rank_tokens=loads,
             max_len=max((len(e['ids']) for e in items), default=0)))

    model = load_causal_lm(plan['model'], device=device)
    for path in plan['base_lora']:
        model = PeftModel.from_pretrained(model, path).merge_and_unload()
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    if args.prev:
        model = PeftModel.from_pretrained(model, str(Path(args.prev)/'lora'), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=plan['lora_rank'], lora_alpha=plan['lora_rank'], lora_dropout=0.0,
                                                 target_modules=LORA_TARGETS))
    base = model.get_base_model()
    core, head = base.model, base.lm_head
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=plan['lr'], weight_decay=0.0)
    if args.prev and (Path(args.prev)/'optim.pt').exists():
        opt.load_state_dict(torch.load(Path(args.prev)/'optim.pt', map_location=device))
        for gr in opt.param_groups:
            gr['lr'] = plan['lr']
    log(dict(stage='loaded', seconds=round(time.time() - t0), trainable=sum(p.numel() for p in params)))

    inv_t = 1.0 / plan['temperature']

    def chunk_logp(h, w, t):
        logits = torch.nn.functional.linear(h, w).float() * inv_t
        return torch.log_softmax(logits, -1).gather(-1, t[:, None]).squeeze(-1).sum()

    model.train()
    sum_lp, sum_n, sum_pos_lp, sum_neg_lp = 0., 0, [0., 0], [0., 0]
    for e in mine:
        hidden = core(input_ids=torch.tensor([e['ids']], device=device), use_cache=False).last_hidden_state[0]
        pos_t = torch.tensor(e['pos'], device=device)
        sel = hidden.index_select(0, pos_t - 1)
        tgt = torch.tensor([e['ids'][i] for i in e['pos']], device=device)
        lp = 0.
        for i in range(0, len(e['pos']), 4096):
            lp = lp + torch.utils.checkpoint.checkpoint(chunk_logp, sel[i:i + 4096], head.weight, tgt[i:i + 4096],
                                                        use_reentrant=False)
        (-e['adv'] * lp / n_tok).backward()
        v = float(lp)
        sum_lp += v; sum_n += len(e['pos'])
        acc = sum_pos_lp if e['adv'] > 0 else sum_neg_lp
        acc[0] += v; acc[1] += len(e['pos'])
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    if world > 1:
        flat = torch.cat([p.grad.reshape(-1) for p in params])
        dist.all_reduce(flat)
        o = 0
        for p in params:
            p.grad.copy_(flat[o:o + p.numel()].view_as(p.grad)); o += p.numel()
        del flat
        sums = torch.tensor([sum_lp, sum_n, *sum_pos_lp, *sum_neg_lp], device=device, dtype=torch.float64)
        dist.all_reduce(sums)
        sum_lp, sum_n, sum_pos_lp, sum_neg_lp = float(sums[0]), int(sums[1]), [float(sums[2]), float(sums[3])], [float(sums[4]), float(sums[5])]
    norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    if items and norm == norm and norm != float('inf'):
        opt.step()
    opt.zero_grad(set_to_none=True)
    entry = dict(step=args.step, items=len(items), scored_tokens=n_tok, grad_norm=round(norm, 4), lr=plan['lr'],
                 logp_per_token=round(sum_lp / max(1, sum_n), 4),
                 logp_per_token_pos=round(sum_pos_lp[0] / max(1, sum_pos_lp[1]), 4),
                 logp_per_token_neg=round(sum_neg_lp[0] / max(1, sum_neg_lp[1]), 4),
                 seconds=round(time.time() - t0), peak_gib=round(torch.cuda.max_memory_allocated(device) / 2**30, 1))
    if world > 1:
        dist.barrier()
    if rank == 0:
        model.save_pretrained(out/'lora')
        torch.save(opt.state_dict(), out/'optim.pt')
        (out/'report.json').write_text(json.dumps(dict(plan=args.plan, step=args.step, prev=args.prev, batch=stats,
                                                       train=entry, groups=groups), indent=1) + '\n')
        (out/'DONE').write_text(json.dumps(entry) + '\n')
    log(entry)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
