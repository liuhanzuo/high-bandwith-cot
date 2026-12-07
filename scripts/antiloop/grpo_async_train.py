"""Asynchronous GRPO trainer for the 27B SWE agent (2026-12-07), one GPU, model loaded once.

Same objective as grpo_train.py (reward, group-mean advantage, -sum A * log pi over all assistant tokens at T 0.7 /
total scored tokens of the batch, one AdamW step per batch of --batch-groups task groups, clip 1.0), but streaming:
the rollout controllers (grpo_async_rollouts.py) write <async rollouts>/groups/<iid>.json as soon as the G samples
of a task are graded; this process computes that group's gradient right away (summed in the fp32 LoRA grads, scaled
by 1 / batch scored tokens before the step), so training overlaps sampling. After each step: ckpt/v<k>/{lora,optim.pt,
report.json}, then LATEST.json {version, lora}; the servers (block_server.py --lora-watch LATEST.json) swap the new
adapter in place within ~15 s. Rollouts in flight finish with the new weights (no importance correction: samples
lag the trained policy by about one version; the lag is recorded per group, groups with lag > --max-lag are dropped).
PROGRESS.json {version, processed} lets the controllers hold back new tasks when this process falls behind.
Resumable: TRAIN_STATE.json lists the groups of every finished step; a restart redoes the unfinished batch.
Ends when every controller wrote ROLLOUTS_DONE.<name>.json and all groups are processed (the last partial batch is
stepped if it has a learning signal).
Usage: grpo_async_train.py --plan PLAN.json --init-ckpt <grpo dir>/ckpt/vN --init-version N [--batch-groups 20]
"""
import argparse, json, math, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parent/'swe')); sys.path.insert(0, str(HERE))

ROLL = Path('/jfs/liuhanzuo/cot-research/antiloop/rollouts')


def write_json(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1) + '\n')
    tmp.replace(path)


def log(**d):
    print(json.dumps(dict(t=time.strftime('%H:%M:%S', time.gmtime()), **d)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--init-ckpt', help='start from this checkpoint (lora + optim.pt), e.g. the last synchronous step')
    ap.add_argument('--init-version', type=int, default=0)
    ap.add_argument('--batch-groups', type=int, default=20); ap.add_argument('--max-lag', type=int, default=3)
    ap.add_argument('--controllers', default='p0,p1', help='names of the controllers whose ROLLOUTS_DONE ends the run')
    args = ap.parse_args()
    plan = json.load(open(args.plan))
    gd = Path(plan['grpo_dir']); ad = gd/'async'; ad.mkdir(parents=True, exist_ok=True)
    groups_dir = ROLL/(plan['rollout_dir'] + '-async')/'groups'
    state_f = ad/'TRAIN_STATE.json'
    state = json.loads(state_f.read_text()) if state_f.exists() else dict(version=args.init_version, steps=[])
    done_groups = {g for s in state['steps'] for g in s['groups']}

    import torch
    import torch.utils.checkpoint
    from transformers import AutoTokenizer
    from dpo_train import render_rollout
    from grpo_train import reward
    from neural.model_loading import LORA_TARGETS, load_causal_lm
    from peft import LoraConfig, PeftModel, get_peft_model

    t0 = time.time()
    device = torch.device('cuda', 0)
    tok = AutoTokenizer.from_pretrained(plan['model'])
    model = load_causal_lm(plan['model'], device=device)
    for path in plan['base_lora']:
        model = PeftModel.from_pretrained(model, path).merge_and_unload()
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    version = state['version']
    start = gd/'ckpt'/f'v{version}' if state['steps'] else (Path(args.init_ckpt) if args.init_ckpt else None)
    if start is not None:
        model = PeftModel.from_pretrained(model, str(start/'lora'), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=plan['lora_rank'], lora_alpha=plan['lora_rank'], lora_dropout=0.0,
                                                 target_modules=LORA_TARGETS))
    base = model.get_base_model()
    core, head = base.model, base.lm_head
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=plan['lr'], weight_decay=0.0)
    if start is not None and (start/'optim.pt').exists():
        opt.load_state_dict(torch.load(start/'optim.pt', map_location=device))
        for gr in opt.param_groups:
            gr['lr'] = plan['lr']
    log(stage='loaded', seconds=round(time.time() - t0), version=version, start=str(start), resumed_steps=len(state['steps']),
        trainable=sum(p.numel() for p in params))
    if start is not None and not (ad/'LATEST.json').exists():
        write_json(ad/'LATEST.json', dict(version=version, lora=str(start/'lora'), time=time.time()))
    inv_t = 1.0 / plan['temperature']

    def chunk_logp(h, w, t):
        logits = torch.nn.functional.linear(h, w).float() * inv_t
        return torch.log_softmax(logits, -1).gather(-1, t[:, None]).squeeze(-1).sum()

    def backward_sample(s):
        """-A * sum log pi of one rollout, backward (gradient summed into p.grad); returns (scored tokens, logp)"""
        msgs = json.loads((Path(s['dir'])/'messages.json').read_text())
        ids, pos = render_rollout(tok, msgs[:2], msgs[2:])
        if s['cut'] and pos and pos[-1] == len(ids) - 1:
            ids, pos = ids[:-1], pos[:-1]
        ids = ids[:plan['max_tokens']]
        pos = [p for p in pos if p < len(ids)]
        if not pos:
            return 0, 0.
        hidden = core(input_ids=torch.tensor([ids], device=device), use_cache=False).last_hidden_state[0]
        sel = hidden.index_select(0, torch.tensor(pos, device=device) - 1)
        tgt = torch.tensor([ids[i] for i in pos], device=device)
        lp = 0.
        for i in range(0, len(pos), 4096):
            lp = lp + torch.utils.checkpoint.checkpoint(chunk_logp, sel[i:i + 4096], head.weight, tgt[i:i + 4096],
                                                        use_reentrant=False)
        (-s['adv'] * lp).backward()
        return len(pos), float(lp)

    def load_group(path):
        g = json.loads(path.read_text())
        samples = []
        for x in g['samples']:
            d = Path(x['dir'])
            if not (d/'RESULT.json').exists():
                continue
            res = json.loads((d/'RESULT.json').read_text())
            vers = [((c.get('hbcot') or {}).get('lora_version')) for c in res.get('calls', [])]
            vers = [v for v in vers if v is not None]
            samples.append(dict(dir=str(d), j=x['j'], reward=reward(res, plan), resolved=bool(res['resolved']),
                                submitted=bool(res.get('submitted')), calls=res['n_calls'],
                                cut=str(res.get('error') or '').startswith('finish_reason'),
                                vmin=min(vers, default=None), vmax=max(vers, default=None)))
        mean = sum(s['reward'] for s in samples) / max(1, len(samples))
        for s in samples:
            s['adv'] = s['reward'] - mean if len(samples) >= 2 else 0.
        return g['iid'], samples

    model.train()
    batch, acc = [], dict(tok=0, lp=0., lp_pos=[0., 0], lp_neg=[0., 0], items=0)
    tb = time.time()

    def step(final=False):
        nonlocal batch, acc, version, tb
        norm = 0.
        if acc['tok'] > 0:
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(1.0 / acc['tok'])
            norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            if math.isfinite(norm):
                opt.step()
        opt.zero_grad(set_to_none=True)
        version += 1
        out = gd/'ckpt'/f'v{version}'
        tmp = gd/'ckpt'/f'.v{version}.tmp'
        model.save_pretrained(tmp/'lora')
        torch.save(opt.state_dict(), tmp/'optim.pt')
        samples = [s for _, ss in batch for s in ss]
        stats = dict(version=version, groups=len(batch), samples=len(samples), items=acc['items'], scored_tokens=acc['tok'],
                     resolved=sum(s['resolved'] for s in samples), resolve_rate=round(sum(s['resolved'] for s in samples) / max(1, len(samples)), 4),
                     submitted=sum(s['submitted'] for s in samples), mean_calls=round(sum(s['calls'] for s in samples) / max(1, len(samples)), 1),
                     mean_reward=round(sum(s['reward'] for s in samples) / max(1, len(samples)), 4),
                     tasks_mixed=sum(1 for _, ss in batch if len({s['resolved'] for s in ss}) == 2),
                     lag_max=max((version - 1 - s['vmin'] for s in samples if s['vmin'] is not None), default=None),
                     grad_norm=round(norm, 4), lr=plan['lr'], logp_per_token=round(acc['lp'] / max(1, acc['tok']), 4),
                     logp_per_token_pos=round(acc['lp_pos'][0] / max(1, acc['lp_pos'][1]), 4),
                     logp_per_token_neg=round(acc['lp_neg'][0] / max(1, acc['lp_neg'][1]), 4),
                     batch_seconds=round(time.time() - tb), final=final,
                     peak_gib=round(torch.cuda.max_memory_allocated(device) / 2**30, 1))
        (tmp/'report.json').write_text(json.dumps(dict(stats=stats, groups={i: ss for i, ss in batch}), indent=1) + '\n')
        if out.exists():                       # leftover of an interrupted earlier attempt at this version
            os.rename(out, gd/'ckpt'/f'.v{version}.old.{int(time.time())}')
        os.rename(tmp, out)
        state['version'] = version
        state['steps'].append(dict(version=version, groups=[i for i, _ in batch], stats=stats))
        write_json(state_f, state)
        write_json(ad/'LATEST.json', dict(version=version, lora=str(out/'lora'), time=time.time()))
        log(stage='step', **stats)
        done_groups.update(i for i, _ in batch)
        batch, acc = [], dict(tok=0, lp=0., lp_pos=[0., 0], lp_neg=[0., 0], items=0)
        tb = time.time()

    seen = set()
    dropped = 0
    while True:
        files = sorted((p for p in groups_dir.glob('*.json') if p.stem not in done_groups and p.stem not in seen),
                       key=lambda p: p.stat().st_mtime) if groups_dir.exists() else []
        for f in files:
            iid, samples = load_group(f)
            seen.add(iid)
            lag = max((version - s['vmin'] for s in samples if s['vmin'] is not None), default=0)
            if lag > args.max_lag:
                dropped += 1
                log(stage='drop', iid=iid, lag=lag); continue
            tg = time.time()
            for s in samples:
                if abs(s['adv']) <= 1e-9:
                    continue
                try:
                    n, lp = backward_sample(s)
                except ValueError as exc:
                    log(stage='skip', dir=s['dir'], reason=str(exc)); continue
                acc['tok'] += n; acc['lp'] += lp; acc['items'] += 1
                side = acc['lp_pos'] if s['adv'] > 0 else acc['lp_neg']
                side[0] += lp; side[1] += n
            batch.append((iid, samples))
            log(stage='group', iid=iid, n=len(samples), resolved=sum(s['resolved'] for s in samples), lag=lag,
                in_batch=len(batch), seconds=round(time.time() - tg))
            write_json(ad/'PROGRESS.json', dict(version=version, processed=len(done_groups) + len(batch) + dropped,
                                                in_batch=len(batch), time=time.time()))
            if len(batch) >= args.batch_groups:
                step()
                write_json(ad/'PROGRESS.json', dict(version=version, processed=len(done_groups) + dropped, in_batch=0,
                                                    time=time.time()))
        if not files:
            finished = all((ad/f'ROLLOUTS_DONE.{c}.json').exists() for c in args.controllers.split(','))
            if finished:
                if batch and acc['tok'] > 0:
                    step(final=True)
                log(stage='finished', version=version, dropped=dropped, seconds=round(time.time() - t0))
                write_json(ad/'DONE.json', dict(version=version, dropped=dropped, time=time.time()))
                return
            time.sleep(20)


if __name__ == '__main__':
    main()
