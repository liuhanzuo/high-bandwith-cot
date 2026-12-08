"""Distillation in the hybrid layout (2026-12-08): the turn being written is read token by token, finished turns sit
in the history as compressed K-token blocks (block_server.py --mode hybrid). Same data, teacher and outputs as
comp_distill_swe.py (teacher = DPO r1+r2 on the ordinary token sequence; student = backbone + LoRA + MTP head + reader;
KL(teacher || student slot) on the scored tokens), but each scored token is predicted as in hybrid serving:
history blocks + this call's template text + this turn so far as ordinary tokens (scripts/antiloop/hyb_distill.py:
one pass over the compressed layout without gradients, a branch with gradients per scored turn).

Why: the training-free hybrid check c2h1 (comp-swe-k2-on1, 12-08 16:33 entry) fixed the code-writing errors of the
compressed arm (failing code commands 12% against 31%) but loops (12.5% exact repeated commands, AR 1.6%): the LoRA,
MTP head and reader were trained only with every turn compressed, never with plain turns reading compressed history.
Per rollout, --turns-per-rollout turns are scored (random for training, fixed per rollout for evaluation); a scored
turn is fed as at most --max-turn-tokens tokens, after re-reading up to --branch-max fed positions before it (from the
start of the previous turn's blocks at most), with gradients. No gradient checkpointing (a checkpointed layer would
append to the cache again on the backward replay).
--block-lora (12-08 21:40): the LoRA only at block positions (neural/masked_lora.py): tool output, template text and
the turn being written are computed by the base weights; --branch-turns N lets the branch reach the blocks of the last N
turns (the LoRA then gets gradients from more blocks).
Usage: hyb_distill_swe.py --out DIR --init-dir DIR [--k 2] [--turns-per-rollout 8] [--branch-max 1024] [--branch-turns 1]
       [--block-lora] [--smoke]
"""
import argparse, glob, json, math, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parent/'swe')); sys.path.insert(0, str(HERE))

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

import run_swe_agent as A
from neural.comp_history import BLK, rollout_segments
from hyb_distill import HybridScorer, turn_plan
from neural.masked_lora import patch_peft

torch.backends.cuda.enable_cudnn_sdp(False)      # see neural/serving.py: cuDNN SDPA is wrong for queries continuing a cache
from neural.model_loading import load_causal_lm
from neural.mtp import MTPHead
from neural.text_blocks import build_reader

ROLL = '/jfs/liuhanzuo/cot-research/antiloop/rollouts'
DPO = '/jfs/liuhanzuo/cot-research/antiloop/dpo'
G = '/jfs/liuhanzuo/cot-research/gsm8k/blocks-27b-gen-mtp-k2'


def rollout_dirs(patterns):
    out = []
    for pat in patterns:
        out += [str(Path(p).parent) for p in sorted(glob.glob(f'{ROLL}/{pat}/RESULT.json'))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/jfs/hf/Qwen/Qwen3.8-27B')
    ap.add_argument('--base-lora', default=f'{DPO}/r1/lora,{DPO}/r2/lora')
    ap.add_argument('--k', type=int, default=2)
    ap.add_argument('--init-g', default=G, help='compressed checkpoint (lora/ + adapters.pt) to start from')
    ap.add_argument('--init-dir', help='start from an earlier output of this script (lora/, mtp_head.pt, reader.pt)')
    ap.add_argument('--train-runs', nargs='+', default=['grpo-r3/s00*/g*/*', 'gym-dpo1-s2/*', 'gym-dpo1-s3/*'])
    ap.add_argument('--eval-runs', nargs='+', default=['grpo-r3-async/g*/*'])
    ap.add_argument('--n-train', type=int, default=1000); ap.add_argument('--n-eval', type=int, default=40)
    ap.add_argument('--eval2-runs', nargs='*', default=[], help='second eval set (holdout tasks allowed)')
    ap.add_argument('--n-eval2', type=int, default=40)
    ap.add_argument('--lr', type=float, default=5e-5, help='LoRA')
    ap.add_argument('--mtp-lr', type=float, default=2e-5); ap.add_argument('--reader-lr', type=float, default=1e-4)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--accum', type=int, default=8); ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--max-tokens', type=int, default=49152, help='teacher sequence cap (longer rollouts are cut)')
    ap.add_argument('--holdout', help='JSON list of task ids whose rollouts are never used')
    ap.add_argument('--out', required=True); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--smoke', action='store_true', help='8 rollouts x 2 epochs, 8k tokens: check the code path')
    ap.add_argument('--turns-per-rollout', type=int, default=8)
    ap.add_argument('--branch-max', type=int, default=1024, help='fed positions re-read with gradients before a turn')
    ap.add_argument('--branch-turns', type=int, default=1,
                    help='the branch re-reads back to the first block of the turn this many turns before at most')
    ap.add_argument('--block-lora', action='store_true',
                    help='the LoRA only at block positions (neural/masked_lora.py), base weights everywhere else')
    ap.add_argument('--max-turn-tokens', type=int, default=1536)
    ap.add_argument('--data-only', action='store_true', help='encode the data, log its statistics and stop (CPU)')
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log = lambda **d: print(json.dumps(dict(t=round(time.time() - t0), **d)), flush=True)
    rng = random.Random(args.seed)
    K = args.k
    tok = AutoTokenizer.from_pretrained(args.model)
    eos = tok.convert_tokens_to_ids('<|im_end|>')
    render = lambda m: tok.apply_chat_template(m, tools=A.TOOLS, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
    held = set(json.load(open(args.holdout))) if args.holdout else set()
    evald = [d for d in rollout_dirs(args.eval_runs) if Path(d).name not in held]
    rng.shuffle(evald); evald = evald[:args.n_eval]
    train = [d for d in rollout_dirs(args.train_runs) if d not in set(evald) and Path(d).name not in held]
    rng.shuffle(train); train = train[:args.n_train]
    eval2 = [d for d in rollout_dirs(args.eval2_runs) if d not in set(train)]
    rng.shuffle(eval2); eval2 = eval2[:args.n_eval2]
    if args.smoke:
        train, evald, eval2, args.accum, args.max_tokens, args.epochs = train[:8], evald[:2], eval2[:2], 2, 8192, 2.0

    def encode(d):
        """(segments, plan, teacher ids, teacher index of every turn's first token, turns scored in evaluation)"""
        msgs = json.loads((Path(d)/'messages.json').read_text())
        res = json.loads((Path(d)/'RESULT.json').read_text())
        calls = res.get('calls', [])
        hb = [c.get('hbcot') or {} for c in calls]
        if calls and all(h.get('tokens') is not None for h in hb):     # the student's own rollout: its exact tokens
            turns = [(h['tokens'], c.get('finish') == 'stop') for h, c in zip(hb, calls)]
        elif any(c.get('finish') != 'stop' for c in calls):
            return None                                   # a teacher turn cut by the token cap: not a policy we imitate
        else:
            turns = [(tok(m['content'] or '', add_special_tokens=False)['input_ids'], True)
                     for m in msgs[2:] if m['role'] == 'assistant']
        try:
            segs = rollout_segments(tok, msgs, turns, K, eos, render)
        except ValueError:
            return None
        teacher, starts = [], []
        for seg in segs:                                  # ordinary tokens: the same stream without block fillers
            if seg[0] == BLK:
                starts.append(len(teacher))
                teacher += [t for b in seg[1] for t in b][:seg[2]]
            else:
                teacher += seg[1]
        _, plan = turn_plan(segs, K, args.branch_max, args.branch_turns)
        for turn in plan:
            turn['tokens'] = turn['tokens'][:args.max_turn_tokens]
        ok = [t for t, st in enumerate(starts) if st + len(plan[t]['tokens']) <= args.max_tokens]
        if not ok:
            return None
        fixed = sorted(random.Random(d).sample(ok, min(len(ok), args.turns_per_rollout)))
        return segs, plan, teacher[:args.max_tokens], starts, ok, fixed

    tr = [e for e in map(encode, train) if e]; ev = [e for e in map(encode, evald) if e]
    ev2 = [e for e in map(encode, eval2) if e]
    log(stage='data', train=len(tr), eval=len(ev), eval2=len(ev2), of=(len(train), len(evald), len(eval2)),
        holdout_tasks=len(held),
        mean_teacher_tokens=round(sum(len(e[2]) for e in tr) / max(1, len(tr))),
        mean_turns=round(sum(len(e[4]) for e in tr) / max(1, len(tr)), 1),
        mean_turn_tokens=round(sum(len(p['tokens']) for e in tr for p in e[1]) / max(1, sum(len(e[1]) for e in tr)), 1))

    if args.data_only:
        branch = [min(p['P'] - p['start'], args.branch_max) + len(p['tokens']) for e in tr for p in e[1]]
        log(stage='data_only', turns=len(branch), mean_branch_positions=round(sum(branch) / max(1, len(branch)), 1),
            max_branch_positions=max(branch, default=0),
            mean_P=round(sum(p['P'] for e in tr for p in e[1]) / max(1, len(branch))),
            per_rollout_grad_positions=round(sum(branch) / max(1, len(tr)) * min(1, args.turns_per_rollout /
                                                                              max(1, sum(len(e[4]) for e in tr) / max(1, len(tr)))), 1))
        return
    device = torch.device('cuda', 0)
    from peft import PeftModel
    model = load_causal_lm(args.model, device=device)
    for path in [x for x in args.base_lora.split(',') if x]:
        model = PeftModel.from_pretrained(model, path).merge_and_unload()
    for p in model.parameters():
        p.requires_grad_(False)
    init = args.init_dir or args.init_g
    model = PeftModel.from_pretrained(model, f'{init}/lora', is_trainable=True)
    if args.block_lora:
        n_patched = patch_peft(model)
    base = model.get_base_model()
    core, lm = base.model, base.lm_head
    if args.init_dir:                                     # an earlier output of this script
        saved = torch.load(f'{init}/reader.pt', map_location='cpu')
        assert saved['k'] == K, (saved['k'], K)
        mtp = MTPHead.from_checkpoint(args.model, base, device=device, dtype=torch.float32,
                                      weights=f'{init}/mtp_head.pt')
        reader_kind, reader_state = saved['kind'], saved['state']
    else:
        adapters = torch.load(f'{init}/adapters.pt', map_location='cpu')
        assert adapters['k'] == K, (adapters['k'], K)
        mtp = MTPHead.from_checkpoint(args.model, base, device=device, dtype=torch.float32)
        mtp.load_state_dict({k.removeprefix('mtp.'): v for k, v in adapters['writer'].items()}, strict=True)
        reader_kind, reader_state = adapters.get('reader_kind', 'mixing'), adapters['reader']
        del adapters
    mtp.train()
    reader = build_reader(reader_kind, base.get_input_embeddings(), K, base.config.get_text_config().hidden_size)
    missing = reader.load_state_dict(reader_state, strict=False)
    assert not missing.unexpected_keys and all(k.startswith('embedding.') for k in missing.missing_keys), missing
    del reader_state
    for name, child in reader.named_children():          # not .to() on the reader: it would cast the shared embedding
        if name != 'embedding':
            child.to(device=device, dtype=torch.float32)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    mtp_params = list(mtp.parameters())
    reader_params = [p for n, p in reader.named_parameters() if not n.startswith('embedding.')]
    for p in mtp_params + reader_params:
        p.requires_grad_(True)
    params = lora_params + mtp_params + reader_params
    log(stage='model', lora=sum(p.numel() for p in lora_params), mtp=sum(p.numel() for p in mtp_params),
        reader=sum(p.numel() for p in reader_params), block_lora_layers=n_patched if args.block_lora else None)

    def kl_chunk(student_h, teacher_h, tgt):
        s = F.log_softmax(lm(student_h.to(lm.weight.dtype)).float(), -1)
        t = F.log_softmax(lm(teacher_h.to(lm.weight.dtype)).float(), -1)
        return (t.exp() * (t - s)).sum(), (s.argmax(-1) == t.argmax(-1)).sum(), (s.argmax(-1) == tgt).sum()

    scorer = HybridScorer(core, reader, mtp, K, device, block_lora=args.block_lora)

    def losses(e, grad, turns=None, scale=1.0):
        """per slot (KL sum, top-1 agreement with the teacher, hits on the rollout token, count) over the scored turns;
        with grad, each branch's KL / count * scale is back-propagated as soon as it is computed"""
        segs, plan, teacher, starts, ok, fixed = e
        turns = fixed if turns is None else turns
        with torch.no_grad(), model.disable_adapter():
            th = core(input_ids=torch.tensor([teacher], device=device), use_cache=False).last_hidden_state[0]
        n_total = sum(len(plan[t]['tokens']) for t in turns)
        res = [[0., 0, 0, 0] for _ in range(K)]

        def branch(t, states, offset):
            seq, P, tst = plan[t]['tokens'], plan[t]['P'], starts[t]
            total = 0.
            for d in range(K):
                sel = [(P - 1 + j - offset, seq[j + d], tst + j + d) for j in range(0, len(seq), K) if j + d < len(seq)]
                if not sel:
                    continue
                si = torch.tensor([q for q, _, _ in sel], device=device)
                ti = torch.tensor([x - 1 for _, _, x in sel], device=device)
                tg = torch.tensor([y for _, y, _ in sel], device=device)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    k_, a_, h_ = kl_chunk(states[d][0].index_select(0, si), th.index_select(0, ti), tg)
                total = total + k_
                res[d][0] += float(k_.detach()); res[d][1] += int(a_); res[d][2] += int(h_); res[d][3] += len(sel)
            if grad and torch.is_tensor(total):
                (total / max(1, n_total) * scale).backward()

        if grad:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                scorer.run(segs, plan, turns, branch)
        else:
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                scorer.run(segs, plan, turns, branch)
        return res

    def evaluate(ev=ev):
        model.eval(); mtp.eval()
        tot = [[0., 0, 0, 0] for _ in range(K)]
        for e in ev:
            for d, (k, a, h, n) in enumerate(losses(e, grad=False)):
                tot[d][0] += float(k); tot[d][1] += a; tot[d][2] += h; tot[d][3] += n
        model.train(); mtp.train()
        return {f'slot{d}': dict(kl=round(k / max(1, n), 4), agree=round(a / max(1, n), 4), acc=round(h / max(1, n), 4))
                for d, (k, a, h, n) in enumerate(tot)}

    def save():
        model.save_pretrained(out/'lora')
        torch.save(dict(num_layers=1 + len(mtp.extra), feature_layers=mtp.feature_layers or None,
                        state={k: v.detach().cpu() for k, v in mtp.state_dict().items()}), out/'mtp_head.pt')
        torch.save(dict(kind=type(reader).__name__.replace('BlockReader', '').lower(), k=K,
                        state={k: v.detach().cpu() for k, v in reader.state_dict().items()
                               if not k.startswith('embedding.')}), out/'reader.pt')

    report = dict(args=vars(args), n_train=len(tr), n_eval=len(ev), n_eval2=len(ev2))
    report['eval_before'] = evaluate(); log(stage='eval_before', **report['eval_before'])
    if ev2:
        report['eval2_before'] = evaluate(ev2); log(stage='eval2_before', **report['eval2_before'])
    opt = torch.optim.AdamW([dict(params=lora_params, lr=args.lr), dict(params=mtp_params, lr=args.mtp_lr),
                             dict(params=reader_params, lr=args.reader_lr)], weight_decay=0.0)
    steps = max(1, math.ceil(len(tr) * args.epochs / args.accum)); warm = max(args.warmup, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    order, hist = [], []
    for step in range(steps):
        acc = [[0., 0, 0] for _ in range(K)]
        for _ in range(args.accum):
            if not order:
                order = list(range(len(tr))); rng.shuffle(order)
            e = tr[order.pop()]
            turns = sorted(rng.sample(e[4], min(len(e[4]), args.turns_per_rollout)))
            parts = losses(e, grad=True, turns=turns, scale=1.0 / args.accum)
            for d, (k, a, h, m) in enumerate(parts):
                acc[d][0] += k; acc[d][1] += a; acc[d][2] += m
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if math.isfinite(norm):
            opt.step()
        opt.zero_grad(set_to_none=True); sched.step()
        entry = dict(step=step + 1, of=steps, grad_norm=round(norm, 3), lr=sched.get_last_lr()[0],
                     kl=[round(k / max(1, m), 4) for k, _, m in acc], agree=[round(a / max(1, m), 4) for _, a, m in acc],
                     peak_gib=round(torch.cuda.max_memory_allocated(device) / 2**30, 1), seconds=round(time.time() - t0))
        hist.append(entry)
        if step % 5 == 0 or step == steps - 1 or args.smoke:
            log(stage='train', **entry)
        if (step + 1) % 40 == 0:
            save()
    save()
    report['history'] = hist
    report['eval_after'] = evaluate(); log(stage='eval_after', **report['eval_after'])
    if ev2:
        report['eval2_after'] = evaluate(ev2); log(stage='eval2_after', **report['eval2_after'])
    report['seconds'] = round(time.time() - t0)
    (out/'report.json').write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
