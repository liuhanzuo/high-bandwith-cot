"""Distil the MTP head onto the DPO backbone on SWE agent rollouts (2026-12-07), before block-decoding GRPO at K=4.

Why: K=4 GRPO from the L1 head (trained on the base 27B's math / chat / SWE-smith outputs) solved 5 of 59 SWE-Gym
rollouts (K=2 with the pretrained head: 79 of 97); 6 of 7 task groups were all-zero, so GRPO had nothing to learn from.
The head has never seen what the DPO backbone (r1 + r2 merged) writes in agent rollouts.
What: backbone = Qwen3.8-27B + PLAN.base_lora merged, frozen. Data = finished K=1 rollouts of DPO-trained policies on
SWE-Gym (never SWE-bench Verified), rendered as the server saw them (dpo_train.render_rollout). For every assistant
token at position p and depth d = 1..--depths: student = lm_head(s_d[p-1-d]) where s_d = mtp(s_{d-1}, token_{t+d})
(teacher-forced chain, as served), teacher = the backbone's own next-token distribution at p-1, loss = KL(teacher ||
student) summed over tokens and depths / tokens. Only the MTP head is trained (fp32, bf16 autocast), from --init.
Held-out rollouts (--eval-runs, the policy closest to the GRPO start) report per depth: KL, top-1 agreement with the
backbone, and accuracy on the sampled token, before and after.
Writes <out>/mtp_head.pt (scripts/mtp_train.py format: block_server.py --mtp-weights / PLAN.mtp_weights) and report.json.
Usage: mtp_distill_swe.py --out DIR [--init L1/mtp_head.pt] [--train-runs ...] [--eval-runs ...] [--n-train 800]
"""
import argparse, glob, json, math, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parent/'swe')); sys.path.insert(0, str(HERE))

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

from dpo_train import render_rollout
from neural.model_loading import load_causal_lm
from neural.mtp import MTPHead

ROLL = '/jfs/liuhanzuo/cot-research/antiloop/rollouts'
DPO = '/jfs/liuhanzuo/cot-research/antiloop/dpo'


def rollout_dirs(patterns):
    out = []
    for pat in patterns:
        out += [str(Path(p).parent) for p in sorted(glob.glob(f'{ROLL}/{pat}/RESULT.json'))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/jfs/hf/Qwen/Qwen3.8-27B')
    ap.add_argument('--base-lora', default=f'{DPO}/r1/lora,{DPO}/r2/lora')
    ap.add_argument('--init', default='/jfs/liuhanzuo/cot-research/mtp-train/L1/mtp_head.pt')
    ap.add_argument('--train-runs', nargs='+', default=['grpo-r3/s00*/g*/*', 'gym-dpo1-s2/*', 'gym-dpo1-s3/*'])
    ap.add_argument('--eval-runs', nargs='+', default=['grpo-r3-async/g*/*'])
    ap.add_argument('--n-train', type=int, default=800); ap.add_argument('--n-eval', type=int, default=40)
    ap.add_argument('--depths', type=int, default=3); ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--accum', type=int, default=8); ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--max-tokens', type=int, default=65536)
    ap.add_argument('--out', required=True); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--smoke', action='store_true', help='8 rollouts x 3 epochs, 8k tokens: check the code path')
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log = lambda **d: print(json.dumps(dict(t=round(time.time() - t0), **d)), flush=True)
    rng = random.Random(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    evald = rollout_dirs(args.eval_runs); rng.shuffle(evald); evald = evald[:args.n_eval]
    train = [d for d in rollout_dirs(args.train_runs) if d not in set(evald)]
    rng.shuffle(train); train = train[:args.n_train]
    if args.smoke:
        train, evald, args.accum, args.max_tokens, args.epochs = train[:8], evald[:2], 1, 8192, 3.0

    def encode(d):
        msgs = json.loads((Path(d)/'messages.json').read_text())
        try:
            ids, pos = render_rollout(tok, msgs[:2], msgs[2:])
        except ValueError:
            return None
        ids = ids[:args.max_tokens]
        pos = [p for p in pos if p < len(ids)]
        return (ids, pos) if pos else None

    tr = [e for e in map(encode, train) if e]; ev = [e for e in map(encode, evald) if e]
    log(stage='data', train=len(tr), eval=len(ev), mean_tokens=round(sum(len(e[0]) for e in tr) / max(1, len(tr))),
        mean_scored=round(sum(len(e[1]) for e in tr) / max(1, len(tr))))

    device = torch.device('cuda', 0)
    backbone = load_causal_lm(args.model, device=device)
    from peft import PeftModel
    for path in [x for x in args.base_lora.split(',') if x]:
        backbone = PeftModel.from_pretrained(backbone, path).merge_and_unload()
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    head = MTPHead.from_checkpoint(args.model, backbone, device=device, dtype=torch.float32, weights=args.init or None).train()
    lm = backbone.lm_head

    def kl_chunk(student_h, teacher_h, tgt):
        s = F.log_softmax(lm(student_h.to(lm.weight.dtype)).float(), -1)
        t = F.log_softmax(lm(teacher_h.to(lm.weight.dtype)).float(), -1)
        kl = (t.exp() * (t - s)).sum()
        return kl, (s.argmax(-1) == t.argmax(-1)).sum(), (s.argmax(-1) == tgt).sum()

    def losses(e, grad):
        """per depth (KL sum, top-1 agreement with the backbone, hits on the sampled token, count)"""
        ids, pos = e
        x = torch.tensor([ids], device=device)
        positions = torch.arange(len(ids), device=device)[None]
        with torch.no_grad():
            s0 = backbone.model(input_ids=x, use_cache=False).last_hidden_state
        state, res = s0, []
        for d in range(1, args.depths + 1):
            nxt = torch.roll(x, -d, 1)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                if grad:
                    state = checkpoint(lambda st, nx: head(st, nx, positions), state, nxt, use_reentrant=False)
                else:
                    with torch.no_grad():
                        state = head(state, nxt, positions)
            ps = [p for p in pos if p - 1 - d >= 0]
            si = torch.tensor([p - 1 - d for p in ps], device=device)
            ti = torch.tensor([p - 1 for p in ps], device=device)
            tg = torch.tensor([ids[p] for p in ps], device=device)
            kl, agree, hit = 0., 0, 0
            for i in range(0, len(ps), 2048):
                sh = state[0].index_select(0, si[i:i + 2048]); th = s0[0].index_select(0, ti[i:i + 2048])
                if grad:
                    k, a, h = checkpoint(kl_chunk, sh, th, tg[i:i + 2048], use_reentrant=False)
                else:
                    with torch.no_grad():
                        k, a, h = kl_chunk(sh, th, tg[i:i + 2048])
                kl = kl + k; agree += int(a); hit += int(h)
            res.append((kl, agree, hit, len(ps)))
        return res

    def evaluate():
        head.eval()
        tot = [[0., 0, 0, 0] for _ in range(args.depths)]
        for e in ev:
            for d, (k, a, h, n) in enumerate(losses(e, grad=False)):
                tot[d][0] += float(k); tot[d][1] += a; tot[d][2] += h; tot[d][3] += n
        head.train()
        return {f'depth{d + 1}': dict(kl=round(k / max(1, n), 4), agree=round(a / max(1, n), 4), acc=round(h / max(1, n), 4))
                for d, (k, a, h, n) in enumerate(tot)}

    report = dict(args=vars(args), n_train=len(tr), n_eval=len(ev))
    report['eval_before'] = evaluate(); log(stage='eval_before', **report['eval_before'])
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.0)
    # warm up from ~0: the head is already good, and Adam's first steps move every weight by about lr in the gradient's
    # sign (a 2-step smoke test at 5e-5 without warm-up raised the depth-1 KL from 0.08 to 1.2)
    steps = max(1, math.ceil(len(tr) * args.epochs / args.accum)); warm = max(args.warmup, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    order, hist = [], []
    for step in range(steps):
        acc = [[0., 0, 0] for _ in range(args.depths)]
        n_tok = 0
        for _ in range(args.accum):
            if not order:
                order = list(range(len(tr))); rng.shuffle(order)
            parts = losses(tr[order.pop()], grad=True)
            n = sum(p[3] for p in parts)
            (sum(p[0] for p in parts) / max(1, n) / args.accum).backward()
            for d, (k, a, h, m) in enumerate(parts):
                acc[d][0] += float(k.detach()); acc[d][1] += a; acc[d][2] += m
            n_tok += n
        norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0))
        if math.isfinite(norm):
            opt.step()
        opt.zero_grad(set_to_none=True); sched.step()
        entry = dict(step=step + 1, of=steps, grad_norm=round(norm, 3), lr=sched.get_last_lr()[0],
                     kl=[round(k / max(1, m), 4) for k, _, m in acc], agree=[round(a / max(1, m), 4) for _, a, m in acc],
                     peak_gib=round(torch.cuda.max_memory_allocated(device) / 2**30, 1))
        hist.append(entry)
        if step % 5 == 0 or step == steps - 1 or args.smoke:
            log(stage='train', **entry)
    torch.save(dict(num_layers=1 + len(head.extra), feature_layers=head.feature_layers or None,
                    state={k: v.detach().cpu() for k, v in head.state_dict().items()}), out/'mtp_head.pt')
    report['history'] = hist
    report['eval_after'] = evaluate(); log(stage='eval_after', **report['eval_after'])
    report['seconds'] = round(time.time() - t0)
    (out/'report.json').write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
