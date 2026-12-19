"""Warm start for compressed block GRPO (2026-12-08): distil the DPO policy into the compressed-history block model.

Why: compressed K=2 (the G checkpoint, general data, history re-read as ordinary tokens) solved 10 of 100 SWE-bench
Verified tasks against 25 for AR, mostly by looping and never submitting; GRPO needs a start that already solves
a good share of SWE-Gym tasks. The block model has never seen agent rollouts in which its own earlier turns stay
compressed (neural/comp_history.py), which is the format GRPO will serve.
What: teacher = Qwen3.8-27B + PLAN base LoRAs (DPO r1 + r2) merged, adapters off, on the ordinary token sequence.
Student = the same backbone + a trainable LoRA + MTP head + block reader (init: the G checkpoint), on the
compressed-history layout of the same rollout (every assistant turn as K-token blocks, the reader turning each block
into one position, kept compressed for the rest of the rollout). For every assistant token (stop token included):
KL(teacher next-token distribution || student slot distribution), summed over tokens / tokens. Data: finished K=1
rollouts of DPO-trained policies on SWE-Gym (never SWE-bench Verified), assistant text tokenised as in the trainers.
Held-out rollouts report per slot: KL, top-1 agreement with the teacher, accuracy on the sampled token, before/after.
--holdout FILE (JSON list of task ids): no rollout of these tasks is used (training or evaluation), so the solve rate
of the distilled model can be checked on tasks it has not seen (tasks/comp_check40.json: 40 tasks outside the GRPO
pool with three DPO r1 samples each).
Writes <out>/lora (PEFT), mtp_head.pt (scripts/mtp_train.py format), reader.pt ({kind, k, state}), report.json: a
start checkpoint for grpo_async_train.py (PLAN.block_mode compressed).
On-policy rounds (2026-12-08): --train-runs may name rollouts sampled by the compressed student itself
(block_server.py --mode compressed --keep-blocks --return-tokens, e.g. comp_check.sh-style runs on SWE-Gym training
tasks). Those carry the generated token ids of every call; the student layout is rebuilt from them exactly as the
server built it, a turn cut by the token cap is kept (the teacher scores the student's runaway output too), and the
teacher reads the same tokens as ordinary tokens -- so the student is corrected on the states it actually visits.
--init-dir DIR starts from an earlier output of this script (lora/, mtp_head.pt, reader.pt) instead of --init-g.
--eval2-runs: a second evaluation set, e.g. student rollouts on the --holdout tasks (allowed here: never trained on),
reported as eval2_before / eval2_after.
--compress-tools (2026-12-09): the content of every tool response is compressed too, as read-only K-token blocks
(comp_history.template_segments, served with block_server --compress-tools); the targets are still the assistant tokens.
--score-tools W (with --compress-tools, 2026-12-09): the tokens of the tool-response blocks are distilled too, as a
second term W * mean KL(teacher || student) over them (comp_history.tool_targets). Why: without it the student only
learns to read tool blocks through the assistant tokens that depend on them; c2t0/c2t1 rollouts keep re-reading the
same file lines. Where the teacher can copy tool output seen before (a file read twice), the student now has to
predict it from the compressed blocks. Reported as tool<slot> in the evaluations and tool_kl in the training log.
Usage: comp_distill_swe.py --out DIR [--k 2] [--init-g DIR | --init-dir DIR] [--n-train 1000] [--compress-tools] [--smoke]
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
from neural.comp_history import BLK, flatten, layout_states, plain_tokens, rollout_segments, score_targets, tool_targets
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
    ap.add_argument('--compress-tools', nargs='?', const='all', default=None, choices=['all', 'reads'],
                    help="tool responses as read-only blocks too; 'reads' only what is not file content (2026-12-10)")
    ap.add_argument('--keep-head', type=int, default=0,
                    help='with --compress-tools: a compressed response keeps its first N tokens ordinary (2026-12-10)')
    ap.add_argument('--keep-tail', type=int, default=0,
                    help='with --compress-tools: likewise its last N tokens')
    ap.add_argument('--score-tools', type=float, default=0.0,
                    help='weight of the KL term on the tokens of tool-response blocks (0 = assistant tokens only)')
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
        """(student layout, teacher ids, targets [(query, slot, token, teacher index)]) or None"""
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
            segs = rollout_segments(tok, msgs, turns, K, eos, render, tools=args.compress_tools,
                                    head=args.keep_head, tail=args.keep_tail)
        except ValueError:
            return None
        teacher, starts = [], []
        for seg in segs:                                  # ordinary tokens: the same stream without block fillers
            if seg[0] == BLK:
                starts.append(len(teacher))
            teacher += plain_tokens(seg)
        fl = flatten(segs, K)
        targets, b = [], 0
        for (first, n_blocks, n_real), start in zip(fl.queries, starts):
            for j in range(n_blocks):
                for dd in range(K):
                    if j * K + dd < n_real:
                        ti = start + j * K + dd
                        if ti < args.max_tokens:
                            targets.append((first + j - 1, dd, teacher[ti], ti))
        if not targets:
            return None
        aux = [x for x in tool_targets(segs, K) if x[3] < args.max_tokens] if args.score_tools else []
        return fl, teacher[:args.max_tokens], targets, aux

    tr = [e for e in map(encode, train) if e]; ev = [e for e in map(encode, evald) if e]
    ev2 = [e for e in map(encode, eval2) if e]
    log(stage='data', train=len(tr), eval=len(ev), eval2=len(ev2), of=(len(train), len(evald), len(eval2)),
        holdout_tasks=len(held),
        mean_teacher_tokens=round(sum(len(e[1]) for e in tr) / max(1, len(tr))),
        mean_fed=round(sum(len(e[0].flat) for e in tr) / max(1, len(tr))),
        mean_scored=round(sum(len(e[2]) for e in tr) / max(1, len(tr))),
        mean_tool_scored=round(sum(len(e[3]) for e in tr) / max(1, len(tr))))

    device = torch.device('cuda', 0)
    from peft import PeftModel
    model = load_causal_lm(args.model, device=device)
    for path in [x for x in args.base_lora.split(',') if x]:
        model = PeftModel.from_pretrained(model, path).merge_and_unload()
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    init = args.init_dir or args.init_g
    model = PeftModel.from_pretrained(model, f'{init}/lora', is_trainable=True)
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
        reader=sum(p.numel() for p in reader_params))

    def kl_chunk(student_h, teacher_h, tgt):
        s = F.log_softmax(lm(student_h.to(lm.weight.dtype)).float(), -1)
        t = F.log_softmax(lm(teacher_h.to(lm.weight.dtype)).float(), -1)
        return (t.exp() * (t - s)).sum(), (s.argmax(-1) == t.argmax(-1)).sum(), (s.argmax(-1) == tgt).sum()

    def losses(e, grad):
        """per slot (KL sum, top-1 agreement with the teacher, hits on the rollout token, count) over the assistant
        tokens, and the same over the tool-block tokens (--score-tools; [] without)"""
        fl, teacher, targets, aux = e
        with torch.no_grad(), model.disable_adapter():
            th = core(input_ids=torch.tensor([teacher], device=device), use_cache=False).last_hidden_state[0]
        upto = max(q for q, _, _, _ in targets + aux) + 1
        ck = (lambda fn, *a: checkpoint(fn, *a, use_reentrant=False)) if grad else None
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if grad:
                states = layout_states(core, reader, mtp, fl, K, device, checkpoint=ck, upto=upto)
            else:
                with torch.no_grad():
                    states = layout_states(core, reader, mtp, fl, K, device, upto=upto)

        def score(tg_list):
            res = []
            for d in range(K):
                sel = [(q, t, ti) for q, dd, t, ti in tg_list if dd == d]
                if not sel:
                    res.append((0., 0, 0, 0)); continue
                si = torch.tensor([q for q, _, _ in sel], device=device)
                ti = torch.tensor([x - 1 for _, _, x in sel], device=device)   # teacher state before the token
                tg = torch.tensor([t for _, t, _ in sel], device=device)
                kl, agree, hit = 0., 0, 0
                for i in range(0, len(sel), 2048):
                    sh = states[d][0].index_select(0, si[i:i + 2048]); tc = th.index_select(0, ti[i:i + 2048])
                    if grad:
                        k, a, h = checkpoint(kl_chunk, sh, tc, tg[i:i + 2048], use_reentrant=False)
                    else:
                        with torch.no_grad():
                            k, a, h = kl_chunk(sh, tc, tg[i:i + 2048])
                    kl = kl + k; agree += int(a); hit += int(h)
                res.append((kl, agree, hit, len(sel)))
            return res

        return score(targets), (score(aux) if aux else [])

    def evaluate(ev=ev):
        model.eval(); mtp.eval()
        tot = [[0., 0, 0, 0] for _ in range(K)]
        tool = [[0., 0, 0, 0] for _ in range(K)]
        for e in ev:
            main, aux = losses(e, grad=False)
            for acc_, parts in ((tot, main), (tool, aux)):
                for d, (k, a, h, n) in enumerate(parts):
                    acc_[d][0] += float(k); acc_[d][1] += a; acc_[d][2] += h; acc_[d][3] += n
        model.train(); mtp.train()
        out = {f'slot{d}': dict(kl=round(k / max(1, n), 4), agree=round(a / max(1, n), 4), acc=round(h / max(1, n), 4))
               for d, (k, a, h, n) in enumerate(tot)}
        if args.score_tools:
            out.update({f'tool{d}': dict(kl=round(k / max(1, n), 4), agree=round(a / max(1, n), 4),
                                         acc=round(h / max(1, n), 4)) for d, (k, a, h, n) in enumerate(tool)})
        return out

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
        tacc = [0., 0]
        for _ in range(args.accum):
            if not order:
                order = list(range(len(tr))); rng.shuffle(order)
            parts, aux = losses(tr[order.pop()], grad=True)
            n = sum(p[3] for p in parts)
            loss = sum(p[0] for p in parts) / max(1, n)
            if aux:
                na = sum(p[3] for p in aux)
                loss = loss + args.score_tools * sum(p[0] for p in aux) / max(1, na)
                tacc[0] += sum(float(p[0].detach()) if torch.is_tensor(p[0]) else p[0] for p in aux); tacc[1] += na
            (loss / args.accum).backward()
            for d, (k, a, h, m) in enumerate(parts):
                acc[d][0] += float(k.detach()) if torch.is_tensor(k) else k; acc[d][1] += a; acc[d][2] += m
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if math.isfinite(norm):
            opt.step()
        opt.zero_grad(set_to_none=True); sched.step()
        entry = dict(step=step + 1, of=steps, grad_norm=round(norm, 3), lr=sched.get_last_lr()[0],
                     kl=[round(k / max(1, m), 4) for k, _, m in acc], agree=[round(a / max(1, m), 4) for _, a, m in acc],
                     **(dict(tool_kl=round(tacc[0] / max(1, tacc[1]), 4)) if args.score_tools else {}),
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
