"""DPO on anti-loop pairs (build_dpo_pairs.py) for the 27B agent backbone (2026-12-04).

Each pair: context (chat messages, rendered exactly as the agent server does: native bash tool, non-thinking,
generation prompt), chosen / rejected = one assistant turn each (its raw text + <|im_end|>, i.e. the tokens the model
produced). Loss = -log sigmoid(beta * ((logp_c - ref_c) - (logp_r - ref_r))) + sft_weight * NLL(chosen) per token.
Reference log-probs come from the same model with the adapter disabled, computed once before training.
Only response positions go through lm_head (contexts are 10-40k tokens). Gradient checkpointing throughout.

--lora-rank R (default 64): LoRA on attention / MLP / Gated DeltaNet projections; saves <output>/lora (PEFT).
--lora-rank 0 means full fine-tuning: not implemented yet (needs FSDP across 8 GPUs for 27B); exits with a message.
Reports held-out pair accuracy (margin > 0) and mean margin before and after training in <output>/report.json.

Trajectory rows (build_traj_pairs.py, round 2): context = [system, task], chosen_msgs / rejected_msgs = a whole rollout
(assistant and tool messages). The rollout is rendered once with the chat template; every assistant turn (raw text +
<|im_end|>) is scored in that single forward pass. The template keeps the empty <think></think> block of every past
assistant turn, so each turn's prefix is exactly the prompt the server rendered when the turn was generated. Log-probs
are summed over all scored tokens of the rollout (chunked through lm_head with checkpointing); the SFT term is the mean
NLL over the chosen rollout's scored tokens.

--init-lora A[,B]: merge these adapters into the backbone first (e.g. the round-1 adapter): training starts from that
model and it is also the reference. Serve the result with block_server.py --lora A,...,<output>/lora.

Usage: dpo_train.py --pairs pairs.jsonl [more.jsonl] --output-dir DIR [--model /jfs/hf/Qwen/Qwen3.8-27B]
       [--beta 0.1] [--lr 1e-5] [--epochs 2] [--grad-accum 8] [--sft-weight 0.1] [--max-tokens 40000] [--limit N]
       [--init-lora /jfs/.../dpo/r1/lora]
"""
import argparse, contextlib, json, math, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parent/'swe'))

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from transformers import AutoTokenizer

import run_swe_agent as A  # noqa: E402  (agent tool schema, so prompts match the server)
from neural.model_loading import LORA_TARGETS, load_causal_lm  # noqa: E402

torch.backends.cuda.enable_cudnn_sdp(False)      # see neural/serving.py: cuDNN SDPA is unreliable on this stack


def encode(tok, row, max_tokens, max_resp):
    if 'chosen_msgs' in row:
        return encode_traj(tok, row, max_tokens)
    prompt = tok(tok.apply_chat_template(row['context'], tools=A.TOOLS, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False), add_special_tokens=False)['input_ids']
    end = tok.convert_tokens_to_ids('<|im_end|>')
    c = tok(row['chosen'], add_special_tokens=False)['input_ids'][:max_resp] + [end]
    r = tok(row['rejected'], add_special_tokens=False)['input_ids'][:max_resp] + [end]
    if c == r or len(prompt) + max(len(c), len(r)) > max_tokens:
        return None
    return dict(id=row['id'], source=row.get('source'), chosen=(prompt + c, list(range(len(prompt), len(prompt) + len(c)))),
                rejected=(prompt + r, list(range(len(prompt), len(prompt) + len(r)))))


def render_rollout(tok, context, msgs):
    """(ids, scored positions): the chat-template rendering of context + msgs, tokenised segment by segment exactly
    as the server saw it (each prompt = everything before an assistant turn, with the generation prompt), and the
    positions of every assistant turn's tokens (raw text + <|im_end|>)."""
    end = tok.convert_tokens_to_ids('<|im_end|>')
    render = lambda m: tok.apply_chat_template(m, tools=A.TOOLS, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
    ids, scored, done = [], [], ''
    turns = [k for k, m in enumerate(msgs) if m['role'] == 'assistant']
    for k in turns:
        prompt = render(context + msgs[:k])
        if not prompt.startswith(done):
            raise ValueError(f'rendering is not prefix-stable at message {k}')
        ids += tok(prompt[len(done):], add_special_tokens=False)['input_ids']
        resp = tok(msgs[k]['content'] or '', add_special_tokens=False)['input_ids'] + [end]
        scored += range(len(ids), len(ids) + len(resp))
        ids += resp
        done = prompt + (msgs[k]['content'] or '') + '<|im_end|>'
    return ids, scored


def encode_traj(tok, row, max_tokens):
    try:
        c = render_rollout(tok, row['context'], row['chosen_msgs'])
        r = render_rollout(tok, row['context'], row['rejected_msgs'])
    except ValueError:
        return None
    if max(len(c[0]), len(r[0])) > max_tokens or not c[1] or not r[1]:
        return None
    return dict(id=row['id'], source=row.get('source'), chosen=c, rejected=r)


def _chunk_logp(hidden, weight, tgt):
    logits = torch.nn.functional.linear(hidden, weight).float()
    return torch.log_softmax(logits, -1).gather(-1, tgt[:, None]).squeeze(-1).sum()


def seq_logp(core, head, seq, device, chunk=4096):
    """sum of log p(token) over the scored positions of seq = (ids, positions); lm_head runs only on those
    positions, in chunks (recomputed in backward) so long rollouts do not hold [n, vocab] logits."""
    ids, pos = seq
    hidden = core(input_ids=torch.tensor([ids], device=device), use_cache=False).last_hidden_state[0]
    pos_t = torch.tensor(pos, device=hidden.device)
    sel = hidden.index_select(0, pos_t - 1).to(head.weight.device)
    tgt = torch.tensor([ids[i] for i in pos], device=head.weight.device)
    total = 0.
    for i in range(0, len(pos), chunk):
        h, t = sel[i:i + chunk], tgt[i:i + chunk]
        if torch.is_grad_enabled():
            total = total + torch.utils.checkpoint.checkpoint(_chunk_logp, h, head.weight, t, use_reentrant=False)
        else:
            total = total + _chunk_logp(h, head.weight, t)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/jfs/hf/Qwen/Qwen3.8-27B')
    ap.add_argument('--pairs', nargs='+', required=True); ap.add_argument('--output-dir', required=True)
    ap.add_argument('--lora-rank', type=int, default=64); ap.add_argument('--lora-alpha', type=int, default=64)
    ap.add_argument('--beta', type=float, default=0.1); ap.add_argument('--sft-weight', type=float, default=0.1)
    ap.add_argument('--lr', type=float, default=1e-5); ap.add_argument('--epochs', type=float, default=2.0)
    ap.add_argument('--grad-accum', type=int, default=8)
    ap.add_argument('--max-tokens', type=int, default=40000); ap.add_argument('--max-resp-tokens', type=int, default=2048)
    ap.add_argument('--eval-frac', type=float, default=0.1); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--max-memory-gib', type=float)
    ap.add_argument('--init-lora', help='merge these adapters (comma-separated) into the backbone first')
    args = ap.parse_args()
    if args.lora_rank <= 0:
        raise SystemExit('full fine-tuning is not implemented yet (27B needs FSDP across 8 GPUs); use --lora-rank > 0')
    from peft import LoraConfig, get_peft_model
    t0 = time.time()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    rows = [json.loads(l) for f in args.pairs for l in open(f)]
    random.Random(args.seed).shuffle(rows)
    rows = rows[:args.limit or None]
    data = [e for e in (encode(tok, r, args.max_tokens, args.max_resp_tokens) for r in rows) if e]
    # hold out whole instances so eval pairs share no context with training pairs
    inst = sorted({r['instance_id'] for r in rows}); random.Random(args.seed).shuffle(inst)
    held = set(inst[:max(1, int(len(inst) * args.eval_frac))]) if len(inst) > 1 else set()
    iid = {r['id']: r['instance_id'] for r in rows}
    train = [e for e in data if iid[e['id']] not in held]
    evals = [e for e in data if iid[e['id']] in held]
    log = lambda d: print(json.dumps(d), flush=True)
    log(dict(pairs=len(rows), usable=len(data), train=len(train), eval=len(evals),
             mean_tokens=round(sum(len(e['chosen'][0]) + len(e['rejected'][0]) for e in data) / max(1, 2 * len(data))),
             mean_scored=round(sum(len(e['chosen'][1]) + len(e['rejected'][1]) for e in data) / max(1, 2 * len(data))),
             max_tokens=max((max(len(e['chosen'][0]), len(e['rejected'][0])) for e in data), default=0)))

    model = load_causal_lm(args.model, max_memory_gib=args.max_memory_gib)
    if args.init_lora:
        from peft import PeftModel
        for path in args.init_lora.split(','):
            model = PeftModel.from_pretrained(model, path).merge_and_unload()
        log(dict(stage='merged', init_lora=args.init_lora))
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                                             target_modules=LORA_TARGETS))
    base = model.get_base_model()
    core, head = base.model, base.lm_head
    device = next(core.parameters()).device

    @torch.no_grad()
    def ref_logps(items):
        model.eval()
        with model.disable_adapter():
            for e in items:
                e['ref_c'] = float(seq_logp(core, head, e['chosen'], device))
                e['ref_r'] = float(seq_logp(core, head, e['rejected'], device))
        model.train()

    @torch.no_grad()
    def evaluate(items):
        model.eval()
        margins = []
        for e in items:
            pc = float(seq_logp(core, head, e['chosen'], device))
            pr = float(seq_logp(core, head, e['rejected'], device))
            margins.append(args.beta * ((pc - e['ref_c']) - (pr - e['ref_r'])))
        model.train()
        n = max(1, len(margins))
        return dict(acc=sum(m > 0 for m in margins) / n, margin=sum(margins) / n, n=len(margins))

    @torch.no_grad()
    def raw_pref(items, adapter=True):
        """share of pairs where the model itself gives the chosen turn a higher per-token log-prob (no reference)"""
        model.eval()
        wins = 0
        with (contextlib.nullcontext() if adapter else model.disable_adapter()):
            for e in items:
                wins += (seq_logp(core, head, e['chosen'], device) / len(e['chosen'][1])
                         > seq_logp(core, head, e['rejected'], device) / len(e['rejected'][1]))
        model.train()
        return float(wins) / max(1, len(items))

    ref_logps(train + evals)
    report = dict(args=vars(args), n_train=len(train), n_eval=len(evals), history=[])
    report['eval_before'] = dict(raw_pref_per_token=raw_pref(evals, adapter=False)) if evals else {}
    log(dict(stage='ref done', seconds=round(time.time() - t0), eval_before=report['eval_before']))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = max(1, math.ceil(len(train) * args.epochs / args.grad_accum))
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    order, step, acc = [], 0, dict(loss=0., z=0., win=0, n=0)
    rng = random.Random(args.seed + 1)
    model.train()
    while step < steps:
        if not order:
            order = list(range(len(train))); rng.shuffle(order)
        e = train[order.pop()]
        pc = seq_logp(core, head, e['chosen'], device)
        pr = seq_logp(core, head, e['rejected'], device)
        z = args.beta * ((pc - e['ref_c']) - (pr - e['ref_r']))
        loss = -F.logsigmoid(z) + args.sft_weight * (-pc / len(e['chosen'][1]))
        (loss / args.grad_accum).backward()
        acc['loss'] += float(loss); acc['z'] += float(z); acc['win'] += int(float(z) > 0); acc['n'] += 1
        if acc['n'] % args.grad_accum == 0:
            norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            if math.isfinite(norm):
                opt.step()
            opt.zero_grad(set_to_none=True); sched.step(); step += 1
            entry = dict(step=step, loss=round(acc['loss'] / acc['n'], 4), margin=round(acc['z'] / acc['n'], 4),
                         train_acc=round(acc['win'] / acc['n'], 3), grad_norm=round(norm, 3), lr=sched.get_last_lr()[0],
                         seconds=round(time.time() - t0), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1))
            report['history'].append(entry); log(entry)
            acc = dict(loss=0., z=0., win=0, n=0)
    model.save_pretrained(out / 'lora')
    if evals:
        report['eval_after'] = dict(evaluate(evals), raw_pref_per_token=raw_pref(evals, adapter=True))
    report['seconds'] = round(time.time() - t0)
    log(dict(eval_after=report.get('eval_after')))
    (out / 'report.json').write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
