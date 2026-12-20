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

Trajectory weights (12-15, OPD): each rollout's gradient is its own mean (total / its own scored tokens), so a long
rollout cannot outweigh a short one; on top of that the three kinds of rollout — resolved / unresolved / ran into the
call cap without resolving — get --fail-weight and --sat-weight, normalized to mean 1 so the step size is unchanged.
A capped rollout is a loop: the teacher sees the same history unfolded, so it has no information the student lacks,
KL is ~0 there and the sample only dilutes the accumulation window — --sat-weight 0 drops it. Sampling must come from
the checkpoint being trained, in the serving layout (rollouts/grpo-c2on3-async from comp-swe-k2-on1 in hybrid K=2).
Usage: hyb_distill_swe.py --out DIR [--init-g DIR | --init-dir DIR | --init-scratch] [--k 2] [--turns-per-rollout 8] [--branch-max 1024] [--branch-turns 1]
       [--block-lora] [--smoke]
"""
import argparse, gc, glob, json, math, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parent/'swe')); sys.path.insert(0, str(HERE))

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, DynamicCache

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
        root = '' if pat.startswith('/') else f'{ROLL}/'           # absolute patterns: SWE-bench result dirs
        out += [str(Path(p).parent) for p in sorted(glob.glob(f'{root}{pat}/RESULT.json'))]
    return out


def resolved(d):
    try:
        return bool(json.loads((Path(d)/'RESULT.json').read_text()).get('resolved'))
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/jfs/hf/Qwen/Qwen3.8-27B')
    ap.add_argument('--base-lora', default=f'{DPO}/r1/lora,{DPO}/r2/lora')
    ap.add_argument('--k', type=int, default=2)
    ap.add_argument('--init-g', default=G, help='compressed checkpoint (lora/ + adapters.pt) to start from')
    ap.add_argument('--init-dir', help='start from an earlier output of this script (lora/, mtp_head.pt, reader.pt)')
    ap.add_argument('--init-scratch', action='store_true',
                    help='(12-18, THINK_PIPELINE "no G" arm) start without G: a fresh LoRA (--lora-rank, alpha = rank, '
                         'LORA_TARGETS, B = 0 so it changes nothing at first), a fresh mixing reader (equal to the '
                         'last-token embedding at first) and the MTP head shipped with --model')
    ap.add_argument('--lora-rank', type=int, default=64, help='--init-scratch only (G used 64)')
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
    ap.add_argument('--objective', default='kl', choices=['kl', 'ce'],
                    help='kl: KL(teacher || student) per scored token; ce: cross-entropy on the rollout token itself '
                         '(self-training on the student\'s own transcripts, no teacher pass)')
    ap.add_argument('--solved-only', action='store_true', help='train only on rollouts that resolved the task')
    ap.add_argument('--fail-weight', type=float, default=1.0,
                    help='weight of a rollout that did not resolve the task (1.0 = uniform, 0 = drop)')
    ap.add_argument('--sat-weight', type=float, default=1.0,
                    help='weight of a rollout that ran into --sat-calls without resolving (a loop: the teacher, which '
                         'sees the same history unfolded, has no privileged information left there and KL is ~0); '
                         '0 drops such rollouts')
    ap.add_argument('--sat-calls', type=int, default=100)
    ap.add_argument('--ce-clip', type=float, default=5.0,
                    help='CE mode: per-token cap on the cross-entropy (nats); without it a single hard token can take '
                         'over the step (on1c: slot 1 per-token CE 0.18 -> 146, grad norm 0.6 -> 85, head diverged)')
    ap.add_argument('--data-only', action='store_true', help='encode the data, log its statistics and stop (CPU)')
    ap.add_argument('--thinking', action='store_true',
                    help='thinking rollouts (run_swe_agent --thinking-history keep, block_server --thinking): rendered '
                         'with enable_thinking=True; a turn is reasoning + "</think>" + content; a rollout is cut at the '
                         'first turn the server could not continue from its history (history_reset)')
    ap.add_argument('--eval-only', action='store_true',
                    help='(12-18) score --eval-runs / --eval2-runs with the --init-dir checkpoint and stop (no training). '
                         'Per slot, besides KL and top-1 agreement: the full model\'s (teacher\'s) log-probability of the '
                         'token actually in the rollout, the share of those tokens it gives p < 0.01, and the expected '
                         'acceptance if the slot were verified by lossless speculative sampling, sum_v min(p_t, p_s) = 1 - TV '
                         '(raw softmax at T=1; the runs sampled at T 1.0 with top-k 20 / top-p 0.95)')
    ap.add_argument('--log-micro', action='store_true',
                    help='log every accumulation micro-batch: rollout, scored turns, longest branch, peak memory')
    ap.add_argument('--freeze-mtp', action='store_true',
                    help='train only the reading side (block LoRA + reader): the MTP head keeps its weights, slot-1 KL '
                         'still reaches the LoRA and reader through it; saves its gradients and optimizer state')
    ap.add_argument('--loss-chunk', type=int, default=0,
                    help='training: score this many positions of a slot at a time on detached states, then back-'
                         'propagate the branch once (0 = all at once); bounds the memory of the vocabulary logits')
    ap.add_argument('--teacher-chunk', type=int, default=0,
                    help='teacher pass in chunks of this many tokens with a KV cache (0 = one pass); bounds the '
                         'activation memory of long teacher sequences')
    ap.add_argument('--eval-every', type=int, default=0,
                    help='(12-20) also score the held-out set every N optimizer steps (stage eval_mid, kept in '
                         'report.json under eval_mid); 0 = only before and after training')
    ap.add_argument('--save-best', action='store_true',
                    help='(12-20) with --eval-every: save the checkpoint whose held-out KL (summed over slots) is the '
                         'lowest so far to <out>/best/; eval_before is the bar, so nothing is saved there if training '
                         'never beats the starting point. The final checkpoint still goes to <out>/')
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log = lambda **d: print(json.dumps(dict(t=round(time.time() - t0), **d)), flush=True)
    rng = random.Random(args.seed)
    K = args.k
    tok = AutoTokenizer.from_pretrained(args.model)
    eos = tok.convert_tokens_to_ids('<|im_end|>')
    render = lambda m: tok.apply_chat_template(m, tools=A.TOOLS, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=args.thinking)

    def think_check(dec, m):
        """thinking: the raw turn is reasoning + '</think>' + content; run_swe_agent stored reasoning.strip() as
        reasoning_content and the rest, leading newlines removed, as content"""
        before, sep, after = dec.rpartition('</think>')
        if not sep:
            return dec == (m['content'] or '')
        return before.strip() == (m.get('reasoning_content') or '').strip() and after.lstrip('\n') == (m['content'] or '')

    def turn_text(m):
        """a recorded assistant message as the tokens the server would have produced"""
        if args.thinking and m.get('reasoning_content') is not None:
            return m['reasoning_content'] + '\n</think>\n\n' + (m['content'] or '')
        return m['content'] or ''
    held = set(json.load(open(args.holdout))) if args.holdout else set()
    evald = [d for d in rollout_dirs(args.eval_runs) if Path(d).name not in held]
    rng.shuffle(evald); evald = evald[:args.n_eval]
    train = [d for d in rollout_dirs(args.train_runs) if d not in set(evald) and Path(d).name not in held]
    if args.solved_only:
        train = [d for d in train if resolved(d)]
    log(stage='select', train=len(train), solved_only=args.solved_only)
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
            turns = [(tok(turn_text(m), add_special_tokens=False)['input_ids'], True)
                     for m in msgs[2:] if m['role'] == 'assistant']
        try:
            segs = rollout_segments(tok, msgs, turns, K, eos, render,
                                    check=think_check if args.thinking else None, truncate=args.thinking)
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

    def traj_kind(d):
        """'res' (resolved) / 'sat' (hit the call cap without resolving: a loop) / 'fail' (gave up early)"""
        try:
            r = json.loads((Path(d) / 'RESULT.json').read_text())
        except Exception:
            return 'fail'
        if r.get('resolved'):
            return 'res'
        if (r.get('n_calls') or 0) >= args.sat_calls or r.get('loop_stop'):
            return 'sat'
        return 'fail'

    wof = dict(res=1.0, fail=args.fail_weight, sat=args.sat_weight)
    tr, tw, kinds, names = [], [], [], []
    for d in train:
        e = encode(d)
        if not e:
            continue
        kinds.append(traj_kind(d))
        if wof[kinds[-1]] > 0:
            tr.append(e); tw.append(wof[kinds[-1]]); names.append(d)
    nk = lambda k: sum(x == k for x in kinds)
    mean_w = sum(tw) / max(1, len(tw))
    tw = [w / mean_w for w in tw]                         # mean 1: the step size stays what it was at 1/--accum
    ev = [e for e in map(encode, evald) if e]
    ev2 = [e for e in map(encode, eval2) if e]
    log(stage='data', train=len(tr), eval=len(ev), eval2=len(ev2), of=(len(train), len(evald), len(eval2)),
        holdout_tasks=len(held),
        weights=dict(resolved=nk('res'), failed=nk('fail'), saturated=nk('sat'), dropped=len(kinds) - len(tr),
                     mean_before_norm=round(mean_w, 3)),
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
    assert not (args.init_scratch and args.init_dir), '--init-scratch and --init-dir exclude each other'
    if args.init_scratch:                                 # no G: zero LoRA (B = 0), same rank / targets as G's
        from peft import LoraConfig, get_peft_model
        from neural.model_loading import LORA_TARGETS
        model = get_peft_model(model, LoraConfig(r=args.lora_rank, lora_alpha=args.lora_rank, lora_dropout=0.0,
                                                 target_modules=LORA_TARGETS))
    else:
        model = PeftModel.from_pretrained(model, f'{init}/lora', is_trainable=True)
    if args.block_lora:
        n_patched = patch_peft(model)
    base = model.get_base_model()
    core, lm = base.model, base.lm_head
    if args.init_scratch:                                 # reader = last-token embedding, MTP head = the checkpoint's own
        torch.manual_seed(args.seed)                      # the reader's gate/up start random (mix/down start at zero)
        mtp = MTPHead.from_checkpoint(args.model, base, device=device, dtype=torch.float32)
        reader_kind, reader_state = 'mixing', None
    elif args.init_dir:                                   # an earlier output of this script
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
    if reader_state is not None:
        missing = reader.load_state_dict(reader_state, strict=False)
        assert not missing.unexpected_keys and all(k.startswith('embedding.') for k in missing.missing_keys), missing
    del reader_state
    for name, child in reader.named_children():          # not .to() on the reader: it would cast the shared embedding
        if name != 'embedding':
            child.to(device=device, dtype=torch.float32)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    mtp_params = [] if args.freeze_mtp else list(mtp.parameters())
    reader_params = [p for n, p in reader.named_parameters() if not n.startswith('embedding.')]
    for p in mtp.parameters():
        p.requires_grad_(not args.freeze_mtp)
    for p in reader_params:
        p.requires_grad_(True)
    params = lora_params + mtp_params + reader_params
    log(stage='model', lora=sum(p.numel() for p in lora_params), mtp=sum(p.numel() for p in mtp_params),
        reader=sum(p.numel() for p in reader_params), block_lora_layers=n_patched if args.block_lora else None)

    def kl_chunk(student_h, teacher_h, tgt, extra=None):
        s = F.log_softmax(lm(student_h.to(lm.weight.dtype)).float(), -1)
        if teacher_h is None:                             # --objective ce: the rollout token is the target
            ce = F.nll_loss(s, tgt, reduction='none').clamp(max=args.ce_clip)
            return -ce.sum(), None, (s.argmax(-1) == tgt).sum()
        t = F.log_softmax(lm(teacher_h.to(lm.weight.dtype)).float(), -1)
        if extra is not None:                             # eval: [teacher logp of the token, its p < 0.01, 1 - TV,
            with torch.no_grad():                         #        student logp of the token]
                tl = t.gather(-1, tgt[:, None])[:, 0]
                extra[0] += float(tl.sum()); extra[1] += int((tl < math.log(0.01)).sum())
                extra[2] += float(torch.minimum(t.exp(), s.exp()).sum())
                extra[3] += float(s.gather(-1, tgt[:, None]).sum())
        return (t.exp() * (t - s)).sum(), (s.argmax(-1) == t.argmax(-1)).sum(), (s.argmax(-1) == tgt).sum()

    scorer = HybridScorer(core, reader, mtp, K, device, block_lora=args.block_lora)

    def losses(e, grad, turns=None, scale=1.0):
        """per slot (KL sum, top-1 agreement with the teacher, hits on the rollout token, count) over the scored turns;
        with grad, each branch's KL / count * scale is back-propagated as soon as it is computed"""
        segs, plan, teacher, starts, ok, fixed = e
        turns = fixed if turns is None else turns
        if args.objective == 'kl':
            with torch.no_grad(), model.disable_adapter():
                if args.teacher_chunk and len(teacher) > args.teacher_chunk:
                    cache, parts = DynamicCache(config=core.config), []
                    for a in range(0, len(teacher), args.teacher_chunk):
                        ids = teacher[a:a + args.teacher_chunk]
                        parts.append(core(input_ids=torch.tensor([ids], device=device),
                                          position_ids=torch.arange(a, a + len(ids), device=device)[None],
                                          cache=cache, use_cache=True).last_hidden_state[0])
                    th = torch.cat(parts); del cache, parts
                else:
                    th = core(input_ids=torch.tensor([teacher], device=device), use_cache=False).last_hidden_state[0]
        else:
            th = None
        n_total = sum(len(plan[t]['tokens']) for t in turns)
        res = [[0., 0, 0, 0, [0., 0, 0., 0.]] for _ in range(K)]   # KL, agree, hits, n, eval extras

        def branch(t, states, offset):
            seq, P, tst = plan[t]['tokens'], plan[t]['P'], starts[t]
            total, roots = 0., []
            for d in range(K):
                sel = [(P - 1 + j - offset, seq[j + d], tst + j + d) for j in range(0, len(seq), K) if j + d < len(seq)]
                if not sel:
                    continue
                si = torch.tensor([q for q, _, _ in sel], device=device)
                ti = torch.tensor([x - 1 for _, _, x in sel], device=device)
                tg = torch.tensor([y for _, y, _ in sel], device=device)
                hs = states[d][0].index_select(0, si)
                if args.loss_chunk and grad:
                    # (12-18) the vocabulary-sized logits of one --loss-chunk slice at a time: loss and backward on a
                    # detached copy of the states, then one backward through the branch with the summed gradient
                    leaf = hs.detach().requires_grad_(True)
                    for a in range(0, len(sel), args.loss_chunk):
                        b = min(len(sel), a + args.loss_chunk)
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            k_, a_, h_ = kl_chunk(leaf[a:b], None if th is None else th.index_select(0, ti[a:b]),
                                                  tg[a:b])
                        (k_ / max(1, n_total) * scale).backward()
                        res[d][0] += float(k_.detach()); res[d][1] += int(a_ or 0); res[d][2] += int(h_)
                    res[d][3] += len(sel)
                    if hs.requires_grad:          # slot 0 of a branch without blocks: nothing trainable upstream
                        roots.append((hs, leaf.grad))
                    continue
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    k_, a_, h_ = kl_chunk(hs, None if th is None else th.index_select(0, ti), tg,
                                          extra=None if grad else res[d][4])
                total = total + k_
                res[d][0] += float(k_.detach()); res[d][1] += int(a_ or 0); res[d][2] += int(h_); res[d][3] += len(sel)
            if roots:
                torch.autograd.backward([r for r, _ in roots], [g for _, g in roots])
            elif grad and torch.is_tensor(total) and total.requires_grad:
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
        tot = [[0., 0, 0, 0, [0., 0, 0., 0.]] for _ in range(K)]
        for e in ev:
            for d, (k, a, h, n, x) in enumerate(losses(e, grad=False)):
                tot[d][0] += float(k); tot[d][1] += a; tot[d][2] += h; tot[d][3] += n
                tot[d][4] = [u + v for u, v in zip(tot[d][4], x)]
            gc.collect()
        model.train(); mtp.train()
        torch.cuda.empty_cache()                          # (12-18) eval leaves fragments; training peaks need the room
        stats = {}
        for d, (k, a, h, n, x) in enumerate(tot):
            n = max(1, n)
            stats[f'slot{d}'] = dict(kl=round(k / n, 4), agree=round(a / n, 4), acc=round(h / n, 4), n=n,
                                   teacher_logp=round(x[0] / n, 4), teacher_p_lt_001=round(x[1] / n, 4),
                                   accept=round(x[2] / n, 4), student_logp=round(x[3] / n, 4))
        return stats

    def save(dest=None):
        dest = Path(dest) if dest else out
        dest.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(dest/'lora')
        torch.save(dict(num_layers=1 + len(mtp.extra), feature_layers=mtp.feature_layers or None,
                        state={k: v.detach().cpu() for k, v in mtp.state_dict().items()}), dest/'mtp_head.pt')
        torch.save(dict(kind=type(reader).__name__.replace('BlockReader', '').lower(), k=K,
                        state={k: v.detach().cpu() for k, v in reader.state_dict().items()
                               if not k.startswith('embedding.')}), dest/'reader.pt')

    kl_sum = lambda st: round(sum(st[f'slot{d}']['kl'] for d in range(K)), 4)
    report = dict(args=vars(args), n_train=len(tr), n_eval=len(ev), n_eval2=len(ev2))
    report['eval_before'] = evaluate(); log(stage='eval_before', **report['eval_before'])
    best = dict(step=0, kl_sum=kl_sum(report['eval_before']))      # --save-best: the bar is the starting point
    if ev2:
        report['eval2_before'] = evaluate(ev2); log(stage='eval2_before', **report['eval2_before'])
    if args.eval_only:
        report['seconds'] = round(time.time() - t0)
        (out/'report.json').write_text(json.dumps(report, indent=1) + '\n')
        return
    groups = [dict(params=lora_params, lr=args.lr), dict(params=mtp_params, lr=args.mtp_lr),
              dict(params=reader_params, lr=args.reader_lr)]
    opt = torch.optim.AdamW([g for g in groups if g['params']], weight_decay=0.0)
    steps = max(1, math.ceil(len(tr) * args.epochs / args.accum)); warm = max(args.warmup, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    order, hist = [], []
    for step in range(steps):
        acc = [[0., 0, 0] for _ in range(K)]
        for _ in range(args.accum):
            if not order:
                order = list(range(len(tr))); rng.shuffle(order)
            i = order.pop()
            e, w = tr[i], tw[i]
            turns = sorted(rng.sample(e[4], min(len(e[4]), args.turns_per_rollout)))
            if args.log_micro:
                torch.cuda.reset_peak_memory_stats(device)
            parts = losses(e, grad=True, turns=turns, scale=w / args.accum)
            # (12-18) hyb_distill.read_only_view binds methods to its linear-attention layers (a reference cycle), so
            # every branch's view and its recurrent states (~150 MB) wait for a full collection: +1-2 GiB per rollout
            gc.collect()
            if args.log_micro:
                pl = e[1]
                log(stage='micro', step=step + 1, rollout='/'.join(names[i].split('/')[-2:]), turns=len(turns),
                    max_branch=max(pl[t]['P'] - pl[t]['start'] + len(pl[t]['tokens']) for t in turns),
                    max_start=max(pl[t]['start'] for t in turns), teacher=len(e[2]),
                    peak_gib=round(torch.cuda.max_memory_allocated(device) / 2**30, 1))
            for d, (k, a, h, m, _) in enumerate(parts):
                acc[d][0] += k; acc[d][1] += a; acc[d][2] += m
        # (12-20) per-component norms before clipping: which of LoRA / MTP head / reader drives a spike
        gn = lambda ps: round(math.sqrt(sum(float(p.grad.float().pow(2).sum()) for p in ps if p.grad is not None)), 3)
        parts_norm = dict(lora=gn(lora_params), mtp=gn(mtp_params), reader=gn(reader_params))
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if math.isfinite(norm):
            opt.step()
        opt.zero_grad(set_to_none=True); sched.step()
        entry = dict(step=step + 1, of=steps, grad_norm=round(norm, 3), grad_norms=parts_norm, lr=sched.get_last_lr()[0],
                     kl=[round(k / max(1, m), 4) for k, _, m in acc], agree=[round(a / max(1, m), 4) for _, a, m in acc],
                     peak_gib=round(torch.cuda.max_memory_allocated(device) / 2**30, 1), seconds=round(time.time() - t0))
        hist.append(entry)
        if step % 5 == 0 or step == steps - 1 or args.smoke:
            log(stage='train', **entry)
        if (step + 1) % 40 == 0:
            save()
        if args.eval_every and (step + 1) % args.eval_every == 0 and step != steps - 1:
            st = evaluate(); log(stage='eval_mid', step=step + 1, **st)
            report.setdefault('eval_mid', []).append(dict(step=step + 1, **st))
            if args.save_best and kl_sum(st) < best['kl_sum']:
                best = dict(step=step + 1, kl_sum=kl_sum(st)); save(out/'best'); log(stage='saved_best', **best)
    save()
    report['history'] = hist
    report['eval_after'] = evaluate(); log(stage='eval_after', **report['eval_after'])
    if args.save_best:
        if kl_sum(report['eval_after']) < best['kl_sum']:              # the final checkpoint is the best one
            best = dict(step=steps, kl_sum=kl_sum(report['eval_after'])); save(out/'best')
        report['best'] = best; log(stage='best', **best)
    if ev2:
        report['eval2_after'] = evaluate(ev2); log(stage='eval2_after', **report['eval2_after'])
    report['seconds'] = round(time.time() - t0)
    (out/'report.json').write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
