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
Block decoding (PLAN.k > 1, 2026-12-07): the policy is the K-token chain of block_server.py --mode mtp-noverify
(each forward emits the backbone token, then K-1 tokens of the chained MTP head; nothing is verified). The servers
return the sampled token ids (--return-tokens); in each assistant turn generated token j sits in slot j % K (the stop
token included). Teacher-forced over the whole rollout: s_0 = backbone states, s_d = mtp(s_{d-1}, token_{t+d}) (exactly
the serving chain, neural/mtp.py chain_acceptance); slot-0 tokens are scored by lm_head(s_0[p-1]), slot-d tokens by
lm_head(s_d[p-1-d]), at T 0.7. Trained: the backbone LoRA (PLAN.lr) and the whole MTP head in fp32 (PLAN.mtp_lr),
starting from PLAN.mtp_weights (None = the pretrained head). Checkpoints add mtp_head.pt (scripts/mtp_train.py
format, so block_server.py --mtp-weights serves it); LATEST.json adds "mtp". The first groups check the slot
alignment: a slot whose mean log-prob is below -3 means the tokens are scored by the wrong head (stop).
Compressed history (PLAN.block_mode == "compressed", 2026-12-08): the servers run block_server.py --mode compressed
--keep-blocks (K tokens per backbone position, every finished turn stays compressed in the context, the reader turns a
block into one input position; neural/comp_history.py). A rollout is scored in one teacher-forced pass over the same
layout the server built (comp_history.rollout_segments / layout_states): slot d of block j from s_d at the position
before the block. Trained: the backbone LoRA, the MTP head (PLAN.mtp_lr) and the block reader (fp32, PLAN.reader_lr;
from <start>/reader.pt or PLAN.reader_weights). Checkpoints add reader.pt; LATEST.json adds "reader". Rollouts whose
server lost the conversation (hbcot.history "reset", or a first call that was not "fresh") are skipped.
Hybrid layout (PLAN.block_mode == "hybrid", 2026-12-15): the servers run block_server.py --mode hybrid --keep-blocks
--block-lora (finished turns as K-token blocks, the turn being written as ordinary chained tokens). A rollout is
scored as in hyb_distill.py: one no-grad pass over the compressed layout the server built
(comp_history.rollout_segments), and a branch with gradients per scored turn (turn_plan: the turn's tokens appended as
ordinary tokens after the compressed history, re-reading PLAN.branch_max fed positions back to the start of the
previous turn's blocks). The policy term is the sampled token's own log-prob at T 0.7 (slot d of turn token j is
lm_head(s_d[P-1+j])), NOT KL: the GRPO objective. PLAN.turns_per_rollout turns per rollout are scored (a deterministic
sample per rollout dir), scaled so the estimate stays the per-token mean; the block tokens of the history are not
targets (they are only re-read, which is where the reader and the block LoRA get gradients), matching what the hybrid
checkpoints were trained on. The KL anchor uses the same branches under async/KL_REF.pt (one extra no-grad pass).
Guard (PLAN.guard {min_submit, max_cut, batches}, 2026-12-08): before each step, the batch's submit rate and the share
of rollouts cut by the output token cap are checked; after `batches` consecutive bad batches the step is not taken,
async/GUARD_STOP.json is written (the controllers stop taking tasks and then STOP their servers) and this process
exits. Added after K=2 drifted over ~8 hours into not submitting and then into runaway tool calls.
PLAN.guard.rel_submit (12-08): the submit rate is also compared with DPO r1 on the same tasks (rollouts/gym-dpo1{,-s2,
-s3}): bad when below r1's rate - rel_submit. Task batches differ a lot (r1 itself submits 43% to 83% per batch), and
a fixed min_submit of 0.6 stopped K=2 on two hard batches where it was level with r1; with rel_submit, min_submit is
only an absolute floor.
Stabilisers (2026-12-08, both off by default): four block runs (K=2 and K=4, before and after the reward fix) all
drifted into runaway tool calls after about five steps. The objective above sums log pi over a rollout, so the long
failed rollouts (100 calls) outweigh the short solved ones: every step pushed sampled tokens down more than up (net
-0.1 to -0.4 of the total advantage x length mass), and nothing pulled the policy back.
PLAN.length_norm: each rollout's term is divided by its number of scored tokens (the 1/|o| of standard GRPO) and the
batch gradient by the number of rollouts with a learning signal, so a group's push up and push down balance.
PLAN.kl_coef (beta > 0): adds beta * KL(pi_ref || pi) at T 0.7 over the full vocabulary at every scored token (same
normalisation as the policy term). pi_ref = the trainable weights (LoRA, MTP head, reader) as they were when this run
first started, kept in async/KL_REF.pt; its states come from one extra no-grad pass per rollout with those weights
swapped in. Step stats add kl_per_token (0 before the first step, then the drift from the start policy).
PLAN.fresh_optimizer: the first start does not load <init ckpt>/optim.pt (a restart under another objective: Adam's
momentum would carry the old objective's gradients, about three quarters of the first update).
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


def render_block(tok, msgs, calls, k, eos):
    """(ids, scored positions, slots): the rollout rendered as the server saw it (prompt segments of the chat
    template), with the recorded token ids of every assistant turn (+ the stop token if it stopped); generated token j
    of a turn sits in block slot j % k"""
    import run_swe_agent as A
    render = lambda m: tok.apply_chat_template(m, tools=A.TOOLS, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
    context, msgs = msgs[:2], msgs[2:]
    ids, pos, slots, done = [], [], [], ''
    turns = [i for i, m in enumerate(msgs) if m['role'] == 'assistant']
    if len(turns) != len(calls):
        raise ValueError(f'{len(turns)} assistant turns, {len(calls)} calls')
    for i, c in zip(turns, calls):
        prompt = render(context + msgs[:i])
        if not prompt.startswith(done):
            raise ValueError(f'rendering is not prefix-stable at message {i}')
        toks = (c.get('hbcot') or {}).get('tokens')
        if toks is None:
            raise ValueError('no recorded tokens (server without --return-tokens)')
        if tok.decode(toks, skip_special_tokens=True) != (msgs[i]['content'] or ''):
            raise ValueError(f'recorded tokens do not decode to the message at {i}')
        ids += tok(prompt[len(done):], add_special_tokens=False)['input_ids']
        resp = list(toks) + ([eos] if c.get('finish') == 'stop' else [])
        pos += range(len(ids), len(ids) + len(resp))
        slots += [j % k for j in range(len(resp))]
        ids += resp
        done = prompt + (msgs[i]['content'] or '') + '<|im_end|>'
    return ids, pos, slots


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
    from neural.mtp import MTPHead
    from peft import LoraConfig, PeftModel, get_peft_model
    K = int(plan.get('k', 1))
    COMP = plan.get('block_mode') == 'compressed'
    HYB = plan.get('block_mode') == 'hybrid'
    assert not HYB or K > 1, 'hybrid needs PLAN.k > 1'
    if HYB:     # see neural/serving.py: cuDNN SDPA is wrong for queries continuing a cache (the hybrid branches)
        torch.backends.cuda.enable_cudnn_sdp(False)

    t0 = time.time()
    device = torch.device('cuda', 0)
    tok = AutoTokenizer.from_pretrained(plan['model'])
    model = load_causal_lm(plan['model'], device=device)
    for path in plan['base_lora']:
        model = PeftModel.from_pretrained(model, path).merge_and_unload()
    for p in model.parameters():
        p.requires_grad_(False)
    if HYB:      # hyb_distill_swe.py: "no gradient checkpointing (a checkpointed layer would append to the cache again
        model.gradient_checkpointing_disable()   # on the backward replay)" -- the branch forward carries a cache
    else:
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
    BLORA = bool(HYB and plan.get('block_lora'))
    if BLORA:                              # the LoRA only at block positions, as the hybrid servers apply it
        from neural.masked_lora import patch_peft
        log(stage='block_lora', layers=patch_peft(model))
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [dict(params=params, lr=plan['lr'])]
    mtp = None
    if K > 1:
        w = start/'mtp_head.pt' if start is not None and (start/'mtp_head.pt').exists() else plan.get('mtp_weights')
        mtp = MTPHead.from_checkpoint(plan['model'], base, device=device, dtype=torch.float32, weights=w).train()
        mtp_params = [p for p in mtp.parameters()]
        for p in mtp_params:
            p.requires_grad_(True)
        groups.append(dict(params=mtp_params, lr=plan['mtp_lr']))
        params = params + mtp_params
        log(stage='mtp', k=K, init=str(w), params=sum(p.numel() for p in mtp_params))
    reader = None
    if COMP or HYB:
        from neural.text_blocks import build_reader
        rw = start/'reader.pt' if start is not None and (start/'reader.pt').exists() else plan.get('reader_weights')
        saved = torch.load(rw, map_location='cpu')
        assert saved['k'] == K, (saved['k'], K)
        reader = build_reader(saved.get('kind', 'mixing'), base.get_input_embeddings(), K,
                              base.config.get_text_config().hidden_size)
        for name_, child in reader.named_children():   # not .to() on the reader: it would cast the shared embedding
            if name_ != 'embedding':
                child.to(device=device, dtype=torch.float32)
        missing = reader.load_state_dict(saved['state'], strict=False)
        assert not missing.unexpected_keys and all(k.startswith('embedding.') for k in missing.missing_keys), missing
        reader_params = [q for n_, q in reader.named_parameters() if not n_.startswith('embedding.')]
        for q in reader_params:
            q.requires_grad_(True)
        groups.append(dict(params=reader_params, lr=plan['reader_lr']))
        params = params + reader_params
        log(stage='reader', init=str(rw), kind=saved.get('kind', 'mixing'), params=sum(q.numel() for q in reader_params))
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    if start is not None and (start/'optim.pt').exists() and not (plan.get('fresh_optimizer') and not state['steps']):
        opt.load_state_dict(torch.load(start/'optim.pt', map_location=device))
        for gr, want in zip(opt.param_groups, groups):
            gr['lr'] = want['lr']
    LN = bool(plan.get('length_norm'))
    BETA = float(plan.get('kl_coef') or 0.)
    ref = None
    if BETA > 0:                                # the policy this run started from (kept across restarts)
        rf = ad/'KL_REF.pt'
        if rf.exists():
            saved = torch.load(rf, map_location='cpu')
            assert len(saved) == len(params) and all(a.shape == q.shape for a, q in zip(saved, params)), 'KL_REF.pt mismatch'
            ref = [a.to(q.device, q.dtype) for a, q in zip(saved, params)]
            del saved
        else:
            assert not state['steps'], 'PLAN.kl_coef on a run that already took steps without async/KL_REF.pt'
            ref = [q.detach().clone() for q in params]
            torch.save([r.cpu() for r in ref], rf.with_name('KL_REF.pt.tmp'))
            rf.with_name('KL_REF.pt.tmp').replace(rf)
    log(stage='loaded', seconds=round(time.time() - t0), version=version, start=str(start), resumed_steps=len(state['steps']),
        trainable=sum(p.numel() for p in params), length_norm=LN, kl_coef=BETA)
    if start is not None and not (ad/'LATEST.json').exists():
        write_json(ad/'LATEST.json', dict(version=version, lora=str(start/'lora'), time=time.time(),
                                          **({'mtp': str(start/'mtp_head.pt')} if K > 1 else {})))
    eos = tok.convert_tokens_to_ids('<|im_end|>')
    slot_lp, slot_n = [0.] * K, [0] * K                  # run totals per block slot (alignment check)
    inv_t = 1.0 / plan['temperature']
    HYB_TURNS = int(plan.get('turns_per_rollout', 8))
    HYB_BRANCH = int(plan.get('branch_max', 1024))
    HYB_BTURNS = int(plan.get('branch_turns', 1))
    HYB_MAXT = int(plan.get('max_turn_tokens', 1536))
    hyb = None
    if HYB:
        from hyb_distill import HybridScorer
        hyb = HybridScorer(core, reader, mtp, K, device, block_lora=BLORA)
        log(stage='hybrid', turns_per_rollout=HYB_TURNS, branch_max=HYB_BRANCH, branch_turns=HYB_BTURNS,
            max_turn_tokens=HYB_MAXT, block_lora=BLORA)

    def chunk_terms(h, w, t, hr):
        """(sum log pi(t), sum KL(pi_ref || pi)) over the positions of one chunk; hr = reference states or None"""
        logp = torch.log_softmax(torch.nn.functional.linear(h, w).float() * inv_t, -1)
        lp = logp.gather(-1, t[:, None]).squeeze(-1).sum()
        if hr is None:
            return lp, lp.new_zeros(())
        pref = torch.log_softmax(torch.nn.functional.linear(hr, w).float() * inv_t, -1)
        return lp, (pref.exp() * (pref - logp)).sum()

    def reference(fn):
        """fn() under the start policy (no grad): the trainable tensors are swapped for async/KL_REF.pt"""
        if ref is None:
            return None
        cur = [q.data for q in params]
        for q, r in zip(params, ref):
            q.data = r
        try:
            with torch.no_grad():
                return fn()
        finally:
            for q, c in zip(params, cur):
                q.data = c

    def score(s, sels, tgts, refs, n):
        """backward of one rollout: sels[d] = states scoring the slot-d tokens tgts[d] (None = no such tokens),
        refs = the same states under the start policy (None = no KL term); returns (scored tokens, logp, KL)"""
        total, kl, per = 0., 0., []
        size = 4096 if refs is None else 512              # the KL term holds several more [chunk, vocab] arrays
        for d, sel in enumerate(sels):
            if sel is None:
                per.append((0., 0)); continue
            lp = 0.
            for i in range(0, len(tgts[d]), size):
                a, b = torch.utils.checkpoint.checkpoint(chunk_terms, sel[i:i + size], head.weight, tgts[d][i:i + size],
                                                         None if refs is None else refs[d][i:i + size], use_reentrant=False)
                lp = lp + a; kl = kl + b
            total = total + lp
            per.append((float(lp), len(tgts[d])))
        ((-s['adv'] * total + BETA * kl) * (1.0 / n if LN else 1.0)).backward()
        if K > 1:
            for d, (v, m) in enumerate(per):
                slot_lp[d] += v; slot_n[d] += m
        return n, float(total), float(kl)

    def backward_block(s):
        msgs = json.loads((Path(s['dir'])/'messages.json').read_text())
        res = json.loads((Path(s['dir'])/'RESULT.json').read_text())
        ids, pos, slots = render_block(tok, msgs, res['calls'], K, eos)
        keep = [i for i, p in enumerate(pos) if p < plan['max_tokens']]
        pos, slots = [pos[i] for i in keep], [slots[i] for i in keep]
        if not pos:
            return 0, 0., 0.
        ids = ids[:pos[-1] + 1]
        T = len(ids)
        ids_t = torch.tensor([ids], device=device)
        positions = torch.arange(T, device=device)[None]
        tgts = [torch.tensor([ids[p] for p, sl in zip(pos, slots) if sl == d], device=device) for d in range(K)]

        def run(grad):
            state = core(input_ids=ids_t, use_cache=False).last_hidden_state      # s_0 [1, T, H]
            out = []
            for d in range(K):
                if d > 0:                                # s_d over every position (its attention needs all of them)
                    nxt = torch.roll(ids_t, -d, 1)
                    state = (torch.utils.checkpoint.checkpoint(lambda st, nx: mtp(st, nx, positions), state, nxt,
                                                               use_reentrant=False) if grad else mtp(state, nxt, positions))
                idx = [p - 1 - d for p, sl in zip(pos, slots) if sl == d]
                out.append(state[0].index_select(0, torch.tensor(idx, device=device)).to(head.weight.dtype) if idx else None)
            return out

        refs = reference(lambda: run(False))
        return score(s, run(True), tgts, refs, len(pos))

    def backward_comp(s):
        """compressed history: one teacher-forced pass over the layout the server built"""
        import run_swe_agent as A
        from neural.comp_history import flatten, layout_states, rollout_segments, score_targets
        msgs = json.loads((Path(s['dir'])/'messages.json').read_text())
        res = json.loads((Path(s['dir'])/'RESULT.json').read_text())
        hb = [c.get('hbcot') or {} for c in res['calls']]
        kinds = [h.get('history') for h in hb]
        if not kinds or kinds[0] != 'fresh' or any(x not in ('hit', 'rebuilt') for x in kinds[1:]):
            raise ValueError(f'served history was not kept: {kinds[:3]}..')
        if any(h.get('tokens') is None for h in hb):
            raise ValueError('no recorded tokens (server without --return-tokens)')
        render = lambda m: tok.apply_chat_template(m, tools=A.TOOLS, tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False)
        segs = rollout_segments(tok, msgs, [(h['tokens'], c.get('finish') == 'stop') for h, c in zip(hb, res['calls'])],
                                K, eos, render)
        fl = flatten(segs, K)
        targets = [t for t in score_targets(fl, K) if t[0] < plan['max_tokens']]
        if not targets:
            return 0, 0., 0.
        upto = max(q for q, _, _ in targets) + 1
        idx = [torch.tensor([q for q, dd, _ in targets if dd == d], device=device) for d in range(K)]
        tgts = [torch.tensor([t for _, dd, t in targets if dd == d], device=device) for d in range(K)]

        def run(grad):
            ck = (lambda fn, *a: torch.utils.checkpoint.checkpoint(fn, *a, use_reentrant=False)) if grad else None
            states = layout_states(core, reader, mtp, fl, K, device, upto=upto, checkpoint=ck)
            return [states[d][0].index_select(0, idx[d]).to(head.weight.dtype) if len(idx[d]) else None for d in range(K)]

        refs = reference(lambda: run(False))
        return score(s, run(True), tgts, refs, len(targets))

    def backward_hyb(s):
        """hybrid layout: -A * sum log pi of the sampled turn tokens (+ the KL anchor), one branch per scored turn;
        the history blocks are not targets, they are only re-read (gradients for the reader and the block LoRA)"""
        import random
        import run_swe_agent as A
        from neural.comp_history import rollout_segments
        from hyb_distill import turn_plan
        msgs = json.loads((Path(s['dir'])/'messages.json').read_text())
        res = json.loads((Path(s['dir'])/'RESULT.json').read_text())
        calls = res['calls']
        hb = [c.get('hbcot') or {} for c in calls]
        if any(h.get('tokens') is None for h in hb):
            raise ValueError('no recorded tokens (server without --return-tokens)')
        render = lambda m: tok.apply_chat_template(m, tools=A.TOOLS, tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False)
        segs = rollout_segments(tok, msgs, [(h['tokens'], c.get('finish') == 'stop') for h, c in zip(hb, calls)],
                                K, eos, render)
        _, ph = turn_plan(segs, K, HYB_BRANCH, HYB_BTURNS)
        for q in ph:
            q['tokens'] = q['tokens'][:HYB_MAXT]
        ok = [t for t, q in enumerate(ph) if q['tokens'] and q['P'] < plan['max_tokens']]
        if not ok:
            return 0, 0., 0.
        n_total = sum(len(ph[t]['tokens']) for t in ok)
        scored = sorted(random.Random(s['dir']).sample(ok, min(len(ok), HYB_TURNS)))
        n_scored = sum(len(ph[t]['tokens']) for t in scored)
        refs = {}

        def bref(t, states, offset):
            refs[t] = [x[0] for x in states]

        if BETA > 0:
            with torch.no_grad():
                reference(lambda: hyb.run(segs, ph, scored, bref))
        scale = (1.0 / n_scored) if LN else (n_total / n_scored)
        stat = dict(lp=[0.] * K, n=[0] * K, kl=0.)

        def branch(t, states, offset):
            q, tot, klt = ph[t], 0., 0.
            for d in range(K):
                sl = [(q['P'] - 1 + j - offset, q['tokens'][j + d]) for j in range(0, len(q['tokens']), K)
                      if j + d < len(q['tokens'])]
                if not sl:
                    continue
                si = torch.tensor([a for a, _ in sl], device=device)
                tg = torch.tensor([b for _, b in sl], device=device)
                step = 512 if BETA > 0 else 2048          # the KL term holds two more [chunk, vocab] arrays
                one = 0.
                for i in range(0, len(sl), step):
                    h = states[d][0].index_select(0, si[i:i + step]).to(head.weight.dtype)
                    logp = torch.log_softmax(torch.nn.functional.linear(h, head.weight).float() * inv_t, -1)
                    one = one + logp.gather(-1, tg[i:i + step, None]).squeeze(-1).sum()
                    if BETA > 0:
                        hr = refs[t][d].index_select(0, si[i:i + step]).to(head.weight.dtype)
                        pref = torch.log_softmax(torch.nn.functional.linear(hr, head.weight).float() * inv_t, -1)
                        klt = klt + (pref.exp() * (pref - logp)).sum()
                tot = tot + one
                stat['lp'][d] += float(one); stat['n'][d] += len(sl)
            stat['kl'] += float(klt)
            ((-s['adv'] * tot + BETA * klt) * scale).backward()

        with torch.autocast('cuda', dtype=torch.bfloat16):
            hyb.run(segs, ph, scored, branch)
        for d in range(K):
            slot_lp[d] += stat['lp'][d]; slot_n[d] += stat['n'][d]
        n_acc = n_scored if LN else n_total
        return n_acc, sum(stat['lp']) * n_acc / n_scored, stat['kl'] * n_acc / n_scored

    def backward_sample(s):
        """-A * sum log pi of one rollout (+ the KL term), backward (gradient summed into p.grad); returns
        (scored tokens, logp, KL)"""
        if HYB:
            return backward_hyb(s)
        if COMP:
            return backward_comp(s)
        if K > 1:
            return backward_block(s)
        msgs = json.loads((Path(s['dir'])/'messages.json').read_text())
        ids, pos = render_rollout(tok, msgs[:2], msgs[2:])
        if s['cut'] and pos and pos[-1] == len(ids) - 1:
            ids, pos = ids[:-1], pos[:-1]
        ids = ids[:plan['max_tokens']]
        pos = [p for p in pos if p < len(ids)]
        if not pos:
            return 0, 0., 0.
        ids_t = torch.tensor([ids], device=device)
        where = torch.tensor(pos, device=device) - 1
        tgt = torch.tensor([ids[i] for i in pos], device=device)
        run = lambda: [core(input_ids=ids_t, use_cache=False).last_hidden_state[0].index_select(0, where)]
        refs = reference(run)
        return score(s, run(), [tgt], refs, len(pos))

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
    batch, acc = [], dict(tok=0, lp=0., lp_pos=[0., 0], lp_neg=[0., 0], items=0, kl=0.)
    tb = time.time()

    guard = plan.get('guard') or {}
    bad_run = [0]

    def r1_submit(iids):
        """DPO r1's submit rate on these tasks (None if it has no rollouts there)"""
        n = sub = 0
        for i in iids:
            for run in ('gym-dpo1', 'gym-dpo1-s2', 'gym-dpo1-s3'):
                f = ROLL/run/i/'RESULT.json'
                if f.exists():
                    n += 1; sub += bool(json.loads(f.read_text()).get('submitted'))
        return sub / n if n else None

    def is_bad(sub, cut, iids):
        """(bad, r1 submit rate): the guard's verdict on one batch"""
        ref = r1_submit(iids) if 'rel_submit' in guard else None
        low = sub < guard.get('min_submit', 0) or (ref is not None and sub < ref - guard['rel_submit'])
        return low or cut > guard.get('max_cut', 1), ref

    for past in state['steps'][::-1]:              # resume: consecutive bad batches at the end of the history
        st_ = past['stats']
        if not guard or 'cut' not in st_:
            break
        if is_bad(st_['submitted'] / max(1, st_['samples']), st_['cut'] / max(1, st_['samples']), past['groups'])[0]:
            bad_run[0] += 1
        else:
            break

    def guard_stop(samples):
        """True when this batch is the `batches`-th bad one in a row (then GUARD_STOP.json is written)"""
        if not guard or not samples:
            return False
        sub = sum(s['submitted'] for s in samples) / len(samples)
        cut = sum(s['cut'] for s in samples) / len(samples)
        bad, ref = is_bad(sub, cut, [i for i, _ in batch])
        bad_run[0] = bad_run[0] + 1 if bad else 0
        log(stage='guard', submit_rate=round(sub, 3), cut_rate=round(cut, 3), bad=bad, bad_in_a_row=bad_run[0],
            **({'r1_submit_rate': round(ref, 3)} if ref is not None else {}), **guard)
        if bad_run[0] < guard.get('batches', 2):
            return False
        write_json(ad/'GUARD_STOP.json', dict(version=version, submit_rate=sub, cut_rate=cut, guard=guard, time=time.time(),
                                              groups=[i for i, _ in batch]))
        return True

    def step(final=False):
        nonlocal batch, acc, version, tb
        if guard_stop([s for _, ss in batch for s in ss]):
            log(stage='guard stop', version=version)
            raise SystemExit(f'guard: {bad_run[0]} bad batches in a row, stopped at v{version} (async/GUARD_STOP.json)')
        norm = 0.
        if acc['tok'] > 0:
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(1.0 / (acc['items'] if LN else acc['tok']))
            norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            if math.isfinite(norm):
                opt.step()
        opt.zero_grad(set_to_none=True)
        version += 1
        out = gd/'ckpt'/f'v{version}'
        tmp = gd/'ckpt'/f'.v{version}.tmp'
        model.save_pretrained(tmp/'lora')
        if mtp is not None:
            torch.save(dict(num_layers=1 + len(mtp.extra), feature_layers=mtp.feature_layers or None,
                            state={k: v.detach().cpu() for k, v in mtp.state_dict().items()}), tmp/'mtp_head.pt')
        if reader is not None:
            torch.save(dict(kind=type(reader).__name__.replace('BlockReader', '').lower(), k=K,
                            state={k: v.detach().cpu() for k, v in reader.state_dict().items()
                                   if not k.startswith('embedding.')}), tmp/'reader.pt')
        torch.save(opt.state_dict(), tmp/'optim.pt')
        samples = [s for _, ss in batch for s in ss]
        stats = dict(version=version, groups=len(batch), samples=len(samples), items=acc['items'], scored_tokens=acc['tok'],
                     resolved=sum(s['resolved'] for s in samples), resolve_rate=round(sum(s['resolved'] for s in samples) / max(1, len(samples)), 4),
                     submitted=sum(s['submitted'] for s in samples), cut=sum(s['cut'] for s in samples), mean_calls=round(sum(s['calls'] for s in samples) / max(1, len(samples)), 1),
                     mean_reward=round(sum(s['reward'] for s in samples) / max(1, len(samples)), 4),
                     tasks_mixed=sum(1 for _, ss in batch if len({s['resolved'] for s in ss}) == 2),
                     lag_max=max((version - 1 - s['vmin'] for s in samples if s['vmin'] is not None), default=None),
                     grad_norm=round(norm, 4), lr=plan['lr'], logp_per_token=round(acc['lp'] / max(1, acc['tok']), 4),
                     logp_per_token_pos=round(acc['lp_pos'][0] / max(1, acc['lp_pos'][1]), 4),
                     logp_per_token_neg=round(acc['lp_neg'][0] / max(1, acc['lp_neg'][1]), 4),
                     **({'kl_per_token': round(acc['kl'] / max(1, acc['tok']), 6)} if BETA > 0 else {}),
                     batch_seconds=round(time.time() - tb), final=final,
                     peak_gib=round(torch.cuda.max_memory_allocated(device) / 2**30, 1))
        (tmp/'report.json').write_text(json.dumps(dict(stats=stats, groups={i: ss for i, ss in batch}), indent=1) + '\n')
        if out.exists():                       # leftover of an interrupted earlier attempt at this version
            os.rename(out, gd/'ckpt'/f'.v{version}.old.{int(time.time())}')
        os.rename(tmp, out)
        state['version'] = version
        state['steps'].append(dict(version=version, groups=[i for i, _ in batch], stats=stats))
        write_json(state_f, state)
        write_json(ad/'LATEST.json', dict(version=version, lora=str(out/'lora'), time=time.time(),
                                          **({'mtp': str(out/'mtp_head.pt')} if mtp is not None else {}),
                                          **({'reader': str(out/'reader.pt')} if reader is not None else {})))
        log(stage='step', **stats)
        done_groups.update(i for i, _ in batch)
        batch, acc = [], dict(tok=0, lp=0., lp_pos=[0., 0], lp_neg=[0., 0], items=0, kl=0.)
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
                    n, lp, kl = backward_sample(s)
                except ValueError as exc:
                    log(stage='skip', dir=s['dir'], reason=str(exc)); continue
                if n == 0:
                    continue
                acc['tok'] += n; acc['lp'] += lp; acc['kl'] += kl; acc['items'] += 1
                side = acc['lp_pos'] if s['adv'] > 0 else acc['lp_neg']
                side[0] += lp; side[1] += n
            batch.append((iid, samples))
            extra = {}
            if K > 1 and sum(slot_n):
                means = [round(slot_lp[d] / max(1, slot_n[d]), 3) for d in range(K)]
                extra = dict(slot_logp=means, slot_tokens=slot_n)
                if sum(slot_n) < 200_000 and min(m for m, n in zip(means, slot_n) if n) < -3:
                    log(stage='alignment check failed', **extra)
                    raise SystemExit('slot alignment check failed: some slot has mean log-prob < -3')
            log(stage='group', iid=iid, n=len(samples), resolved=sum(s['resolved'] for s in samples), lag=lag,
                in_batch=len(batch), seconds=round(time.time() - tg), **extra,
                **({'kl_per_token': round(acc['kl'] / max(1, acc['tok']), 6)} if BETA > 0 else {}))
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
