"""Where does the hybrid student differ from the teacher? (2026-12-08, diagnostic, no training)

For AR (DPO r1) rollouts of held-out tasks, every scored turn's tokens are predicted two ways by the same student
(backbone + DPO r1+r2 + the checkpoint's LoRA, MTP head, reader):
  hyb    as in hybrid serving: earlier turns as compressed blocks, this turn as ordinary tokens (HybridScorer)
  plain  everything as ordinary tokens (the same LoRA / MTP head, no compression anywhere)
and KL(teacher || student) per token is dumped (teacher = DPO r1+r2 without the LoRA on the ordinary sequence), with
the teacher stream and the turn spans, so hyb_kl_where_report.py can split the gap by where a token could be copied
from (an earlier assistant turn = compressed history in hyb, or tool output / template text, or nowhere).
--tools all (2026-12-09): the tool responses are compressed too (block_server --compress-tools), in both the history
and this call; --tools old: as served with --plain-tools (the responses since the previous turn as ordinary tokens);
--tools reads (2026-12-10): only the file reads stay ordinary tokens (block_server --compress-tools reads).
Usage: hyb_kl_where.py --ckpt DIR --out FILE.pt [--turns-per-rollout 16] [--block-lora] [--tools none|all|old|reads]
"""
import argparse, glob, json, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parent/'swe')); sys.path.insert(0, str(HERE))

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

import run_swe_agent as A
from neural.comp_history import BLK, TOK, flatten, layout_states, plain_tokens, rollout_segments
from hyb_distill import HybridScorer, turn_plan
from neural.masked_lora import lora_mask, patch_peft

torch.backends.cuda.enable_cudnn_sdp(False)
from neural.model_loading import load_causal_lm
from neural.mtp import MTPHead
from neural.text_blocks import build_reader

ROLL = '/jfs/liuhanzuo/cot-research/antiloop/rollouts'
DPO = '/jfs/liuhanzuo/cot-research/antiloop/dpo'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/jfs/hf/Qwen/Qwen3.8-27B')
    ap.add_argument('--base-lora', default=f'{DPO}/r1/lora,{DPO}/r2/lora')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--holdout', default='/jfs/liuhanzuo/cot-research/antiloop/tasks/comp_check40.json')
    ap.add_argument('--runs', nargs='+', default=['gym-dpo1', 'gym-dpo1-s2', 'gym-dpo1-s3'])
    ap.add_argument('--n', type=int, default=40)
    ap.add_argument('--turns-per-rollout', type=int, default=16)
    ap.add_argument('--branch-max', type=int, default=1024)
    ap.add_argument('--max-turn-tokens', type=int, default=1536)
    ap.add_argument('--max-tokens', type=int, default=49152)
    ap.add_argument('--out', required=True)
    ap.add_argument('--block-lora', action='store_true',
                    help='the LoRA only at block positions (neural/masked_lora.py); plain layout = no LoRA')
    ap.add_argument('--tools', default='none', choices=('none', 'all', 'old', 'reads'))
    ap.add_argument('--keep-head', type=int, default=0, help='tokens kept plain at the start of a compressed response')
    ap.add_argument('--keep-tail', type=int, default=0, help='likewise at its end')
    args = ap.parse_args()
    t0 = time.time()
    log = lambda **d: print(json.dumps(dict(t=round(time.time() - t0), **d)), flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    eos = tok.convert_tokens_to_ids('<|im_end|>')
    render = lambda m: tok.apply_chat_template(m, tools=A.TOOLS, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
    held = json.load(open(args.holdout))
    dirs = [f'{ROLL}/{r}/{t}' for t in held for r in args.runs if Path(f'{ROLL}/{r}/{t}/RESULT.json').exists()]
    random.Random(0).shuffle(dirs)
    saved = torch.load(f'{args.ckpt}/reader.pt', map_location='cpu')
    K = saved['k']

    def encode(d):
        msgs = json.loads((Path(d)/'messages.json').read_text())
        calls = json.loads((Path(d)/'RESULT.json').read_text()).get('calls', [])
        if any(c.get('finish') != 'stop' for c in calls):
            return None
        turns = [(tok(m['content'] or '', add_special_tokens=False)['input_ids'], True)
                 for m in msgs[2:] if m['role'] == 'assistant']
        try:
            segs = rollout_segments(tok, msgs, turns, K, eos, render,
                                    tools=('reads' if args.tools == 'reads' else args.tools != 'none'),
                                    head=args.keep_head, tail=args.keep_tail)
        except ValueError:
            return None
        teacher, starts = [], []
        for seg in segs:
            if seg[0] == BLK:
                starts.append(len(teacher))
            teacher += plain_tokens(seg)
        _, plan = turn_plan(segs, K, args.branch_max, plain_tools=args.tools == 'old')
        for turn in plan:
            turn['tokens'] = turn['tokens'][:args.max_turn_tokens]
        ok = [t for t, st in enumerate(starts) if st + len(plan[t]['tokens']) <= args.max_tokens]
        if not ok or len(teacher) > args.max_tokens:
            return None
        return d, segs, plan, teacher, starts, sorted(random.Random(d).sample(ok, min(len(ok), args.turns_per_rollout)))

    data = []
    for d in dirs:
        e = encode(d)
        if e:
            data.append(e)
        if len(data) == args.n:
            break
    log(stage='data', rollouts=len(data), candidates=len(dirs), k=K)

    device = torch.device('cuda', 0)
    from peft import PeftModel
    model = load_causal_lm(args.model, device=device)
    for path in [x for x in args.base_lora.split(',') if x]:
        model = PeftModel.from_pretrained(model, path).merge_and_unload()
    for p in model.parameters():
        p.requires_grad_(False)
    model = PeftModel.from_pretrained(model, f'{args.ckpt}/lora').eval()
    if args.block_lora:
        log(stage='patch', layers=patch_peft(model))
    base = model.get_base_model()
    core, lm = base.model, base.lm_head
    mtp = MTPHead.from_checkpoint(args.model, base, device=device, dtype=torch.float32,
                                  weights=f'{args.ckpt}/mtp_head.pt').eval()
    reader = build_reader(saved['kind'], base.get_input_embeddings(), K, base.config.get_text_config().hidden_size)
    missing = reader.load_state_dict(saved['state'], strict=False)
    assert not missing.unexpected_keys and all(k.startswith('embedding.') for k in missing.missing_keys), missing
    for name, child in reader.named_children():
        if name != 'embedding':
            child.to(device=device, dtype=torch.float32)
    reader.eval()
    scorer = HybridScorer(core, reader, mtp, K, device, block_lora=args.block_lora)
    if args.block_lora:                                  # the patch: mask None == PEFT, all ones == PEFT, zeros == off
        ids = torch.tensor([data[0][3][:512]], device=device)
        with torch.no_grad():
            ref = core(input_ids=ids, use_cache=False).last_hidden_state
            with lora_mask(torch.ones_like(ids)):
                ones = core(input_ids=ids, use_cache=False).last_hidden_state
            with lora_mask(torch.zeros_like(ids)):
                zeros = core(input_ids=ids, use_cache=False).last_hidden_state
            with model.disable_adapter():
                off = core(input_ids=ids, use_cache=False).last_hidden_state
        log(stage='mask_check', ones_vs_peft=float((ones - ref).abs().max()), zeros_vs_off=float((zeros - off).abs().max()),
            peft_vs_off=float((ref - off).abs().max()))

    def kl_rows(student_h, teacher_h):
        s = F.log_softmax(lm(student_h.to(lm.weight.dtype)).float(), -1)
        t = F.log_softmax(lm(teacher_h.to(lm.weight.dtype)).float(), -1)
        return (t.exp() * (t - s)).sum(-1), s.argmax(-1) == t.argmax(-1)

    out = []
    for i, (d, segs, plan, teacher, starts, turns) in enumerate(data):
        rec = dict(dir=d, teacher=teacher, starts=starts, n_real=[sg[2] for sg in segs if sg[0] == BLK], turns=turns,
                   rows=[])          # rows: (turn, j, slot, teacher index of the target, kl_hyb, agree_hyb, kl_plain, agree_plain)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            with model.disable_adapter():
                th = core(input_ids=torch.tensor([teacher], device=device), use_cache=False).last_hidden_state[0]
            fl = flatten([(TOK, teacher)], K)
            if args.block_lora:                                           # no blocks: no LoRA anywhere
                with model.disable_adapter():
                    plain = layout_states(core, reader, mtp, fl, K, device)
            else:
                plain = layout_states(core, reader, mtp, fl, K, device)   # [s_0 .. s_{k-1}] over the plain stream
            hyb = {}

            def branch(t, states, offset):
                seq, P, tst = plan[t]['tokens'], plan[t].get('Pb', plan[t]['P']), starts[t]
                for dd in range(K):
                    sel = [(P - 1 + j - offset, tst + j + dd, j) for j in range(0, len(seq), K) if j + dd < len(seq)]
                    if not sel:
                        continue
                    si = torch.tensor([q for q, _, _ in sel], device=device)
                    xi = torch.tensor([x for _, x, _ in sel], device=device)
                    kh, ah = kl_rows(states[dd][0].index_select(0, si), th.index_select(0, xi - 1))
                    # plain stream: the target at teacher index x is predicted by slot dd at position x - 1 - dd
                    kp, ap_ = kl_rows(plain[dd][0].index_select(0, xi - 1 - dd), th.index_select(0, xi - 1))
                    for (q, x, j), a, b, c, e in zip(sel, kh.tolist(), ah.tolist(), kp.tolist(), ap_.tolist()):
                        rec['rows'].append((t, j + dd, dd, x, a, bool(b), c, bool(e)))

            scorer.run(segs, plan, turns, branch)
        del th, plain
        out.append(rec)
        rows = rec['rows']
        log(stage='rollout', i=i, dir=d.split('rollouts/')[1], tokens=len(teacher), scored=len(rows),
            fed=len(flatten(segs, K).flat),
            kl_hyb=round(sum(r[4] for r in rows if r[2] == 0) / max(1, sum(r[2] == 0 for r in rows)), 4),
            kl_plain=round(sum(r[6] for r in rows if r[2] == 0) / max(1, sum(r[2] == 0 for r in rows)), 4))
        torch.save(dict(args=vars(args), k=K, rollouts=out), args.out)
    log(stage='done', rollouts=len(out))


if __name__ == '__main__':
    main()
