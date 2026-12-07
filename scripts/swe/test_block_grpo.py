"""CPU checks for block-decoding GRPO (2026-12-07).

1. MTP head swap: a 2B MTP head saved in the trainer's format (perturbed weights) is copied into another head by
   block_server.LoraSwap.apply_mtp and must equal it exactly (bf16 target, fp32 file); the same file must load through
   MTPHead.from_checkpoint(weights=...) as block_server.py --mtp-weights does.
2. render_block on real rollouts: 27B tokenizer, 20 finished rollouts of the K=1 GRPO run with each assistant turn's
   tokens simulated as tok(content) (the servers will record the true ids). Checks: every scored position holds the
   turn's token or the stop token, slots run 0..k-1 from each turn start, decoding the scored ids of a turn gives back
   its message, and the rendering matches dpo_train.render_rollout (same ids, same scored positions).
Usage: test_block_grpo.py
"""
import glob, json, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent/'antiloop'))

import torch
from transformers import AutoTokenizer

from block_server import LoraSwap
from neural.model_loading import load_causal_lm
from neural.mtp import MTPHead


def main():
    ok = True
    m2 = '/jfs/hf/Qwen/Qwen3.5-2B'
    model = load_causal_lm(m2, device='cpu').eval()
    src = MTPHead.from_checkpoint(m2, model, device='cpu', dtype=torch.float32)
    with torch.no_grad():
        for p in src.parameters():
            p.add_(torch.randn_like(p) * 0.01)
    path = Path(tempfile.mkdtemp())/'mtp_head.pt'
    torch.save(dict(num_layers=1 + len(src.extra), feature_layers=src.feature_layers or None,
                    state={k: v.detach().cpu() for k, v in src.state_dict().items()}), path)
    served = MTPHead.from_checkpoint(m2, model, device='cpu', dtype=torch.bfloat16)
    eng = type('E', (), {})(); eng.mtp = served
    n = LoraSwap(model, eng).apply_mtp(path)
    want = {k: v.to(torch.bfloat16) for k, v in src.state_dict().items()}
    same = all(torch.equal(served.state_dict()[k], want[k]) for k in want)
    loaded = MTPHead.from_checkpoint(m2, model, device='cpu', dtype=torch.bfloat16, weights=str(path))
    same_load = all(torch.equal(loaded.state_dict()[k], want[k]) for k in want)
    print(dict(mtp_swap_tensors=n, swap_equal=same, from_checkpoint_equal=same_load)); ok &= same and same_load

    from grpo_async_train import render_block
    from dpo_train import render_rollout
    tok = AutoTokenizer.from_pretrained('/jfs/hf/Qwen/Qwen3.8-27B')
    eos = tok.convert_tokens_to_ids('<|im_end|>')
    dirs = sorted(glob.glob('/jfs/liuhanzuo/cot-research/antiloop/rollouts/grpo-r3/s001/g0/*/RESULT.json'))[:20]
    checked, bad = 0, []
    for f in dirs:
        d = Path(f).parent
        res, msgs = json.loads(open(f).read()), json.loads((d/'messages.json').read_text())
        asst = [m for m in msgs[2:] if m['role'] == 'assistant']
        calls = [dict(c, hbcot=dict(c.get('hbcot') or {}, tokens=tok(m['content'] or '', add_special_tokens=False)['input_ids']))
                 for c, m in zip(res['calls'], asst)]
        for k in (2, 4):
            ids, pos, slots = render_block(tok, msgs, calls, k, eos)
            rids, rpos = render_rollout(tok, msgs[:2], msgs[2:])
            same_render = ids == rids and pos == rpos if all(c['finish'] == 'stop' for c in calls) else ids[:len(rids)] == rids[:len(ids)]
            # per turn: slots restart at 0, decoded ids give the message
            turns, cur = [], []
            for p, s in zip(pos, slots):
                if cur and p != cur[-1] + 1:
                    turns.append(cur); cur = []
                cur.append(p)
            turns.append(cur)
            slot_ok = all(slots[pos.index(t[0]) + j] == j % k for t in turns for j in range(len(t)))
            text_ok = all(tok.decode([ids[p] for p in t], skip_special_tokens=True) == (m['content'] or '')
                          for t, m in zip(turns, asst))
            if not (same_render and slot_ok and text_ok and len(turns) == len(asst)):
                bad.append(dict(dir=str(d), k=k, same_render=same_render, slot_ok=slot_ok, text_ok=text_ok,
                                turns=len(turns), asst=len(asst)))
            checked += 1
    print(dict(render_checked=checked, render_bad=bad[:3], n_bad=len(bad))); ok &= not bad
    print('ALL OK' if ok else 'FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
