"""Test of the hybrid-layout scorer (scripts/antiloop/hyb_distill.py) on a small model of the family (default
Qwen3.5-2B), fp32, 2026-12-08.

A random conversation layout (template text segments and K-token block turns). For every turn t:
* states: the branch states of HybridScorer (main path over the compressed layout with caches, read-only cache view,
  branch over the last fed positions + the turn as ordinary tokens) == layout_states over
  flatten(segments up to P_t + [(TOK, turn tokens)]) at the same fed positions (all K depths)
* gradients: for a turn whose branch starts at fed index 0 (nothing on the main path), the gradient of a loss on the
  branch states w.r.t. the reader and MTP parameters == the same loss through layout_states
* the main caches are not changed by the branches (scoring turns one by one == scoring them all in one run)
2026-12-09: the layout also has tool responses as read-only blocks (TBLK), and every case runs with plain_tools off
and on (turn_plan(plain_tools=True): the responses since the previous turn as ordinary tokens in the branch).
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "antiloop"))

import torch

from hyb_distill import HybridScorer, turn_plan
from neural.comp_history import BLK, TBLK, TOK, flatten, layout_states
from neural.model_loading import load_causal_lm
from neural.mtp import MTPHead
from neural.text_blocks import MixingBlockReader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.5-2B")
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--branch-max", type=int, nargs="+", default=[48, 100000])
    ap.add_argument("--dtype", default="float64", choices=("float32", "float64"))
    args = ap.parse_args()
    dt = getattr(torch, args.dtype)
    tol = 1e-9 if dt == torch.float64 else 2e-3            # relative state error
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.enable_cudnn_sdp(False)
    model = load_causal_lm(args.model, dtype=dt).eval()
    for p in model.parameters():
        p.requires_grad = False
    core = model.model
    vocab = model.config.vocab_size if hasattr(model.config, "vocab_size") else model.lm_head.weight.shape[0]
    ok_all = True
    for k in args.k:
        rng = random.Random(k)
        torch.manual_seed(k)
        mtp = MTPHead.from_checkpoint(args.model, model, dtype=dt).eval()
        reader = MixingBlockReader(model.get_input_embeddings(), k, model.config.hidden_size).cuda()
        for name, child in reader.named_children():
            if name != "embedding":
                child.to(dtype=dt)
        with torch.no_grad():
            reader.mix.weight.normal_(0, 0.3 * reader.mix.weight.shape[1] ** -0.5)
            reader.down.weight.normal_(0, 0.3 * reader.down.weight.shape[1] ** -0.5)
        reader.eval()
        trainable = [p for n, p in reader.named_parameters() if not n.startswith("embedding.")] + list(mtp.parameters())
        for p in trainable:
            p.requires_grad_(True)
        tok = lambda n: [rng.randrange(1000, min(vocab, 100000)) for _ in range(n)]
        segs = []
        for t in range(5):
            segs.append((TOK, tok(rng.randrange(20, 90))))
            if t % 2 == 0:                                   # a tool response read as blocks + template text after it
                nb = rng.randrange(3, 30)
                segs.append((TBLK, [tok(k) for _ in range(nb)], nb * k))
                segs.append((TOK, tok(rng.randrange(3, 12))))
            n_real = rng.randrange(5, 40)
            seq = tok(n_real)
            seq += [seq[-1]] * (-n_real % k)
            segs.append((BLK, [seq[i:i + k] for i in range(0, len(seq), k)], n_real))
        segs.append((TOK, tok(30)))
        for bm, pt in [(bm, pt) for bm in args.branch_max for pt in (False, True)]:
            _, plan = turn_plan(segs, k, bm, plain_tools=pt)
            scorer = HybridScorer(core, reader, mtp, k, "cuda", chunk=64)
            got = {}
            with torch.no_grad():
                scorer.run(segs, plan, list(range(len(plan))), lambda t, st, off: got.__setitem__(t, (st, off)))
            single = {}
            for t in range(len(plan)):
                with torch.no_grad():
                    scorer.run(segs, plan, [t], lambda tt, st, off: single.__setitem__(tt, (st, off)))
            worst, worst_single, per_turn, agree, total = 0.0, 0.0, [], 0, 0
            for t, turn in enumerate(plan):
                fb = flatten(turn.get("prefix", segs[:turn["seg"]]) + [(TOK, turn["tokens"])], k)
                with torch.no_grad():
                    ref = layout_states(core, reader, mtp, fb, k, "cuda")
                st, off = got[t]
                rel_t = 0.0
                for d in range(k):
                    r = ref[d][0, off:off + st[d].shape[1]]
                    rel = float((st[d][0] - r).abs().max() / r.abs().max())
                    rel_t = max(rel_t, rel)
                    worst = max(worst, rel)
                    worst_single = max(worst_single, float((st[d][0] - single[t][0][d][0]).abs().max() / r.abs().max()))
                    with torch.no_grad():
                        la = model.lm_head(st[d][0]).argmax(-1); lb = model.lm_head(r).argmax(-1)
                    agree += int((la == lb).sum()); total += la.numel()
                per_turn.append(round(rel_t, 12))
            # gradients for a branch that starts at 0
            g_ok = None
            zero = [t for t, turn in enumerate(plan) if turn["start"] == 0]
            if zero:
                t = zero[-1]
                turn = plan[t]
                fb = flatten(turn.get("prefix", segs[:turn["seg"]]) + [(TOK, turn["tokens"])], k)
                w = [torch.randn(1, len(fb.flat), model.config.hidden_size, device="cuda") for _ in range(k)]
                for p in trainable:
                    p.grad = None
                ref = layout_states(core, reader, mtp, fb, k, "cuda")
                sum((r * ww).sum() for r, ww in zip(ref, w)).backward()
                g_ref = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in trainable]
                for p in trainable:
                    p.grad = None

                def bf(tt, st, off):
                    sum((s * ww[:, off:off + s.shape[1]]).sum() for s, ww in zip(st, w)).backward()
                # one chunk: a fresh cache fed in several chunks with gradients breaks autograd (the linear-attention
                # states are updated in place); training branches are single chunks (chunk 8192, branch <= 2,560)
                HybridScorer(core, reader, mtp, k, "cuda", chunk=10**6).run(segs, plan, [t], bf)
                g = [p.grad if p.grad is not None else torch.zeros_like(p) for p in trainable]
                rel = max(float((a - b).abs().max() / (b.abs().max() + 1e-12)) for a, b in zip(g, g_ref))
                g_ok = rel
            res = dict(k=k, branch_max=bm, plain_tools=pt, turns=len(plan), starts=[p["start"] for p in plan], P=[p["P"] for p in plan],
                       dtype=args.dtype, max_rel_state_diff=worst, per_turn_rel=per_turn,
                       max_rel_single_vs_all=worst_single, argmax_agree=f"{agree}/{total}", grad_rel_diff=g_ok)
            print(json.dumps(res), flush=True)
            ok_all &= worst < tol and worst_single < tol and (g_ok is None or g_ok < tol * 10)
    print(json.dumps({"all_ok": bool(ok_all)}), flush=True)


if __name__ == "__main__":
    main()
