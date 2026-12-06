"""Where spec mode and AR greedy disagree (2026-12-06): is it a near-tie flip or a bug?

Same 6 prompts as scripts/swe/test_engine.py. For each prompt: plain greedy AR with a per-step record of the top-2
logit margin, the engine in spec mode (greedy), and the engine in chain k=1 (AR) mode. At a divergence, prints the AR
margin there and the logits of both candidate tokens recomputed by one teacher-forced forward over the shared prefix
(a third numerical path). A margin far above fp32 noise (1e-3) at the divergence means a bug.
Usage: spec_diverge_check.py [--model /jfs/hf/Qwen/Qwen3.5-2B] [--k 2] [--max-new 128]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from transformers import AutoTokenizer, DynamicCache

from neural.model_loading import load_causal_lm
from neural.mtp import MTPHead
from neural.serving import Engine
from test_engine import Runner, first_diff


@torch.no_grad()
def greedy(model, ids, max_new, eos):
    cache = DynamicCache(config=model.config)
    out = model(input_ids=torch.tensor([ids], device="cuda"), cache=cache, use_cache=True)
    tokens, margins = [], []
    for _ in range(max_new):
        logits = out.logits[0, -1].float()
        top = logits.topk(2)
        margins.append((top.values[0] - top.values[1]).item())
        token = int(top.indices[0])
        if token == eos:
            break
        tokens.append(token)
        out = model(input_ids=torch.tensor([[token]], device="cuda"), cache=cache, use_cache=True)
    return tokens, margins


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.5-2B")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--no-tf32", action="store_true", help="exact fp32 convolutions (cuDNN defaults to TF32)")
    args = parser.parse_args()
    if args.no_tf32:
        torch.backends.cudnn.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_causal_lm(args.model, dtype=torch.float32).eval()
    for p in model.parameters():
        p.requires_grad = False
    mtp = MTPHead.from_checkpoint(args.model, model, dtype=torch.float32).eval()
    eos = tok.eos_token_id
    questions = [json.loads(l)["question"] for l in open("/jfs/liuhanzuo/datasets/gsm8k/test.jsonl")][:6]
    long_doc = (Path(__file__).resolve().parents[2] / "neural" / "serving.py").read_text()
    prompts = []
    for i, q in enumerate(questions):
        content = q if i % 2 == 0 else (long_doc[: 3000 * i] + "\n\nQuestion: " + q)
        prompts.append(tok(tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False),
                           add_special_tokens=False)["input_ids"])
    spec = Runner(Engine(model, "spec", args.k, eos, mtp=mtp, max_new_tokens=args.max_new, temperature=0.0,
                         max_batch=8, token_budget=400_000, prefill_chunk=1024))
    ar = Runner(Engine(model, "chain", 1, eos, max_new_tokens=args.max_new, temperature=0.0, max_batch=8,
                       token_budget=400_000, prefill_chunk=1024))
    for i, ids in enumerate(prompts):
        want, margins = greedy(model, ids, args.max_new, eos)
        got = spec.wait([spec.submit(ids)])[0]
        eng = ar.wait([ar.submit(ids)])[0]
        d, d_ar = first_diff(got, want), first_diff(eng, want)
        entry = {"k": args.k, "tf32": torch.backends.cudnn.allow_tf32, "prompt": i, "len": len(ids), "spec_vs_greedy": d, "ar_engine_vs_greedy": d_ar}
        if d is not None and d < len(want) and d < len(got):
            prefix = torch.tensor([ids + want[:d]], device="cuda")
            with torch.no_grad():
                logits = model(input_ids=prefix).logits[0, -1].float()
            entry.update(greedy_margin=margins[d], greedy_token=want[d], spec_token=got[d],
                         teacher_forced_logits={"greedy_token": logits[want[d]].item(), "spec_token": logits[got[d]].item()},
                         smallest_margins_before=sorted(margins[:d])[:3],
                         text=tok.decode(want[max(0, d - 8):d + 1]))
        print(json.dumps(entry), flush=True)


if __name__ == "__main__":
    main()
