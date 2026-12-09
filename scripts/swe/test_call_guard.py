"""Tests for Engine(force_after=...) (the tool-call format guard, 2026-12-09), greedy, small model, fp32.
For K in --ks, on a few prompts (run one at a time and all together):
  1. a rule whose context never occurs changes nothing (tokens identical to the unguarded engine);
  2. for every slot d of a step: a rule built from the unguarded reply (context = the 5 tokens before reply token i,
     i % K == d, forced token != the one written there) gives the same reply up to i-1 and the forced token at i,
     alone and in a batch with the other prompts;
  3. K = 1: the tokens after the forced one equal an unguarded engine started from prompt + reply[:i] + [forced]
     (the forced token is really what is fed back).
  4. block_server.call_guard(tokenizer of --model) is the rule "</parameter>\\n</" -> "function".
Usage: test_call_guard.py [--model /jfs/hf/Qwen/Qwen3.5-2B] [--ks 1 2 3 4] [--max-new 48]"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from transformers import AutoTokenizer

from neural.model_loading import load_causal_lm
from neural.mtp import MTPHead
from neural.serving import Engine
from test_engine import Runner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.5-2B")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--max-new", type=int, default=48)
    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_causal_lm(args.model, dtype=torch.float32).eval()
    for p in model.parameters():
        p.requires_grad = False
    mtp = MTPHead.from_checkpoint(args.model, model, dtype=torch.float32).eval()
    eos = tok.eos_token_id
    questions = [json.loads(l)["question"] for l in open("/jfs/liuhanzuo/datasets/gsm8k/test.jsonl")][:3]
    prompts = [tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False), add_special_tokens=False)["input_ids"]
               for q in questions]
    import block_server
    rule = block_server.call_guard(tok)
    assert tok.decode(rule[0][0]) == "</parameter>\n</" and tok.decode([rule[0][1]]) == "function", rule
    print(json.dumps({"call_guard": {"context": [tok.decode([t]) for t in rule[0][0]],
                                     "forced": tok.decode([rule[0][1]])}}), flush=True)

    def run(k, rules, batch, items=None):
        engine = Engine(model, "chain", k, eos, mtp=mtp if k > 1 else None, max_new_tokens=args.max_new,
                        temperature=0.0, max_batch=8, force_after=rules)
        runner = Runner(engine)
        todo = items or prompts
        if batch:
            return runner.wait([runner.submit(p) for p in todo])
        return [runner.wait([runner.submit(p)])[0] for p in todo]

    ok = True
    for k in args.ks:
        base = run(k, None, False)
        never = run(k, [([-5, -4, -3, -2, -1], 7)], False)
        same = never == base
        ok &= same
        print(json.dumps({"k": k, "test": "rule that never matches", "identical": same,
                          "lengths": [len(t) for t in base]}), flush=True)
        for d in range(k):
            ref = base[0]
            i = next(j for j in range(5, len(ref) - 2) if j % k == d and len(set(ref[j - 5:j])) > 1
                     and all(ref[m - 5:m] != ref[j - 5:j] for m in range(5, j)))
            forced = ref[i] + 1 if ref[i] + 1 != eos else ref[i] + 2
            rules = [(ref[i - 5:i], forced)]
            single = run(k, rules, False)[0]
            batched = run(k, rules, True)
            res = {"k": k, "slot": d, "index": i, "prefix_same": single[:i] == ref[:i],
                   "forced_written": single[i] == forced, "changed_after": single[i + 1:] != ref[i + 1:],
                   "batch_prefix_same": batched[0][:i] == ref[:i], "batch_forced_written": batched[0][i] == forced,
                   "batch_first_diff_vs_single": next((j for j, (a, b) in enumerate(zip(batched[0], single)) if a != b), None)}
            good = res["prefix_same"] and res["forced_written"] and res["batch_prefix_same"] and res["batch_forced_written"]
            if k == 1:                         # the forced token is fed back: same continuation as a fresh prompt
                cont = run(1, None, False, items=[prompts[0] + single[:i + 1]])[0]
                res["continuation_same"] = cont[:len(single) - i - 1] == single[i + 1:]
                good &= res["continuation_same"]
            res["ok"] = good
            ok &= good
            print(json.dumps(res), flush=True)
    print(json.dumps({"all_ok": bool(ok)}), flush=True)
    import os
    os._exit(0 if ok else 1)


if __name__ == "__main__":
    main()
