"""GSM8K test with confidence-gated adaptive block size (neural/adaptive.py): MTP chain up to kmax tokens per step,
slot d accepted only while its greedy probability >= tau; accepted tokens are fed back uncompressed. Sweeps tau and
reports accuracy, forward steps, tokens per step, the accepted-length histogram and paired differences vs AR.

Usage: adaptive_k_eval.py --taus 0.9 0.7 0.5 0.3 [--kmax 4] --output report.json
"""
import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoTokenizer

from neural.adaptive import AdaptiveMTPDecoder
from neural.model_loading import load_causal_lm
from neural.mtp import MTPHead
from scripts.gsm8k_generate import build_prompt, extract_answer, normalize


def paired(a, b, ids, n=10000, seed=0):
    d = [int(a[i]) - int(b[i]) for i in ids]
    rng = random.Random(seed)
    boots = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return {"diff": round(100 * sum(d) / len(d), 1), "ci95": [round(100 * boots[int(.025 * n)], 1),
                                                             round(100 * boots[int(.975 * n)], 1)]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.8-27B")
    parser.add_argument("--test", default="/jfs/liuhanzuo/datasets/gsm8k/test.jsonl")
    parser.add_argument("--ar-predictions", default="/jfs/liuhanzuo/cot-research/gsm8k-27b/traces-test-1024.jsonl")
    parser.add_argument("--kmax", type=int, default=4)
    parser.add_argument("--taus", type=float, nargs="+", default=[0.9, 0.7, 0.5, 0.3])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-memory-gib", type=float, help="split the model over all visible GPUs (shared dev box)")
    parser.add_argument("--mtp-weights", help="trained MTP head from scripts/mtp_train.py (default: pretrained)")
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_causal_lm(args.model, max_memory_gib=args.max_memory_gib).eval()
    for p in model.parameters():
        p.requires_grad = False
    mtp = MTPHead.from_checkpoint(args.model, model, weights=args.mtp_weights).eval()
    decoder = AdaptiveMTPDecoder(model, mtp, args.kmax, tok.eos_token_id)
    rows = [json.loads(line) for line in open(args.test)][:args.limit]
    ar = {r["id"]: bool(r["correct"]) for r in map(json.loads, open(args.ar_predictions))}
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["question"]))
    report = {"args": vars(args), "results": []}
    out = Path(args.output)
    for tau in args.taus:
        started = time.monotonic()
        preds = {}
        for start in range(0, len(order), args.batch_size):
            chunk = [rows[i] for i in order[start:start + args.batch_size]]
            prompts = [tok(build_prompt(tok, r["question"]), add_special_tokens=False)["input_ids"] for r in chunk]
            tokens, steps, accepted = decoder.generate(prompts, tau, args.max_new_tokens)
            for r, toks, n, acc in zip(chunk, tokens, steps, accepted):
                text = tok.decode(toks, skip_special_tokens=True)
                preds[r["id"]] = {"id": r["id"], "correct": extract_answer(text) == normalize(r["final"]),
                                  "tokens": len(toks), "steps": n, "accepted": acc, "text": text}
        ids = [r["id"] for r in rows]
        hist = Counter(a for p in preds.values() for a in p["accepted"])
        entry = {"tau": tau, "kmax": args.kmax,
                 "accuracy": sum(preds[i]["correct"] for i in ids) / len(ids),
                 "mean_steps": sum(preds[i]["steps"] for i in ids) / len(ids),
                 "mean_tokens": sum(preds[i]["tokens"] for i in ids) / len(ids),
                 "accept_hist": dict(sorted(hist.items())), "seconds": round(time.monotonic() - started)}
        entry["tokens_per_step"] = entry["mean_tokens"] / entry["mean_steps"]
        if all(i in ar for i in ids):
            entry["vs_ar"] = paired({i: preds[i]["correct"] for i in ids}, ar, ids)
            entry["ar_accuracy"] = sum(ar[i] for i in ids) / len(ids)
        report["results"].append(entry)
        print(json.dumps(entry), flush=True)
        with open(out.with_name(out.stem + f"-tau{tau}.predictions.jsonl"), "w") as handle:
            for i in ids:
                handle.write(json.dumps(preds[i]) + "\n")
        out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
