"""Qwen3.8-27B MTP head on GSM8K test: (A) lossless 1-draft speculative decoding forward count from
exact teacher-forced draft acceptance on the model's own greedy outputs; (B) training-free K=2
decoding without verification (backbone token + MTP token per step, both fed back, no compression)."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoTokenizer

from neural.model_loading import load_causal_lm
from neural.mtp import MTPHead, draft_acceptance, mtp_pair_generate, speculative_steps
from scripts.gsm8k_generate import build_prompt, extract_answer, normalize
from scripts.wandb_live import Live


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.8-27B")
    parser.add_argument("--traces", default="/jfs/liuhanzuo/cot-research/gsm8k-27b/traces-test-1024.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--accept-batch", type=int, default=16)
    parser.add_argument("--decode-batch", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--wandb-project")
    args = parser.parse_args()
    started = time.monotonic()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_causal_lm(args.model).eval()
    mtp = MTPHead.from_checkpoint(args.model, model).eval()
    rows = [json.loads(line) for line in open(args.traces)]
    if args.limit:
        rows = rows[:args.limit]
    report = {"args": vars(args), "count": len(rows)}

    # (A) lossless speculative decoding.
    prompts = [tok(build_prompt(tok, r["question"]), add_special_tokens=False)["input_ids"] for r in rows]
    completions = [tok(r["completion"], add_special_tokens=False)["input_ids"] for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]) + len(completions[i]))
    flags = [None] * len(rows)
    hits = total = main_hits = 0
    for start in range(0, len(order), args.accept_batch):
        chunk = order[start:start + args.accept_batch]
        seqs = [prompts[i] + completions[i] + [tok.eos_token_id] for i in chunk]
        out = draft_acceptance(model, mtp, seqs, [len(prompts[i]) for i in chunk], tok.pad_token_id)
        for i, f in zip(chunk, out["flags"]):
            flags[i] = f
        hits += out["draft_acceptance"] * out["positions"]
        main_hits += out["main_greedy_agreement"] * out["positions"]
        total += out["positions"]
    ar_steps = [len(c) + 1 for c in completions]
    spec_steps = [speculative_steps(f, n) for f, n in zip(flags, ar_steps)]
    report["lossless"] = {
        "draft_acceptance": hits / total,
        "main_greedy_agreement_approx": main_hits / total,
        "accuracy": sum(r["correct"] for r in rows) / len(rows),
        "ar_mean_forward_steps": sum(ar_steps) / len(rows),
        "spec_mean_forward_steps": sum(spec_steps) / len(rows),
        "step_reduction": sum(ar_steps) / sum(spec_steps),
    }
    print(json.dumps({"lossless": report["lossless"]}), flush=True)

    # (B) training-free K=2 without verification.
    results = []
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]["question"]))
    for start in range(0, len(order), args.decode_batch):
        chunk = order[start:start + args.decode_batch]
        toks, steps = mtp_pair_generate(model, mtp, [prompts[i] for i in chunk], tok.eos_token_id,
                                        tok.pad_token_id, args.max_new_tokens, "cuda")
        for i, t, n in zip(chunk, toks, steps):
            text = tok.decode(t, skip_special_tokens=True)
            predicted = extract_answer(text)
            results.append({"id": rows[i]["id"], "correct": predicted == normalize(rows[i]["final"]),
                            "tokens": len(t), "steps": n + 1, "same_as_ar": t == completions[i], "text": text})
        print(json.dumps({"decoded": len(results), "elapsed": round(time.monotonic() - started)}), flush=True)
    report["noverify_k2"] = {
        "accuracy": sum(r["correct"] for r in results) / len(results),
        "mean_forward_steps": sum(r["steps"] for r in results) / len(results),
        "mean_tokens": sum(r["tokens"] for r in results) / len(results),
        "identical_to_ar_fraction": sum(r["same_as_ar"] for r in results) / len(results),
    }
    report["noverify_k2"]["tokens_per_step"] = report["noverify_k2"]["mean_tokens"] / report["noverify_k2"]["mean_forward_steps"]
    print(json.dumps({"noverify_k2": report["noverify_k2"]}), flush=True)
    report["elapsed_seconds"] = time.monotonic() - started
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    with open(Path(args.output).with_suffix(".predictions.jsonl"), "w") as handle:
        for r in results:
            handle.write(json.dumps(r) + "\n")
    live = Live(args.wandb_project, "gsm8k-mtp-Qwen3.8-27B-standard", "gsm8k-mtp", vars(args), "eval")
    live.final(2, "lossless_spec", {k: v for k, v in report["lossless"].items()})
    live.final(2, "noverify_k2", report["noverify_k2"])
    live.finish()


if __name__ == "__main__":
    main()
