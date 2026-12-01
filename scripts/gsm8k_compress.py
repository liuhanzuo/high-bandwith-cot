"""Rewrite Qwen3-8B's own correct GSM8K CoT traces into equations-only form.

Qwen3-8B (non-thinking, greedy) is asked to compress each correct trace into a short list of
equations ending with '#### <answer>'. A rewrite is kept only if its extracted answer still
matches the gold answer. Output rows keep the original fields and replace ``completion`` with
the compressed text (``original_completion`` holds the verbose trace).
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gsm8k_generate import extract_answer, greedy_complete, normalize
from neural.model_loading import load_causal_lm

REWRITE = (
    "Rewrite the solution below as a compact list of the arithmetic equations it uses, one per line, "
    "in the order they are computed. Use only numbers, + - * / ( ) and =. No words, no units, no "
    "explanations. End with a final line of the form '#### 42' (the number only).\n\nProblem:\n{question}\n\nSolution:\n{solution}"
)


def clean(raw):
    """Strip blank lines/trailing spaces and rewrite the answer line as '#### <number>'."""
    lines = [line.strip() for line in raw.replace("<answer>", "").replace("</answer>", "").splitlines()]
    lines = [line for line in lines if line]
    predicted = extract_answer("\n".join(lines))
    body = [line for line in lines if not line.startswith("####")]
    if predicted is None:
        return "\n".join(lines), None
    return "\n".join(body + [f"#### {predicted}"]), predicted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3-8B")
    parser.add_argument("--traces", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    started = time.monotonic()
    rows = [json.loads(line) for line in open(args.traces)]
    rows = [r for r in rows if r["correct"] and not r["truncated"]]
    if args.limit:
        rows = rows[:args.limit]
    rows = rows[args.shard::args.num_shards]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    model = load_causal_lm(args.model, "cuda").eval()
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]["completion"]))
    out = [None] * len(rows)
    for start in range(0, len(order), args.batch_size):
        chunk = order[start:start + args.batch_size]
        prompts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": REWRITE.format(question=rows[i]["question"], solution=rows[i]["completion"])}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for i in chunk]
        completions = greedy_complete(model, tokenizer, prompts, args.max_new_tokens)
        for i, ids in zip(chunk, completions):
            raw = tokenizer.decode(ids, skip_special_tokens=True)
            text, predicted = clean(raw)
            out[i] = {**rows[i], "original_completion": rows[i]["completion"],
                      "original_completion_tokens": rows[i]["completion_tokens"],
                      "completion": text, "completion_tokens": len(ids), "predicted": predicted,
                      "raw_completion": raw, "correct": predicted == normalize(rows[i]["final"]) and "####" in raw,
                      "truncated": len(ids) >= args.max_new_tokens}
        print(json.dumps({"done": min(start + args.batch_size, len(order)), "of": len(order),
                          "elapsed": round(time.monotonic() - started, 1)}), flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as handle:
        for row in out:
            handle.write(json.dumps(row) + "\n")
    kept = [r for r in out if r["correct"] and not r["truncated"]]
    print(json.dumps({
        "rows": len(out), "kept": len(kept),
        "mean_original_tokens": sum(r["original_completion_tokens"] for r in kept) / max(1, len(kept)),
        "mean_compressed_tokens": sum(r["completion_tokens"] for r in kept) / max(1, len(kept)),
        "elapsed": time.monotonic() - started,
    }))


if __name__ == "__main__":
    main()
