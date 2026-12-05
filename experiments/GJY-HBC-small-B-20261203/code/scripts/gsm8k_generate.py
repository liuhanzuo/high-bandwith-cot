"""Generate Qwen3-8B (non-thinking) CoT traces on GSM8K and score them.

Used twice: on ``train`` to build self-distillation traces (only correct ones are kept for
block training) and on ``test`` as the autoregressive (K=1, no adapter) baseline. Supports
``--shard i --num-shards n`` so a multi-GPU job can run one process per GPU.
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neural.model_loading import load_causal_lm  # noqa: E402
from transformers import AutoTokenizer

INSTRUCTION = "Solve the problem step by step. Put the final numeric answer on the last line as '#### <answer>'."
EQUATION_INSTRUCTION = ("Solve the problem. Write only the equations needed, one per line, "
                        "then the final numeric answer on the last line as '#### <answer>'.")
INSTRUCTIONS = {"standard": INSTRUCTION, "equations": EQUATION_INSTRUCTION}
NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def build_prompt(tokenizer, question, instruction=INSTRUCTION):
    messages = [{"role": "user", "content": f"{question}\n\n{instruction}"}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def extract_answer(text):
    if "####" in text:
        tail = text.split("####")[-1]
        found = NUMBER.findall(tail)
        if found:
            return normalize(found[0])
    found = NUMBER.findall(text)
    return normalize(found[-1]) if found else None


def normalize(number):
    number = number.replace(",", "").rstrip(".")
    try:
        value = float(number)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return str(int(value)) if value == int(value) else str(value)


def greedy_complete(model, tokenizer, prompt_texts, max_new_tokens):
    """Greedy completion through the K=1 block decoder at identity initialisation.

    Exactly equivalent to ``model.generate(do_sample=False)`` (checked token-for-token on Qwen3.8-27B)
    but much faster on hybrid linear-attention models without the causal_conv1d kernel.
    Returns token-id lists without EOS/padding.
    """
    from neural.block_interface import CalibratedSlotWriter
    from neural.text_blocks import ResidualBlockReader, block_generate

    hidden = model.config.hidden_size
    if not hasattr(model, "_identity_block_modules"):
        writer = CalibratedSlotWriter(model.get_output_embeddings(), 1, hidden, rank=1).to(model.device)
        reader = ResidualBlockReader(model.get_input_embeddings(), 1, hidden, rank=1).to(model.device)
        model._identity_block_modules = (writer, reader)
    writer, reader = model._identity_block_modules
    ids = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in prompt_texts]
    tokens, _, _, _ = block_generate(model, writer, reader, ids, 1, tokenizer.eos_token_id, tokenizer.pad_token_id,
                                     max_new_tokens, model.device)
    return [[t for t in row if t != tokenizer.pad_token_id] for row in tokens]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3-8B")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    started = time.monotonic()
    rows = [json.loads(line) for line in open(args.data)]
    if args.limit:
        rows = rows[:args.limit]
    rows = rows[args.shard::args.num_shards]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    model = load_causal_lm(args.model, "cuda").eval()
    # Longest prompts first keeps padding small.
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]["question"]))
    results = [None] * len(rows)
    for start in range(0, len(order), args.batch_size):
        chunk = order[start:start + args.batch_size]
        prompts = [build_prompt(tokenizer, rows[i]["question"]) for i in chunk]
        completions = greedy_complete(model, tokenizer, prompts, args.max_new_tokens)
        for i, ids in zip(chunk, completions):
            text = tokenizer.decode(ids, skip_special_tokens=True)
            predicted = extract_answer(text)
            results[i] = {**rows[i], "completion": text, "completion_tokens": len(ids),
                          "predicted": predicted, "correct": predicted == normalize(rows[i]["final"]),
                          "truncated": len(ids) >= args.max_new_tokens}
        print(json.dumps({"done": min(start + args.batch_size, len(order)), "of": len(order),
                          "elapsed": round(time.monotonic() - started, 1)}), flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as handle:
        for row in results:
            handle.write(json.dumps(row) + "\n")
    accuracy = sum(r["correct"] for r in results) / len(results)
    tokens = sum(r["completion_tokens"] for r in results) / len(results)
    print(json.dumps({"accuracy": accuracy, "mean_completion_tokens": tokens, "count": len(results),
                      "truncated": sum(r["truncated"] for r in results), "elapsed": time.monotonic() - started}))


if __name__ == "__main__":
    sys.exit(main())
