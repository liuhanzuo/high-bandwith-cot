"""Self-distil the next assistant turn for chat-format rows ({"messages": [...], "tools": [...]?}) with
Qwen3.8-27B in non-thinking mode (greedy, K=1 block decoder at identity = exact greedy AR, much faster than
HF generate on the hybrid model). Rows whose prompt exceeds --max-context are dropped. Shardable.

Output rows keep id/source/messages/tools and add completion, completion_tokens, truncated, prompt_tokens,
and correct=True (no verifier for general data; the trainer only drops truncated rows)."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoTokenizer

from neural.block_interface import CalibratedSlotWriter
from neural.model_loading import load_causal_lm
from neural.text_blocks import ResidualBlockReader, block_generate


def chat_prompt_ids(tok, row):
    text = tok.apply_chat_template(row["messages"], tools=row.get("tools") or None, tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.8-27B")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-context", type=int, default=12000)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--token-budget", type=int, default=400000, help="max batch_size x (longest prompt + max_new)")
    parser.add_argument("--max-batch", type=int, default=128)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    started = time.monotonic()
    tok = AutoTokenizer.from_pretrained(args.model)
    rows = [json.loads(line) for line in open(args.data)]
    rows = rows[args.shard::args.num_shards]
    if args.limit:
        rows = rows[:args.limit]
    for row in rows:
        row["_ids"] = chat_prompt_ids(tok, row)
    kept = [r for r in rows if len(r["_ids"]) <= args.max_context]
    kept.sort(key=lambda r: len(r["_ids"]))
    model = load_causal_lm(args.model).eval()
    for p in model.parameters():
        p.requires_grad = False
    hidden = model.config.hidden_size
    writer = CalibratedSlotWriter(model.get_output_embeddings(), 1, hidden, rank=1).cuda()
    reader = ResidualBlockReader(model.get_input_embeddings(), 1, hidden, rank=1).cuda()
    out = open(args.output, "w")
    done = 0
    position = 0
    while position < len(kept):
        batch = [kept[position]]
        while (position + len(batch) < len(kept) and len(batch) < args.max_batch and
               (len(batch) + 1) * (len(kept[position + len(batch)]["_ids"]) + args.max_new_tokens) <= args.token_budget):
            batch.append(kept[position + len(batch)])
        position += len(batch)
        with torch.no_grad():
            tokens, _, _, _ = block_generate(model, writer, reader, [r["_ids"] for r in batch], 1, tok.eos_token_id,
                                             tok.pad_token_id, args.max_new_tokens, "cuda")
        for row, toks in zip(batch, tokens):
            toks = [t for t in toks if t != tok.pad_token_id]
            record = {k: v for k, v in row.items() if k != "_ids"}
            record.update({"completion": tok.decode(toks, skip_special_tokens=True), "completion_tokens": len(toks),
                           "prompt_tokens": len(row["_ids"]), "truncated": len(toks) >= args.max_new_tokens,
                           "correct": True})
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
        done += len(batch)
        print(json.dumps({"done": done, "of": len(kept), "batch": len(batch), "longest_prompt": len(batch[-1]["_ids"]),
                          "elapsed": round(time.monotonic() - started)}), flush=True)
    out.close()
    print(json.dumps({"rows": len(rows), "kept_by_context": len(kept), "elapsed": time.monotonic() - started}))


if __name__ == "__main__":
    main()
