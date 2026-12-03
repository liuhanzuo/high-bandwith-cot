"""Self-distil the next assistant turn for chat-format rows ({"messages": [...], "tools": [...]?}) with
Qwen3.8-27B in non-thinking mode (greedy AR). Rows whose prompt exceeds --max-context are dropped. Shardable.

Default decoder: neural/serving.py continuous batching (a row leaves as soon as it ends, so a batch never waits
for its longest completion); --static uses the original static K=1 block decoder (same greedy algorithm).

Output rows keep id/source/messages/tools and add completion, completion_tokens, truncated, prompt_tokens,
and correct=True (no verifier for general data; the trainer only drops truncated rows).

--teacher mtp2: the teacher is the UNCOMPRESSED MTP K=2 decoder (each step: backbone token + chained pretrained-MTP
token, both fed back as two positions, no verification; greedy). Its 2-token blocks are exactly the blocks a
compressed K=2 student with the same frozen backbone and MTP head should emit (idea 2: train only the reader).
GSM8K-style rows ({"question", "final"}) are also accepted: prompt = the trainer's standard GSM8K prompt, and
`correct` is the answer check (the trainer drops incorrect rows)."""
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
from scripts.gsm8k_generate import build_prompt, extract_answer, normalize


def chat_prompt_ids(tok, row):
    if "question" in row and "messages" not in row:          # GSM8K-style row: the trainer's standard prompt
        return tok(build_prompt(tok, row["question"]), add_special_tokens=False)["input_ids"]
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
    parser.add_argument("--static", action="store_true", help="original static batching")
    parser.add_argument("--teacher", choices=("ar", "mtp2"), default="ar",
                        help="ar: greedy AR; mtp2: uncompressed MTP K=2 (backbone + chained MTP token per step)")
    parser.add_argument("--kv-budget", type=int, default=2_000_000, help="engine: max rows x padded KV length")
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

    def write(row, toks):
        record = {k: v for k, v in row.items() if k != "_ids"}
        text = tok.decode(toks, skip_special_tokens=True)
        correct = True
        if "final" in row and "messages" not in row:
            correct = extract_answer(text) == normalize(row["final"])
        record.update({"completion": text, "completion_tokens": len(toks), "teacher": args.teacher,
                       "prompt_tokens": len(row["_ids"]), "truncated": len(toks) >= args.max_new_tokens,
                       "correct": correct})
        out.write(json.dumps(record, ensure_ascii=False) + "\n")

    assert not (args.static and args.teacher != "ar"), "--static only implements the AR teacher"
    if not args.static:
        import threading
        from neural.serving import Engine
        if args.teacher == "mtp2":
            from neural.mtp import MTPHead
            mtp = MTPHead.from_checkpoint(args.model, model).eval()
            engine = Engine(model, "chain", 2, tok.eos_token_id, mtp=mtp, max_new_tokens=args.max_new_tokens,
                            temperature=0.0, max_batch=args.max_batch, token_budget=args.kv_budget,
                            session_budget_bytes=0)
        else:
            engine = Engine(model, "chain", 1, tok.eos_token_id, max_new_tokens=args.max_new_tokens,
                            temperature=0.0, max_batch=args.max_batch, token_budget=args.kv_budget,
                            session_budget_bytes=0)
        finished = threading.Semaphore(0)

        def on_done(row, error):
            if error is not None:
                print(json.dumps({"error": error, "id": row.item["row"].get("id")}), flush=True)
            else:
                write(row.item["row"], row.tokens)
            finished.release()

        engine.on_done = on_done
        threading.Thread(target=engine.loop, daemon=True).start()
        for row in kept:                                   # sorted by prompt length: little padding waste
            engine.submit({"ids": row["_ids"], "sid": None, "row": row})
        for done in range(1, len(kept) + 1):
            finished.acquire()
            if done % 500 == 0 or done == len(kept):
                out.flush()
                print(json.dumps({"done": done, "of": len(kept), "rows_in_batch": len(engine.rows),
                                  "generated": engine.stats["generated_tokens"],
                                  "elapsed": round(time.monotonic() - started)}), flush=True)
        kept_done = len(kept)
    else:
        kept_done = 0
    done = 0
    position = kept_done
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
            write(row, [t for t in toks if t != tok.pad_token_id])
        done += len(batch)
        print(json.dumps({"done": done, "of": len(kept), "batch": len(batch), "longest_prompt": len(batch[-1]["_ids"]),
                          "elapsed": round(time.monotonic() - started)}), flush=True)
    out.close()
    print(json.dumps({"rows": len(rows), "kept_by_context": len(kept), "elapsed": time.monotonic() - started}))


if __name__ == "__main__":
    main()
