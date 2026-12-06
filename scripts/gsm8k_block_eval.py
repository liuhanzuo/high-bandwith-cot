"""Evaluate a saved block-CoT checkpoint (``lora/`` + ``adapters.pt``) on GSM8K test with greedy block
decoding and write ``test-predictions.jsonl`` + ``eval-report.json`` into the checkpoint directory."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoTokenizer

from scripts.gsm8k_block_rl import build_modules
from scripts.gsm8k_block_train import evaluate
from scripts.gsm8k_generate import INSTRUCTIONS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.8-27B")
    parser.add_argument("--init-dir", required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--test", default="/jfs/liuhanzuo/datasets/gsm8k/test.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    student, backbone, writer, reader, kind, fmt = build_modules(args, torch.device("cuda"))
    rows = [json.loads(line) for line in open(args.test)]
    metrics, results = evaluate(backbone, writer, reader, tokenizer, rows, args.k, args.eval_batch_size,
                                args.max_new_tokens, torch.device("cuda"), args.limit, INSTRUCTIONS[fmt])
    out = Path(args.init_dir)
    with open(out / "test-predictions.jsonl", "w") as handle:
        for row in results:
            handle.write(json.dumps(row) + "\n")
    report = {"args": vars(args), "writer_kind": kind, "format": fmt,
              "eval": {k: v for k, v in metrics.items() if k != "samples"},
              "elapsed_seconds": time.monotonic() - started}
    (out / "eval-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"eval": report["eval"]}), flush=True)


if __name__ == "__main__":
    main()
