"""Re-evaluate AR or a K=2 checkpoint in a separate process, excluding load and warmup."""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from transformers import AutoTokenizer

from neural.block_interface import CalibratedSlotWriter
from neural.model_loading import load_causal_lm
from neural.text_blocks import ResidualBlockReader
from scripts.gsm8k_block_rl import build_modules
from scripts.gsm8k_block_train import evaluate
from scripts.gsm8k_generate import INSTRUCTIONS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--checkpoint", help="Omit for native AR")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.test.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len({row["id"] for row in rows}) == 1319
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if args.checkpoint:
        k = 2
        init = SimpleNamespace(model=args.model, k=k, init_dir=args.checkpoint)
        student, model, writer, reader, kind, fmt = build_modules(init, device)
        assert kind == "mtp" and fmt == "standard"
    else:
        k = 1
        model = load_causal_lm(args.model, device).eval()
        width = model.config.hidden_size
        writer = CalibratedSlotWriter(model.get_output_embeddings(), 1, width, rank=1).to(device)
        reader = ResidualBlockReader(model.get_input_embeddings(), 1, width, rank=1).to(device)
    for module in (model, reader, writer):
        module.eval()

    def run(data, limit):
        return evaluate(model, writer, reader, tokenizer, data, k, 32, limit, device, None, INSTRUCTIONS["standard"])

    with torch.no_grad():
        run(rows[:32], 16)
        torch.cuda.synchronize()
        start = time.monotonic()
        metrics, predictions = run(rows, 1024)
        torch.cuda.synchronize()
        seconds = time.monotonic() - start
    metrics.pop("samples", None)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "predictions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in predictions), encoding="utf-8")
    timing = dict(k=k, batch=32, max_tokens=1024, gpu=torch.cuda.get_device_name(), metrics=metrics, eval_seconds=seconds)
    (args.output / "timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
