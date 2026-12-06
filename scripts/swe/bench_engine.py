"""Decode-step cost of neural/serving.py under an agent-like load: B rows with long, unequal contexts (left-padded
batch), comparing chain k=1 (AR), chain k=2 (MTP no-verify) and compressed k=2. Drives the engine directly
(no thread): admit all rows, then time `_step()` with EOS disabled. Optional torch.profiler table per mode.

Usage: bench_engine.py [--model ...] [--rows 24] [--min-len 10000] [--max-len 50000] [--steps 20] [--profile]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from neural.model_loading import load_causal_lm
from neural.mtp import MTPBlockWriter, MTPHead
from neural.serving import Engine
from neural.text_blocks import MixingBlockReader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.5-2B")
    parser.add_argument("--rows", type=int, default=24)
    parser.add_argument("--min-len", type=int, default=10000)
    parser.add_argument("--max-len", type=int, default=50000)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--modes", nargs="+", default=["ar", "mtp2", "comp2"], help="ar | mtpK | compK")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output")
    parser.add_argument("--repeat-kv", action="store_true",
                        help="restore transformers' original sdpa path (repeat_kv for multi-token queries) to compare")
    args = parser.parse_args()
    if args.repeat_kv:
        from transformers.integrations import sdpa_attention
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        import neural.serving as serving
        ALL_ATTENTION_FUNCTIONS["sdpa"] = serving._ORIGINAL_SDPA
        sdpa_attention.sdpa_attention_forward = serving._ORIGINAL_SDPA
    model = load_causal_lm(args.model).eval()
    for p in model.parameters():
        p.requires_grad = False
    mtp = MTPHead.from_checkpoint(args.model, model).eval()
    hidden = model.config.hidden_size
    rng = random.Random(0)
    lengths = sorted(rng.randint(args.min_len, args.max_len) for _ in range(args.rows))
    prompts = [[rng.randint(1000, 50000) for _ in range(n)] for n in lengths]
    report = {"args": vars(args), "lengths": lengths, "modes": {}}
    for mode in args.modes:
        k = 1 if mode == "ar" else int(mode.lstrip("mtpcomp"))       # ar | mtpK | compK
        if mode.startswith("comp"):
            reader = MixingBlockReader(model.get_input_embeddings(), k, hidden).cuda().to(torch.bfloat16)
            engine = Engine(model, "compressed", k, -1, mtp=MTPBlockWriter(mtp, k).mtp, reader=reader,
                            max_new_tokens=10**6, max_batch=args.rows, token_budget=10**9)
        else:
            engine = Engine(model, "chain", k, -1, mtp=mtp if k > 1 else None, max_new_tokens=10**6,
                            max_batch=args.rows, token_budget=10**9)
        torch.cuda.synchronize()
        start = time.monotonic()
        engine._admit([{"ids": p, "sid": None} for p in prompts])
        torch.cuda.synchronize()
        admit_s = time.monotonic() - start
        for _ in range(3):
            engine._step()
        torch.cuda.synchronize()
        start = time.monotonic()
        for _ in range(args.steps):
            engine._step()
        torch.cuda.synchronize()
        step_ms = (time.monotonic() - start) / args.steps * 1000
        entry = {"admit_seconds": round(admit_s, 2), "step_ms": round(step_ms, 1),
                 "tokens_per_step": engine.k, "ms_per_token_per_row": round(step_ms / engine.k, 1),
                 "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
        if args.profile:
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(3):
                    engine._step()
                torch.cuda.synchronize()
            table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=15, max_name_column_width=60)
            entry["profile_top"] = table
            print(f"===== {mode}\n{table}", flush=True)
        report["modes"][mode] = {k: v for k, v in entry.items() if k != "profile_top"}
        print(json.dumps({mode: report["modes"][mode]}), flush=True)
        del engine
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
