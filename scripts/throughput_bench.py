"""Wall-clock throughput and memory of block decoding on Qwen3.8-27B (speed only, no accuracy).

Every method generates exactly ``--tokens`` tokens per sequence (EOS disabled) from the same GSM8K
prompts, so tokens/s and peak memory are directly comparable. Weights of the trained adapters do
not change speed, so the writer/reader here are freshly initialised modules of the trained shapes.

Methods
* ``ar``             K=1 block decoder at identity init (token-for-token equal to greedy AR)
* ``compressed-K``   K-token blocks, chained MTP slots, mixing reader: ONE backbone position per block
* ``uncompressed-K`` K tokens per step fed back as K positions (no verification). Its per-step cost
                     is a lower bound for one step of MTP speculative decoding with K-1 drafts; the
                     speculative estimate below uses the exact accepted lengths measured on GSM8K
                     (``--spec-accept``) and ignores rejection/rollback overhead (optimistic for spec).

The implementation is plain HF/PyTorch (no CUDA graphs, Python loop per step), so absolute numbers
are far from an optimised server; relative comparisons at the same batch size are the point.
"""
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
from neural.mtp import MTPBlockWriter, MTPHead, mtp_chain_generate
from neural.text_blocks import MixingBlockReader, ResidualBlockReader, block_generate
from scripts.gsm8k_generate import build_prompt
from scripts.wandb_live import Live


def timed(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    out = fn()
    torch.cuda.synchronize()
    return out, time.monotonic() - start, torch.cuda.max_memory_allocated() / 2**30


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.8-27B")
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 128])
    parser.add_argument("--ks", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--spec-accept", type=float, nargs="+", default=[1.960, 2.833, 3.573],
                        help="tokens per target forward of lossless MTP speculative decoding with 1,2,3 drafts")
    parser.add_argument("--methods", nargs="+", help="subset of method names to run (default: all)")
    parser.add_argument("--run-name", default="throughput-bench-Qwen3.8-27B")
    parser.add_argument("--wandb-project")
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_causal_lm(args.model).eval()
    for p in model.parameters():
        p.requires_grad = False
    mtp = MTPHead.from_checkpoint(args.model, model).eval()
    hidden = model.config.hidden_size
    weights_gib = torch.cuda.memory_allocated() / 2**30
    rows = [json.loads(line) for line in open("/jfs/liuhanzuo/datasets/gsm8k/test.jsonl")]
    prompts_all = [tok(build_prompt(tok, r["question"]), add_special_tokens=False)["input_ids"] for r in rows]
    no_eos, pad = -1, tok.pad_token_id
    ar_writer = CalibratedSlotWriter(model.get_output_embeddings(), 1, hidden, rank=1).cuda()
    ar_reader = ResidualBlockReader(model.get_input_embeddings(), 1, hidden, rank=1).cuda()
    block_modules = {k: (MTPBlockWriter(mtp, slots=k),
                         MixingBlockReader(model.get_input_embeddings(), k, hidden).cuda().to(torch.bfloat16))
                     for k in args.ks}
    methods = [("ar", 1, lambda p: block_generate(model, ar_writer, ar_reader, p, 1, no_eos, pad, args.tokens, "cuda")),
               # AR through the same input_ids code path as the uncompressed-K / speculative proxy
               ("ar-chain", 1, lambda p: mtp_chain_generate(model, mtp, p, 1, no_eos, pad, args.tokens, "cuda"))]
    for k in args.ks:
        writer, reader = block_modules[k]
        methods.append((f"compressed-{k}", k, lambda p, k=k, w=writer, r=reader:
                        block_generate(model, w, r, p, k, no_eos, pad, args.tokens, "cuda")))
        methods.append((f"uncompressed-{k}", k, lambda p, k=k:
                        mtp_chain_generate(model, mtp, p, k, no_eos, pad, args.tokens, "cuda")))
    if args.methods:
        methods = [m for m in methods if m[0] in args.methods]
    results = []
    with torch.no_grad():
        methods[0][2](prompts_all[:2])                                     # warm up kernels / autotune
        for batch in args.batches:
            prompts = prompts_all[:batch]
            for name, k, fn in methods:
                fn(prompts[:min(batch, 2)])                                # per-method warm-up
                out, seconds, peak = timed(lambda: fn(prompts))
                steps = sum(out[1]) / len(out[1])
                entry = {"method": name, "k": k, "batch": batch, "seconds": seconds,
                         "tokens_per_second": batch * args.tokens / seconds,
                         "mean_forward_steps": steps, "seconds_per_step": seconds / max(1.0, steps),
                         "peak_gib": peak, "peak_minus_weights_gib": peak - weights_gib}
                results.append(entry)
                print(json.dumps(entry), flush=True)
            # Optimistic speculative-decoding estimate: steps = tokens / accept, step cost = uncompressed-(d+1)
            ar = next((r for r in results if r["batch"] == batch and r["method"] == "ar"), None) or \
                next(r for r in results if r["batch"] == batch)
            for drafts, accept in enumerate(args.spec_accept, start=1):
                proxy = next((r for r in results if r["batch"] == batch and r["method"] == f"uncompressed-{drafts + 1}"), None)
                if proxy is None:
                    continue
                seconds = (args.tokens / accept) * proxy["seconds_per_step"]
                entry = {"method": f"spec-est-{drafts}draft", "k": drafts + 1, "batch": batch, "seconds": seconds,
                         "tokens_per_second": batch * args.tokens / seconds, "mean_forward_steps": args.tokens / accept,
                         "seconds_per_step": proxy["seconds_per_step"], "peak_gib": proxy["peak_gib"],
                         "peak_minus_weights_gib": proxy["peak_minus_weights_gib"], "estimated": True}
                results.append(entry)
                print(json.dumps(entry), flush=True)
            for r in results:
                if r["batch"] == batch:
                    r["speedup_vs_ar"] = r["tokens_per_second"] / ar["tokens_per_second"]
    report = {"args": vars(args), "weights_gib": weights_gib, "results": results}
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    live = Live(args.wandb_project, args.run_name, "throughput", vars(args), "bench")
    if live.run is not None:
        import wandb
        table = wandb.Table(columns=["method", "k", "batch", "tokens_per_second", "speedup_vs_ar", "peak_minus_weights_gib",
                                     "seconds_per_step", "estimated"])
        for r in results:
            table.add_data(r["method"], r["k"], r["batch"], r["tokens_per_second"], r.get("speedup_vs_ar"),
                           r["peak_minus_weights_gib"], r["seconds_per_step"], bool(r.get("estimated", False)))
        live.run.log({"throughput_table": table})
    live.finish()


if __name__ == "__main__":
    main()
