"""Decode-step cost of neural/serving.py under an agent-like load: B rows with long, unequal contexts (left-padded
batch), comparing chain k=1 (AR), chain k=2 (MTP no-verify), compressed k=2, adaptive K and lossless speculative
decoding (specK: k-1 MTP drafts verified per step; tokens/step measured from its acceptance). Drives the engine
directly (no thread): admit all rows, then time `_step()` with EOS disabled. Optional torch.profiler table per mode.
Prompts are random tokens, or (--swe-run) real SWE agent contexts cut before an assistant turn, which makes the
acceptance of adaptive/spec modes meaningful (sampling settings = the SWE server's: T 0.7, top-p 0.8, top-k 20).

Usage: bench_engine.py [--model ...] [--rows 24] [--min-len 10000] [--max-len 50000] [--steps 20] [--profile]
                       [--swe-run swe-ar-dpo-r1] [--lora DIR] [--modes ar mtp2 spec2 spec3]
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


def swe_prompts(args):
    """One context per instance of an SWE run: the longest prefix ending before an assistant turn whose prompt is at
    most --max-len tokens (kept if at least --min-len), in the agent's native tool format."""
    from transformers import AutoTokenizer
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_swe_agent as agent
    tok = AutoTokenizer.from_pretrained(args.model)

    def encode(msgs):
        text = tok.apply_chat_template(msgs, tools=agent.TOOLS, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        return tok(text, add_special_tokens=False)["input_ids"]
    prompts = []
    for path in sorted(Path(f"/jfs/liuhanzuo/cot-research/swe/results/{args.swe_run}").glob("*/messages.json")):
        msgs = json.loads(path.read_text())
        cuts = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        lo, hi, best = 0, len(cuts) - 1, None
        while lo <= hi:                                      # prompt length grows with the cut
            mid = (lo + hi) // 2
            ids = encode(msgs[:cuts[mid]])
            if len(ids) <= args.max_len:
                best, lo = ids, mid + 1
            else:
                hi = mid - 1
        if best is not None and len(best) >= args.min_len:
            prompts.append(best)
        if len(prompts) == args.rows:
            break
    assert len(prompts) == args.rows, f"only {len(prompts)} contexts in [{args.min_len}, {args.max_len}]"
    return sorted(prompts, key=len)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.5-2B")
    parser.add_argument("--rows", type=int, default=24)
    parser.add_argument("--min-len", type=int, default=10000)
    parser.add_argument("--max-len", type=int, default=50000)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--modes", nargs="+", default=["ar", "mtp2", "comp2"], help="ar | mtpK | compK | adaptK | specK")
    parser.add_argument("--swe-run", help="real contexts from /jfs/liuhanzuo/cot-research/swe/results/<run>/*/messages.json")
    parser.add_argument("--lora", help="merge this PEFT LoRA adapter into the backbone first")
    parser.add_argument("--tau", type=float, default=0.9)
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
    if args.lora:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.lora).merge_and_unload().eval()
    for p in model.parameters():
        p.requires_grad = False
    mtp = MTPHead.from_checkpoint(args.model, model).eval()
    hidden = model.config.hidden_size
    rng = random.Random(0)
    if args.swe_run:
        prompts = swe_prompts(args)
        lengths = [len(p) for p in prompts]
    else:
        lengths = sorted(rng.randint(args.min_len, args.max_len) for _ in range(args.rows))
        prompts = [[rng.randint(1000, 50000) for _ in range(n)] for n in lengths]
    report = {"args": vars(args), "lengths": lengths, "modes": {}}
    for mode in args.modes:
        k = 1 if mode == "ar" else int(mode.lstrip("mtpcomadeis"))   # ar | mtpK | compK | adaptK | specK
        if mode.startswith(("adapt", "spec")):
            engine = Engine(model, "spec" if mode.startswith("spec") else "adaptive", k, -1, mtp=mtp, tau=args.tau,
                            max_new_tokens=10**6, max_batch=args.rows, token_budget=10**9)
        elif mode.startswith("comp"):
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
        hist0 = list(engine.stats.get("accept_hist", []))
        start = time.monotonic()
        for _ in range(args.steps):
            engine._step()
        torch.cuda.synchronize()
        step_ms = (time.monotonic() - start) / args.steps * 1000
        per_step = engine.k
        if hist0:                                           # adaptive / spec: accepted tokens per row-step
            hist = [b - a for a, b in zip(hist0, engine.stats["accept_hist"])]
            per_step = sum(n * c for n, c in enumerate(hist)) / max(1, sum(hist))
        entry = {"admit_seconds": round(admit_s, 2), "step_ms": round(step_ms, 1),
                 "tokens_per_step": round(per_step, 3), "ms_per_token_per_row": round(step_ms / per_step, 1),
                 "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
        if args.profile:                                   # per-phase time (synchronized at phase ends)
            engine.phase_times, engine._phase_t = {}, None
            torch.cuda.synchronize()
            start = time.monotonic()
            for _ in range(5):
                engine._phase()
                engine._step()
            torch.cuda.synchronize()
            entry["phases_ms"] = {k: round(v / 5 * 1000, 1) for k, v in engine.phase_times.items()}
            entry["phased_step_ms"] = round((time.monotonic() - start) / 5 * 1000, 1)
            engine.phase_times = None
            print(json.dumps({mode + "_phases": entry["phases_ms"], "phased_step_ms": entry["phased_step_ms"]}), flush=True)
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(3):
                    engine._step()
                torch.cuda.synchronize()
            events = prof.key_averages()
            table = events.table(sort_by="self_cuda_time_total", row_limit=25, max_name_column_width=60)
            entry["profile_top"] = table
            launches = sum(e.count for e in events if e.key in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC"))
            syncs = sum(e.count for e in events if "Synchronize" in e.key or e.key in ("cudaMemcpyAsync", "aten::item",
                                                                                     "aten::_local_scalar_dense"))
            entry["kernel_launches_per_step"] = round(launches / 3)
            entry["sync_like_calls_per_step"] = round(syncs / 3)
            print(f"===== {mode} (3 steps; launches/step {launches / 3:.0f}, sync-like calls/step {syncs / 3:.0f})\n{table}",
                  flush=True)
        report["modes"][mode] = {k: v for k, v in entry.items() if k != "profile_top"}
        print(json.dumps({mode: report["modes"][mode]}), flush=True)
        del engine
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
