"""Chained MTP on Qwen3.8-27B / GSM8K test (training-free):
(0) consistency: compressed K-block greedy decoding vs teacher-forced logits (random-ish reader);
(A) chained draft correctness for depths 1..D on the model's own greedy outputs and the exact forward
    count of lossless chained speculative decoding with 1..D drafts;
(B) no-verify K-token decoding WITHOUT compression for K in --ks (accuracy, forward steps)."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoTokenizer

from neural.model_loading import load_causal_lm
from neural.mtp import (MTPBlockWriter, MTPHead, chain_acceptance, mtp_block_logits, mtp_chain_generate,
                        speculative_steps_chain)
from neural.text_blocks import IGNORE, MixingBlockReader, block_generate, rollout_batch
from scripts.gsm8k_generate import build_prompt, extract_answer, normalize
from scripts.wandb_live import Live


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.8-27B")
    parser.add_argument("--traces", default="/jfs/liuhanzuo/cot-research/gsm8k-27b/traces-test-1024.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--mtp-weights", help="trained MTP head from scripts/mtp_train.py (default: pretrained)")
    parser.add_argument("--lora", help="merge this PEFT LoRA adapter into the backbone first")
    parser.add_argument("--depths", type=int, default=3)
    parser.add_argument("--ks", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--decode-batch", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--wandb-project")
    args = parser.parse_args()
    started = time.monotonic()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_causal_lm(args.model).eval()
    if args.lora:                                       # e.g. the anti-loop DPO adapter: evaluate the adapted backbone
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.lora).merge_and_unload().eval()
    mtp = MTPHead.from_checkpoint(args.model, model, weights=args.mtp_weights).eval()
    rows = [json.loads(line) for line in open(args.traces)]
    if args.limit:
        rows = rows[:args.limit]
    prompts = [tok(build_prompt(tok, r["question"]), add_special_tokens=False)["input_ids"] for r in rows]
    completions = [tok(r["completion"], add_special_tokens=False)["input_ids"] for r in rows]
    report = {"args": vars(args), "count": len(rows)}

    # (0) consistency of compressed chained decoding vs teacher forcing, K = max(ks)
    k = max(args.ks)
    writer = MTPBlockWriter(mtp, slots=k)
    reader = MixingBlockReader(model.get_input_embeddings(), k, model.config.hidden_size).cuda()
    with torch.no_grad():
        reader.mix.weight.normal_(std=1e-3)
    sub = prompts[:6]
    _, _, blocks, _ = block_generate(model, writer, reader, sub, k, tok.eos_token_id, tok.pad_token_id, 48, "cuda")
    batch = rollout_batch(sub, blocks, k, tok.eos_token_id, tok.pad_token_id, torch.device("cuda"))
    with torch.no_grad():
        logits = mtp_block_logits(model, reader, writer, batch, k)
    pred, m = logits.argmax(-1), batch.targets != IGNORE
    top2 = logits.topk(2, dim=-1).values
    mismatch = m & (pred != batch.targets)
    report["consistency"] = {"k": k, "agreement": (pred[m] == batch.targets[m]).float().mean().item(),
                             "per_slot": [(pred[..., s][m[..., s]] == batch.targets[..., s][m[..., s]]).float().mean().item()
                                          for s in range(k)],
                             "mismatch_margins": (top2[..., 0] - top2[..., 1])[mismatch].tolist()[:20]}
    print(json.dumps({"consistency": report["consistency"]}), flush=True)
    del reader, logits

    # (A) chained acceptance + lossless speculative forward counts
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]) + len(completions[i]))
    flags = [None] * len(rows)
    for start in range(0, len(order), 16):
        chunk = order[start:start + 16]
        out = chain_acceptance(model, mtp, [prompts[i] + completions[i] + [tok.eos_token_id] for i in chunk],
                               [len(prompts[i]) for i in chunk], tok.pad_token_id, args.depths)
        for i, f in zip(chunk, out):
            flags[i] = f
    ar_steps = [len(c) + 1 for c in completions]
    depth_acc = []
    for d in range(args.depths):
        num = sum(f[d] for fl in flags for f in fl[:-(d + 1)] if True)
        den = sum(max(0, len(fl) - (d + 1)) for fl in flags)
        depth_acc.append(num / max(1, den))
    report["chain_acceptance_by_depth"] = depth_acc
    report["lossless"] = {"accuracy": sum(r["correct"] for r in rows) / len(rows),
                          "ar_mean_forward_steps": sum(ar_steps) / len(rows)}
    for drafts in range(1, args.depths + 1):
        spec = [speculative_steps_chain(f, n, drafts) for f, n in zip(flags, ar_steps)]
        report["lossless"][f"drafts{drafts}_mean_forward_steps"] = sum(spec) / len(rows)
        report["lossless"][f"drafts{drafts}_step_reduction"] = sum(ar_steps) / sum(spec)
    print(json.dumps({"chain_acceptance_by_depth": depth_acc, "lossless": report["lossless"]}), flush=True)

    # (B) no-verify, no-compression K-token decoding
    report["noverify"] = {}
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]["question"]))
    for kk in args.ks:
        results = []
        for start in range(0, len(order), args.decode_batch):
            chunk = order[start:start + args.decode_batch]
            toks, steps = mtp_chain_generate(model, mtp, [prompts[i] for i in chunk], kk, tok.eos_token_id,
                                             tok.pad_token_id, args.max_new_tokens, "cuda")
            for i, t, n in zip(chunk, toks, steps):
                predicted = extract_answer(tok.decode(t, skip_special_tokens=True))
                results.append({"id": rows[i]["id"], "correct": predicted == normalize(rows[i]["final"]),
                                "tokens": len(t), "steps": n + 1})
        entry = {"accuracy": sum(r["correct"] for r in results) / len(results),
                 "mean_forward_steps": sum(r["steps"] for r in results) / len(results),
                 "mean_tokens": sum(r["tokens"] for r in results) / len(results)}
        report["noverify"][str(kk)] = entry
        out = Path(args.output)
        with open(out.with_name(out.stem + f"-noverify-k{kk}.predictions.jsonl"), "w") as handle:   # for paired CIs
            for r in sorted(results, key=lambda r: r["id"]):
                handle.write(json.dumps(r) + "\n")
        print(json.dumps({"noverify_k": kk, **entry, "elapsed": round(time.monotonic() - started)}), flush=True)
    report["elapsed_seconds"] = time.monotonic() - started
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    live = Live(args.wandb_project, "gsm8k-mtp-chain-Qwen3.8-27B-standard", "gsm8k-mtp", vars(args), "eval")
    for drafts in range(1, args.depths + 1):
        live.final(drafts + 1, "lossless_spec", {"accuracy": report["lossless"]["accuracy"],
                                                  "mean_forward_steps": report["lossless"][f"drafts{drafts}_mean_forward_steps"]})
    for kk, entry in report["noverify"].items():
        live.final(int(kk), "noverify", entry)
    live.finish()


if __name__ == "__main__":
    main()
