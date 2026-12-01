"""Gate 0 for cold-start v3: can the *expanded* Qwen3-8B teacher answer the delayed queries?

Reads the DAG in native text (``neural/text_dag.py``) and scores the argmax over the five
digit tokens after each delayed query, on configuration-held-out tasks. Modes:

* ``no_block``     prompt (no block header) + query
* ``block_mode1``  prompt + header + reference block with offset x0 + query
* ``block_mode2``  same with offset (x0+1) mod 5

Optional ``--adapter`` loads a PEFT LoRA adapter (teacher SFT) before scoring.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from neural.text_dag import TextDagCodec, layer0_config, make_split_tasks

MODES = ("no_block", "block_mode1", "block_mode2")


def example_ids(codec, task, mode, query_index=None, with_answers=False):
    """Token ids for one task in a given mode. If with_answers, append all queries+answers."""
    x0 = task.inputs[0][1]
    ids = codec.encode_prompt(task, include_block_header=mode != "no_block").tolist()
    if mode != "no_block":
        offset = x0 if mode == "block_mode1" else (x0 + 1) % codec.modulus
        ids += codec.encode_value_block(task, 0, offset).tolist()
    query_count = len(task.layers[0]) + 1
    if with_answers:
        for q in range(query_count):
            ids += codec.encode_delayed_query(task, 0, q).tolist()
            ids.append(codec.value_token(codec.delayed_query_answer(task, 0, q)))
        return ids
    return ids + codec.encode_delayed_query(task, 0, query_index).tolist()


def shot_prefix(codec, shots, mode):
    separator = codec.tokenizer("\n\n", add_special_tokens=False)["input_ids"]
    prefix = []
    for task in shots:
        prefix += example_ids(codec, task, mode, with_answers=True) + separator
    return prefix


@torch.no_grad()
def score(model, codec, tasks, shots, mode, batch_size, device):
    prefix = shot_prefix(codec, shots, mode)
    query_count = len(tasks[0].layers[0]) + 1
    per_query = []
    digit_mass = []
    for q in range(query_count):
        correct = []
        for start in range(0, len(tasks), batch_size):
            chunk = tasks[start:start + batch_size]
            ids = torch.tensor([prefix + example_ids(codec, t, mode, q) for t in chunk], device=device)
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            probs = logits.softmax(-1)
            values = logits[:, codec.value_base:codec.value_base + codec.modulus]
            prediction = values.argmax(-1)
            answers = torch.tensor([codec.delayed_query_answer(t, 0, q) for t in chunk], device=device)
            correct.append((prediction == answers).float())
            digit_mass.append(probs[:, codec.value_base:codec.value_base + codec.modulus].sum(-1))
        per_query.append(torch.cat(correct).mean().item())
    return {
        "per_query_accuracy": per_query,
        "min_query_accuracy": min(per_query),
        "mean_digit_mass": torch.cat(digit_mass).mean().item(),
        "prefix_tokens": len(prefix),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3-8B")
    parser.add_argument("--adapter")
    parser.add_argument("--split", default="sealed")
    parser.add_argument("--base-seeds", type=int, nargs="+", default=[9000, 19000])
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--shots", type=int, nargs="+", default=[0, 4])
    parser.add_argument("--shot-seed", type=int, default=300000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    codec = TextDagCodec(tokenizer)
    model = Qwen3ForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).eval()
    train_configs = {layer0_config(t) for t in make_split_tasks("train", args.shot_seed, max(args.shots) or 1)}
    results = {}
    for base in args.base_seeds:
        tasks = make_split_tasks(args.split, base, args.count)
        overlap = len({layer0_config(t) for t in tasks} & train_configs) if args.split != "train" else None
        for k in args.shots:
            shots = make_split_tasks("train", args.shot_seed, k) if k else []
            for mode in MODES:
                key = f"{args.split}{base}/shots{k}/{mode}"
                results[key] = score(model, codec, tasks, shots, mode, args.batch_size, device)
                results[key]["shot_config_overlap"] = overlap
                print(json.dumps({key: results[key]}), flush=True)
    output = {
        "model": args.model,
        "adapter": args.adapter,
        "split": args.split,
        "count": args.count,
        "results": results,
        "elapsed_seconds": time.monotonic() - started,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
