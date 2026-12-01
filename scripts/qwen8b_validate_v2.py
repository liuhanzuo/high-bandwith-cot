import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import Qwen3ForCausalLM

from neural import BlockWriter, DagTokenCodec, DiscretePacketReader, build_coldstart_batch
from pilot.dag_tasks import generate_dag_task
from scripts.coldstart_evaluation import evaluate_coldstart


def passes_gate(metrics: dict) -> bool:
    return (
        metrics["exact_Z_mean"] >= 0.20
        and metrics["min_query_sampled_success"] >= 0.05
        and min(metrics["per_query_sampled_success"]) > 0.0
        and metrics["reference_mode_coverage"] >= 0.90
        and metrics["effective_mode_count_mean"] >= 1.50
        and metrics["mean_slot_entropy"] >= 0.40
        and metrics["successful_parent_draws"] >= 2
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--base-seed", type=int, default=9000)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--readback-draws", type=int, default=8)
    parser.add_argument("--seed", type=int, default=771)
    args = parser.parse_args()
    device = torch.device("cuda:0")
    adapters = torch.load(Path(args.checkpoint) / "adapters.pt", map_location="cpu", weights_only=True)
    if adapters.get("format_version") != 2:
        raise ValueError("this validator requires a version-2 cold-start checkpoint")
    model = Qwen3ForCausalLM.from_pretrained(
        args.checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    tasks = [
        generate_dag_task(width=2, depth=2, modulus=5, seed=args.base_seed + index)
        for index in range(args.eval_batch_size)
    ]
    codec = DagTokenCodec.from_task(tasks[0], model.config.vocab_size, adapters["original_vocab_size"])
    writer = BlockWriter(
        model.get_output_embeddings(),
        adapters["slots"],
        model.config.hidden_size,
        extra_tokens=model.config.vocab_size - adapters["original_vocab_size"],
    ).to(device)
    reader = DiscretePacketReader(
        model.get_input_embeddings(),
        adapters["slots"],
        model.config.hidden_size,
    ).to(device)
    writer.load_state_dict(adapters["writer"], strict=False)
    reader.load_state_dict(adapters["reader"], strict=False)
    writer.eval()
    reader.eval()
    batch = build_coldstart_batch(codec, tasks, device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    metrics = evaluate_coldstart(
        model,
        writer,
        reader,
        codec,
        batch,
        draws=args.draws,
        readback_draws=args.readback_draws,
        generator=generator,
    )
    result = {
        "checkpoint": args.checkpoint,
        "format_version": 2,
        "reader_objective": adapters["reader_objective"],
        "training_seed": adapters["seed"],
        "base_seed": args.base_seed,
        "eval_batch_size": args.eval_batch_size,
        "training_seed_range": [adapters["train_seed_base"], adapters["training_seed_end"]],
        "train_eval_overlap_count": len(set(range(
            adapters["train_seed_base"],
            adapters["training_seed_end"],
        )) & set(range(args.base_seed, args.base_seed + args.eval_batch_size))),
        "passes_initialization_gate": passes_gate(metrics),
        **metrics,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
