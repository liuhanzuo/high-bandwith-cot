import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import Qwen3ForCausalLM

from neural import (
    BlockWriter,
    DiscretePacketReader,
    PacketBatch,
    QwenPacketRuntime,
    reader_distillation_loss,
    resize_qwen_for_dag,
    slot_cross_entropy,
)
from pilot.dag_tasks import generate_dag_task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3-8B")
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--objective", choices=("joint", "read", "write"), default="joint")
    parser.add_argument("--train-embedding", action="store_true")
    parser.add_argument("--read-weight", type=float, default=1.0)
    args = parser.parse_args()
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()

    model = Qwen3ForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()
    tasks = [generate_dag_task(width=2, depth=2, modulus=5, seed=1000 + index) for index in range(args.batch_size)]
    resized = resize_qwen_for_dag(model, tasks[0])
    codec = resized.codec
    for parameter in model.parameters():
        parameter.requires_grad = False
    embedding_weight = model.get_input_embeddings().weight
    embedding_weight.requires_grad = args.train_embedding and args.objective != "read"

    def keep_only_new_rows(gradient):
        gradient[:resized.original_vocab_size].zero_()
        return gradient

    if embedding_weight.requires_grad:
        embedding_weight.register_hook(keep_only_new_rows)
    slots = tasks[0].width + 1
    writer = BlockWriter(
        model.get_output_embeddings(),
        slots,
        model.config.hidden_size,
        extra_tokens=resized.new_vocab_size - resized.original_vocab_size,
    ).to(device)
    reader = DiscretePacketReader(model.get_input_embeddings(), slots, model.config.hidden_size).to(device)
    runtime = QwenPacketRuntime(model, reader)
    prompts = torch.stack([codec.encode_prompt(task) for task in tasks]).to(device)
    packets = PacketBatch(
        torch.stack([codec.encode_value_block(task, 0, offset=index % 5) for index, task in enumerate(tasks)]).to(device),
        torch.full((args.batch_size,), slots, dtype=torch.long, device=device),
        slots,
        codec.pad_id,
    )
    with torch.no_grad():
        prefix = runtime.encode_prefix(prompts)
        teacher = runtime.expand_variable(prefix, packets.tokens, packets.lengths, pad_id=codec.pad_id)

    def evaluate_unseen():
        eval_tasks = [
            generate_dag_task(width=2, depth=2, modulus=5, seed=2000 + index)
            for index in range(args.batch_size)
        ]
        eval_prompts = torch.stack([codec.encode_prompt(task) for task in eval_tasks]).to(device)
        eval_packets = torch.stack([
            codec.encode_value_block(task, 0, offset=(2 * index) % 5)
            for index, task in enumerate(eval_tasks)
        ]).to(device)
        with torch.no_grad():
            eval_prefix = runtime.encode_prefix(eval_prompts)
            eval_teacher = runtime.expand_variable(
                eval_prefix,
                eval_packets,
                torch.full((args.batch_size,), slots, dtype=torch.long, device=device),
                pad_id=codec.pad_id,
            )
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                eval_student = runtime.extend_macro(eval_prefix, eval_packets, pad_id=codec.pad_id)
                eval_logits = writer(eval_prefix.hidden_states[:, -1])
            read = reader_distillation_loss(
                eval_student.hidden_states[:, -1].float(),
                eval_teacher.last_hidden_state.float(),
            )
            write = slot_cross_entropy(eval_logits.float(), eval_packets, pad_id=codec.pad_id)
            correct = eval_logits.argmax(dim=-1) == eval_packets
            return {
                "read_loss": read.item(),
                "write_loss": write.item(),
                "token_accuracy": correct.float().mean().item(),
                "block_accuracy": correct.all(dim=-1).float().mean().item(),
            }

    evaluation_initial = evaluate_unseen()
    if args.objective == "read":
        parameters = list(reader.parameters())
    elif args.objective == "write":
        parameters = list(writer.parameters()) + [embedding_weight]
    else:
        parameters = list(writer.parameters()) + list(reader.parameters()) + [embedding_weight]
    unique_parameters = list({id(parameter): parameter for parameter in parameters if parameter.requires_grad}.values())
    optimizer = torch.optim.Adam(unique_parameters, lr=args.learning_rate)
    history = []
    for step in range(args.steps):
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            student = runtime.extend_macro(prefix, packets.tokens, pad_id=codec.pad_id)
            logits = writer(prefix.hidden_states[:, -1])
        read_loss = reader_distillation_loss(
            student.hidden_states[:, -1].float(),
            teacher.last_hidden_state.float(),
        )
        write_loss = slot_cross_entropy(logits.float(), packets.tokens, pad_id=codec.pad_id)
        if args.objective == "read":
            loss = read_loss
        elif args.objective == "write":
            loss = write_loss
        else:
            loss = args.read_weight * read_loss + write_loss
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            token_accuracy = (logits.argmax(dim=-1) == packets.tokens).float().mean().item()
        history.append({
            "step": step,
            "loss": loss.item(),
            "read_loss": read_loss.item(),
            "write_loss": write_loss.item(),
            "token_accuracy": token_accuracy,
        })
    evaluation_final = evaluate_unseen()
    result = {
        "model": args.model,
        "steps": args.steps,
        "objective": args.objective,
        "train_embedding": args.train_embedding,
        "read_weight": args.read_weight,
        "batch_size": args.batch_size,
        "original_vocab_size": resized.original_vocab_size,
        "new_vocab_size": resized.new_vocab_size,
        "decreased": history[-1]["loss"] < history[0]["loss"],
        "initial": history[0],
        "final": history[-1],
        "history": history,
        "evaluation_initial": evaluation_initial,
        "evaluation_final": evaluation_final,
        "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        "elapsed_seconds": time.monotonic() - started,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
