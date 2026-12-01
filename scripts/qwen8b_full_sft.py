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
    reader_distillation_loss,
    resize_qwen_for_dag,
    slot_cross_entropy,
)
from pilot.dag_tasks import generate_dag_task


def packet_forward(model, reader, prompts, packets, macro, queries=None, query_padding_id=None):
    prompt_embeddings = model.get_input_embeddings()(prompts)
    prompt_length = prompts.shape[1]
    packet_length = packets.shape[1]
    if macro:
        packet_state = reader(packets, pad_id=-1)
        inputs = torch.cat([prompt_embeddings, packet_state.unsqueeze(1)], dim=1)
        positions = torch.arange(prompt_length, device=prompts.device).unsqueeze(0)
        packet_position = prompt_length + packet_length - 1
        positions = torch.cat([
            positions.expand(prompts.shape[0], -1),
            torch.full((prompts.shape[0], 1), packet_position, device=prompts.device),
        ], dim=1)
        attention_mask = torch.ones(inputs.shape[:2], dtype=torch.long, device=prompts.device)
    else:
        expanded = model.get_input_embeddings()(packets)
        inputs = torch.cat([prompt_embeddings, expanded], dim=1)
        packet_position = prompt_length + packet_length - 1
        positions = torch.arange(inputs.shape[1], device=prompts.device).unsqueeze(0).expand(prompts.shape[0], -1)
        attention_mask = torch.ones(inputs.shape[:2], dtype=torch.long, device=prompts.device)
    if queries is not None:
        query_embeddings = model.get_input_embeddings()(queries)
        query_positions = torch.arange(queries.shape[1], device=queries.device).unsqueeze(0)
        query_positions = query_positions + packet_position + 1
        positions = torch.cat([
            positions,
            query_positions.expand(prompts.shape[0], -1),
        ], dim=1)
        inputs = torch.cat([inputs, query_embeddings], dim=1)
        if query_padding_id is None:
            query_mask = torch.ones_like(queries)
        else:
            query_mask = (queries != query_padding_id).long()
        attention_mask = torch.cat([attention_mask, query_mask], dim=1)
    outputs = model.model(
        inputs_embeds=inputs,
        position_ids=positions,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    )
    return outputs.last_hidden_state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3-8B")
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--query-count", type=int, default=1)
    parser.add_argument("--query-stride", type=int, default=1009)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--adapter-lr", type=float, default=1e-4)
    parser.add_argument("--writer-lr", type=float)
    parser.add_argument("--reader-lr", type=float)
    parser.add_argument("--read-weight", type=float, default=20.0)
    parser.add_argument("--query-risk-weight", type=float, default=0.0)
    parser.add_argument("--query-loss-weights")
    parser.add_argument("--distribution-weight", type=float, default=0.0)
    parser.add_argument("--resample", action="store_true")
    parser.add_argument("--shared-query-tasks", action="store_true")
    parser.add_argument("--nonzero-offset", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()

    model = Qwen3ForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="sdpa",
    ).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    def make_tasks(base, count=None):
        count = args.batch_size if count is None else count
        if args.query_count == 1:
            return [generate_dag_task(width=2, depth=2, modulus=5, seed=base + index) for index in range(count)]
        return [
            generate_dag_task(
                width=2,
                depth=2,
                modulus=5,
                seed=base + group + (0 if args.shared_query_tasks else query * args.query_stride),
            )
            for group in range(count)
            for query in range(args.query_count)
        ]

    tasks = make_tasks(3000)

    def packet_offset(index):
        if args.nonzero_offset:
            return 1 + index % 4
        return index % 5
    resized = resize_qwen_for_dag(model, tasks[0])
    codec = resized.codec
    slots = tasks[0].width + 1
    writer = BlockWriter(
        model.get_output_embeddings(),
        slots,
        model.config.hidden_size,
        extra_tokens=resized.new_vocab_size - resized.original_vocab_size,
    ).to(device)
    reader = DiscretePacketReader(model.get_input_embeddings(), slots, model.config.hidden_size).to(device)
    prompts = torch.stack([codec.encode_prompt(task) for task in tasks]).to(device)
    packets = torch.stack([
        codec.encode_value_block(task, 0, offset=packet_offset(index))
        for index, task in enumerate(tasks)
    ]).to(device)

    if not args.resample:
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            teacher_hidden = packet_forward(model, reader, prompts, packets, macro=False)[:, -1].float()
    eval_tasks = make_tasks(4000, args.eval_batch_size)
    eval_prompts = torch.stack([codec.encode_prompt(task) for task in eval_tasks]).to(device)
    eval_packets = torch.stack([
        codec.encode_value_block(task, 0, offset=packet_offset(2 * index))
        for index, task in enumerate(eval_tasks)
    ]).to(device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        eval_teacher = packet_forward(model, reader, eval_prompts, eval_packets, macro=False)[:, -1].float()

    def evaluate_unseen():
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            hidden = packet_forward(model, reader, eval_prompts, eval_packets, macro=True)
            logits = writer(hidden[:, eval_prompts.shape[1] - 1])
        read = reader_distillation_loss(hidden[:, -1].float(), eval_teacher)
        write = slot_cross_entropy(logits.float(), eval_packets, pad_id=codec.pad_id)
        correct = logits.argmax(dim=-1) == eval_packets
        per_query_block = [
            correct.all(dim=-1)[query::args.query_count].float().mean().item()
            for query in range(args.query_count)
        ]
        zero_blocks = (logits.argmax(dim=-1) == codec.value_token(0)).all(dim=-1)
        return {
            "read_loss": read.item(),
            "write_loss": write.item(),
            "token_accuracy": correct.float().mean().item(),
            "block_accuracy": correct.all(dim=-1).float().mean().item(),
            "zero_block_rate": zero_blocks.float().mean().item(),
            "per_query_block_accuracy": per_query_block,
            "min_query_block_accuracy": min(per_query_block),
        }

    evaluation_initial = evaluate_unseen()
    model_parameter_ids = {id(parameter) for parameter in model.parameters()}
    writer_parameters = [
        parameter for parameter in writer.parameters()
        if id(parameter) not in model_parameter_ids
    ]
    reader_parameters = [
        parameter for parameter in reader.parameters()
        if id(parameter) not in model_parameter_ids
    ]
    optimizer = torch.optim.SGD([
        {"params": model.parameters(), "lr": args.backbone_lr},
        {"params": writer_parameters, "lr": args.writer_lr or args.adapter_lr},
        {"params": reader_parameters, "lr": args.reader_lr or args.adapter_lr},
    ])
    history = []
    for step in range(args.steps):
        if args.resample:
            tasks = make_tasks(3000 + step * args.batch_size)
            prompts = torch.stack([codec.encode_prompt(task) for task in tasks]).to(device)
            packets = torch.stack([
                codec.encode_value_block(task, 0, offset=packet_offset(index + step))
                for index, task in enumerate(tasks)
            ]).to(device)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                teacher_hidden = packet_forward(model, reader, prompts, packets, macro=False)[:, -1].float()
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            hidden = packet_forward(model, reader, prompts, packets, macro=True)
            logits = writer(hidden[:, prompts.shape[1] - 1])
        read_loss = reader_distillation_loss(hidden[:, -1].float(), teacher_hidden)
        write_loss = slot_cross_entropy(logits.float(), packets, pad_id=codec.pad_id)
        query_write_losses = [
            slot_cross_entropy(
                logits[query::args.query_count].float(),
                packets[query::args.query_count],
                pad_id=codec.pad_id,
            )
            for query in range(args.query_count)
        ]
        worst_query_write = torch.stack(query_write_losses).max()
        if args.query_loss_weights:
            query_weights = [float(value) for value in args.query_loss_weights.split(",")]
            if len(query_weights) != args.query_count or any(value <= 0 for value in query_weights):
                raise ValueError("query loss weights must be positive and match query_count")
            weighted_write = sum(
                weight * loss for weight, loss in zip(query_weights, query_write_losses)
            ) / sum(query_weights)
        else:
            weighted_write = write_loss
        value_logits = logits.float()[..., codec.value_base:codec.value_base + codec.modulus]
        predicted_distribution = torch.softmax(value_logits, dim=-1).mean(dim=0)
        target_distribution = torch.nn.functional.one_hot(
            packets - codec.value_base,
            num_classes=codec.modulus,
        ).float().mean(dim=0)
        distribution_loss = -(
            target_distribution * torch.log(predicted_distribution + 1e-8)
        ).sum(dim=-1).mean()
        loss = (
            args.read_weight * read_loss
            + weighted_write
            + args.query_risk_weight * worst_query_write
            + args.distribution_weight * distribution_loss
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            token_accuracy = (logits.argmax(dim=-1) == packets).float().mean().item()
        history.append({
            "step": step,
            "loss": loss.item(),
            "read_loss": read_loss.item(),
            "write_loss": write_loss.item(),
            "query_write_losses": [value.item() for value in query_write_losses],
            "worst_query_write_loss": worst_query_write.item(),
            "distribution_loss": distribution_loss.item(),
            "token_accuracy": token_accuracy,
        })
    evaluation_final = evaluate_unseen()
    result = {
        "model": args.model,
        "steps": args.steps,
        "seed": args.seed,
        "query_count": args.query_count,
        "query_risk_weight": args.query_risk_weight,
        "query_loss_weights": args.query_loss_weights,
        "distribution_weight": args.distribution_weight,
        "resample": args.resample,
        "shared_query_tasks": args.shared_query_tasks,
        "nonzero_offset": args.nonzero_offset,
        "query_stride": args.query_stride,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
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
    if args.checkpoint:
        checkpoint = Path(args.checkpoint)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        model.to(torch.bfloat16)
        model.save_pretrained(checkpoint, safe_serialization=True)
        writer_state = {
            name: value.detach().cpu()
            for name, value in writer.state_dict().items()
            if not name.startswith("lm_head.")
        }
        reader_state = {
            name: value.detach().cpu()
            for name, value in reader.state_dict().items()
            if not name.startswith("token_embedding.")
        }
        torch.save({
            "writer": writer_state,
            "reader": reader_state,
            "original_vocab_size": resized.original_vocab_size,
            "slots": slots,
            "query_count": args.query_count,
            "query_stride": args.query_stride,
            "seed": args.seed,
            "nonzero_offset": args.nonzero_offset,
        }, checkpoint / "adapters.pt")


if __name__ == "__main__":
    main()
