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
    build_coldstart_batch,
    consistent_legal_block_log_probs,
    functional_response_distillation_loss,
    legal_block_statistics,
    reader_distillation_loss,
    resize_qwen_for_dag,
    success_coverage_loss,
    two_mode_slot_cross_entropy,
)
from pilot.dag_tasks import generate_dag_task
from scripts.coldstart_evaluation import evaluate_coldstart
from scripts.qwen8b_full_sft import packet_forward


def make_tasks(base: int, count: int):
    return [
        generate_dag_task(width=2, depth=2, modulus=5, seed=base + index)
        for index in range(count)
    ]


def adapter_state(module, shared_prefix: str) -> dict:
    return {
        name: value.detach().cpu()
        for name, value in module.state_dict().items()
        if not name.startswith(shared_prefix)
    }


def save_checkpoint(path, model, writer, reader, resized, metadata):
    checkpoint = Path(path)
    checkpoint.mkdir(parents=True, exist_ok=True)
    adapters = {
        "format_version": 2,
        "writer": adapter_state(writer, "lm_head."),
        "reader": adapter_state(reader, "token_embedding."),
        "original_vocab_size": resized.original_vocab_size,
        "slots": writer.slots,
        **metadata,
    }
    torch.save(adapters, checkpoint / "adapters.pt")
    model.to(torch.bfloat16)
    model.save_pretrained(checkpoint, safe_serialization=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3-8B")
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--reader-objective", choices=("hidden", "functional"), required=True)
    parser.add_argument("--backbone-lr", type=float, default=1e-6)
    parser.add_argument("--writer-lr", type=float, default=3e-4)
    parser.add_argument("--reader-lr", type=float, default=1e-3)
    parser.add_argument("--optimizer", choices=("adamw", "sgd"), default="adamw")
    parser.add_argument("--read-weight", type=float)
    parser.add_argument("--teacher-weight", type=float, default=0.1)
    parser.add_argument("--coverage-weight", type=float, default=1.0)
    parser.add_argument("--mode-weight", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-draws", type=int, default=64)
    parser.add_argument("--readback-draws", type=int, default=4)
    parser.add_argument("--train-seed-base", type=int, default=100000)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--writer-only", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.eval_every < 1:
        raise ValueError("steps, batch size, and evaluation interval must be positive")
    train_seeds = set(range(args.train_seed_base, args.train_seed_base + args.steps * args.batch_size))
    evaluation_seeds = set(range(4000, 4000 + args.eval_batch_size))
    if train_seeds & evaluation_seeds:
        raise ValueError("training and development task seeds overlap")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    model = Qwen3ForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="sdpa",
    ).to(device)
    if device.type == "cuda":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    if args.freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False
    reference = make_tasks(args.train_seed_base, 1)[0]
    resized = resize_qwen_for_dag(model, reference)
    codec = resized.codec
    writer = BlockWriter(
        model.get_output_embeddings(),
        reference.width + 1,
        model.config.hidden_size,
        extra_tokens=resized.new_vocab_size - resized.original_vocab_size,
    ).to(device)
    reader = DiscretePacketReader(
        model.get_input_embeddings(),
        reference.width + 1,
        model.config.hidden_size,
    ).to(device)
    if args.writer_only:
        for parameter in reader.parameters():
            parameter.requires_grad = False
    development = build_coldstart_batch(
        codec,
        make_tasks(4000, args.eval_batch_size),
        device,
    )
    generator = torch.Generator(device=device).manual_seed(args.seed + 10000)
    evaluation_history = [{
        "step": -1,
        **evaluate_coldstart(
            model,
            writer,
            reader,
            codec,
            development,
            draws=args.eval_draws,
            readback_draws=args.readback_draws,
            generator=generator,
        ),
    }]
    model_parameter_ids = {id(parameter) for parameter in model.parameters()}
    writer_parameters = [
        parameter for parameter in writer.parameters()
        if id(parameter) not in model_parameter_ids and parameter.requires_grad
    ]
    reader_parameters = [
        parameter for parameter in reader.parameters()
        if id(parameter) not in model_parameter_ids and parameter.requires_grad
    ]
    groups = [
        {"params": [parameter for parameter in model.parameters() if parameter.requires_grad], "lr": args.backbone_lr},
        {"params": writer_parameters, "lr": args.writer_lr},
        {"params": reader_parameters, "lr": args.reader_lr},
    ]
    groups = [group for group in groups if group["params"]]
    optimizer_class = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.SGD
    optimizer_options = {"weight_decay": 0.01} if args.optimizer == "adamw" else {}
    optimizer = optimizer_class(groups, **optimizer_options)
    warmup_steps = max(5, int(0.05 * args.steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, (step + 1) / warmup_steps),
    )
    read_weight = args.read_weight
    if read_weight is None:
        read_weight = 20.0 if args.reader_objective == "hidden" else 1.0
    history = []
    for step in range(args.steps):
        batch = build_coldstart_batch(
            codec,
            make_tasks(args.train_seed_base + step * args.batch_size, args.batch_size),
            device,
        )
        prompts = batch.repeat_for_queries(batch.prompts)
        packets = batch.repeat_for_queries(batch.first_packets)
        optimizer.zero_grad()
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            student = packet_forward(
                model,
                reader,
                prompts,
                packets,
                macro=True,
                queries=batch.queries,
                query_padding_id=codec.pad_id,
            )
            logits = writer(student[:, batch.prompts.shape[1] - 1])
            student_response_logits = model.get_output_embeddings()(student[:, -1])
        with torch.no_grad(), torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            teacher = packet_forward(
                model,
                reader,
                prompts,
                packets,
                macro=False,
                queries=batch.queries,
                query_padding_id=codec.pad_id,
            )
            teacher_response_logits = model.get_output_embeddings()(teacher[:, -1])
        read_loss = reader_distillation_loss(
            student[:, batch.prompts.shape[1]].float(),
            teacher[:, batch.prompts.shape[1] + packets.shape[1] - 1].float(),
        )
        response = functional_response_distillation_loss(
            student_response_logits,
            teacher_response_logits,
            batch.answers,
            codec.value_base,
            codec.modulus,
            teacher_weight=args.teacher_weight,
        )
        write_loss = two_mode_slot_cross_entropy(
            logits.float(),
            batch.repeat_for_queries(batch.first_packets),
            batch.repeat_for_queries(batch.second_packets),
            codec.value_base,
            codec.modulus,
        )
        reader_loss = read_loss if args.reader_objective == "hidden" else response.loss
        reference_offsets = torch.stack([
            batch.first_packets[:, 0] - codec.value_base,
            batch.second_packets[:, 0] - codec.value_base,
        ], dim=1)
        coverage = success_coverage_loss(
            logits[::batch.query_count],
            batch.expected_states,
            reference_offsets,
            codec.value_base,
            codec.modulus,
        )
        loss = (
            write_loss
            + args.coverage_weight * coverage.success_floor
            + args.mode_weight * coverage.mode_floor
        )
        if not args.writer_only:
            loss = loss + read_weight * reader_loss
        loss.backward()
        trainable = [parameter for group in groups for parameter in group["params"]]
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            legal = legal_block_statistics(consistent_legal_block_log_probs(
                logits[::batch.query_count],
                batch.expected_states,
                codec.value_base,
                codec.modulus,
            ))
        history.append({
            "step": step,
            "loss": loss.item(),
            "read_loss": read_loss.item(),
            "reader_objective_loss": reader_loss.item(),
            "write_loss": write_loss.item(),
            "answer_cross_entropy": response.answer_cross_entropy.item(),
            "teacher_kl": response.teacher_kl.item(),
            "success_floor_loss": coverage.success_floor.item(),
            "mode_floor_loss": coverage.mode_floor.item(),
            "exact_Z_mean": legal["success_probability"].mean().item(),
            "effective_mode_count_mean": legal["effective_mode_count"].mean().item(),
        })
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            evaluation_history.append({
                "step": step,
                **evaluate_coldstart(
                    model,
                    writer,
                    reader,
                    codec,
                    development,
                    draws=args.eval_draws,
                    readback_draws=args.readback_draws,
                    generator=generator,
                ),
            })
        print(json.dumps({"run": args.output, **history[-1]}), flush=True)
    metadata = {
        "seed": args.seed,
        "reader_objective": args.reader_objective,
        "writer_only": args.writer_only,
        "query_count": development.query_count,
        "train_seed_base": args.train_seed_base,
        "training_seed_end": args.train_seed_base + args.steps * args.batch_size,
        "development_seed_base": 4000,
        "audit_seed_bases": [9000, 19000],
    }
    save_checkpoint(args.checkpoint, model, writer, reader, resized, metadata)
    result = {
        "model": args.model,
        "checkpoint": args.checkpoint,
        "format_version": 2,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "seed": args.seed,
        "reader_objective": args.reader_objective,
        "read_weight": read_weight,
        "teacher_weight": args.teacher_weight,
        "coverage_weight": args.coverage_weight,
        "mode_weight": args.mode_weight,
        "backbone_lr": args.backbone_lr,
        "writer_lr": args.writer_lr,
        "reader_lr": args.reader_lr,
        "optimizer": args.optimizer,
        "freeze_backbone": args.freeze_backbone,
        "writer_only": args.writer_only,
        "train_seed_base": args.train_seed_base,
        "development_seed_base": 4000,
        "train_eval_overlap_count": len(train_seeds & evaluation_seeds),
        "initial": history[0],
        "final": history[-1],
        "history": history,
        "evaluation_history": evaluation_history,
        "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0,
        "elapsed_seconds": time.monotonic() - started,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"completed": args.output, "final_evaluation": evaluation_history[-1]}, indent=2))


if __name__ == "__main__":
    main()
