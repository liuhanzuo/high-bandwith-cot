"""Cold-start v3, writer stage: independent-slot block writer on a frozen expanded teacher.

Pipeline
1. Load Qwen3-8B (BF16) and merge the teacher LoRA from ``qwen8b_text_teacher_sft.py``.
2. Cache the post-norm hidden state at the last prompt token (end of the block header) for
   configuration-split train / dev / sealed tasks (``neural/text_dag.py``).
3. Train writers on cached features with the two-mode CE (0.6/0.4), per-group gradient
   clipping and AdamW; select the learning rate on ``dev`` only.
4. Save each writer, reload it from disk into a fresh module, and audit both sealed families.

Writer-stage gate (split from the delayed-query gate, which needs a trained reader):
mean exact Z >= 0.20, >= 90% of inputs with both reference modes >= 0.15 conditional mass,
mean effective successful modes >= 1.5, mean slot entropy >= 0.4, >= 2 successful sampled
parent draws, zero train/audit configuration overlap -- for every seed and both families.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from neural import (
    BlockWriter,
    CalibratedSlotWriter,
    build_coldstart_batch,
    consistent_legal_block_log_probs,
    legal_block_statistics,
    sample_consistent_blocks,
    success_coverage_loss,
    two_mode_slot_cross_entropy,
)
from neural.text_dag import TextDagCodec, layer0_config, make_split_tasks

GATE = {
    "exact_Z_mean": 0.20,
    "reference_mode_coverage": 0.90,
    "effective_mode_count_mean": 1.5,
    "mean_slot_entropy": 0.4,
    "successful_parent_draws": 2,
}


@torch.no_grad()
def cache_features(model, codec, tasks, device, batch_size=256):
    features = []
    for start in range(0, len(tasks), batch_size):
        prompts = torch.stack([codec.encode_prompt(t) for t in tasks[start:start + batch_size]]).to(device)
        hidden = model.model(input_ids=prompts, use_cache=False).last_hidden_state[:, -1]
        features.append(hidden.float())
    batch = build_coldstart_batch(codec, tasks, device)
    return torch.cat(features), batch


def make_writer(kind, model, codec, rank, device):
    head = model.get_output_embeddings()
    if kind == "calibrated":
        return CalibratedSlotWriter(
            head, 3, model.config.hidden_size, rank=rank,
            value_slice=(codec.value_base, codec.value_base + codec.modulus),
        ).to(device)
    if kind == "v2":
        return BlockWriter(head, 3, model.config.hidden_size).to(device)
    raise ValueError(kind)


def run(writer, hidden):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=hidden.is_cuda):
        return writer(hidden).float()


def own_parameters(writer):
    return [p for n, p in writer.named_parameters() if not n.startswith("lm_head.") and p.requires_grad]


def subset(batch, index):
    return {
        "first": batch.first_packets[index],
        "second": batch.second_packets[index],
        "states": batch.expected_states[index],
    }


@torch.no_grad()
def evaluate(writer, features, batch, codec, draws, generator):
    logits = run(writer, features)
    legal = legal_block_statistics(consistent_legal_block_log_probs(
        logits, batch.expected_states, codec.value_base, codec.modulus))
    sampled = sample_consistent_blocks(
        logits, batch.expected_states, codec.value_base, codec.modulus, draws=draws, generator=generator)
    offsets = torch.stack([
        batch.first_packets[:, 0] - codec.value_base,
        batch.second_packets[:, 0] - codec.value_base,
    ], dim=1)
    reference = torch.gather(legal["conditional_mode_probabilities"], 1, offsets)
    values = logits[..., codec.value_base:codec.value_base + codec.modulus].float().softmax(-1)
    entropy = -(values * values.clamp_min(1e-12).log()).sum(-1)
    ce = two_mode_slot_cross_entropy(
        logits, batch.first_packets, batch.second_packets, codec.value_base, codec.modulus).item()
    slot_greedy = (values.argmax(-1) + codec.value_base == batch.first_packets).float().mean(0)
    return {
        "two_mode_ce": ce,
        "exact_Z_mean": legal["success_probability"].mean().item(),
        "exact_Z_min": legal["success_probability"].min().item(),
        "sampled_Z_mean": sampled["success_probability"].mean().item(),
        "successful_parent_draws": int(sampled["success"].sum().item()),
        "reference_mode_coverage": (reference >= 0.15).all(-1).float().mean().item(),
        "reference_mode_probabilities_mean": reference.mean(0).tolist(),
        "effective_mode_count_mean": legal["effective_mode_count"].mean().item(),
        "mean_slot_entropy": entropy.mean().item(),
        "per_slot_greedy_mode1_accuracy": slot_greedy.tolist(),
        "draws": draws,
    }


def gate_report(metrics):
    checks = {
        "exact_Z_mean": metrics["exact_Z_mean"] >= GATE["exact_Z_mean"],
        "reference_mode_coverage": metrics["reference_mode_coverage"] >= GATE["reference_mode_coverage"],
        "effective_mode_count_mean": metrics["effective_mode_count_mean"] >= GATE["effective_mode_count_mean"],
        "mean_slot_entropy": metrics["mean_slot_entropy"] >= GATE["mean_slot_entropy"],
        "successful_parent_draws": metrics["successful_parent_draws"] >= GATE["successful_parent_draws"],
    }
    return {"checks": checks, "passed": all(checks.values())}


def train_writer(args, kind, lr, seed, model, codec, data, device, log):
    torch.manual_seed(seed)
    writer = make_writer(kind, model, codec, args.rank, device)
    train_h, train_b = data["train"]
    if kind == "calibrated":
        writer.calibrate(train_h)
    params = own_parameters(writer)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    warmup = max(10, args.steps // 20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))),
    )
    order = torch.Generator(device="cpu").manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    curve = [{"step": -1, **evaluate(writer, *data["dev"], codec, args.draws, generator)}]
    n = train_h.shape[0]
    permutation = torch.randperm(n, generator=order)
    cursor = 0
    for step in range(args.steps):
        if cursor + args.batch_size > n:
            permutation = torch.randperm(n, generator=order)
            cursor = 0
        index = permutation[cursor:cursor + args.batch_size].to(device)
        cursor += args.batch_size
        part = subset(train_b, index)
        logits = run(writer, train_h[index])
        loss = two_mode_slot_cross_entropy(logits, part["first"], part["second"], codec.value_base, codec.modulus)
        if args.coverage_weight or args.mode_weight:
            offsets = torch.stack([
                part["first"][:, 0] - codec.value_base,
                part["second"][:, 0] - codec.value_base,
            ], dim=1)
            coverage = success_coverage_loss(logits, part["states"], offsets, codec.value_base, codec.modulus)
            loss = loss + args.coverage_weight * coverage.success_floor + args.mode_weight * coverage.mode_floor
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            curve.append({"step": step, "train_loss": loss.item(),
                          **evaluate(writer, *data["dev"], codec, args.draws, generator)})
    log({"kind": kind, "lr": lr, "seed": seed, "final_dev": curve[-1]})
    return writer, curve


def writer_payload(writer, kind, args, lr, seed):
    state = {k: v.detach().cpu() for k, v in writer.state_dict().items() if not k.startswith("lm_head.")}
    return {"format_version": 3, "kind": kind, "rank": args.rank, "lr": lr, "seed": seed, "state": state,
            "teacher_adapter": args.teacher_adapter, "model": args.model}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3-8B")
    parser.add_argument("--teacher-adapter")
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--train-count", type=int, default=16384)
    parser.add_argument("--dev-count", type=int, default=256)
    parser.add_argument("--sealed-count", type=int, default=512)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--lrs", type=float, nargs="+", default=[3e-4, 1e-3, 3e-3])
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--coverage-weight", type=float, default=0.0)
    parser.add_argument("--mode-weight", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--v2-ablation-lr", type=float, default=1e-5)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device(args.device)
    report = {"args": vars(args), "gate": GATE}

    def log(entry):
        print(json.dumps(entry), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    codec = TextDagCodec(tokenizer)
    model = Qwen3ForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    if args.teacher_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.teacher_adapter).merge_and_unload().eval()
    for p in model.parameters():
        p.requires_grad = False

    splits = {
        "train": make_split_tasks("train", 100000, args.train_count),
        "dev": make_split_tasks("dev", 4000, args.dev_count),
        "sealed9000": make_split_tasks("sealed", 9000, args.sealed_count),
        "sealed19000": make_split_tasks("sealed", 19000, args.sealed_count),
    }
    train_configs = {layer0_config(t) for t in splits["train"]}
    report["config_overlap_with_train"] = {
        name: len({layer0_config(t) for t in tasks} & train_configs) for name, tasks in splits.items() if name != "train"
    }
    report["distinct_train_configs"] = len(train_configs)
    data = {name: cache_features(model, codec, tasks, device) for name, tasks in splits.items()}
    h = data["train"][0]
    report["writer_input_geometry"] = {
        "mean_norm_h": h.norm(dim=-1).mean().item(),
        "norm_of_mean_h": h.mean(0).norm().item(),
        "between_prompt_variance_fraction": ((h - h.mean(0)).pow(2).sum(-1).mean() / h.pow(2).sum(-1).mean()).item(),
    }
    log({"geometry": report["writer_input_geometry"], "overlap": report["config_overlap_with_train"]})
    generator = torch.Generator(device=device).manual_seed(0)
    initial = make_writer("calibrated", model, codec, args.rank, device)
    initial.calibrate(h)
    report["initial_teacher_head_dev"] = evaluate(initial, *data["dev"], codec, args.draws, generator)
    log({"initial_teacher_head_dev": report["initial_teacher_head_dev"]})
    del initial

    # Learning-rate selection on dev only (first seed).
    sweep = {}
    for lr in args.lrs:
        _, curve = train_writer(args, "calibrated", lr, args.seeds[0], model, codec, data, device, log)
        sweep[str(lr)] = curve
    best_lr = max(args.lrs, key=lambda lr: sweep[str(lr)][-1]["exact_Z_mean"])
    report["lr_sweep_dev_curves"] = sweep
    report["selected_lr"] = best_lr
    log({"selected_lr_on_dev": best_lr})

    # v2-style writer ablation on identical features (identity full-rank projection, raw h).
    _, ablation_curve = train_writer(args, "v2", args.v2_ablation_lr, args.seeds[0], model, codec, data, device, log)
    report["v2_writer_ablation_dev_curve"] = ablation_curve

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    audits = {}
    for seed in args.seeds:
        writer, curve = train_writer(args, "calibrated", best_lr, seed, model, codec, data, device, log)
        path = checkpoint_dir / f"writer-seed{seed}.pt"
        torch.save(writer_payload(writer, "calibrated", args, best_lr, seed), path)
        del writer
        payload = torch.load(path, map_location=device)
        reloaded = make_writer("calibrated", model, codec, payload["rank"], device)
        missing, unexpected = reloaded.load_state_dict(payload["state"], strict=False)
        if unexpected or any(not k.startswith("lm_head.") for k in missing):
            raise RuntimeError(f"writer reload mismatch: {missing} {unexpected}")
        seed_audit = {"dev_curve": curve, "checkpoint": str(path)}
        audit_generator = torch.Generator(device=device).manual_seed(seed + 77)
        for family in ("sealed9000", "sealed19000"):
            metrics = evaluate(reloaded, *data[family], codec, args.draws, audit_generator)
            seed_audit[family] = {"metrics": metrics, **gate_report(metrics)}
            log({"seed": seed, "family": family, "metrics": metrics, **gate_report(metrics)})
        audits[str(seed)] = seed_audit
        del reloaded
    report["sealed_audits"] = audits
    report["writer_stage_gate_passed"] = all(
        audits[str(seed)][family]["passed"] for seed in args.seeds for family in ("sealed9000", "sealed19000")
    ) and all(v == 0 for v in report["config_overlap_with_train"].values())
    report["elapsed_seconds"] = time.monotonic() - started
    log({"writer_stage_gate_passed": report["writer_stage_gate_passed"]})
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
