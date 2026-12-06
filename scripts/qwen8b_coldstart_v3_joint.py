"""Cold-start v3, joint stage: backbone LoRA + independent-slot writer.

Starts from the frozen-teacher writer checkpoints of ``qwen8b_coldstart_v3_writer.py`` and
the merged read+write teacher, adds a fresh backbone LoRA and trains it jointly with the
writer (two-mode CE + optional coverage floors). Each parameter group is clipped separately.
The student backbone's delayed-query accuracy on dev is tracked as a guard, because the
reader stage needs it.

The final audit reloads everything from disk (base BF16 -> merge teacher -> load student
LoRA -> load writer) before computing sealed features, then applies the writer-stage gate.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer, Qwen3ForCausalLM

from neural import build_coldstart_batch, success_coverage_loss, two_mode_slot_cross_entropy
from neural.text_dag import TextDagCodec, layer0_config, make_split_tasks
from scripts.qwen8b_coldstart_v3_writer import cache_features, evaluate, gate_report, make_writer, run
from scripts.qwen8b_text_teacher import score

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_teacher(model_path, teacher_adapter, device):
    model = Qwen3ForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    return PeftModel.from_pretrained(model, teacher_adapter).merge_and_unload()


def load_writer(path, model, codec, device):
    payload = torch.load(path, map_location=device)
    writer = make_writer(payload["kind"], model, codec, payload["rank"], device)
    missing, unexpected = writer.load_state_dict(payload["state"], strict=False)
    if unexpected or any(not k.startswith("lm_head.") for k in missing):
        raise RuntimeError(f"writer reload mismatch: {missing} {unexpected}")
    return writer, payload


def query_guard(model, codec, tasks, device):
    model.eval()
    result = {mode: score(model, codec, tasks, [], mode, 128, device)["per_query_accuracy"]
              for mode in ("no_block", "block_mode1")}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3-8B")
    parser.add_argument("--teacher-adapter", required=True)
    parser.add_argument("--writer-dir", required=True, help="directory with writer-seed{seed}.pt from the frozen stage")
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-count", type=int, default=16384)
    parser.add_argument("--dev-count", type=int, default=256)
    parser.add_argument("--sealed-count", type=int, default=512)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--writer-lr", type=float, default=1e-3)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--coverage-weight", type=float, default=1.0)
    parser.add_argument("--mode-weight", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    codec = TextDagCodec(tokenizer)
    train_tasks = make_split_tasks("train", 100000, args.train_count)
    dev_tasks = make_split_tasks("dev", 4000, args.dev_count)
    sealed = {f"sealed{b}": make_split_tasks("sealed", b, args.sealed_count) for b in (9000, 19000)}
    train_configs = {layer0_config(t) for t in train_tasks}
    overlap = {name: len({layer0_config(t) for t in tasks} & train_configs)
               for name, tasks in [("dev", dev_tasks), *sealed.items()]}
    report = {"args": vars(args), "config_overlap_with_train": overlap, "seeds": {}}
    print(json.dumps({"overlap": overlap}), flush=True)
    checkpoint_root = Path(args.checkpoint_dir)

    for seed in args.seeds:
        torch.manual_seed(seed)
        teacher = load_teacher(args.model, args.teacher_adapter, device)
        teacher.config.use_cache = False
        teacher.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        teacher.enable_input_require_grads()
        writer, payload = load_writer(Path(args.writer_dir) / f"writer-seed{seed}.pt", teacher, codec, device)
        student = get_peft_model(teacher, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
                                                     target_modules=TARGETS))
        base = student.get_base_model()
        backbone_params = [p for p in student.parameters() if p.requires_grad]
        writer_params = [p for n, p in writer.named_parameters() if not n.startswith("lm_head.") and p.requires_grad]
        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": args.backbone_lr},
            {"params": writer_params, "lr": args.writer_lr},
        ], weight_decay=0.0)
        warmup = max(10, args.steps // 20)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))),
        )
        order = torch.Generator(device="cpu").manual_seed(seed)
        generator = torch.Generator(device=device).manual_seed(seed + 1)
        curve = []

        def dev_eval(step):
            student.eval()
            features, batch = cache_features(base, codec, dev_tasks, device)
            entry = {"step": step, **evaluate(writer, features, batch, codec, args.draws, generator),
                     "query_guard": query_guard(student, codec, dev_tasks, device)}
            student.train()
            curve.append(entry)
            print(json.dumps({"seed": seed, "dev": entry}), flush=True)

        dev_eval(-1)
        student.train()
        for step in range(args.steps):
            index = torch.randint(len(train_tasks), (args.batch_size,), generator=order).tolist()
            batch = build_coldstart_batch(codec, [train_tasks[i] for i in index], device)
            hidden = base.model(input_ids=batch.prompts, use_cache=False).last_hidden_state[:, -1]
            logits = run(writer, hidden)
            loss = two_mode_slot_cross_entropy(
                logits, batch.first_packets, batch.second_packets, codec.value_base, codec.modulus)
            if args.coverage_weight or args.mode_weight:
                offsets = torch.stack([batch.first_packets[:, 0] - codec.value_base,
                                       batch.second_packets[:, 0] - codec.value_base], dim=1)
                coverage = success_coverage_loss(logits, batch.expected_states, offsets, codec.value_base, codec.modulus)
                loss = loss + args.coverage_weight * coverage.success_floor + args.mode_weight * coverage.mode_floor
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            backbone_norm = torch.nn.utils.clip_grad_norm_(backbone_params, 1.0).item()
            writer_norm = torch.nn.utils.clip_grad_norm_(writer_params, 1.0).item()
            optimizer.step()
            scheduler.step()
            if step % 50 == 0:
                print(json.dumps({"seed": seed, "step": step, "loss": loss.item(),
                                  "backbone_grad_norm": backbone_norm, "writer_grad_norm": writer_norm}), flush=True)
            if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
                dev_eval(step)

        seed_dir = checkpoint_root / f"seed{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        student.save_pretrained(seed_dir / "student-lora")
        state = {k: v.detach().cpu() for k, v in writer.state_dict().items() if not k.startswith("lm_head.")}
        torch.save({**payload, "state": state, "stage": "joint", "student_lora": str(seed_dir / "student-lora")},
                   seed_dir / "writer.pt")
        del student, teacher, base, writer, optimizer
        torch.cuda.empty_cache()

        # Reload from disk for the sealed audit.
        reloaded = load_teacher(args.model, args.teacher_adapter, device)
        reloaded = PeftModel.from_pretrained(reloaded, seed_dir / "student-lora").merge_and_unload().eval()
        writer, _ = load_writer(seed_dir / "writer.pt", reloaded, codec, device)
        audit_generator = torch.Generator(device=device).manual_seed(seed + 77)
        seed_report = {"dev_curve": curve, "checkpoint": str(seed_dir)}
        for family, tasks in sealed.items():
            features, batch = cache_features(reloaded, codec, tasks, device)
            metrics = evaluate(writer, features, batch, codec, args.draws, audit_generator)
            seed_report[family] = {"metrics": metrics, **gate_report(metrics),
                                   "query_guard": query_guard(reloaded, codec, tasks, device)}
            print(json.dumps({"seed": seed, "family": family, **seed_report[family]}), flush=True)
        report["seeds"][str(seed)] = seed_report
        del reloaded, writer
        torch.cuda.empty_cache()

    report["writer_stage_gate_passed"] = all(
        report["seeds"][str(s)][f]["passed"] for s in args.seeds for f in sealed
    ) and all(v == 0 for v in overlap.values())
    report["peak_cuda_gib"] = torch.cuda.max_memory_allocated() / 2**30
    report["elapsed_seconds"] = time.monotonic() - started
    print(json.dumps({"writer_stage_gate_passed": report["writer_stage_gate_passed"]}), flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
