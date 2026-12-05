"""Outcome-reward RL (GRPO-style, on-policy) for K-slot block CoT on GSM8K.

Starts from an SFT run of ``gsm8k_block_train.py`` (``--init-dir`` with ``lora/`` and
``adapters.pt``) and trains the backbone LoRA, block writer and block reader with

    loss = - sum_{rollouts i, emitted slots s} A_i log pi(b_{i,s} | ...) / (#emitted slots)

where A_i = r_i - mean(r over the G rollouts of the same question) and r = 1 for a correct final
answer. Rollouts are sampled with the same block decoder used at evaluation (temperature T), and
log-probabilities are recomputed by teacher forcing on the emitted blocks (one update per batch,
so the importance ratio is 1). Groups whose rollouts all agree contribute no gradient and are
skipped.

Model selection uses a 500-question dev split held out from GSM8K train (never test); GSM8K test
is evaluated once at the end for the final and the best-dev parameters.
"""
import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoTokenizer

from neural.block_interface import CalibratedSlotWriter
from neural.model_loading import LORA_TARGETS, load_causal_lm
from neural.text_blocks import (
    IGNORE,
    ResidualBlockReader,
    SerialSlotWriter,
    build_reader,
    block_generate,
    rollout_batch,
    teacher_forced_hidden,
    writer_logits,
)
from scripts.gsm8k_block_train import encode, evaluate
from scripts.gsm8k_generate import INSTRUCTIONS, extract_answer, normalize
from scripts.wandb_live import Live

SHARED = ("lm_head.", "embedding.")


def split_train(rows, dev_size):
    ranked = sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    return ranked[dev_size:], ranked[:dev_size]


def build_modules(args, device):
    model = load_causal_lm(args.model, device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    student = PeftModel.from_pretrained(model, Path(args.init_dir) / "lora", is_trainable=True)
    backbone = student.get_base_model()
    adapters = torch.load(Path(args.init_dir) / "adapters.pt", map_location=device)
    if adapters["k"] != args.k:
        raise ValueError(f"checkpoint K={adapters['k']} but --k {args.k}")
    kind = adapters.get("writer_kind", "independent")
    hidden_size = backbone.config.hidden_size
    if kind == "mtp":
        from neural.mtp import MTPBlockWriter, MTPHead
        writer = MTPBlockWriter(MTPHead.from_checkpoint(args.model, backbone, device=device, dtype=torch.float32),
                                slots=args.k)
    elif kind == "serial":
        serial_rank = adapters["writer"]["source"].shape[-1]
        rank = adapters["writer"]["down"].shape[-1]
        writer = SerialSlotWriter(backbone.get_output_embeddings(), backbone.get_input_embeddings(), args.k,
                                  hidden_size, rank=rank, serial_rank=serial_rank).to(device)
    else:
        rank = adapters["writer"]["down"].shape[-1]
        writer = CalibratedSlotWriter(backbone.get_output_embeddings(), args.k, hidden_size, rank=rank).to(device)
    reader_kind = adapters.get("reader_kind", "residual")
    reader_rank = adapters["reader"]["down"].shape[-1] if reader_kind == "residual" else 0
    reader = build_reader(reader_kind, backbone.get_input_embeddings(), args.k, hidden_size, rank=reader_rank).to(device)
    for module, state in ((writer, adapters["writer"]), (reader, adapters["reader"])):
        missing, unexpected = module.load_state_dict(state, strict=False)
        if unexpected or any(not name.startswith(SHARED) for name in missing):
            raise RuntimeError(f"adapter reload mismatch: missing={missing} unexpected={unexpected}")
    return student, backbone, writer, reader, kind, adapters.get("format", "standard")


def slot_microbatches(lengths, k, budget):
    """Group sequence indices (sorted by block count) so that B * Mmax * K <= budget."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    groups, current = [], []
    for i in order:
        mmax = max([lengths[j] for j in current] + [lengths[i]])
        if current and (len(current) + 1) * mmax * k > budget:
            groups.append(current)
            current = []
        current.append(i)
    if current:
        groups.append(current)
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3-8B")
    parser.add_argument("--init-dir", required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--train", default="/jfs/liuhanzuo/datasets/gsm8k/train.jsonl")
    parser.add_argument("--test", default="/jfs/liuhanzuo/datasets/gsm8k/test.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--prompts-per-step", type=int, default=64)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--lora-lr", type=float, default=2e-5)
    parser.add_argument("--adapter-lr", type=float, default=1e-4)
    parser.add_argument("--mtp-lr", type=float, default=1e-5)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--eval-max-new-tokens", type=int, default=512)
    parser.add_argument("--dev-size", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--rollout-batch", type=int, default=512)
    parser.add_argument("--slot-budget", type=int, default=4096)
    parser.add_argument("--test-limit", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test-before", action="store_true", help="also evaluate GSM8K test before RL")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-name")
    args = parser.parse_args()
    started = time.monotonic()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def log(entry):
        print(json.dumps(entry), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    eos_id, pad_id = tokenizer.eos_token_id, tokenizer.pad_token_id
    student, backbone, writer, reader, kind, fmt = build_modules(args, device)
    instruction = INSTRUCTIONS[fmt]
    train_rows = [json.loads(line) for line in open(args.train)]
    pool, dev_rows = split_train(train_rows, args.dev_size)
    test_rows = [json.loads(line) for line in open(args.test)]
    if args.test_limit:
        test_rows = test_rows[:args.test_limit]
    report = {"args": vars(args), "writer_kind": kind, "format": fmt, "pool": len(pool), "dev": len(dev_rows)}
    log({"writer_kind": kind, "format": fmt, "pool": len(pool), "dev": len(dev_rows)})
    tag = "" if Path(args.model).name == "Qwen3-8B" else f"{Path(args.model).name}-"
    live = Live(args.wandb_project, args.wandb_name or f"gsm8k-rl-{tag}{fmt}-{kind}-k{args.k}", "gsm8k-rl",
                {**vars(args), "writer": kind, "format": fmt, "model_name": Path(args.model).name}, "rl")

    lora_params = [p for p in student.parameters() if p.requires_grad]
    writer_params = [p for n, p in writer.named_parameters() if not n.startswith(SHARED)]
    reader_params = [p for n, p in reader.named_parameters() if not n.startswith(SHARED)]
    adapter_params = writer_params + reader_params
    optimizer = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lora_lr},
        {"params": reader_params, "lr": args.adapter_lr},
        {"params": writer_params, "lr": args.mtp_lr if kind == "mtp" else args.adapter_lr},
    ], weight_decay=0.0)
    warmup = 10
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup))
    trainable = {f"lora::{n}": p for n, p in student.named_parameters() if p.requires_grad}
    trainable.update({f"writer::{n}": p for n, p in writer.named_parameters() if not n.startswith(SHARED)})
    trainable.update({f"reader::{n}": p for n, p in reader.named_parameters() if not n.startswith(SHARED)})

    def snapshot():
        return {name: p.detach().to("cpu", copy=True) for name, p in trainable.items()}

    def restore(state):
        with torch.no_grad():
            for name, p in trainable.items():
                p.copy_(state[name].to(p.device))

    def run_eval(rows, tag, step):
        metrics, results = evaluate(backbone, writer, reader, tokenizer, rows, args.k, args.eval_batch_size,
                                    args.eval_max_new_tokens, device, None, instruction)
        student.train()
        entry = {"step": step, "split": tag, **{k: v for k, v in metrics.items() if k != "samples"}}
        log({"eval": entry})
        if tag == "dev":
            live.log({f"dev/{k}": v for k, v in entry.items() if k not in ("step", "split")}, step=step)
        else:
            prefix = "test" if tag == "test" else tag.replace("-", "_")
            live.final(args.k, prefix, {k: v for k, v in entry.items() if k not in ("split", "step")})
        return entry, results

    evaluations = []
    if args.test_before:
        report["test_before"], _ = run_eval(test_rows, "test-before", 0)
    best_entry, _ = run_eval(dev_rows, "dev", 0)
    evaluations.append(best_entry)
    best_state = snapshot()
    best_step = 0
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    order = []
    history = []
    for step in range(1, args.steps + 1):
        step_started = time.monotonic()
        questions = []
        for _ in range(args.prompts_per_step):
            if not order:
                order = list(range(len(pool)))
                random.shuffle(order)
            questions.append(pool[order.pop()])
        prompts = [encode(tokenizer, q, with_completion=False, instruction=instruction) for q in questions]
        expanded = [p for p in prompts for _ in range(args.group_size)]
        student.eval()
        tokens, steps, blocks, finished = [], [], [], []
        for start in range(0, len(expanded), args.rollout_batch):
            t, s, b, f = block_generate(backbone, writer, reader, expanded[start:start + args.rollout_batch],
                                        args.k, eos_id, pad_id, args.max_new_tokens, device,
                                        temperature=args.temperature, generator=generator)
            tokens += t
            steps += s
            blocks += b
            finished += f
        rollout_seconds = time.monotonic() - step_started
        rewards = torch.tensor([
            float(extract_answer(tokenizer.decode(t, skip_special_tokens=True)) == normalize(q["final"]))
            for t, q in zip(tokens, [q for q in questions for _ in range(args.group_size)])
        ]).view(args.prompts_per_step, args.group_size)
        advantages = (rewards - rewards.mean(1, keepdim=True)).view(-1)
        informative = [i for i in range(len(expanded)) if advantages[i] != 0]

        student.train()
        optimizer.zero_grad(set_to_none=True)
        entropy_sum, slot_count, loss_value = 0.0, 0, 0.0
        if informative:
            emitted = [sum(len(blk) if eos_id not in blk else blk.index(eos_id) + 1 for blk in blocks[i])
                       for i in informative]
            total_slots = sum(emitted)
            groups = slot_microbatches([len(blocks[i]) for i in informative], args.k, args.slot_budget)
            for group in groups:
                indices = [informative[g] for g in group]
                batch = rollout_batch([expanded[i] for i in indices], [blocks[i] for i in indices],
                                      args.k, eos_id, pad_id, device)
                if kind == "mtp":
                    from neural.mtp import mtp_block_logits
                    logits = mtp_block_logits(backbone, reader, writer, batch, args.k)
                    hidden = None
                else:
                    hidden, _ = teacher_forced_hidden(backbone, reader, batch, args.k)
                    logits = writer_logits(writer, hidden, batch.blocks)
                mask = batch.targets != IGNORE
                selected = logits[mask].float()
                slot_logp = -F.cross_entropy(selected, batch.targets[mask], reduction="none")
                weights = advantages[indices].to(device)[:, None, None].expand_as(mask)[mask]
                loss = -(weights * slot_logp).sum() / total_slots
                loss.backward()
                loss_value += loss.item()
                with torch.no_grad():
                    logp = selected.log_softmax(-1)
                    entropy_sum += -(logp.exp() * logp).sum().item()
                    slot_count += int(mask.sum())
                del logits, selected, hidden
        lora_norm = torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item() if informative else 0.0
        adapter_norm = torch.nn.utils.clip_grad_norm_(adapter_params, 1.0).item() if informative else 0.0
        skipped = not (math.isfinite(lora_norm) and math.isfinite(adapter_norm))
        if skipped:  # never let a non-finite gradient reach the parameters
            optimizer.zero_grad(set_to_none=True)
        elif informative:
            optimizer.step()
        scheduler.step()
        entry = {
            "step": step,
            "reward_mean": rewards.mean().item(),
            "groups_all_correct": (rewards.min(1).values == 1).float().mean().item(),
            "groups_all_wrong": (rewards.max(1).values == 0).float().mean().item(),
            "informative_rollouts": len(informative),
            "mean_forward_steps": sum(steps) / len(steps),
            "mean_tokens": sum(len(t) for t in tokens) / len(tokens),
            "unfinished": 1 - sum(finished) / len(finished),
            "loss": loss_value,
            "slot_entropy": entropy_sum / max(1, slot_count),
            "lora_grad_norm": lora_norm,
            "adapter_grad_norm": adapter_norm,
            "skipped": skipped,
            "rollout_seconds": rollout_seconds,
            "step_seconds": time.monotonic() - step_started,
        }
        history.append(entry)
        log(entry)
        live.log({f"rl/{k}": v for k, v in entry.items() if k != "step"}, step=step)
        if step % args.eval_every == 0 or step == args.steps:
            dev_entry, _ = run_eval(dev_rows, "dev", step)
            evaluations.append(dev_entry)
            if dev_entry["accuracy"] > best_entry["accuracy"]:
                best_entry, best_state, best_step = dev_entry, snapshot(), step

    report["history"] = history
    report["dev_evaluations"] = evaluations
    report["best_dev_step"] = best_step
    final_test, final_results = run_eval(test_rows, "test", args.steps)
    report["test_final"] = final_test
    final_state = snapshot()
    if best_step != args.steps:
        restore(best_state)
        best_test, best_results = run_eval(test_rows, "test-best-dev", best_step)
    else:
        best_test, best_results = final_test, final_results
    report["test_best_dev"] = best_test
    # Persist the best-dev parameters.
    student.save_pretrained(out_dir / "lora")
    torch.save({
        "k": args.k, "writer_kind": kind, "format": fmt, "rl_step": best_step,
        "reader_kind": getattr(reader, "__class__").__name__.replace("BlockReader", "").lower(),
        "writer": {n: v.cpu() for n, v in writer.state_dict().items() if not n.startswith(SHARED)},
        "reader": {n: v.cpu() for n, v in reader.state_dict().items() if not n.startswith(SHARED)},
    }, out_dir / "adapters.pt")
    with open(out_dir / "test-predictions-best-dev.jsonl", "w") as handle:
        for row in best_results:
            handle.write(json.dumps(row) + "\n")
    del final_state
    report["peak_cuda_gib"] = torch.cuda.max_memory_allocated() / 2**30
    report["elapsed_seconds"] = time.monotonic() - started
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    log({"done": True, "test_final": final_test["accuracy"], "test_best_dev": best_test["accuracy"],
         "best_dev_step": best_step})
    live.summary({"best_dev_step": best_step})
    live.finish()


if __name__ == "__main__":
    main()
