"""GSM8K pilot: train K-slot independent block writer + block reader + backbone LoRA on
Qwen3-8B self-distilled CoT, then evaluate greedy block decoding on GSM8K test.

The measured quantity is the bandwidth/accuracy curve: accuracy and forward steps for
K = 1, 2, 4, 8 with identical data, budget and evaluation. K=1 is the plain-SFT control and,
before training, reproduces ordinary greedy decoding (``--eval-before``).
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer

from neural.block_interface import CalibratedSlotWriter
from neural.model_loading import LORA_TARGETS, load_causal_lm
from neural.text_blocks import (
    IGNORE,
    build_reader,
    ResidualBlockReader,
    SerialSlotWriter,
    block_decode,
    block_loss,
    collate_blocks,
    teacher_forced_hidden,
)
from scripts.gsm8k_generate import INSTRUCTIONS, build_prompt, extract_answer, normalize
from scripts.wandb_live import Live

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode(tokenizer, row, with_completion=True, instruction=INSTRUCTIONS["standard"]):
    """GSM8K rows (question + instruction), chat rows ({"messages", "tools"?}; non-thinking chat template) or raw
    pretraining continuation rows ({"prompt_ids", "completion_ids"}, no template)."""
    if "prompt_ids" in row:
        return row["prompt_ids"] if not with_completion else (row["prompt_ids"], row["completion_ids"])
    if "messages" in row:
        text = tokenizer.apply_chat_template(row["messages"], tools=row.get("tools") or None, tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        prompt = tokenizer(text, add_special_tokens=False)["input_ids"]
    else:
        prompt = tokenizer(build_prompt(tokenizer, row["question"], instruction), add_special_tokens=False)["input_ids"]
    if not with_completion:
        return prompt
    return prompt, tokenizer(row["completion"], add_special_tokens=False)["input_ids"]


def load_traces(entries, seed):
    """Each entry is `path` or `path::N` (N rows after a seeded shuffle)."""
    rows = []
    for entry in entries:
        path, _, count = entry.partition("::")
        part = [json.loads(line) for line in open(path)]
        part = [r for r in part if r.get("correct", True) and not r.get("truncated", False)]
        if count:
            random.Random(seed).shuffle(part)
            part = part[:int(count)]
        rows.extend(part)
    return rows


def token_budget_batches(examples, batch_size, budget, rng):
    """Length-bucketed batches with batch_size * longest_sequence <= budget (one epoch)."""
    order = list(range(len(examples)))
    rng.shuffle(order)
    batches = []
    for start in range(0, len(order), 512):
        window = sorted(order[start:start + 512], key=lambda i: len(examples[i][0]) + len(examples[i][1]))
        batch, longest = [], 0
        for i in window:
            length = len(examples[i][0]) + len(examples[i][1]) + 1
            if batch and (len(batch) >= batch_size or (len(batch) + 1) * max(longest, length) > budget):
                batches.append(batch)
                batch, longest = [], 0
            batch.append(i)
            longest = max(longest, length)
        if batch:
            batches.append(batch)
    rng.shuffle(batches)
    return batches


def evaluate(backbone, writer, reader, tokenizer, rows, k, batch_size, max_tokens, device, limit=None,
             instruction=INSTRUCTIONS["standard"]):
    rows = rows[:limit] if limit else rows
    backbone.eval()
    results = []
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]["question"]))
    for start in range(0, len(order), batch_size):
        chunk = [rows[i] for i in order[start:start + batch_size]]
        prompts = [encode(tokenizer, r, with_completion=False, instruction=instruction) for r in chunk]
        tokens, steps = block_decode(backbone, writer, reader, prompts, k, tokenizer.eos_token_id,
                                     tokenizer.pad_token_id, max_tokens, device)
        for row, toks, n in zip(chunk, tokens, steps):
            text = tokenizer.decode(toks, skip_special_tokens=True)
            predicted = extract_answer(text)
            results.append({"id": row["id"], "correct": predicted == normalize(row["final"]),
                            "predicted": predicted, "tokens": len(toks), "steps": n, "text": text})
    accuracy = sum(r["correct"] for r in results) / len(results)
    return {
        "accuracy": accuracy,
        "count": len(results),
        "mean_forward_steps": sum(r["steps"] for r in results) / len(results),
        "mean_tokens": sum(r["tokens"] for r in results) / len(results),
        "tokens_per_step": sum(r["tokens"] for r in results) / max(1, sum(r["steps"] for r in results)),
        "samples": results[:8],
    }, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3-8B")
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--traces", nargs="+", default=["/jfs/liuhanzuo/cot-research/gsm8k/qwen3-8b-nothink-train.jsonl"],
                        help="one or more trace files, each optionally `path::N`")
    parser.add_argument("--max-batch-tokens", type=int, default=0, help="token-budget batching (0: fixed batch size)")
    parser.add_argument("--max-seq-tokens", type=int, default=0, help="drop examples longer than this (0: keep all)")
    parser.add_argument("--test", default="/jfs/liuhanzuo/datasets/gsm8k/test.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--adapter-rank", type=int, default=64)
    parser.add_argument("--lora-lr", type=float, default=2e-4)
    parser.add_argument("--adapter-lr", type=float, default=1e-3)
    parser.add_argument("--max-train", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--eval-before", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--writer", choices=("independent", "serial", "mtp"), default="independent")
    parser.add_argument("--mtp-lr", type=float, default=2e-5)
    parser.add_argument("--reader", choices=("residual", "mixing"), default="residual")
    parser.add_argument("--serial-rank", type=int, default=256)
    parser.add_argument("--format", choices=tuple(INSTRUCTIONS), default="standard")
    parser.add_argument("--freeze-backbone", action="store_true",
                        help="no LoRA: the backbone stays frozen (only reader / writer adapters train)")
    parser.add_argument("--freeze-mtp", action="store_true", help="MTP writer: keep the pretrained MTP head frozen")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-name")
    args = parser.parse_args()
    started = time.monotonic()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"args": vars(args)}
    tag = "" if Path(args.model).name == "Qwen3-8B" else f"{Path(args.model).name}-"
    live = Live(args.wandb_project, args.wandb_name or f"gsm8k-sft-{tag}{args.format}-{args.writer}-k{args.k}",
                "gsm8k-sft", {**vars(args), "model_name": Path(args.model).name}, "sft")

    def log(entry):
        print(json.dumps(entry), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_causal_lm(args.model, device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    hidden_size = model.config.hidden_size
    instruction = INSTRUCTIONS[args.format]
    if args.writer == "mtp":
        from neural.mtp import MTPBlockWriter, MTPHead
        writer = MTPBlockWriter(MTPHead.from_checkpoint(args.model, model, device=device, dtype=torch.float32),
                                slots=args.k)
    elif args.writer == "serial":
        writer = SerialSlotWriter(model.get_output_embeddings(), model.get_input_embeddings(), args.k, hidden_size,
                                  rank=args.adapter_rank, serial_rank=args.serial_rank).to(device)
    else:
        writer = CalibratedSlotWriter(model.get_output_embeddings(), args.k, hidden_size, rank=args.adapter_rank).to(device)
    reader = build_reader(args.reader, model.get_input_embeddings(), args.k, hidden_size, rank=args.adapter_rank).to(device)
    if args.freeze_backbone:
        for p in model.parameters():
            p.requires_grad_(False)
        student = backbone = model
    else:
        student = get_peft_model(model, LoraConfig(r=args.lora_rank, lora_alpha=args.lora_rank, lora_dropout=0.0,
                                                   target_modules=LORA_TARGETS))
        backbone = student.get_base_model()
    if args.writer == "mtp" and args.freeze_mtp:
        for p in writer.parameters():
            p.requires_grad_(False)

    traces = load_traces(args.traces, args.seed)
    if args.max_train:
        traces = traces[:args.max_train]
    examples = [encode(tokenizer, t, instruction=instruction) for t in traces]
    if args.max_seq_tokens:
        examples = [e for e in examples if len(e[0]) + len(e[1]) + 1 <= args.max_seq_tokens]
    test_rows = [json.loads(line) for line in open(args.test)]
    report["train_examples"] = len(examples)
    report["mean_completion_tokens"] = sum(len(c) for _, c in examples) / len(examples)
    log({"train_examples": len(examples), "mean_completion_tokens": report["mean_completion_tokens"]})

    # Calibrate writer input statistics on teacher-forced hiddens at initialisation (not needed for MTP).
    if args.writer != "mtp":
        with torch.no_grad():
            student.eval()
            hiddens = []
            for start in range(0, min(256, len(examples)), args.batch_size):
                batch = collate_blocks(examples[start:start + args.batch_size], args.k, tokenizer.eos_token_id,
                                       tokenizer.pad_token_id, device)
                hidden, valid = teacher_forced_hidden(backbone, reader, batch, args.k)
                hiddens.append(hidden[valid].float())
            writer.calibrate(torch.cat(hiddens))
            del hiddens

    if args.eval_before:
        metrics, _ = evaluate(backbone, writer, reader, tokenizer, test_rows, args.k, args.eval_batch_size,
                              args.max_new_tokens, device, args.eval_limit, instruction)
        report["eval_before"] = metrics
        log({"eval_before": {k: v for k, v in metrics.items() if k != "samples"}})

    lora_params = [] if args.freeze_backbone else [p for p in student.parameters() if p.requires_grad]
    shared = ("lm_head.", "embedding.")
    writer_params = [p for n, p in writer.named_parameters() if not n.startswith(shared) and p.requires_grad]
    reader_params = [p for n, p in reader.named_parameters() if not n.startswith("embedding.")]
    if args.writer == "mtp":
        adapter_params = reader_params + writer_params
        groups = [{"params": lora_params, "lr": args.lora_lr},
                  {"params": reader_params, "lr": args.adapter_lr},
                  {"params": writer_params, "lr": args.mtp_lr}]
    else:
        adapter_params = writer_params + reader_params
        groups = [{"params": lora_params, "lr": args.lora_lr},
                  {"params": adapter_params, "lr": args.adapter_lr}]
    groups = [g for g in groups if g["params"]]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    log({"trainable": {"lora": sum(p.numel() for p in lora_params), "reader": sum(p.numel() for p in reader_params),
                       "writer": sum(p.numel() for p in writer_params)}})
    batch_rng = random.Random(args.seed + 1)
    epoch_batches = token_budget_batches(examples, args.batch_size, args.max_batch_tokens, batch_rng) \
        if args.max_batch_tokens else None
    steps_per_epoch = len(epoch_batches) if epoch_batches else math.ceil(len(examples) / args.batch_size)
    total_steps = args.max_steps or int(args.epochs * steps_per_epoch)
    warmup = max(10, total_steps // 30)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
    history = []
    order = []
    student.train()
    for step in range(total_steps):
        if epoch_batches is not None:
            if not order:
                order = epoch_batches if step == 0 else token_budget_batches(examples, args.batch_size,
                                                                             args.max_batch_tokens, batch_rng)
                order = list(order)
            chunk = [examples[i] for i in order.pop()]
        else:
            if not order:
                order = list(range(len(examples)))
                random.shuffle(order)
            chunk = [examples[order.pop()] for _ in range(min(args.batch_size, len(order)))]
        batch = collate_blocks(chunk, args.k, tokenizer.eos_token_id, tokenizer.pad_token_id, device)
        if args.writer == "mtp":
            from neural.mtp import mtp_block_logits
            logits = mtp_block_logits(backbone, reader, writer, batch, args.k)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch.targets.reshape(-1), ignore_index=IGNORE)
            del logits
        else:
            hidden, _ = teacher_forced_hidden(backbone, reader, batch, args.k)
            loss = block_loss(writer, hidden, batch.targets, batch.blocks)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        lora_norm = torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item() if lora_params else 0.0
        adapter_norm = torch.nn.utils.clip_grad_norm_([p for p in adapter_params if p.requires_grad], 1.0).item()
        skipped = not (math.isfinite(lora_norm) and math.isfinite(adapter_norm) and math.isfinite(loss.item()))
        if skipped:  # a non-finite gradient would turn every parameter into NaN through clipping
            optimizer.zero_grad(set_to_none=True)
        else:
            optimizer.step()
        scheduler.step()
        history.append({"step": step, "loss": loss.item(), "lora_grad_norm": lora_norm, "adapter_grad_norm": adapter_norm,
                        "skipped": skipped})
        live.log({"train/loss": loss.item(), "train/lora_grad_norm": lora_norm, "train/adapter_grad_norm": adapter_norm},
                 step=step)
        if step % 25 == 0 or step + 1 == total_steps:
            log({**history[-1], "elapsed": round(time.monotonic() - started, 1)})
    report["history"] = history

    if not args.freeze_backbone:                  # frozen backbone: nothing to save (no lora/ directory)
        student.save_pretrained(out_dir / "lora")
    torch.save({
        "frozen_backbone": args.freeze_backbone,
        "k": args.k,
        "writer_kind": args.writer,
        "reader_kind": args.reader,
        "format": args.format,
        "writer": {k: v.cpu() for k, v in writer.state_dict().items() if not k.startswith(shared)},
        "reader": {k: v.cpu() for k, v in reader.state_dict().items() if not k.startswith("embedding.")},
    }, out_dir / "adapters.pt")

    metrics, results = evaluate(backbone, writer, reader, tokenizer, test_rows, args.k, args.eval_batch_size,
                                args.max_new_tokens, device, args.eval_limit, instruction)
    report["eval_after"] = metrics
    log({"eval_after": {k: v for k, v in metrics.items() if k != "samples"}})
    with open(out_dir / "test-predictions.jsonl", "w") as handle:
        for row in results:
            handle.write(json.dumps(row) + "\n")
    report["peak_cuda_gib"] = torch.cuda.max_memory_allocated() / 2**30
    report["elapsed_seconds"] = time.monotonic() - started
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    live.final(args.k, "test", {key: value for key, value in metrics.items() if key != "samples"})
    live.finish()


if __name__ == "__main__":
    main()
