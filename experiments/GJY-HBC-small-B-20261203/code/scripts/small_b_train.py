"""Small-model A--G block-CoT ablation with explicit expanded/compressed readback."""
import argparse
import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neural.block_interface import CalibratedSlotWriter
from neural.text_blocks import (
    IGNORE, MixingBlockReader, SerialSlotWriter, collate_blocks,
    decode_block, teacher_forced_hidden, writer_logits,
)
from scripts.gsm8k_block_train import encode
from scripts.gsm8k_generate import extract_answer, normalize


GROUPS = {
    "A": (1, "plain", "expanded"),
    "B": (2, "independent", "compressed"),
    "C": (2, "serial", "expanded"),
    "D": (2, "serial", "compressed"),
    "E": (4, "serial", "expanded"),
    "F": (4, "serial", "compressed"),
    "G": (4, "independent", "compressed"),
}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class PlainWriter(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.lm_head = head

    def forward(self, hidden):
        return self.lm_head(hidden.to(self.lm_head.weight.dtype)).float().unsqueeze(-2)


class LastTokenReader(nn.Module):
    def __init__(self, embedding):
        super().__init__()
        self.embedding = embedding

    def forward(self, tokens):
        return self.embedding(tokens[..., -1])


def emit(record):
    print(json.dumps(record, ensure_ascii=False), flush=True)


def write_json(path, record):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def expanded_hidden(backbone, reader, batch, k):
    """Query each block before any token from that block enters the backbone."""
    device = batch.prompt_ids.device
    lengths = batch.prompt_lengths + (batch.block_counts - 1) * k
    total = int(lengths.max())
    ids = batch.prompt_ids.new_zeros(len(lengths), total)
    mask = torch.zeros_like(ids)
    queries = batch.block_counts.new_zeros(len(lengths), batch.blocks.shape[1])
    for row in range(len(lengths)):
        start, count = int(batch.prompt_lengths[row]), int(batch.block_counts[row])
        ids[row, :start] = batch.prompt_ids[row, :start]
        if count > 1:
            ids[row, start:int(lengths[row])] = batch.blocks[row, :count - 1].flatten()
        mask[row, :int(lengths[row])] = 1
        queries[row, :count] = start - 1 + k * torch.arange(count, device=device)
    states = backbone.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    gathered = states.gather(1, queries.unsqueeze(-1).expand(-1, -1, states.shape[-1]))
    valid = torch.arange(batch.blocks.shape[1], device=device)[None] < batch.block_counts[:, None]
    return gathered, valid


def bounded_loss(writer, hidden, targets, blocks, chunk_blocks=64):
    """Checkpoint vocabulary projections so memory scales with a fixed chunk size."""
    states = hidden.flatten(0, 1)
    labels = targets.flatten(0, 1)
    content = blocks.flatten(0, 1)
    denominator = (labels != IGNORE).sum().clamp_min(1)
    losses = []

    def chunk_loss(features, teacher, expected):
        logits = writer_logits(writer, features, teacher)
        return F.cross_entropy(logits.flatten(0, 1), expected.flatten(), ignore_index=IGNORE, reduction="sum")

    for start in range(0, len(states), chunk_blocks):
        end = start + chunk_blocks
        losses.append(checkpoint(chunk_loss, states[start:end], content[start:end], labels[start:end],
                                 use_reentrant=False))
    return torch.stack(losses).sum() / denominator


@torch.no_grad()
def generate(backbone, writer, reader, prompts, k, read_mode, eos, pad, max_tokens, temperature=0.0):
    device = next(backbone.parameters()).device
    size, width = len(prompts), max(map(len, prompts))
    ids = torch.full((size, width), pad, device=device, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, prompt in enumerate(prompts):
        ids[row, -len(prompt):] = torch.tensor(prompt, device=device)
        mask[row, -len(prompt):] = 1
    lengths = mask.sum(1)
    position = (mask.cumsum(1) - 1).clamp_min(0)
    result = backbone.model(input_ids=ids, attention_mask=mask, position_ids=position, use_cache=True)
    hidden, cache = result.last_hidden_state[:, -1], result.past_key_values
    tokens, blocks = [[] for _ in prompts], [[] for _ in prompts]
    steps, done, finished = [0] * size, [False] * size, [False] * size
    for step in range(1, math.ceil(max_tokens / k) + 1):
        choices = decode_block(writer, hidden, temperature=temperature)
        for row, block in enumerate(choices.tolist()):
            if done[row]:
                continue
            blocks[row].append(block)
            steps[row] += 1
            for token in block:
                if token == eos:
                    done[row] = finished[row] = True
                    break
                tokens[row].append(token)
                if len(tokens[row]) == max_tokens:
                    done[row] = True
                    break
        if all(done):
            break
        added = 1 if read_mode == "compressed" else k
        mask = torch.cat((mask, mask.new_ones(size, added)), dim=1)
        kwargs = {"attention_mask": mask, "past_key_values": cache, "use_cache": True}
        if read_mode == "compressed":
            kwargs["inputs_embeds"] = reader(choices).to(hidden.dtype).unsqueeze(1)
            kwargs["position_ids"] = (lengths - 1 + step * k).unsqueeze(1)
        else:
            kwargs["input_ids"] = choices
            kwargs["position_ids"] = lengths[:, None] + (step - 1) * k + torch.arange(k, device=device)[None]
        result = backbone.model(**kwargs)
        hidden, cache = result.last_hidden_state[:, -1], result.past_key_values
    return tokens, steps, blocks, finished


def build(args):
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                                               torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    student = get_peft_model(base, LoraConfig(r=64, lora_alpha=64, lora_dropout=0.0,
                                            target_modules=TARGETS, task_type="CAUSAL_LM"))
    backbone = student.get_base_model()
    k, kind, mode = GROUPS[args.group]
    size = backbone.config.hidden_size
    head, embedding = backbone.get_output_embeddings(), backbone.get_input_embeddings()
    if kind == "plain":
        writer = PlainWriter(head)
    elif kind == "serial":
        writer = SerialSlotWriter(head, embedding, k, size, rank=64, serial_rank=256)
    else:
        writer = CalibratedSlotWriter(head, k, size, rank=64)
    # Reader initialisation is deliberately after writer initialisation for matched C/D and E/F heads.
    reader = MixingBlockReader(embedding, k, size) if mode == "compressed" else LastTokenReader(embedding)
    return tokenizer, student, backbone, writer.cuda(), reader.cuda()


def own_parameters(module):
    return [p for name, p in module.named_parameters()
            if p.requires_grad and not name.startswith(("lm_head.", "embedding."))]


def save(args, output, step, student, writer, reader, optimizer, scheduler):
    directory = output / f"checkpoint-{step:05d}"
    directory.mkdir(exist_ok=True)
    student.save_pretrained(directory / "lora")
    torch.save({"group": args.group, "step": step,
                "writer": {n: p.detach().cpu() for n, p in writer.state_dict().items()
                           if not n.startswith(("lm_head.", "embedding."))},
                "reader": {n: p.detach().cpu() for n, p in reader.state_dict().items()
                           if not n.startswith("embedding.")},
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                "python_rng": random.getstate()}, directory / "training.pt")
    write_json(directory / "config.json", vars(args))


@torch.no_grad()
def evaluate(args, rows, tokenizer, backbone, writer, reader, output, split):
    backbone.eval()
    k, _, mode = GROUPS[args.group]
    predictions = []
    for start in range(0, len(rows), args.eval_batch):
        chunk = rows[start:start + args.eval_batch]
        prompts = [encode(tokenizer, row, with_completion=False) for row in chunk]
        tokens, steps, _, finished = generate(backbone, writer, reader, prompts, k, mode,
                                             tokenizer.eos_token_id, tokenizer.pad_token_id, args.max_new_tokens)
        for row, sample, count, ended in zip(chunk, tokens, steps, finished):
            text = tokenizer.decode(sample, skip_special_tokens=True)
            answer = extract_answer(text)
            predictions.append({"id": row["id"], "correct": answer == normalize(str(row["final"])),
                                "predicted": answer, "tokens": len(sample), "steps": count,
                                "finished": ended, "text": text})
    metrics = {"count": len(predictions),
               "accuracy": sum(row["correct"] for row in predictions) / len(predictions),
               "mean_forward_steps": sum(row["steps"] for row in predictions) / len(predictions),
               "mean_tokens": sum(row["tokens"] for row in predictions) / len(predictions),
               "unfinished": sum(not row["finished"] for row in predictions) / len(predictions)}
    (output / f"{split}-predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions), encoding="utf-8")
    write_json(output / f"{split}-metrics.json", metrics)
    emit({"evaluation": split, **metrics})
    return metrics


@torch.no_grad()
def benchmark(args, rows, tokenizer, backbone, writer, reader, output):
    """Paired batch-1 timings on a fixed 32-question test subset, including prefill."""
    backbone.eval()
    k, _, mode = GROUPS[args.group]
    ordered = sorted(rows, key=lambda row: hashlib.sha256(row["id"].encode()).hexdigest())[:32]
    samples = []
    warmup = encode(tokenizer, ordered[0], with_completion=False)
    generate(backbone, writer, reader, [warmup], k, mode,
             tokenizer.eos_token_id, tokenizer.pad_token_id, 32)
    for row in ordered:
        prompt = encode(tokenizer, row, with_completion=False)
        timings = []
        for _ in range(3):
            torch.cuda.synchronize()
            started = time.perf_counter()
            tokens, steps, _, finished = generate(
                backbone, writer, reader, [prompt], k, mode,
                tokenizer.eos_token_id, tokenizer.pad_token_id, args.max_new_tokens)
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - started)
        samples.append({"id": row["id"], "seconds": statistics.median(timings),
                        "repeats_seconds": timings, "tokens": len(tokens[0]),
                        "forward_steps": steps[0], "finished": finished[0]})
    ordered_times = sorted(row["seconds"] for row in samples)
    index95 = math.ceil(0.95 * len(ordered_times)) - 1
    gpu_state = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.used", "--format=csv,noheader,nounits"], text=True)
    write_json(output / "latency.json", {"batch_size": 1, "subset": "first 32 by SHA256(test ID)",
               "count": len(samples), "repeats": 3, "max_new_tokens": args.max_new_tokens,
               "p50_seconds": statistics.median(ordered_times), "p95_seconds": ordered_times[index95],
               "gpu_state_after_measurement": gpu_state,
               "sharing_at_launch": args.shared_gpu,
               "samples": samples})


def train(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "DONE.json").exists():
        emit({"already_completed": args.group})
        return
    started = time.monotonic()
    random.seed(args.seed)
    properties = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(args.memory_limit_gib * 2**30 / properties.total_memory)
    tokenizer, student, backbone, writer, reader = build(args)
    k, _, mode = GROUPS[args.group]
    hidden_fn = teacher_forced_hidden if mode == "compressed" else expanded_hidden
    rows = read_jsonl(args.train)
    examples = [encode(tokenizer, row) for row in rows]
    if any(len(prompt) + len(target) + 1 > args.max_sequence for prompt, target in examples):
        raise ValueError("Prepared training data exceed the shared sequence limit")
    write_json(output / "config.json", vars(args))
    lora = [p for p in student.parameters() if p.requires_grad]
    adapters = own_parameters(writer) + own_parameters(reader)
    groups = [{"params": lora, "lr": 2e-4}]
    if adapters:
        groups.append({"params": adapters, "lr": 1e-3})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    steps = math.ceil(len(examples) / args.batch_size)
    warmup = max(10, steps // 30)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / warmup)
        * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps))))
    if isinstance(writer, CalibratedSlotWriter):
        with torch.no_grad():
            student.eval()
            features = []
            for start in range(0, min(128, len(examples)), 4):
                batch = collate_blocks(examples[start:start + 4], k, tokenizer.eos_token_id,
                                       tokenizer.pad_token_id, "cuda")
                states, valid = hidden_fn(backbone, reader, batch, k)
                features.append(states[valid].float())
            writer.calibrate(torch.cat(features))
            del features
    emit({"group": args.group, "k": k, "read_mode": mode, "examples": len(examples), "updates": steps,
          "trainable_lora": sum(p.numel() for p in lora), "trainable_adapters": sum(p.numel() for p in adapters)})
    order = list(range(len(examples)))
    random.Random(args.seed).shuffle(order)
    dev = read_jsonl(args.dev)
    with (output / "history.jsonl").open("a", encoding="utf-8", buffering=1) as history:
        for step, start in enumerate(range(0, len(order), args.batch_size), 1):
            student.train()
            indices = order[start:start + args.batch_size]
            # The effective batch is fixed across groups. Length-aware microbatches bound peak memory.
            indices.sort(key=lambda index: len(examples[index][0]) + len(examples[index][1]))
            total_targets = sum(len(examples[index][1]) + 1 for index in indices)
            optimizer.zero_grad(set_to_none=True)
            loss_value = 0.0
            offset = 0
            while offset < len(indices):
                count = min(args.microbatch, len(indices) - offset)
                part = [examples[index] for index in indices[offset:offset + count]]
                batch = collate_blocks(part, k, tokenizer.eos_token_id, tokenizer.pad_token_id, "cuda")
                states, _ = hidden_fn(backbone, reader, batch, k)
                weight = sum(len(target) + 1 for _, target in part) / total_targets
                loss = bounded_loss(writer, states, batch.targets, batch.blocks) * weight
                loss.backward()
                loss_value += float(loss.detach())
                del batch, states, loss
                offset += count
            norms = [float(torch.nn.utils.clip_grad_norm_(parameters, 1.0))
                     for parameters in (lora, adapters) if parameters]
            if not math.isfinite(loss_value) or not all(math.isfinite(value) for value in norms):
                raise FloatingPointError(f"Nonfinite training values at step {step}")
            optimizer.step()
            scheduler.step()
            record = {"step": step, "loss": loss_value, "gradient_norms": norms,
                      "elapsed_seconds": time.monotonic() - started,
                      "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30}
            history.write(json.dumps(record) + "\n")
            if step % 25 == 0 or step == steps:
                emit(record)
            if step % 500 == 0 or step == steps:
                save(args, output, step, student, writer, reader, optimizer, scheduler)
                evaluate(args, dev, tokenizer, backbone, writer, reader, output, f"dev-{step}")
    metrics = evaluate(args, read_jsonl(args.test), tokenizer, backbone, writer, reader, output, "test")
    benchmark(args, read_jsonl(args.test), tokenizer, backbone, writer, reader, output)
    write_json(output / "DONE.json", {"group": args.group, "seed": args.seed, "updates": steps,
                                     "train_examples": len(examples), "test": metrics,
                                     "elapsed_seconds": time.monotonic() - started})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True, choices=GROUPS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--dev", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--max-sequence", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--memory-limit-gib", type=float, default=16.0)
    parser.add_argument("--shared-gpu", action="store_true")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
