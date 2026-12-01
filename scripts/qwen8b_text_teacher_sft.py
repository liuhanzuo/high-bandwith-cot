"""LoRA SFT of the expanded Qwen3-8B teacher on native-text DAG tasks (cold-start v3, gate 0).

Deployment format only: zero-shot, one delayed query per sequence, answer = next digit token.
Each training task is shown either without a block or with a consistent block whose offset is
drawn uniformly from 0..4, so the teacher learns to read every legal block, not only the two
reference modes. Training uses the ``train`` configuration split; development evaluation uses
``dev`` configurations (no overlap). Sealed evaluation is a separate call to
``qwen8b_text_teacher.py --adapter``.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen3ForCausalLM

from neural.text_dag import TextDagCodec, make_split_tasks
from scripts.qwen8b_text_teacher import MODES, example_ids, score


def read_row(codec, task, query_index, offset):
    """Query-answer row. offset None -> no block; otherwise a consistent block with that offset."""
    ids = codec.encode_prompt(task, include_block_header=offset is not None).tolist()
    if offset is not None:
        ids += codec.encode_value_block(task, 0, offset).tolist()
    ids += codec.encode_delayed_query(task, 0, query_index).tolist()
    return ids, [(len(ids) - 1, codec.value_token(codec.delayed_query_answer(task, 0, query_index)))]


def write_row(codec, task, offset):
    """Expanded block-writing row: predict the three block digits autoregressively after the header."""
    prompt = codec.encode_prompt(task).tolist()
    block = codec.encode_value_block(task, 0, offset).tolist()
    ids = prompt + block
    return ids, [(len(prompt) - 1 + i, token) for i, token in enumerate(block)]


def collate(rows, pad_id, device):
    width = max(len(ids) for ids, _ in rows)
    input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    row_index, positions, targets = [], [], []
    for i, (ids, pairs) in enumerate(rows):
        input_ids[i, :len(ids)] = torch.tensor(ids)
        mask[i, :len(ids)] = 1
        for position, target in pairs:
            row_index.append(i)
            positions.append(position)
            targets.append(target)
    return (
        input_ids.to(device),
        mask.to(device),
        torch.tensor(row_index, device=device),
        torch.tensor(positions, device=device),
        torch.tensor(targets, device=device),
    )


def selected_logits(model, input_ids, mask, row_index, positions):
    """Logits only at the supervised positions (avoids a full [B, T, V] tensor)."""
    keep = torch.unique(positions)
    logits = model(input_ids=input_ids, attention_mask=mask, logits_to_keep=keep).logits
    return logits[row_index, torch.searchsorted(keep, positions)].float()


@torch.no_grad()
def block_writing_metrics(model, codec, tasks, device, batch_size=64):
    """Exact legal-block probability of the expanded autoregressive teacher (all 5 offsets)."""
    log_probs = []
    for start in range(0, len(tasks), batch_size):
        chunk = tasks[start:start + batch_size]
        rows = [write_row(codec, task, k) for task in chunk for k in range(codec.modulus)]
        input_ids, mask, row_index, positions, targets = collate(rows, codec.pad_id, device)
        token_lp = selected_logits(model, input_ids, mask, row_index, positions).log_softmax(-1)
        token_lp = token_lp.gather(-1, targets[:, None]).squeeze(-1)
        log_probs.append(token_lp.view(len(chunk), codec.modulus, -1).sum(-1))
    log_probs = torch.cat(log_probs)
    x0 = torch.tensor([t.inputs[0][1] for t in tasks], device=device)
    z = log_probs.exp().sum(-1)
    conditional = log_probs.softmax(-1)
    rows = torch.arange(len(tasks), device=device)
    return {
        "expanded_exact_Z_mean": z.mean().item(),
        "expanded_exact_Z_min": z.min().item(),
        "mode1_conditional_mean": conditional[rows, x0].mean().item(),
        "mode2_conditional_mean": conditional[rows, (x0 + 1) % codec.modulus].mean().item(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3-8B")
    parser.add_argument("--output", required=True)
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--tasks-per-step", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--dev-count", type=int, default=256)
    parser.add_argument("--train-seed-base", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--write-weight", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--first-mode-weight", type=float, default=0.6)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    started = time.monotonic()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    codec = TextDagCodec(tokenizer)
    model = Qwen3ForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=args.dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    warmup = max(10, args.steps // 30)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min(1.0, (s + 1) / warmup) * max(0.1, 1 - s / args.steps),
    )
    train_tasks = make_split_tasks("train", args.train_seed_base, args.steps * args.tasks_per_step)
    dev_tasks = make_split_tasks("dev", 4000, args.dev_count)
    history, evaluations = [], []

    def evaluate(step):
        model.eval()
        result = {"step": step}
        for mode in MODES:
            result[mode] = score(model, codec, dev_tasks, [], mode, 128, device)
        result["block_writing"] = block_writing_metrics(model, codec, dev_tasks, device)
        model.train()
        evaluations.append(result)
        print(json.dumps({"eval": result}), flush=True)

    evaluate(-1)
    model.train()
    query_count = len(train_tasks[0].layers[0]) + 1
    for step in range(args.steps):
        chunk = train_tasks[step * args.tasks_per_step:(step + 1) * args.tasks_per_step]
        read_rows, write_rows = [], []
        for task in chunk:
            offset = random.choice([None, 0, 1, 2, 3, 4])
            for q in range(query_count):
                read_rows.append(read_row(codec, task, q, offset))
            if args.write_weight > 0:
                x0 = task.inputs[0][1]
                mode_offset = x0 if random.random() < args.first_mode_weight else (x0 + 1) % codec.modulus
                write_rows.append(write_row(codec, task, mode_offset))
        rows = read_rows + write_rows
        input_ids, mask, row_index, positions, targets = collate(rows, codec.pad_id, device)
        selected = selected_logits(model, input_ids, mask, row_index, positions)
        token_loss = F.cross_entropy(selected, targets, reduction="none")
        is_write = row_index >= len(read_rows)
        read_loss = token_loss[~is_write].mean()
        write_loss = token_loss[is_write].mean() if is_write.any() else token_loss.sum() * 0.0
        loss = read_loss + args.write_weight * write_loss
        answers = targets[~is_write]
        selected = selected[~is_write]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            accuracy = (selected.argmax(-1) == answers).float().mean().item()
        history.append({"step": step, "loss": loss.item(), "read_loss": read_loss.item(), "write_loss": write_loss.item(), "train_accuracy": accuracy, "grad_norm": grad_norm})
        if step % 20 == 0:
            print(json.dumps(history[-1]), flush=True)
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            evaluate(step)
    model.save_pretrained(args.adapter_dir)
    result = {
        "model": args.model,
        "adapter_dir": args.adapter_dir,
        "args": vars(args),
        "train_configs": "train split (config hash buckets 0-6)",
        "dev_configs": "dev split (bucket 7)",
        "history": history,
        "evaluations": evaluations,
        "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        "elapsed_seconds": time.monotonic() - started,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
