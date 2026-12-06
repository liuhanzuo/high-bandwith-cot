"""Train the MTP head for deep chained drafting (backbone frozen), FastMTP / GLM-5 style.

The head is shared across chain depths, exactly as it is used at inference: depth 1 reads the backbone's final
hidden state h_t and token_{t+1}; depth d reads the depth d-1 output state and token_{t+d}; depth d predicts
token_{t+d+1}. Training unrolls the chain to --depths over whole sequences (prompt + completion) and puts a
cross-entropy loss on every depth at completion positions. Data are the backbone's own outputs (self-distillation),
so the targets are what the backbone itself would write. --num-layers > 1 adds decoder layers after the pretrained
one (zero-initialised output projections: identical to the 1-layer head at step 0).

Saves {"num_layers", "state"} to <output-dir>/mtp_head.pt (load with MTPHead.from_checkpoint(..., weights=...)) and
reports teacher-forced per-depth top-1 agreement on GSM8K test AR traces before and after training.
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
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

from neural.model_loading import load_causal_lm
from neural.mtp import FeatureCapture, MTPHead
from scripts.gsm8k_block_train import encode, load_traces, token_budget_batches
from scripts.gsm8k_generate import build_prompt

torch.backends.cuda.enable_cudnn_sdp(False)      # see neural/serving.py: cuDNN SDPA is unreliable on this stack


def collate(examples, pad, device):
    """Right-padded [B, T] ids / mask / positions and a [B, T] bool marking completion tokens."""
    seqs = [p + c for p, c in examples]
    lmax = max(map(len, seqs))
    ids = torch.full((len(seqs), lmax), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), lmax), dtype=torch.long)
    completion = torch.zeros((len(seqs), lmax), dtype=torch.bool)
    for i, (p, c) in enumerate(examples):
        n = len(p) + len(c)
        ids[i, :n] = torch.tensor(p + c)
        mask[i, :n] = 1
        completion[i, len(p):n] = True
    positions = torch.arange(lmax)[None].expand(len(seqs), lmax).contiguous()
    return ids.to(device), mask.to(device), positions.to(device), completion.to(device)


def chunked_ce(head, states, targets, chunk=2048):
    """Sum of cross-entropy of lm_head(states) vs targets; logits are recomputed in backward chunk by chunk."""
    total = states.new_zeros((), dtype=torch.float32)
    for start in range(0, states.shape[0], chunk):
        s, t = states[start:start + chunk], targets[start:start + chunk]
        total = total + checkpoint(lambda x, y: F.cross_entropy(
            head.lm_head(x.to(device=head.lm_head.weight.device, dtype=head.lm_head.weight.dtype)).float(),
            y.to(head.lm_head.weight.device), reduction="sum").to(total.device), s, t, use_reentrant=False)
    return total


def chain_losses(backbone, head, ids, mask, positions, completion, depths, with_grad=True):
    """Per-depth (summed CE, hits, count) of the chained head over completion positions."""
    if head.capture is not None:
        head.capture.clear()
    with torch.no_grad():
        hidden = backbone.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                use_cache=False).last_hidden_state
        features = head.capture.take() if head.capture is not None else None   # [B,T,H] per selected layer
    state, out = hidden, []
    for d in range(1, depths + 1):
        tokens = torch.roll(ids, -d, dims=1)                        # token_{t+d}
        with torch.autocast("cuda", dtype=torch.bfloat16):              # fp32 master weights, bf16 compute
            if with_grad:                                                # recompute the head in backward: its
                state = checkpoint(lambda s, tk: head(s, tk, positions, attention_mask=mask, features=features),
                                   state, tokens, use_reentrant=False)   # 3 depths x long batches dominate memory
            else:
                state = head(state, tokens, positions, attention_mask=mask, features=features)
        # position t predicts token_{t+d+1}: both t+1 .. t+d+1 must exist and the target must be a completion token
        target_ok = torch.zeros_like(completion)
        target_ok[:, :-(d + 1)] = completion[:, d + 1:] & (mask[:, d + 1:] > 0)
        sel = target_ok.nonzero(as_tuple=True)
        targets = torch.roll(ids, -(d + 1), dims=1)[sel]               # never wraps: t + d + 1 < T is enforced
        states = state[tuple(i.to(state.device) for i in sel)]
        if with_grad:
            loss = chunked_ce(head, states, targets)
            hits = None
        else:
            with torch.no_grad():
                loss = states.new_zeros((), dtype=torch.float32)
                hits = 0
                for start in range(0, states.shape[0], 4096):
                    logits = head.lm_head(states[start:start + 4096].to(device=head.lm_head.weight.device,
                                                                         dtype=head.lm_head.weight.dtype)).float()
                    tgt = targets[start:start + 4096].to(logits.device)
                    loss = loss + F.cross_entropy(logits, tgt, reduction="sum").to(loss.device)
                    hits += int((logits.argmax(-1) == tgt).sum())
        out.append((loss, hits, int(targets.numel())))
    return out


@torch.no_grad()
def evaluate(backbone, head, tok, examples, depths, device, batch=8):
    head.eval()
    totals = [[0.0, 0, 0] for _ in range(depths)]
    for start in range(0, len(examples), batch):
        ids, mask, positions, completion = collate(examples[start:start + batch], tok.pad_token_id, device)
        for d, (loss, hits, n) in enumerate(chain_losses(backbone, head, ids, mask, positions, completion, depths,
                                                         with_grad=False)):
            totals[d][0] += float(loss)
            totals[d][1] += hits
            totals[d][2] += n
    head.train()
    return {f"depth{d + 1}": {"acc": h / max(1, n), "ce": l / max(1, n)} for d, (l, h, n) in enumerate(totals)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.8-27B")
    parser.add_argument("--traces", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--feature-layers", type=int, nargs="+",
                        help="EAGLE-3 style: also read these frozen backbone layer outputs (e.g. 15 31 47)")
    parser.add_argument("--depths", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5, help="pretrained MTP layer")
    parser.add_argument("--lr-new", type=float, default=2e-4, help="extra (zero-initialised) layers")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-batch-tokens", type=int, default=32000)
    parser.add_argument("--max-seq-tokens", type=int, default=14000)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--eval-samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-memory-gib", type=float,
                        help="split the backbone over all visible GPUs (shared dev-box GPUs); head goes to the last")
    args = parser.parse_args()
    started = time.monotonic()
    torch.manual_seed(args.seed)
    device = "cuda"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    backbone = load_causal_lm(args.model, max_memory_gib=args.max_memory_gib).eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    head_device = backbone.lm_head.weight.device
    head = MTPHead.from_checkpoint(args.model, backbone, device=head_device, dtype=torch.float32,
                                   num_layers=args.num_layers,
                                   feature_layers=args.feature_layers).train()
    if args.feature_layers:
        head.attach(FeatureCapture(backbone, args.feature_layers))

    def log(entry):
        print(json.dumps(entry), flush=True)

    traces = load_traces(args.traces, args.seed)
    examples = [encode(tok, t) for t in traces]
    examples = [(p, c + [tok.eos_token_id]) for p, c in examples if len(p) + len(c) + 1 <= args.max_seq_tokens]
    test = [json.loads(l) for l in open("/jfs/liuhanzuo/cot-research/gsm8k-27b/traces-test-1024.jsonl")]
    random.Random(args.seed).shuffle(test)
    eval_examples = [(tok(build_prompt(tok, r["question"]), add_special_tokens=False)["input_ids"],
                      tok(r["completion"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id])
                     for r in test[:args.eval_samples]]
    report = {"args": vars(args), "train_examples": len(examples)}
    report["eval_before"] = evaluate(backbone, head, tok, eval_examples, args.depths, device)
    log({"train_examples": len(examples), "eval_before": report["eval_before"]})

    pretrained = [p for n, p in head.named_parameters() if not n.startswith("extra.")]
    extra = [p for n, p in head.named_parameters() if n.startswith("extra.")]
    groups = [{"params": pretrained, "lr": args.lr}] + ([{"params": extra, "lr": args.lr_new}] if extra else [])
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    rng = random.Random(args.seed + 1)
    batches = token_budget_batches(examples, args.batch_size, args.max_batch_tokens, rng)
    total_steps = args.max_steps or int(math.ceil(len(batches) * args.epochs))
    warmup = min(100, max(1, total_steps // 20))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
    history, order = [], []
    for step in range(total_steps):
        if not order:
            order = list(batches) if step == 0 else token_budget_batches(examples, args.batch_size,
                                                                          args.max_batch_tokens, rng)
        chunk = [examples[i] for i in order.pop()]
        ids, mask, positions, completion = collate(chunk, tok.pad_token_id, device)
        parts = chain_losses(backbone, head, ids, mask, positions, completion, args.depths)
        count = sum(n for _, _, n in parts)
        loss = sum(l for l, _, _ in parts) / max(1, count)           # equal weight per depth (per token)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0).item()
        if math.isfinite(norm) and math.isfinite(loss.item()):
            optimizer.step()
        scheduler.step()
        if step % 25 == 0 or step == total_steps - 1:
            entry = {"step": step, "loss": loss.item(), "grad_norm": norm,
                     "per_depth_ce": [round(float(l.detach()) / max(1, n), 4) for l, _, n in parts],
                     "elapsed": round(time.monotonic() - started, 1)}
            history.append(entry)
            log(entry)
    report["history"] = history
    torch.save({"num_layers": args.num_layers, "feature_layers": head.feature_layers or None,
                "state": {k: v.cpu() for k, v in head.state_dict().items()}}, out_dir / "mtp_head.pt")
    report["eval_after"] = evaluate(backbone, head, tok, eval_examples, args.depths, device)
    report["elapsed_seconds"] = time.monotonic() - started
    log({"eval_after": report["eval_after"]})
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
