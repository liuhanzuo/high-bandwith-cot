"""Diagnose why the v2 pure-writer gate stays at the uniform legal-block baseline.

A. Step-0 gradient norms (writer-only loss, full backbone trainable) and the share left
   after the global clip_grad_norm_(all trainable, 1.0) used by qwen8b_coldstart_v2.py.
B. Geometry of the post-norm last-prompt hidden state the writer reads.
C. Linear-probe ceiling on frozen Qwen3-8B features (same function class as the frozen writer).
D. Replay the actual writer module on cached frozen features under the original optimizer
   regime and under alternatives.
"""
import json
import math
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/high-bandwith-cot")
from transformers import Qwen3ForCausalLM  # noqa: E402

from neural import (  # noqa: E402
    BlockWriter,
    build_coldstart_batch,
    consistent_legal_block_log_probs,
    legal_block_statistics,
    resize_qwen_for_dag,
    two_mode_slot_cross_entropy,
)
from pilot.dag_tasks import expected_layer, generate_dag_task  # noqa: E402

OUT = sys.argv[1]
MODEL = "/jfs/hf/Qwen/Qwen3-8B"
started = time.monotonic()
report = {}


def log(key, value):
    report[key] = value
    print(json.dumps({key: value}), flush=True)


def make_tasks(base, count):
    return [generate_dag_task(width=2, depth=2, modulus=5, seed=base + i) for i in range(count)]


torch.manual_seed(101)
device = torch.device("cuda:0")
model = Qwen3ForCausalLM.from_pretrained(
    MODEL, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
).to(device)
log("load_seconds", time.monotonic() - started)

# Replicate the freeze-then-resize order of --freeze-backbone to see what stays trainable.
for p in model.parameters():
    p.requires_grad = False
reference = make_tasks(100000, 1)[0]
resized = resize_qwen_for_dag(model, reference)
codec = resized.codec
trainable_after_resize = {n: p.numel() for n, p in model.named_parameters() if p.requires_grad}
log("freeze_then_resize_trainable_params", trainable_after_resize)

emb = model.get_input_embeddings().weight.float()
orig_norm = emb[: resized.original_vocab_size].norm(dim=-1)
new_norm = emb[resized.original_vocab_size:].norm(dim=-1)
log("input_embedding_row_norm", {
    "original_mean": orig_norm.mean().item(),
    "original_p05_p95": [orig_norm.quantile(0.05).item(), orig_norm.quantile(0.95).item()],
    "new_tokens_mean": new_norm.mean().item(),
    "new_token_count": int(new_norm.numel()),
})
prompt_tokens = codec.encode_prompt(reference, include_answers=False)
log("prompt_length", int(prompt_tokens.numel()))
log("prompt_tokens_all_new", bool((prompt_tokens >= resized.original_vocab_size).all()))

writer = BlockWriter(
    model.get_output_embeddings(),
    reference.width + 1,
    model.config.hidden_size,
    extra_tokens=resized.new_vocab_size - resized.original_vocab_size,
).to(device)
writer_init = {k: v.detach().clone() for k, v in writer.state_dict().items() if not k.startswith("lm_head.")}

# ---------------- A. step-0 gradient norms ----------------
for p in model.parameters():
    p.requires_grad = True
batch = build_coldstart_batch(codec, make_tasks(100000, 4), device)
with torch.autocast("cuda", dtype=torch.bfloat16):
    h0 = model.model(input_ids=batch.prompts, use_cache=False).last_hidden_state[:, -1]
    logits0 = writer(h0)
loss0 = two_mode_slot_cross_entropy(logits0, batch.first_packets, batch.second_packets, codec.value_base, codec.modulus)
loss0.backward()
model_ids = {id(p) for p in model.parameters()}
backbone_sq = sum(p.grad.float().pow(2).sum().item() for p in model.parameters() if p.grad is not None)
groups = {
    "backbone_all": math.sqrt(backbone_sq),
    "writer.slot_projections": writer.slot_projections.grad.norm().item(),
    "writer.slot_embeddings": writer.slot_embeddings.grad.norm().item(),
    "writer.extra_lm_head": writer.extra_lm_head.weight.grad.norm().item(),
}
writer_sq = sum(v ** 2 for k, v in groups.items() if k.startswith("writer."))
total_full = math.sqrt(backbone_sq + writer_sq)
total_frozen = math.sqrt(writer_sq)
log("step0_loss", loss0.item())
log("step0_grad_norms", groups)
log("step0_clip", {
    "total_norm_full_backbone": total_full,
    "clip_coef_full_backbone": min(1.0, 1.0 / total_full),
    "writer_update_norm_per_step_full_sgd_lr1e-3": 1e-3 * math.sqrt(writer_sq) * min(1.0, 1.0 / total_full),
    "backbone_update_norm_per_step_full_sgd_lr1e-6": 1e-6 * math.sqrt(backbone_sq) * min(1.0, 1.0 / total_full),
    "total_norm_writer_only": total_frozen,
    "writer_update_norm_per_step_frozen_sgd_lr1e-3": 1e-3 * math.sqrt(writer_sq) * min(1.0, 1.0 / total_frozen),
    "slot_projection_frobenius_norm": writer.slot_projections.norm().item(),
})
model.zero_grad(set_to_none=True)
writer.zero_grad(set_to_none=True)
for p in model.parameters():
    p.requires_grad = False
del h0, logits0, loss0
torch.cuda.empty_cache()


# ---------------- B. feature extraction ----------------
@torch.no_grad()
def features(base, count, bs=256):
    tasks = make_tasks(base, count)
    hs = []
    for i in range(0, count, bs):
        b = build_coldstart_batch(codec, tasks[i:i + bs], device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs.append(model.model(input_ids=b.prompts, use_cache=False).last_hidden_state[:, -1].float())
    full = build_coldstart_batch(codec, tasks, device)
    x0 = torch.tensor([t.inputs[0][1] for t in tasks], device=device)
    x1 = torch.tensor([t.inputs[1][1] for t in tasks], device=device)
    states = full.expected_states
    labels = {
        "x0": x0,
        "x1": x1,
        "s0_0": states[:, 0],
        "s0_1": states[:, 1],
        "slot1_mode1=(s0_0+x0)%5": (states[:, 0] + x0) % 5,
        "slot2_mode1=(s0_1+x0)%5": (states[:, 1] + x0) % 5,
    }
    return torch.cat(hs), labels, full


N_TRAIN = 4000
h_tr, y_tr, b_tr = features(100000, N_TRAIN)
h_te, y_te, b_te = features(9000, 1000)
mu = h_tr.mean(0)
log("writer_input_geometry", {
    "mean_norm_h": h_tr.norm(dim=-1).mean().item(),
    "norm_of_mean_h": mu.norm().item(),
    "between_prompt_variance_fraction": ((h_tr - mu).pow(2).sum(-1).mean() / h_tr.pow(2).sum(-1).mean()).item(),
})
uniq = len({tuple(t.inputs) + tuple((o.operator, o.right) for o in t.layers[0]) for t in make_tasks(100000, N_TRAIN)})
log("distinct_layer0_configs_in_train", uniq)

# ---------------- C. linear probes ----------------
sd = h_tr.std(0) + 1e-6
z_tr = (h_tr - mu) / sd
z_te = (h_te - mu) / sd


def fit_probe(z, y, zt, yt, classes=5, steps=1500, wd=1e-3):
    W = torch.zeros(z.shape[1], classes, device=device, requires_grad=True)
    b = torch.zeros(classes, device=device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=3e-3)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(z @ W + b, y) + wd * W.pow(2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return {
            "train_acc": ((z @ W + b).argmax(-1) == y).float().mean().item(),
            "test_acc": ((zt @ W + b).argmax(-1) == yt).float().mean().item(),
            "majority_test_acc": (yt == torch.mode(y).values).float().mean().item(),
        }


log("linear_probe_frozen_last_position", {k: fit_probe(z_tr, y_tr[k], z_te, y_te[k]) for k in y_tr})


# ---------------- D. writer replay on frozen features ----------------
def eval_writer(w, h, b):
    with torch.no_grad():
        lg = w(h)
        ce = two_mode_slot_cross_entropy(lg, b.first_packets, b.second_packets, codec.value_base, codec.modulus).item()
        stats = legal_block_statistics(consistent_legal_block_log_probs(lg, b.expected_states, codec.value_base, codec.modulus))
        sel = F.softmax(lg[..., codec.value_base:codec.value_base + codec.modulus].float(), -1)
        ent = -(sel * sel.clamp_min(1e-12).log()).sum(-1).mean().item()
        greedy_offset_acc = (lg[:, 0, codec.value_base:codec.value_base + 5].argmax(-1)
                             == (b.first_packets[:, 0] - codec.value_base)).float().mean().item()
        return {"ce": ce, "exact_Z": stats["success_probability"].mean().item(), "slot_entropy": ent,
                "offset_slot_greedy_acc_mode1": greedy_offset_acc}


def index_batch(b, idx):
    return type("B", (), {
        "first_packets": b.first_packets[idx],
        "second_packets": b.second_packets[idx],
        "expected_states": b.expected_states[idx],
    })()


def replay(name, opt_name, lr, steps, bs, clip, extra_clip_norm=0.0, warmup=5, wd=0.0):
    torch.manual_seed(0)
    w = BlockWriter(model.get_output_embeddings(), 3, 4096, extra_tokens=resized.new_vocab_size - resized.original_vocab_size).to(device)
    w.load_state_dict({**w.state_dict(), **writer_init})
    params = [p for n, p in w.named_parameters() if not n.startswith("lm_head.")]
    if opt_name == "sgd":
        opt = torch.optim.SGD(params, lr=lr)
    else:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    curve = [{"step": -1, **eval_writer(w, h_te, b_te)}]
    moved = 0.0
    for step in range(steps):
        idx = torch.arange(step * bs, (step + 1) * bs, device=device) % N_TRAIN
        bb = index_batch(b_tr, idx)
        opt.zero_grad()
        lg = w(h_tr[idx])
        loss = two_mode_slot_cross_entropy(lg, bb.first_packets, bb.second_packets, codec.value_base, codec.modulus)
        loss.backward()
        if clip is not None:
            # emulate a global clip that also includes a backbone gradient of norm extra_clip_norm
            gn = math.sqrt(sum(p.grad.pow(2).sum().item() for p in params) + extra_clip_norm ** 2)
            coef = min(1.0, clip / (gn + 1e-6))
            for p in params:
                p.grad.mul_(coef)
        before = [p.detach().clone() for p in params]
        opt.step()
        sched.step()
        moved += math.sqrt(sum((p.detach() - q).pow(2).sum().item() for p, q in zip(params, before)))
        if (step + 1) % max(1, steps // 10) == 0 or step + 1 == steps:
            curve.append({"step": step, "train_loss": loss.item(), **eval_writer(w, h_te, b_te)})
    result = {"optimizer": opt_name, "lr": lr, "steps": steps, "batch": bs, "clip": clip,
              "extra_clip_norm": extra_clip_norm, "total_param_path_length": moved,
              "final_test": curve[-1], "curve": curve}
    log(f"replay::{name}", result)
    w.cpu()
    del w


bb_norm = groups["backbone_all"]
replay("original_sgd1e-3_clip_frozen_50x4", "sgd", 1e-3, 50, 4, 1.0)
replay("original_sgd1e-3_clip_fullbackbone_50x4", "sgd", 1e-3, 50, 4, 1.0, extra_clip_norm=bb_norm)
replay("sgd1e-3_noclip_50x4", "sgd", 1e-3, 50, 4, None)
replay("adamw1e-4_50x4(frozen20-like)", "adamw", 1e-4, 50, 4, 1.0, wd=0.01)
replay("adamw1e-5_2000x64", "adamw", 1e-5, 2000, 64, 1.0, wd=0.0)
replay("adamw1e-6_2000x64", "adamw", 1e-6, 2000, 64, 1.0, wd=0.0)

ideal = 0.6 ** 3 + 0.4 ** 3
log("reference_values", {"uniform_Z": 5 / 125, "ideal_two_mode_Z": ideal,
                         "uniform_ce": math.log(5), "ideal_two_mode_ce": -(0.6 * math.log(0.6) + 0.4 * math.log(0.4))})
log("elapsed_seconds", time.monotonic() - started)
with open(OUT, "w") as f:
    json.dump(report, f, indent=2)
