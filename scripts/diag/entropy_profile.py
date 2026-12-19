#!/usr/bin/env python3
"""Per-segment surprisal/entropy profile of recorded agent trajectories (2026-12-14).

For every recorded conversation, render it with the model's own chat template, run the model over
it, and at each position record (a) the surprisal of the token that actually came next and (b) the
entropy of the model's predictive distribution. Positions are labelled by which message they belong
to (system / issue / assistant reply / tool output), so the profile can be aggregated by segment.

This is the measurement behind the paper's claim that a model's own writing is far more predictable
per token than the tool output it reads: it turns "replies are redundant, tools are not" from an
assertion into a curve.

Run: python scripts/diag/entropy_profile.py --results /jfs/.../swe-v500-ar-s0 --limit 6 \
        --out /jfs/liuhanzuo/cot-research/analysis/entropy_profile.json
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROLES = ["system", "user", "assistant", "tool", "other"]
IDX = {r: i for i, r in enumerate(ROLES)}


def message_spans(text, messages):
    """character span of each message's content inside the rendered conversation"""
    spans, pos = [], 0
    for m in messages:
        c = m.get("content") or ""
        role = m.get("role")
        if not c:
            spans.append((pos, pos, role))
            continue
        i = text.find(c, pos)
        if i < 0:
            i = text.find(c)
        if i < 0:                     # template rewrote it; leave unlabelled
            spans.append((pos, pos, role))
            continue
        spans.append((i, i + len(c), role))
        pos = i + len(c)
    return spans


def label_array(offsets, spans):
    out = np.full(len(offsets), IDX["other"], dtype=np.int64)
    for a, b, role in spans:
        k = IDX.get(role, IDX["other"])
        for t, (s, e) in enumerate(offsets):
            if s >= a and s < b:
                out[t] = k
    return out


def profile(model, tok, ids, labels, chunk):
    n = len(ids)
    sums = {r: {"n": 0, "sur": 0.0, "ent": 0.0} for r in ROLES}
    past = None
    with torch.no_grad():
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            out = model(input_ids=torch.tensor([ids[s:e]], device="cuda:0"),
                        past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[0].float()          # [C, V]: drop the batch dimension
            lp = logits.log_softmax(-1)
            # position t predicts token t+1, so the last chunk position has no target in this chunk
            m = min(e - s, n - 1 - s)
            sur = -lp[:m].gather(1, torch.tensor(ids[s + 1:s + 1 + m], device="cuda:0").unsqueeze(-1)).squeeze(-1)
            ent = -(lp[:m].exp() * lp[:m]).sum(-1)
            lab = torch.tensor(labels[s + 1:s + 1 + m], device="cuda:0")
            sur, ent = sur.cpu().numpy(), ent.cpu().numpy()
            lab = lab.cpu().numpy()
            for k, r in enumerate(ROLES):
                sel = lab == k
                if sel.any():
                    sums[r]["n"] += int(sel.sum())
                    sums[r]["sur"] += float(sur[sel].sum())
                    sums[r]["ent"] += float(ent[sel].sum())
    return sums


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="dir holding <task>/messages.json subdirs")
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=24000, help="cap per conversation")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.8-27B")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16,
                                                 device_map="cuda:0").eval()

    dirs = sorted(glob.glob(os.path.join(a.results, "*/messages.json")))[:a.limit]
    total = {r: {"n": 0, "sur": 0.0, "ent": 0.0} for r in ROLES}
    per_task = {}
    for p in dirs:
        msgs = json.load(open(p))
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        ids = enc["input_ids"][:a.max_tokens]
        offs = enc["offset_mapping"][:a.max_tokens]
        labels = label_array(offs, message_spans(text, msgs))
        s = profile(model, tok, ids, labels, a.chunk)
        per_task[os.path.basename(os.path.dirname(p))] = {r: dict(v) for r, v in s.items() if v["n"]}
        for r in ROLES:
            for k in ("n", "sur", "ent"):
                total[r][k] += s[r][k]
        print(f"{os.path.basename(os.path.dirname(p))}: {len(ids)} tokens", flush=True)

    n_all = sum(v["n"] for v in total.values()) or 1
    summary = {}
    for r in ROLES:
        v = total[r]
        if not v["n"]:
            continue
        summary[r] = {"tokens": v["n"], "share": v["n"] / n_all,
                      "surprisal_nats": v["sur"] / v["n"], "entropy_nats": v["ent"] / v["n"]}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"summary": summary, "per_task": per_task, "files": [os.path.basename(os.path.dirname(p)) for p in dirs]},
              open(a.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print("nats/token: surprise is -log p(actual); entropy is the model's own predictive entropy")


if __name__ == "__main__":
    main()
