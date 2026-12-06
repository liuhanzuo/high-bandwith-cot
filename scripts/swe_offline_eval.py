"""Offline out-of-domain test on SWE-bench agent turns (no agent loop).

Uses Qwen3.8-27B's own SWE-bench Verified trajectories from the CoAgent dense run (thinking on, T=1).
For sampled assistant turns: prompt = chat template of the history (as the model saw it), completion =
the assistant text it produced. Teacher-forced metrics on the completion tokens:
* AR top-1 agreement of the base model (reference: how often argmax equals the sampled token);
* chained MTP draft correctness at depths 1..3 (base MTP head) -> lossless speculative potential;
* per-slot top-1 agreement of the compressed K-block checkpoints (trained on GSM8K-style math only).
The same metrics on GSM8K test traces (in-domain) are computed for comparison. Agreement with sampled
tokens is a proxy, not task success.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from neural.model_loading import load_causal_lm
from neural.mtp import MTPBlockWriter, MTPHead, mtp_block_logits
from neural.text_blocks import IGNORE, build_reader, collate_blocks
from scripts.gsm8k_generate import build_prompt

SWE = Path("/jfs/liuhanzuo/comem59_conversation_20261013/research/coagent/experiments_20261111/"
           "deployment4x2_20261118/bench_results/swe1126_dense")


def swe_samples(tok, n_instances, turns_per_instance, max_context, max_completion, seed):
    dirs = sorted(d for d in SWE.iterdir() if (d / "messages.json").exists())
    random.Random(seed).shuffle(dirs)
    out = []
    for d in dirs:
        messages = json.loads((d / "messages.json").read_text())
        assistant = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
        picks = sorted(random.Random(seed + len(out)).sample(assistant, min(turns_per_instance, len(assistant))))
        used = 0
        for i in picks:
            prompt = tok.apply_chat_template(messages[:i], tokenize=False, add_generation_prompt=True)
            p = tok(prompt, add_special_tokens=False)["input_ids"]
            c = tok(messages[i]["content"] or "", add_special_tokens=False)["input_ids"][:max_completion]
            if len(p) + len(c) > max_context or len(c) < 8:
                continue
            out.append({"source": "swe", "instance": d.name, "turn": i, "prompt": p, "completion": c})
            used += 1
        if len({s["instance"] for s in out}) >= n_instances:
            break
    return out


def gsm_samples(tok, n, seed):
    rows = [json.loads(l) for l in open("/jfs/liuhanzuo/cot-research/gsm8k-27b/traces-test-1024.jsonl")]
    random.Random(seed).shuffle(rows)
    return [{"source": "gsm8k", "prompt": tok(build_prompt(tok, r["question"]), add_special_tokens=False)["input_ids"],
             "completion": tok(r["completion"], add_special_tokens=False)["input_ids"]} for r in rows[:n]]


@torch.no_grad()
def base_metrics(model, mtp, sample, eos, depths=3):
    ids = torch.tensor([sample["prompt"] + sample["completion"] + [eos]], device="cuda")
    n, start = ids.shape[1], len(sample["prompt"]) - 1          # position start predicts the first completion token
    positions = torch.arange(n, device="cuda")[None]
    hidden = model.model(input_ids=ids, position_ids=positions, use_cache=False).last_hidden_state
    span = torch.arange(start, n - 1, device="cuda")
    main = model.lm_head(hidden[0, span]).argmax(-1) == ids[0, span + 1]
    result = {"ar_hits": int(main.sum()), "ar_total": len(span)}
    state = hidden
    for d in range(1, depths + 1):
        tokens = torch.roll(ids, -d, dims=1)
        state = mtp(state, tokens, positions)
        span_d = torch.arange(start, n - 1 - d, device="cuda")
        pred = mtp.lm_head(state[0, span_d].to(mtp.lm_head.weight.dtype)).argmax(-1)
        hits = pred == ids[0, span_d + d + 1]
        result[f"mtp{d}_hits"], result[f"mtp{d}_total"] = int(hits.sum()), len(span_d)
    return result


@torch.no_grad()
def block_metrics(backbone, reader, writer, sample, k, eos, pad):
    batch = collate_blocks([(sample["prompt"], sample["completion"])], k, eos, pad, torch.device("cuda"))
    logits = mtp_block_logits(backbone, reader, writer, batch, k)
    pred, mask = logits.argmax(-1), batch.targets != IGNORE
    out = {}
    for s in range(k):
        m = mask[..., s]
        out[f"slot{s}_hits"] = int((pred[..., s][m] == batch.targets[..., s][m]).sum())
        out[f"slot{s}_total"] = int(m.sum())
    return out


def aggregate(records, prefix_keys):
    agg = {}
    for key in prefix_keys:
        hits = sum(r.get(f"{key}_hits", 0) for r in records)
        total = sum(r.get(f"{key}_total", 0) for r in records)
        agg[key] = hits / total if total else None
    return agg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.8-27B")
    parser.add_argument("--checkpoints", nargs="+", default=[
        "/jfs/liuhanzuo/cot-research/gsm8k/blocks-27b-big2-mtp-std-k2",
        "/jfs/liuhanzuo/cot-research/gsm8k/blocks-27b-big2-mtp-std-k3",
        "/jfs/liuhanzuo/cot-research/gsm8k/blocks-27b-big2-mtp-std-k4"])
    parser.add_argument("--swe-instances", type=int, default=40)
    parser.add_argument("--turns-per-instance", type=int, default=4)
    parser.add_argument("--max-context", type=int, default=12000)
    parser.add_argument("--max-completion", type=int, default=1024)
    parser.add_argument("--gsm-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mtp-weights", help="trained MTP head for the base (uncompressed) chain metrics")
    args = parser.parse_args()
    started = time.monotonic()
    tok = AutoTokenizer.from_pretrained(args.model)
    eos, pad = tok.eos_token_id, tok.pad_token_id
    base = load_causal_lm(args.model).eval()
    mtp = MTPHead.from_checkpoint(args.model, base, weights=args.mtp_weights).eval()
    samples = swe_samples(tok, args.swe_instances, args.turns_per_instance, args.max_context, args.max_completion,
                          args.seed) + gsm_samples(tok, args.gsm_samples, args.seed)
    print(json.dumps({"swe_samples": sum(s["source"] == "swe" for s in samples),
                      "swe_instances": len({s.get("instance") for s in samples if s["source"] == "swe"}),
                      "mean_swe_prompt": sum(len(s["prompt"]) for s in samples if s["source"] == "swe") /
                      max(1, sum(s["source"] == "swe" for s in samples))}), flush=True)
    for s in samples:
        s.update(base_metrics(base, mtp, s, eos))
    report = {"args": vars(args), "base": {}}
    for src in ("swe", "gsm8k"):
        recs = [s for s in samples if s["source"] == src]
        report["base"][src] = aggregate(recs, ["ar", "mtp1", "mtp2", "mtp3"])
    print(json.dumps({"base": report["base"]}), flush=True)

    model = None
    report["compressed"] = {}
    for path in args.checkpoints:
        path = Path(path)
        adapters = torch.load(path / "adapters.pt", map_location="cuda")
        k = adapters["k"]
        name = path.name
        if not (path / "lora").exists():                    # frozen-backbone checkpoint: the base model itself
            if model is not None:
                raise ValueError("put frozen-backbone checkpoints first or evaluate them separately")
            backbone = base
        else:
            if model is None:
                model = PeftModel.from_pretrained(base, path / "lora", adapter_name=name).eval()
            else:
                model.load_adapter(path / "lora", adapter_name=name)
            model.set_adapter(name)
            backbone = model.get_base_model()
        writer = MTPBlockWriter(MTPHead.from_checkpoint(args.model, backbone, dtype=torch.float32), slots=k).eval()
        writer.load_state_dict(adapters["writer"], strict=False)
        reader = build_reader(adapters.get("reader_kind", "residual"), backbone.get_input_embeddings(), k,
                              backbone.config.hidden_size,
                              rank=adapters["reader"]["down"].shape[-1] if "down" in adapters["reader"] else 64).cuda()
        reader.load_state_dict(adapters["reader"], strict=False)
        for s in samples:
            s.update({f"{name}::{key}": v for key, v in block_metrics(backbone, reader, writer, s, k, eos, pad).items()})
        entry = {}
        for src in ("swe", "gsm8k"):
            recs = [{key.split("::", 1)[1]: v for key, v in s.items() if key.startswith(name + "::")}
                    for s in samples if s["source"] == src]
            entry[src] = aggregate(recs, [f"slot{i}" for i in range(k)])
        report["compressed"][name] = {"k": k, **entry}
        print(json.dumps({name: report["compressed"][name]}), flush=True)
        del writer, reader
        torch.cuda.empty_cache()
    report["elapsed_seconds"] = time.monotonic() - started
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
