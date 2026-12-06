"""Equivalence tests for neural/serving.py (continuous batching + per-session prefix cache) against the offline
decoders in neural/mtp.py, greedy decoding, on a small model of the same family (default Qwen3.5-2B).

* single:  engine with one request at a time == offline batch-1 decoding (exact up to bf16 noise)
* batched: staggered arrivals, rows of very different lengths share the padded batch
* prefix:  2-turn agent conversation; turn 2 with the session snapshot == turn 2 prefilled from scratch
Modes: chain k=1 (AR), chain k=2 (MTP no-verify), compressed k=2 (fresh writer/reader), adaptive K, and spec K
(lossless speculative decoding, compared against AR; its stats show tokens per backbone forward).
Agreement = fraction of identical outputs and mean first-divergence position (bf16 batch-shape noise can flip a
near-tie argmax; a real bug shows up as early divergence on most rows)."""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from transformers import AutoTokenizer

from neural.model_loading import load_causal_lm
from neural.adaptive import AdaptiveMTPDecoder
from neural.mtp import MTPBlockWriter, MTPHead, mtp_block_generate, mtp_chain_generate
from neural.serving import Engine
from neural.text_blocks import MixingBlockReader


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def report(name, got, want):
    same = sum(g == w for g, w in zip(got, want))
    diffs = [first_diff(g, w) for g, w in zip(got, want)]
    diffs = [d for d in diffs if d is not None]
    print(json.dumps({"test": name, "identical": f"{same}/{len(want)}",
                      "first_divergence": diffs, "mean_len": sum(map(len, want)) / len(want)}), flush=True)
    return same, len(want)


class Runner:
    def __init__(self, engine):
        self.engine = engine
        self.results = {}
        engine.on_done = self.done
        threading.Thread(target=engine.loop, daemon=True).start()

    def done(self, row, error):
        item = row.item
        item["tokens"], item["error"], item["steps"] = row.tokens, error, row.steps
        item["event"].set()

    def submit(self, ids, sid=None):
        item = {"ids": ids, "sid": sid, "event": threading.Event()}
        self.engine.submit(item)
        return item

    def wait(self, items):
        for item in items:
            item["event"].wait()
            assert item["error"] is None, item["error"]
        return [item["tokens"] for item in items]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.5-2B")
    parser.add_argument("--max-new", type=int, default=96)
    parser.add_argument("--modes", nargs="+", default=["ar", "mtp2", "comp2"])
    parser.add_argument("--fp32", action="store_true", help="float32 weights: removes bf16 near-tie flips")
    parser.add_argument("--tau", type=float, default=0.6, help="adaptK: confidence threshold")
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    if args.fp32:      # cuDNN convolutions default to TF32: the multi-token DeltaNet conv (F.conv1d) would then differ
        torch.backends.cudnn.allow_tf32 = False         # from the 1-token reference path by ~1e-3 (spec vs AR)
    model = load_causal_lm(args.model, dtype=dtype).eval()
    for p in model.parameters():
        p.requires_grad = False
    mtp = MTPHead.from_checkpoint(args.model, model, dtype=dtype).eval()
    eos, pad = tok.eos_token_id, tok.pad_token_id
    hidden = model.config.hidden_size
    questions = [json.loads(l)["question"] for l in open("/jfs/liuhanzuo/datasets/gsm8k/test.jsonl")][:6]
    long_doc = open(Path(__file__).resolve().parents[2] / "neural" / "serving.py").read()
    prompts = []
    for i, q in enumerate(questions):
        content = q if i % 2 == 0 else (long_doc[: 3000 * i] + "\n\nQuestion: " + q)
        prompts.append(tok(tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False),
                           add_special_tokens=False)["input_ids"])
    print(json.dumps({"prompt_lengths": [len(p) for p in prompts]}), flush=True)
    tools = [{"type": "function", "function": {"name": "bash", "description": "Run a bash command.",
                                               "parameters": {"type": "object", "properties": {
                                                   "command": {"type": "string"}}, "required": ["command"]}}}]
    totals = [0, 0]
    for mode in args.modes:
        # ar | mtpK | compK | adaptK | specK (lossless speculative decoding: must equal AR)
        k = 1 if mode == "ar" else int(mode[5:] if mode.startswith("adapt") else mode[4:] if mode.startswith("spec")
                                       else mode.lstrip("mtpcomp"))
        reader = None
        if mode.startswith("spec"):
            offline = lambda ps: mtp_chain_generate(model, mtp, ps, 1, eos, pad, args.max_new, "cuda")[0]
        elif mode.startswith("adapt"):
            decoder = AdaptiveMTPDecoder(model, mtp, k, eos)
            offline = lambda ps, d=decoder: d.generate([list(p) for p in ps], args.tau, args.max_new)[0]
        elif mode.startswith("comp"):
            writer = MTPBlockWriter(mtp, slots=k)
            reader = MixingBlockReader(model.get_input_embeddings(), k, hidden).cuda().to(dtype)
            offline = lambda ps, k=k, w=writer, r=reader: mtp_block_generate(model, w, r, ps, k, eos, pad, args.max_new,
                                                                             "cuda")[0]
        else:
            offline = lambda ps, k=k: mtp_chain_generate(model, mtp, ps, k, eos, pad, args.max_new, "cuda")[0]
        kind = ("compressed" if mode.startswith("comp") else "adaptive" if mode.startswith("adapt")
                else "spec" if mode.startswith("spec") else "chain")
        engine = Engine(model, kind, k, eos, mtp=mtp if k > 1 else None, tau=args.tau,
                        reader=reader, max_new_tokens=args.max_new, temperature=0.0, max_batch=8,
                        token_budget=400_000, prefill_chunk=1024)     # small chunk: exercises chunked prefill
        run = Runner(engine)
        want = [offline([p])[0] for p in prompts]
        got = [run.wait([run.submit(p)])[0] for p in prompts]
        totals = [a + b for a, b in zip(totals, report(f"{mode}/single", got, want))]
        items = []
        for p in prompts:                                   # staggered arrivals while others decode
            items.append(run.submit(p))
            time.sleep(0.15)
        totals = [a + b for a, b in zip(totals, report(f"{mode}/batched", run.wait(items), want))]
        # agent-style prefix test: native tools, two turns, same session
        convs, turn2 = [], []
        for i, q in enumerate(questions[:4]):
            msgs = [{"role": "system", "content": "You solve tasks with the bash tool."},
                    {"role": "user", "content": q + ("\n" + long_doc[:2000 * i] if i else "")}]
            ids1 = tok(tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False), add_special_tokens=False)["input_ids"]
            convs.append((msgs, ids1))
        first = run.wait([run.submit(ids1, sid=f"s{i}") for i, (_, ids1) in enumerate(convs)])
        for i, ((msgs, ids1), toks) in enumerate(zip(convs, first)):
            msgs = msgs + [{"role": "assistant", "content": tok.decode(toks, skip_special_tokens=True)},
                           {"role": "tool", "content": f"exit_code: 0\nresult line {i}\n" * 20}]
            ids2 = tok(tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False), add_special_tokens=False)["input_ids"]
            assert ids2[:len(ids1)] == ids1, f"template is not prefix-stable for conversation {i}"
            turn2.append(ids2)
        hits0 = engine.stats["prefix_hits"]
        cached = run.wait([run.submit(ids2, sid=f"s{i}") for i, ids2 in enumerate(turn2)])
        hits = engine.stats["prefix_hits"] - hits0
        fresh = run.wait([run.submit(ids2) for ids2 in turn2])
        want2 = [offline([ids2])[0] for ids2 in turn2]
        print(json.dumps({"mode": mode, "prefix_hits": hits, "of": len(turn2),
                          "prefill_tokens": engine.stats["prefill_tokens"]}), flush=True)
        totals = [a + b for a, b in zip(totals, report(f"{mode}/prefix-vs-fresh", cached, fresh))]
        totals = [a + b for a, b in zip(totals, report(f"{mode}/prefix-vs-offline", cached, want2))]
        assert hits == len(turn2), "prefix cache was not used"
        print(json.dumps({"mode": mode, "stats": engine.stats}), flush=True)
    print(json.dumps({"identical_total": f"{totals[0]}/{totals[1]}"}))


if __name__ == "__main__":
    main()
