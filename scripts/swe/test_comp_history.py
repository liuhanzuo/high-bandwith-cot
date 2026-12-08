"""Tests for compressed history (neural/comp_history.py, Engine(keep_blocks=True)) on a small model of the family
(default Qwen3.5-2B), greedy decoding, 2026-12-08.

Multi-turn tool conversations, each turn served with the session's compressed history:
* hit-vs-rebuilt: every turn served from the GPU session cache == the same turn with the cache dropped before it (the
  context rebuilt from the CPU segments)
* batched: the conversations interleaved in one batch == one at a time
* segments: the History the server keeps == comp_history.rollout_segments(messages, recorded tokens) (what the trainer
  rebuilds from a rollout)
* teacher forcing: comp_history.layout_states over the whole conversation; the argmax at every scored slot == the
  served (greedy) token
The reader is the mixing reader with small random weights (not the identity-like init), so blocks really mix.
"""
import argparse
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from transformers import AutoTokenizer

from neural.comp_history import flatten, layout_states, rollout_segments, score_targets
from neural.model_loading import load_causal_lm
from neural.mtp import MTPHead, _head
from neural.serving import Engine
from neural.text_blocks import MixingBlockReader

TOOLS = [{"type": "function", "function": {"name": "bash", "description": "Run a bash command.",
                                           "parameters": {"type": "object", "properties": {
                                               "command": {"type": "string"}}, "required": ["command"]}}}]


class Runner:
    def __init__(self, engine):
        self.engine = engine
        engine.on_done = self.done
        threading.Thread(target=engine.loop, daemon=True).start()

    def done(self, row, error):
        item = row.item
        item["tokens"], item["error"], item["finished"] = list(row.tokens), error, row.finished
        item["event"].set()

    def submit(self, ids, text, sid):
        item = {"ids": ids, "text": text, "sid": sid, "event": threading.Event()}
        self.engine.submit(item)
        return item

    def wait(self, item):
        item["event"].wait()
        assert item["error"] is None, item["error"]
        return item


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.5-2B")
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--fp32", action="store_true")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    if args.fp32:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    model = load_causal_lm(args.model, dtype=dtype).eval()
    for p in model.parameters():
        p.requires_grad = False
    eos = tok.eos_token_id
    assert tok.convert_ids_to_tokens(eos) == "<|im_end|>", tok.convert_ids_to_tokens(eos)
    render = lambda msgs: tok.apply_chat_template(msgs, tools=TOOLS, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
    encode = lambda text: tok(text, add_special_tokens=False)["input_ids"]
    tasks = ["List the files in the current directory.", "What is 17 * 23? Check it with bash.",
             "Count the lines of setup.py.", "Print the python version."]
    ok_all = True
    for k in args.k:
        torch.manual_seed(0)
        mtp = MTPHead.from_checkpoint(args.model, model, dtype=dtype).eval()
        hidden = model.config.hidden_size
        reader = MixingBlockReader(model.get_input_embeddings(), k, hidden).cuda()
        with torch.no_grad():
            reader.mix.weight.normal_(0, 0.3 * reader.mix.weight.shape[1] ** -0.5)
            reader.down.weight.normal_(0, 0.3 * reader.down.weight.shape[1] ** -0.5)
        reader.eval()

        def engine():
            return Engine(model, "compressed", k, eos, mtp=mtp, reader=reader, max_new_tokens=args.max_new,
                          temperature=0.0, max_batch=8, token_budget=400_000, prefill_chunk=256, keep_blocks=True,
                          encode=encode, detok=lambda t: tok.decode(t, skip_special_tokens=True))

        def converse(run, sid, i, drop_cache=False, record=None):
            """one conversation; returns (messages, [(tokens, finished)], [history kinds])"""
            msgs = [{"role": "system", "content": "You solve tasks with the bash tool. Keep replies short."},
                    {"role": "user", "content": tasks[i]}]
            turns, kinds = [], []
            for t in range(args.turns):
                if drop_cache and t:
                    run.engine.run_between_steps(lambda: run.engine.sessions.clear())
                text = render(msgs)
                item = run.wait(run.submit(encode(text), text, sid))
                turns.append((item["tokens"], item["finished"]))
                kinds.append(item["history"])
                if record is not None:
                    record.append(item)
                msgs = msgs + [{"role": "assistant", "content": tok.decode(item["tokens"], skip_special_tokens=True)}]
                if not item["finished"]:
                    break
                msgs = msgs + [{"role": "tool", "content": f"exit_code: 0\noutput line {t} of task {i}\n" * (3 + 5 * t)}]
            return msgs, turns, kinds

        run = Runner(engine())
        seq = [converse(run, f"a{i}", i) for i in range(len(tasks))]
        hist_ok = sum(run.engine.histories.get(f"a{i}") is not None for i in range(len(tasks)))
        # segments the server keeps == what the trainer rebuilds
        seg_same = 0
        for i, (msgs, turns, kinds) in enumerate(seq):
            if not turns[-1][1]:
                continue
            mine = rollout_segments(tok, msgs, turns, k, eos, render)
            seg_same += mine == run.engine.histories[f"a{i}"].segments
        rebuilt = [converse(run, f"b{i}", i, drop_cache=True) for i in range(len(tasks))]
        run2 = Runner(engine())
        threads, batched = [], [None] * len(tasks)

        def go(i):
            batched[i] = converse(run2, f"c{i}", i)
        for i in range(len(tasks)):
            threads.append(threading.Thread(target=go, args=(i,)))
            threads[-1].start()
        for th in threads:
            th.join()
        same = lambda xs, ys: sum(a[1] == b[1] for a, b in zip(xs, ys))
        # teacher forcing over each whole conversation
        agree = total = 0
        worst = []
        with torch.no_grad():
            for i, (msgs, turns, kinds) in enumerate(seq):
                segments = rollout_segments(tok, msgs, turns, k, eos, render)
                fl = flatten(segments, k)
                states = layout_states(model.model, reader, mtp, fl, k, "cuda")
                for q, d, target in score_targets(fl, k):
                    st = states[d][0, q]
                    logits = model.lm_head(st) if d == 0 else _head(mtp, st[None])[0]
                    agree += int(logits.argmax()) == target
                    total += 1
                    if int(logits.argmax()) != target:
                        top = logits.float().topk(2).values
                        worst.append(round(float(top[0] - top[1]), 4))
        res = dict(k=k, turns=[len(t) for _, t, _ in seq], stopped=[sum(f for _, f in t) for _, t, _ in seq],
                   kinds=[kd for _, _, kd in seq], kinds_rebuilt=[kd for _, _, kd in rebuilt],
                   hit_vs_rebuilt=f"{same(seq, rebuilt)}/{len(seq)}", batched_vs_single=f"{same(seq, batched)}/{len(seq)}",
                   segments_equal=f"{seg_same}/{sum(t[-1][1] for _, t, _ in seq)}", histories_kept=hist_ok,
                   teacher_forcing=f"{agree}/{total}", mismatch_top2_gaps=worst[:10],
                   stats={key: v for key, v in run.engine.stats.items() if key.startswith(("history", "prefix", "fed", "flat"))})
        print(json.dumps(res), flush=True)
        ok_all &= same(seq, rebuilt) == len(seq) and agree == total and seg_same == sum(t[-1][1] for _, t, _ in seq)
    print(json.dumps({"all_ok": bool(ok_all)}), flush=True)


if __name__ == "__main__":
    main()
