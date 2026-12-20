"""Tests for the hybrid serving mode (Engine(mode="chain", keep_blocks=True, plain_turn=True)) on a small model of the
family (default Qwen3.5-2B), greedy decoding, 2026-12-08 (plain_recent cases WRITE:BLOCK:N added the same day;
tool-response compression WRITE:BLOCK:N:T 2026-12-09, T = 1 compress_tools, T >= 2 + plain_tools = T - 1).

Hybrid: the turn being written is decoded like chain mode (K tokens per step, fed back as K ordinary positions); every
finished turn joins the history as compressed blocks (neural/comp_history.py). Multi-turn tool conversations:
* first turn == plain chain mode (no history yet, so nothing is compressed)
* hit-vs-rebuilt: every turn served from the session's snapshot == the same turn with the caches dropped before it
* batched: the conversations interleaved in one batch == one at a time
* segments: the History the server keeps == comp_history.rollout_segments(messages, recorded tokens)
* teacher forcing, per turn: layout_states over (history as blocks + this call's template text + this turn as
  ordinary tokens); the argmax at every scored slot == the served (greedy) token
The reader is the mixing reader with small random weights, so blocks really mix.
Speculative writing (2026-12-20, case s2:BLOCK..., Engine(mode="spec", plain_turn=True)): the turn is written by lossless
speculative decoding, so greedy it must equal hybrid with 1 token per step on the same history (whole conversations,
"vs_write_k1"); first turn == plain AR; teacher forcing checks the backbone argmax at every token. A sampled run
(temperature 0.7) reports the acceptance histogram and backbone forwards per token. --dist N: distribution check --
one call of a finished conversation (compressed history + tool response) sampled N times by speculative writing and
N times (twice, different seeds) by 1 token per step; total variation and a chi-square two-sample test on the first
1/2/3 tokens, with k1-vs-k1 as the noise floor.
"""
import argparse
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from transformers import AutoTokenizer

from neural.comp_history import TOK, flatten, layout_states, recent_layout, rollout_segments
from neural.masked_lora import HookLoRA, lora_mask
from neural.model_loading import load_causal_lm
from neural.mtp import MTPHead, _head
from neural.serving import Engine, History
from neural.text_blocks import MixingBlockReader
from scripts.swe.test_comp_history import TOOLS, Runner


def dist_check(spec_runner, k1_runner, hist, text, ids, n, m=3):
    """first m tokens of one call (history ``hist`` + ``text``), n samples per arm at temperature 0.7: spec, k1, k1'"""
    from collections import Counter

    def sample(make, seed):
        r = make(temperature=0.7, seed=seed, max_new_tokens=m)

        def setup():
            for j in range(n):
                r.engine.histories[f"d{j}"] = History(hist.text, list(hist.segments))
        r.engine.run_between_steps(setup)
        items = [r.submit(ids, text, f"d{j}") for j in range(n)]
        out = [tuple(r.wait(it)["tokens"][:m]) for it in items]
        return out, r.engine.stats

    def compare(a, b, length):
        ca, cb = Counter(x[:length] for x in a), Counter(x[:length] for x in b)
        keys = sorted(set(ca) | set(cb), key=lambda key: -(ca[key] + cb[key]))
        tv = 0.5 * sum(abs(ca[key] / len(a) - cb[key] / len(b)) for key in keys)
        cells, rest = [], [0, 0]                 # chi-square: categories with < 10 samples pooled
        for key in keys:
            if ca[key] + cb[key] >= 10:
                cells.append((ca[key], cb[key]))
            else:
                rest[0] += ca[key]
                rest[1] += cb[key]
        if sum(rest):
            cells.append(tuple(rest))
        stat = 0.0
        for x, y in cells:
            tot = x + y
            for obs, size in ((x, len(a)), (y, len(b))):
                exp = tot * size / (len(a) + len(b))
                stat += (obs - exp) ** 2 / exp
        df = max(1, len(cells) - 1)
        pval = float(torch.special.gammaincc(torch.tensor(df / 2, dtype=torch.float64),
                                             torch.tensor(stat / 2, dtype=torch.float64)))
        return dict(tv=round(tv, 4), chi2=round(stat, 1), df=df, p=round(pval, 4), categories=len(keys))

    spec_s, st = sample(spec_runner, 11)
    k1_s, _ = sample(k1_runner, 12)
    k1b_s, _ = sample(k1_runner, 13)
    return dict(n=n, spec_accept_hist=st["accept_hist"],
                spec_vs_k1={length: compare(spec_s, k1_s, length) for length in range(1, m + 1)},
                k1_vs_k1={length: compare(k1b_s, k1_s, length) for length in range(1, m + 1)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.5-2B")
    ap.add_argument("--cases", nargs="+", default=["2:2", "3:3", "1:2"],
                    help="WRITE:BLOCK[:N[:T]] = tokens written per step : history block width [: last N turns read as "
                         "ordinary tokens (plain_recent) [: tool responses 1 = compressed, 2 = compressed except the "
                         "ones after the last turn]]")
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--block-lora", action="store_true",
                    help="a random LoRA (HookLoRA) applied at history-block positions only (Engine(block_lora=True))")
    ap.add_argument("--dist", type=int, default=0, help="spec cases: samples per arm for the distribution check")
    ap.add_argument("--tool-kind", default="all", choices=["all", "reads"],
                    help="compress_tools: 'all' every tool response, 'reads' only what is not file content")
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
    render = lambda msgs: tok.apply_chat_template(msgs, tools=TOOLS, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
    encode = lambda text: tok(text, add_special_tokens=False)["input_ids"]
    detok = lambda t: tok.decode(t, skip_special_tokens=True)
    tasks = ["cat the file a.py in the current directory.", "What is 17 * 23? Check it with bash.",
             "sed -n 1,20p the file a.py, then grep for 'def' in a.py.", "Print the python version."]
    ok_all = True
    for case in args.cases:
        spec = case.startswith("s")                         # s2:...: speculative writing (verified K=2)
        k, bk, *rest = map(int, case.lstrip("s").split(":"))  # k = tokens written per step, bk = history block width
        kk = 1 if spec else k                               # tokens per step of the equivalent unverified writer
        nr = rest[0] if rest else 0                         # plain_recent
        tt = rest[1] if len(rest) > 1 else 0                # tool responses
        torch.manual_seed(0)
        mtp = MTPHead.from_checkpoint(args.model, model, dtype=dtype).eval()
        reader = MixingBlockReader(model.get_input_embeddings(), bk, model.config.hidden_size).cuda()
        with torch.no_grad():
            reader.mix.weight.normal_(0, 0.3 * reader.mix.weight.shape[1] ** -0.5)
            reader.down.weight.normal_(0, 0.3 * reader.down.weight.shape[1] ** -0.5)
        reader.eval()
        if args.block_lora:                     # random rank-8 LoRA on every projection, big enough to matter
            g = torch.Generator().manual_seed(1)
            ab = {}
            for name, mod in model.named_modules():
                if isinstance(mod, torch.nn.Linear) and name.split(".")[-1] in (
                        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv",
                        "in_proj_z", "out_proj") and ".layers." in name and "mtp" not in name:
                    out_f, in_f = mod.weight.shape
                    ab[name] = (torch.randn(8, in_f, generator=g).cuda() * in_f ** -0.5,
                                torch.randn(out_f, 8, generator=g).cuda() * 0.5 * float(mod.weight.float().std()))
            hooks = HookLoRA(model)
            n_hooked = hooks.set(ab)
        common = dict(max_new_tokens=args.max_new, temperature=0.0, max_batch=8, token_budget=400_000,
                      prefill_chunk=256)

        def hybrid(mode="spec" if spec else "chain", write=k, **over):
            return Engine(model, mode, write, eos, mtp=mtp, reader=reader, keep_blocks=True, plain_turn=True,
                          block_k=bk, plain_recent=nr, block_lora=args.block_lora,
                          compress_tools=(args.tool_kind if tt >= 1 else False), plain_tools=max(0, tt - 1),
                          encode=encode, detok=detok, **{**common, **over})

        def converse(run, sid, i, drop_cache=False):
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
                msgs = msgs + [{"role": "assistant", "content": detok(item["tokens"])}]
                if not item["finished"]:
                    break
                msgs = msgs + [{"role": "tool", "content": f"exit_code: 0\noutput line {t} of task {i}\n" * (3 + 5 * t)}]
            return msgs, turns, kinds

        run = Runner(hybrid())
        seq = [converse(run, f"a{i}", i) for i in range(len(tasks))]
        # first turn == plain chain mode
        chain = Runner(Engine(model, "chain", kk, eos, mtp=mtp if kk > 1 else None, **common))
        first_same = 0
        for i, (msgs, turns, _) in enumerate(seq):
            text = render(msgs[:2])
            first_same += chain.wait(chain.submit(encode(text), text, f"p{i}"))["tokens"] == turns[0][0]
        # segments the server keeps == what the trainer rebuilds
        seg_same = n_stopped = 0
        for i, (msgs, turns, _) in enumerate(seq):
            if not turns[-1][1]:
                continue
            n_stopped += 1
            seg_same += (rollout_segments(tok, msgs, turns, bk, eos, render,
                                          tools=args.tool_kind if tt >= 1 else False)
                         == run.engine.histories[f"a{i}"].segments)
        rebuilt = [converse(run, f"b{i}", i, drop_cache=True) for i in range(len(tasks))]
        run2 = Runner(hybrid())
        batched = [None] * len(tasks)

        def go(i):
            batched[i] = converse(run2, f"c{i}", i)
        threads = [threading.Thread(target=go, args=(i,)) for i in range(len(tasks))]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        same = lambda xs, ys: sum(a[1] == b[1] for a, b in zip(xs, ys))
        vs_k1 = sampled = None
        if spec:                    # lossless: the whole conversation == hybrid writing 1 token per step
            run1 = Runner(hybrid("chain", 1))
            ref = [converse(run1, f"r{i}", i) for i in range(len(tasks))]
            vs_k1 = same(seq, ref)
            run_s = Runner(hybrid(temperature=0.7, seed=3))
            for i in range(len(tasks)):
                converse(run_s, f"t{i}", i)
            st = run_s.engine.stats
            sampled = dict(accept_hist=st["accept_hist"], tokens=st["generated_tokens"],
                           steps_per_token=round(st["forward_steps"] / max(1, st["generated_tokens"]), 3),
                           history={key: v for key, v in st.items() if key.startswith("history")})
            if args.dist:
                i0 = next(i for i, (_, t, _) in enumerate(seq) if t[-1][1] and len(t) >= 2)
                hist0, text0 = run.engine.histories[f"a{i0}"], render(seq[i0][0])
                sampled["dist"] = dist_check(lambda **o: Runner(hybrid(**o)), lambda **o: Runner(hybrid("chain", 1, **o)),
                                             hist0, text0, encode(text0), args.dist)
        # teacher forcing, one forward per turn: history blocks + template text + this turn as ordinary tokens
        agree = total = 0
        worst = []
        with torch.no_grad():
            for msgs, turns, _ in seq:
                for t, (toks, stopped) in enumerate(turns):
                    # segments up to this call's template text (turn t itself marked stopped only so that
                    # rollout_segments accepts a cut turn; its blocks are dropped)
                    hist = rollout_segments(tok, msgs[:3 + 2 * t], turns[:t] + [(toks, True)], bk, eos, render,
                                            tools=args.tool_kind if tt >= 1 else False)
                    prefix = hist[:-1]                               # ... + this call's template text segments
                    if nr or tt >= 2:
                        prefix = recent_layout(prefix, nr, max(0, tt - 1))[0]
                    seq_t = list(toks) + ([eos] if stopped else [])
                    fl = flatten(prefix + [(TOK, seq_t)], bk)
                    P = len(flatten(prefix, bk).flat)                # fed index of the turn's first token
                    with lora_mask(torch.tensor(fl.kind, device="cuda")[None] if args.block_lora else None):
                        states = layout_states(model.model, reader, mtp, fl, kk, "cuda")
                    for j in range(0, len(seq_t), kk):
                        q = P - 1 + j
                        for d in range(kk):
                            if j + d >= len(seq_t):
                                break
                            st = states[d][0, q]
                            logits = model.lm_head(st) if d == 0 else _head(mtp, st[None])[0]
                            hit = int(logits.argmax()) == seq_t[j + d]
                            agree += hit
                            total += 1
                            if not hit:
                                top = logits.float().topk(2).values
                                worst.append(round(float(top[0] - top[1]), 4))
        if args.block_lora:
            hooks.set({})
        n_tblk = sum(sg[0] == "tblk" for h in run.engine.histories.values() for sg in h.segments)
        res = dict(write_k=k, spec=spec, block_k=bk, plain_recent=nr, tools=tt, tool_block_segments=n_tblk, block_lora=n_hooked if args.block_lora else 0, turns=[len(t) for _, t, _ in seq], stopped=[sum(f for _, f in t) for _, t, _ in seq],
                   kinds=[kd for _, _, kd in seq], kinds_rebuilt=[kd for _, _, kd in rebuilt],
                   first_turn_vs_chain=f"{first_same}/{len(seq)}",
                   hit_vs_rebuilt=f"{same(seq, rebuilt)}/{len(seq)}", batched_vs_single=f"{same(seq, batched)}/{len(seq)}",
                   segments_equal=f"{seg_same}/{n_stopped}", teacher_forcing=f"{agree}/{total}",
                   mismatch_top2_gaps=worst[:10],
                   **({"vs_write_k1": f"{vs_k1}/{len(seq)}", "sampled": sampled,
                       "greedy_accept_hist": run.engine.stats["accept_hist"],
                       "greedy_steps_per_token": round(run.engine.stats["forward_steps"]
                                                       / max(1, run.engine.stats["generated_tokens"]), 3)}
                      if spec else {}),
                   stats={key: v for key, v in run.engine.stats.items() if key.startswith(("history", "prefix", "fed", "flat"))})
        print(json.dumps(res), flush=True)
        ok_all &= (first_same == len(seq) and same(seq, rebuilt) == len(seq) and same(seq, batched) == len(seq)
                   and agree == total and seg_same == n_stopped and (not spec or vs_k1 == len(seq)))
    print(json.dumps({"all_ok": bool(ok_all)}), flush=True)


if __name__ == "__main__":
    main()
