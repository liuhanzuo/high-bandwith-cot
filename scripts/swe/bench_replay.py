"""Model-side speed on identical conversations (2026-12-09): recorded SWE agent conversations are replayed through
neural/serving.py, built exactly as scripts/swe/block_server.py builds it, with every arm FORCED to write the recorded
reply tokens -- the same calls, the same reply tokens and the same tool outputs for every arm, and tool outputs arrive
at once (no sandbox). What differs between arms is only how a reply is written (1 or K tokens per backbone step) and
how the history is read (ordinary tokens or K-token blocks). Sampling still runs at every slot (its result is replaced
by the recorded token), so a step costs what it costs when serving.

One arm per process (a job runs the arms one after another on the same GPU):
  bench_replay.py --arm ar|mtp|hybrid [--k K] [--ckpt DIR] [--block-lora] [--compress-tools] [--plain-tools N]
                  [--lora A,B] [--run swe-ar-dpo-r2b] [--stride 4] --loads 1:3 8:8 24:24 [--calibrate 8:8 [--bracket]]
                  --output FILE
--ckpt (hybrid): reader.pt, mtp_head.pt and, with --block-lora, lora/ (speed depends on their shapes only).
--loads C:N = the first N conversations (every --stride-th instance of --run, sorted by id), C running at a time; a
conversation = all its calls in order, each sent when the previous reply is back, as the agent does.
Reported per load: wall seconds, reply tokens per second, time inside _admit (prefill of the new suffix + joining the
batch) and inside _step (decoding), request latencies, engine statistics; every reply is checked against the recording.
"""
import argparse
import json
import queue
import socket
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

RESULTS = Path("/jfs/liuhanzuo/cot-research/swe/results")


def conversations(tok, args, close):
    """[(instance, [{ids, text, forced}])]: the prompt before every assistant turn and the tokens of that turn as the
    chat template renders it (what the served history of the next call must start with)"""
    import run_swe_agent as agent

    def render(msgs, gen=True):
        return tok.apply_chat_template(msgs, tools=agent.TOOLS, tokenize=False, add_generation_prompt=gen,
                                       enable_thinking=False)

    def encode(text):
        return tok(text, add_special_tokens=False)["input_ids"]
    need = max(n for _, n in args.loads)
    out, cut = [], 0
    for path in sorted((RESULTS / args.run).glob("*/messages.json"))[::args.stride]:
        msgs = json.loads(path.read_text())
        turns = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        if args.max_calls:
            turns = turns[:args.max_calls]
        texts = [render(msgs[:i]) for i in turns]
        calls = []
        for j, i in enumerate(turns):
            nxt = texts[j + 1] if j + 1 < len(turns) else render(msgs[:i + 1], gen=False)
            reply = nxt[len(texts[j]):].split("<|im_end|>")[0]
            forced = encode(reply)
            if not nxt.startswith(texts[j]) or close(tok.decode(forced, skip_special_tokens=True)) != reply + "<|im_end|>":
                cut += 1                       # the template does not render this turn as a continuation: stop here
                break
            calls.append({"ids": encode(texts[j]), "text": texts[j], "forced": forced})
        if len(calls) >= 2:
            out.append((path.parent.name, calls))
        if len(out) == need:
            break
    assert len(out) == need, f"only {len(out)} conversations"
    return out, cut


class Forcer:
    """replaces every sampled token by the recorded one and times _admit / _step (synchronized at their ends)"""

    def __init__(self, engine, eos):
        self.engine, self.eos, self.by_sid = engine, eos, {}
        self.item, self.slot = None, 0
        self.seconds = {"admit": 0.0, "step": 0.0}
        self.sample = engine._choose
        engine._choose = self.choose
        prefill, mixed, step, admit = engine._prefill, engine._prefill_mixed, engine._step, engine._admit

        def forced_prefill(sid, ids):
            self.item, self.slot = self.by_sid[sid], 0
            try:
                return prefill(sid, ids)
            finally:
                self.item = None

        def forced_mixed(item):
            self.item, self.slot = item, 0
            try:
                return mixed(item)
            finally:
                self.item = None

        def forced_step():
            self.item, self.slot = None, 0
            return self.timed("step", step)

        engine._prefill, engine._prefill_mixed = forced_prefill, forced_mixed
        engine._step, engine._admit = forced_step, lambda items: self.timed("admit", admit, items)

    def timed(self, name, fn, *a):
        start = time.perf_counter()
        try:
            return fn(*a)
        finally:
            torch.cuda.synchronize()
            self.seconds[name] += time.perf_counter() - start

    def choose(self, logits):
        token = self.sample(logits)                      # pay for sampling, as the server does
        d, self.slot = self.slot, self.slot + 1
        if self.item is not None:                        # prefill of one request: its first block
            rows = [(self.item["forced"], 0)]
        else:                                            # a step: row.tokens already holds the block fed in it
            rows = [(r.item["forced"], len(r.tokens)) for r in self.engine.rows]
        assert len(rows) == token.shape[0], (len(rows), tuple(token.shape))
        return torch.tensor([f[o + d] if o + d < len(f) else self.eos for f, o in rows], device=token.device,
                            dtype=token.dtype)


def run_load(engine, forcer, convs, concurrency):
    todo = queue.Queue()
    for conv in convs:
        todo.put(conv)
    latencies, errors, wrong = [], [], []

    def worker():
        while True:
            try:
                name, calls = todo.get_nowait()
            except queue.Empty:
                return
            sid = f"bench:{name}"
            for n, call in enumerate(calls):
                item = {"ids": call["ids"], "text": call["text"], "sid": sid, "forced": call["forced"],
                        "event": threading.Event()}
                forcer.by_sid[sid] = item
                start = time.perf_counter()
                engine.submit(item)
                item["event"].wait()
                latencies.append(time.perf_counter() - start)
                if item.get("error"):
                    errors.append((name, n, str(item["error"])[:200]))
                    break
                if list(item["row"].tokens) != call["forced"] or not item["row"].finished:
                    wrong.append((name, n))
            engine.release(sid)

    before = dict(engine.stats)
    forcer.seconds = {"admit": 0.0, "step": 0.0}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    delta = {k: v - before[k] for k, v in engine.stats.items() if isinstance(v, int) and k != "max_rows"}
    latencies.sort()
    return {"concurrency": concurrency, "conversations": len(convs), "seconds": round(seconds, 1),
            "tokens_per_second": round(delta["generated_tokens"] / seconds, 1),
            "admit_seconds": round(forcer.seconds["admit"], 1), "step_seconds": round(forcer.seconds["step"], 1),
            "step_ms": round(forcer.seconds["step"] / max(1, delta["engine_steps"]) * 1000, 1),
            "request_seconds": {"mean": round(statistics.mean(latencies), 2),
                                "median": round(latencies[len(latencies) // 2], 2),
                                "p90": round(latencies[int(len(latencies) * 0.9)], 2)},
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
            **delta, "wrong_replies": len(wrong), "failed": errors[:5]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=("ar", "mtp", "hybrid"))
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.8-27B")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--ckpt", help="hybrid: directory with reader.pt, mtp_head.pt (and lora/ for --block-lora)")
    parser.add_argument("--reader-weights", help="hybrid without --ckpt")
    parser.add_argument("--block-lora", action="store_true")
    parser.add_argument("--compress-tools", action="store_true")
    parser.add_argument("--plain-tools", type=int, default=0)
    parser.add_argument("--lora", help="adapters merged into the backbone first (comma-separated), as served")
    parser.add_argument("--run", default="swe-ar-dpo-r2b")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--max-calls", type=int, default=0, help="only the first N calls of each conversation (tests)")
    parser.add_argument("--loads", nargs="+", default=["1:3", "8:8", "24:24"], help="CONCURRENCY:CONVERSATIONS")
    parser.add_argument("--max-batch", type=int, default=24)
    parser.add_argument("--token-budget", type=int, default=1_200_000)
    parser.add_argument("--session-budget-gib", type=float, default=80.0)
    parser.add_argument("--calibrate", default="", help="C:N -- afterwards, the same load decoded by an AR engine on "
                        "the same backbone and GPU (block-LoRA hooks stay off outside block positions)")
    parser.add_argument("--bracket", action="store_true", help="with --calibrate: the AR reference before the "
                        "loads as well (ar_same_gpu_before), so a drift of the machine during the job shows")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    assert args.calibrate or not args.bracket, "--bracket needs --calibrate"
    args.loads = [tuple(int(x) for x in load.split(":")) for load in args.loads]
    import block_server
    from neural.comp_history import closed_text
    from neural.masked_lora import HookLoRA
    hybrid = args.arm == "hybrid"
    ckpt = Path(args.ckpt) if args.ckpt else None
    served = argparse.Namespace(
        model=args.model, mode={"ar": "ar", "mtp": "mtp-noverify", "hybrid": "hybrid"}[args.arm], k=args.k, tau=0.9,
        write_k=None, block_lora=args.block_lora, plain_recent=0, compress_tools=args.compress_tools,
        plain_tools=args.plain_tools, checkpoint=None, keep_blocks=hybrid,
        reader_weights=(str(ckpt / "reader.pt") if ckpt else args.reader_weights) if hybrid else None,
        mtp_weights=str(ckpt / "mtp_head.pt") if hybrid and ckpt and (ckpt / "mtp_head.pt").exists() else None,
        lora=args.lora, lora_watch=None,
        max_new_tokens=10**6, temperature=0.7, top_k=20, top_p=0.8, max_batch=args.max_batch,
        token_budget=args.token_budget, prefill_chunk=8192, session_budget_gib=args.session_budget_gib, seed=0,
        thinking=False)
    load_start = time.perf_counter()
    tok, engine = block_server.build_engine(served)
    engine.on_done = block_server.on_done
    hooked = 0
    if args.block_lora:                                  # as block_server.main does for --block-lora --lora-watch
        swap = block_server.LoraSwap(engine.backbone, engine, hooks=HookLoRA(engine.backbone))
        hooked = swap.apply(str(ckpt / "lora"), 0)
    loaded_gib = round(torch.cuda.memory_allocated() / 2**30, 1)        # weights (+ hooks), before any cache
    convs, cut = conversations(tok, args, closed_text)
    forcer = Forcer(engine, tok.eos_token_id)
    threading.Thread(target=engine.loop, daemon=True).start()
    print(json.dumps({"arm": args.arm, "k": engine.k if args.arm != "ar" else 1, "load_seconds": round(time.perf_counter() - load_start),
                      "block_lora_modules": hooked, "conversations": len(convs), "cut_conversations": cut,
                      "calls": [len(c) for _, c in convs],
                      "reply_tokens": sum(len(x["forced"]) for _, c in convs for x in c)}), flush=True)
    warm = [(name + ":warm", calls[:3]) for name, calls in convs[:2]]       # kernels, allocator, compiled paths
    print(json.dumps({"warmup": run_load(engine, forcer, warm, 2)}), flush=True)
    report = {"args": {k: v for k, v in vars(args).items()}, "served": vars(served), "block_lora_modules": hooked,
              "cut_conversations": cut, "gpu": torch.cuda.get_device_name(0), "host": socket.gethostname(),
              "loaded_gib": loaded_gib, "loads": []}
    reference_engine = []

    def reference(key):               # AR on the same GPU, weights and conversations: the within-job reference
        from neural.serving import Engine
        concurrency, n = (int(x) for x in args.calibrate.split(":"))
        torch.cuda.empty_cache()
        if not reference_engine:
            ar = Engine(engine.backbone, "chain", 1, tok.eos_token_id, max_new_tokens=10**6, temperature=0.7,
                        top_k=20, top_p=0.8, seed=0, max_batch=args.max_batch, token_budget=args.token_budget,
                        prefill_chunk=8192, session_budget_bytes=int(args.session_budget_gib * 2**30),
                        on_done=block_server.on_done)
            reference_engine.extend([ar, Forcer(ar, tok.eos_token_id)])
            threading.Thread(target=ar.loop, daemon=True).start()
        ar, ar_forcer = reference_engine
        run_load(ar, ar_forcer, warm, 2)
        report[key] = run_load(ar, ar_forcer, convs[:n], concurrency)
        print(json.dumps({key: report[key]}), flush=True)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
        torch.cuda.empty_cache()

    if args.bracket:
        reference("ar_same_gpu_before")
        run_load(engine, forcer, warm, 2)
    for concurrency, n in args.loads:
        entry = run_load(engine, forcer, convs[:n], concurrency)
        report["loads"].append(entry)
        print(json.dumps(entry), flush=True)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    if args.calibrate:
        reference("ar_same_gpu")
    sys.stdout.flush()
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
