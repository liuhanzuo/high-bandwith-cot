"""Replay recorded SWE agent conversations through neural/serving.py to reproduce engine failures.

Each recorded instance (messages.json) becomes a session that sends, in order, the prompt before every assistant
turn (native tool template), waiting for the engine's reply before the next one -- the same arrival pattern as
the real agent (prefix-cache hits, rows joining/leaving a batch of up to --max-batch rows). Generated text is
ignored. Every sampling call is checked for non-finite logits (synchronous); on the first one the batch state is
dumped. Usage: replay_engine.py --runs DIR [--model ...] [--mode ar|mtp2]
"""
import argparse
import glob
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from transformers import AutoTokenizer

from neural import serving
from neural.model_loading import load_causal_lm
from neural.mtp import MTPHead

TOOLS = [{"type": "function", "function": {
    "name": "bash", "description": "Run a bash command in /testbed and return its exit code and output (stdout and stderr together). "
                                   "Each call starts a fresh shell: files you write persist, but cd, variables and activated environments do not.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The bash command to run."}},
                   "required": ["command"]}}}]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True)
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.5-2B")
    parser.add_argument("--mode", default="ar", choices=("ar", "mtp2"))
    parser.add_argument("--max-batch", type=int, default=24)
    parser.add_argument("--max-new", type=int, default=512)
    parser.add_argument("--check", action="store_true", help="synchronous non-finite check on every sampling call")
    parser.add_argument("--only", nargs="*", help="replay only these instance ids")
    parser.add_argument("--stop-after", type=int, default=3, help="exit after this many non-finite events")
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_causal_lm(args.model).eval()
    for p in model.parameters():
        p.requires_grad = False
    k = 1 if args.mode == "ar" else 2
    mtp = MTPHead.from_checkpoint(args.model, model).eval() if k > 1 else None
    engine = serving.Engine(model, "chain", k, tok.eos_token_id, mtp=mtp, max_new_tokens=args.max_new,
                            max_batch=args.max_batch)
    bad = {"count": 0}
    if args.check:
        original = engine._choose

        def checked(logits):
            finite = torch.isfinite(logits).all(-1)
            if not bool(finite.all()):
                bad["count"] += 1
                rows = (~finite).nonzero().flatten().tolist()
                info = {"in_prefill": current.get("info"), "nonfinite_rows": rows, "batch_rows": len(engine.rows), "logits_shape": list(logits.shape),
                        "mask_width": None if engine.mask is None else engine.mask.shape[1],
                        "row_info": [{"plen": r.plen, "steps": r.steps, "last": r.last, "sid": r.item.get("sid")}
                                     for r in engine.rows]}
                info["row_info"] = info["row_info"][:3]
                print(json.dumps({"NONFINITE": info}), flush=True)
                if bad["count"] >= args.stop_after:
                    import os
                    os._exit(3)
                logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)
            return original(logits)

        engine._choose = checked
        current = {}
        original_prefill = engine._prefill

        def prefill(sid, ids):
            sess = engine.sessions.get(sid)
            current["info"] = {"sid": sid, "len": len(ids), "snapshot": len(sess.ids) if sess else None,
                               "extends": bool(sess and ids[:len(sess.ids)] == sess.ids)}
            try:
                return original_prefill(sid, ids)
            finally:
                current["info"] = None

        engine._prefill = prefill
    done_events = {}

    def on_done(row, error):
        row.item["error"] = error
        row.item["event"].set()

    engine.on_done = on_done
    threading.Thread(target=engine.loop, daemon=True).start()
    sessions = []
    for path in sorted(glob.glob(f"{args.runs}/*/messages.json")):
        messages = json.loads(Path(path).read_text())
        prompts = []
        for i, m in enumerate(messages):
            if m["role"] == "assistant":
                text = tok.apply_chat_template(messages[:i], tools=TOOLS, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
                prompts.append(tok(text, add_special_tokens=False)["input_ids"])
        if not args.only or Path(path).parent.name in args.only:
            sessions.append((Path(path).parent.name, prompts))
    print(json.dumps({"sessions": len(sessions), "requests": sum(len(p) for _, p in sessions),
                      "max_prompt": max(max(map(len, p)) for _, p in sessions if p)}), flush=True)
    errors = []

    def run(name, prompts):
        for ids in prompts:
            item = {"ids": ids, "sid": f"replay:{name}", "event": threading.Event()}
            engine.submit(item)
            item["event"].wait()
            if item["error"]:
                errors.append((name, len(ids), item["error"][:200]))
                return
        engine.release(f"replay:{name}")

    started = time.monotonic()
    threads = [threading.Thread(target=run, args=s) for s in sessions]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(json.dumps({"elapsed": round(time.monotonic() - started), "nonfinite_events": bad["count"],
                      "errors": errors[:5], "stats": engine.stats}), flush=True)


if __name__ == "__main__":
    main()
