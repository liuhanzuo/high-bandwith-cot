"""OpenAI-style chat server for Qwen3.8-27B block decoding, for scripts/swe/run_swe_agent.py
(POST /v1/chat/completions with optional `tools` and `session_id`, POST /release, GET / for stats). One GPU.

Engine: neural/serving.py -- continuous batching (rows join after their own prefill and leave when done) and a
per-session prompt-prefix cache (an agent call only prefills the new suffix of its history). Decoding is
token-for-token the offline algorithm of each mode (verified in fp32 by scripts/swe/test_engine.py).

Modes (same server code and sampling for every arm):
  ar            plain autoregressive decoding
  mtp-noverify  K tokens per step: backbone token + K-1 chained pretrained-MTP tokens, fed back as K positions
                (no verification, no compression, no training)
  mtp-adaptive  up to K tokens per step from the MTP chain, slot d kept while p(token) >= --tau (neural/adaptive.py)
  compressed    trained K-block checkpoint (LoRA + MTP writer + reader): K tokens per backbone position

Thinking is off by default (enable_thinking=False), matching how the block checkpoints were trained. Tools are
rendered with the model's own chat template (native XML tool calls). Sampling defaults follow Qwen's non-thinking
recommendation and override the request (applied to all arms).
Writes {"url": ...} to --ready-file once loaded; exits when <ready-file dir>/STOP appears (stats in FINAL_STATS.json).
"""
import argparse
import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from transformers import AutoTokenizer

from neural.model_loading import load_causal_lm
from neural.mtp import MTPBlockWriter, MTPHead
from neural.serving import Engine
from neural.text_blocks import build_reader


def build_engine(args):
    model = load_causal_lm(args.model).eval()
    if args.lora:                                            # e.g. an anti-loop DPO adapter (scripts/antiloop/dpo_train.py)
        from peft import PeftModel
        for path in args.lora.split(","):                    # stacked rounds: r1,r2 = merge r1, then r2 on top
            model = PeftModel.from_pretrained(model, path).merge_and_unload().eval()
    hidden = model.config.hidden_size
    tok = AutoTokenizer.from_pretrained(args.model)
    common = dict(max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k,
                  top_p=args.top_p, seed=args.seed, max_batch=args.max_batch, token_budget=args.token_budget,
                  prefill_chunk=args.prefill_chunk, session_budget_bytes=int(args.session_budget_gib * 2**30))
    if args.mode == "compressed":
        from peft import PeftModel
        adapters = torch.load(Path(args.checkpoint) / "adapters.pt", map_location="cuda")
        k = adapters["k"]
        if (Path(args.checkpoint) / "lora").exists():       # frozen-backbone checkpoints have no LoRA
            model = PeftModel.from_pretrained(model, Path(args.checkpoint) / "lora").merge_and_unload().eval()
        writer = MTPBlockWriter(MTPHead.from_checkpoint(args.model, model, dtype=torch.bfloat16), slots=k).eval()
        writer.load_state_dict({key: v.to(torch.bfloat16) for key, v in adapters["writer"].items()}, strict=False)
        kind = adapters.get("reader_kind", "residual")
        rank = adapters["reader"]["down"].shape[-1] if kind == "residual" else 0
        reader = build_reader(kind, model.get_input_embeddings(), k, hidden, rank=rank).cuda()
        reader.load_state_dict(adapters["reader"], strict=False)
        engine = Engine(model, "compressed", k, tok.eos_token_id, mtp=writer.mtp, reader=reader.eval(), **common)
    elif args.mode == "mtp-noverify":
        mtp = MTPHead.from_checkpoint(args.model, model, weights=args.mtp_weights).eval()
        engine = Engine(model, "chain", args.k, tok.eos_token_id, mtp=mtp, **common)
    elif args.mode == "mtp-adaptive":
        mtp = MTPHead.from_checkpoint(args.model, model, weights=args.mtp_weights).eval()
        engine = Engine(model, "adaptive", args.k, tok.eos_token_id, mtp=mtp, tau=args.tau, **common)
    elif args.mode == "mtp-spec":                            # lossless: same output distribution as AR
        mtp = MTPHead.from_checkpoint(args.model, model, weights=args.mtp_weights).eval()
        engine = Engine(model, "spec", args.k, tok.eos_token_id, mtp=mtp, **common)
    else:
        engine = Engine(model, "chain", 1, tok.eos_token_id, **common)
    for p in model.parameters():
        p.requires_grad = False
    return tok, engine


def make_handler(args, tok, engine):
    def encode(body):
        text = tok.apply_chat_template(body["messages"], tools=body.get("tools") or None, tokenize=False,
                                       add_generation_prompt=True, enable_thinking=args.thinking)
        return tok(text, add_special_tokens=False)["input_ids"]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            return

        def reply(self, code, payload):
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply(200, {"ok": True, "mode": args.mode, "k": engine.k, "rows": len(engine.rows),
                             "sessions": len(engine.sessions), **engine.stats})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            path = self.path.rstrip("/")
            if path == "/release":
                if body.get("session_id"):
                    engine.release(body["session_id"])
                return self.reply(200, {"ok": True})
            if path != "/v1/chat/completions":
                return self.reply(404, {"error": "unknown path"})
            if engine.fatal:
                return self.reply(503, {"error": "server fatal: " + engine.fatal})
            ids = encode(body)
            if len(ids) > args.max_context:
                return self.reply(400, {"error": f"context full: {len(ids)} > {args.max_context} tokens"})
            item = {"ids": ids, "sid": body.get("session_id"), "event": threading.Event(), "t0": time.monotonic()}
            engine.submit(item)
            item["event"].wait()
            if item.get("error"):
                return self.reply(500, {"error": item["error"]})
            row = item["row"]
            self.reply(200, {
                "choices": [{"index": 0, "message": {"role": "assistant",
                                                     "content": tok.decode(row.tokens, skip_special_tokens=True)},
                             "finish_reason": "stop" if row.finished else "length"}],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": len(row.tokens),
                          "total_tokens": len(ids) + len(row.tokens)},
                "hbcot_metrics": {"mode": args.mode, "k": engine.k, "forward_steps": row.steps,
                                  "queue_seconds": round(row.started - item["t0"], 2),
                                  "request_seconds": round(time.monotonic() - item["t0"], 2)},
            })

    return Handler


def on_done(row, error):
    row.item["row"], row.item["error"] = row, error
    row.item["event"].set()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.8-27B")
    parser.add_argument("--mode", choices=("ar", "mtp-noverify", "mtp-adaptive", "mtp-spec", "compressed"), required=True)
    parser.add_argument("--tau", type=float, default=0.9, help="mtp-adaptive: accept slot d while p(token) >= tau")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--checkpoint")
    parser.add_argument("--mtp-weights", help="mtp-noverify: trained MTP head from scripts/mtp_train.py")
    parser.add_argument("--lora", help="merge this PEFT LoRA adapter into the backbone before serving (any mode); "
                        "a comma-separated list is merged in order (e.g. DPO r1,r2)")
    parser.add_argument("--port", type=int, default=8711)
    parser.add_argument("--ready-file", required=True)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--max-context", type=int, default=131072)
    parser.add_argument("--max-batch", type=int, default=24)
    parser.add_argument("--token-budget", type=int, default=1_200_000, help="max rows x padded KV length")
    parser.add_argument("--prefill-chunk", type=int, default=8192)
    parser.add_argument("--session-budget-gib", type=float, default=80.0, help="GPU memory for session snapshots")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    tok, engine = build_engine(args)
    engine.on_done = on_done
    threading.Thread(target=engine.loop, daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(args, tok, engine))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host = socket.gethostbyname(socket.gethostname())
    ready = Path(args.ready_file)
    ready.parent.mkdir(parents=True, exist_ok=True)
    ready.write_text(json.dumps({"url": f"http://{host}:{args.port}", "mode": args.mode, "k": engine.k,
                                 "args": vars(args)}) + "\n")
    print(json.dumps({"ready": f"http://{host}:{args.port}", "mode": args.mode, "k": engine.k}), flush=True)
    stop = ready.parent / "STOP"
    last = time.monotonic()
    while not stop.exists() and not engine.fatal:
        time.sleep(10)
        if time.monotonic() - last > 600:
            print(json.dumps({"stats": engine.stats, "rows": len(engine.rows), "sessions": len(engine.sessions),
                              "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}), flush=True)
            last = time.monotonic()
    if engine.fatal:                      # unrecoverable CUDA error: leave a marker and end the job
        (ready.parent / "FATAL.json").write_text(json.dumps({"error": engine.fatal, "stats": engine.stats}) + "\n")
        print(json.dumps({"fatal": engine.fatal}), flush=True)
        time.sleep(60)                    # let in-flight requests get their 503
    try:
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    except Exception:
        peak = None
    final = {**engine.stats, "peak_gib": peak, "fatal": engine.fatal}
    print(json.dumps({"stopping": True, "stats": final}), flush=True)
    (ready.parent / "FINAL_STATS.json").write_text(json.dumps(final, indent=2) + "\n")


if __name__ == "__main__":
    main()
