"""OpenAI-style chat server for Qwen3.8-27B with block decoding, compatible with run_swe_agent.py
(POST /v1/chat/completions, POST /release). One GPU, static batching of concurrent requests.

Modes (same server code and sampling for every arm, so the comparison is fair):
  ar            K=1 block decoder at identity init (exactly autoregressive sampling)
  mtp-noverify  K tokens per step: backbone token + K-1 chained pretrained-MTP tokens, all fed back as K
                positions (no verification, no compression, no training)
  compressed    trained K-block checkpoint (LoRA + MTP writer + reader): K tokens per backbone position

Thinking is off by default (enable_thinking=False), matching how the block checkpoints were trained.
Sampling defaults follow Qwen's non-thinking recommendation and override the request (applied to all arms).
Writes {"url": ...} to --ready-file once loaded; exits when <ready-file dir>/STOP appears.
"""
import argparse
import json
import queue
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from transformers import AutoTokenizer

from neural.block_interface import CalibratedSlotWriter
from neural.model_loading import load_causal_lm
from neural.mtp import MTPBlockWriter, MTPHead, mtp_chain_generate
from neural.text_blocks import ResidualBlockReader, block_generate, build_reader


class Engine:
    def __init__(self, args):
        self.args = args
        self.tok = AutoTokenizer.from_pretrained(args.model)
        self.eos = self.tok.eos_token_id
        self.pad = self.tok.pad_token_id
        model = load_causal_lm(args.model).eval()
        hidden = model.config.hidden_size
        self.k = args.k
        if args.mode == "compressed":
            from peft import PeftModel
            adapters = torch.load(Path(args.checkpoint) / "adapters.pt", map_location="cuda")
            self.k = adapters["k"]
            model = PeftModel.from_pretrained(model, Path(args.checkpoint) / "lora").merge_and_unload().eval()
            writer = MTPBlockWriter(MTPHead.from_checkpoint(args.model, model, dtype=torch.bfloat16), slots=self.k).eval()
            writer.load_state_dict({k: v.to(torch.bfloat16) for k, v in adapters["writer"].items()}, strict=False)
            kind = adapters.get("reader_kind", "residual")
            rank = adapters["reader"]["down"].shape[-1] if kind == "residual" else 0
            reader = build_reader(kind, model.get_input_embeddings(), self.k, hidden, rank=rank).cuda()
            reader.load_state_dict(adapters["reader"], strict=False)
            self.generate = lambda prompts, gen: block_generate(model, writer, reader, prompts, self.k, self.eos, self.pad,
                                                                args.max_new_tokens, "cuda", args.temperature, gen,
                                                                args.top_k, args.top_p)[:2]
        elif args.mode == "mtp-noverify":
            mtp = MTPHead.from_checkpoint(args.model, model).eval()
            self.generate = lambda prompts, gen: mtp_chain_generate(model, mtp, prompts, self.k, self.eos, self.pad,
                                                                    args.max_new_tokens, "cuda", args.temperature, gen,
                                                                    args.top_k, args.top_p)
        else:
            self.k = 1
            writer = CalibratedSlotWriter(model.get_output_embeddings(), 1, hidden, rank=1).cuda()
            reader = ResidualBlockReader(model.get_input_embeddings(), 1, hidden, rank=1).cuda()
            self.generate = lambda prompts, gen: block_generate(model, writer, reader, prompts, 1, self.eos, self.pad,
                                                                args.max_new_tokens, "cuda", args.temperature, gen,
                                                                args.top_k, args.top_p)[:2]
        for p in model.parameters():
            p.requires_grad = False
        self.generator = torch.Generator(device="cuda").manual_seed(args.seed)
        self.queue = queue.Queue()
        self.stats = {"requests": 0, "batches": 0, "generated_tokens": 0, "forward_steps": 0, "prompt_tokens": 0}

    def encode(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=self.args.thinking)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def loop(self):
        while True:
            first = self.queue.get()
            time.sleep(self.args.gather_seconds)
            pending = [first]
            while True:
                try:
                    pending.append(self.queue.get_nowait())
                except queue.Empty:
                    break
            pending.sort(key=lambda item: len(item["ids"]))
            while pending:
                batch, longest = [], 0
                while pending and len(batch) < self.args.max_batch:
                    nxt = max(longest, len(pending[0]["ids"]))
                    if batch and nxt * (len(batch) + 1) > self.args.token_budget:
                        break
                    longest = nxt
                    batch.append(pending.pop(0))
                self.run(batch)

    @torch.no_grad()
    def run(self, batch):
        started = time.monotonic()
        try:
            tokens, steps = self.generate([item["ids"] for item in batch], self.generator)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(batch) > 1:          # retry in halves instead of failing the requests
                half = len(batch) // 2
                self.run(batch[:half])
                self.run(batch[half:])
                return
            batch[0]["error"] = "OutOfMemoryError on a single request"
            batch[0]["done"].set()
            return
        except Exception as error:  # report the failure to every waiting request instead of hanging them
            for item in batch:
                item["error"] = f"{type(error).__name__}: {error}"
                item["done"].set()
            torch.cuda.empty_cache()
            return
        for item, toks, n in zip(batch, tokens, steps):
            finish = "length" if len(toks) >= self.args.max_new_tokens else "stop"
            item["result"] = {
                "choices": [{"index": 0, "message": {"role": "assistant", "content": self.tok.decode(toks, skip_special_tokens=True)},
                             "finish_reason": finish}],
                "usage": {"prompt_tokens": len(item["ids"]), "completion_tokens": len(toks),
                          "total_tokens": len(item["ids"]) + len(toks)},
                "hbcot_metrics": {"mode": self.args.mode, "k": self.k, "forward_steps": n, "batch_size": len(batch),
                                  "batch_seconds": round(time.monotonic() - started, 2)},
            }
            self.stats["generated_tokens"] += len(toks)
            self.stats["forward_steps"] += n
            self.stats["prompt_tokens"] += len(item["ids"])
            item["done"].set()
        self.stats["requests"] += len(batch)
        self.stats["batches"] += 1


def make_handler(engine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def reply(self, code, payload):
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply(200, {"ok": True, "mode": engine.args.mode, "k": engine.k, **engine.stats})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path.rstrip("/") == "/release":
                return self.reply(200, {"ok": True})
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self.reply(404, {"error": "unknown path"})
            ids = engine.encode(body["messages"])
            if len(ids) > engine.args.max_context:
                return self.reply(400, {"error": f"context full: {len(ids)} > {engine.args.max_context} tokens"})
            item = {"ids": ids, "done": threading.Event()}
            engine.queue.put(item)
            item["done"].wait()
            if "error" in item:
                return self.reply(500, {"error": item["error"]})
            self.reply(200, item["result"])

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.8-27B")
    parser.add_argument("--mode", choices=("ar", "mtp-noverify", "compressed"), required=True)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--checkpoint")
    parser.add_argument("--port", type=int, default=8711)
    parser.add_argument("--ready-file", required=True)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--max-context", type=int, default=131072)
    parser.add_argument("--max-batch", type=int, default=16)
    parser.add_argument("--token-budget", type=int, default=600000, help="max (batch size x longest prompt)")
    parser.add_argument("--gather-seconds", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    engine = Engine(args)
    threading.Thread(target=engine.loop, daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(engine))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host = socket.gethostbyname(socket.gethostname())
    ready = Path(args.ready_file)
    ready.parent.mkdir(parents=True, exist_ok=True)
    ready.write_text(json.dumps({"url": f"http://{host}:{args.port}", "mode": args.mode, "k": engine.k,
                                 "args": vars(args)}) + "\n")
    print(json.dumps({"ready": f"http://{host}:{args.port}", "mode": args.mode, "k": engine.k}), flush=True)
    stop = ready.parent / "STOP"
    last = time.monotonic()
    while not stop.exists():
        time.sleep(10)
        if time.monotonic() - last > 600:
            print(json.dumps({"stats": engine.stats, "queue": engine.queue.qsize()}), flush=True)
            last = time.monotonic()
    print(json.dumps({"stopping": True, "stats": engine.stats}), flush=True)
    (ready.parent / "FINAL_STATS.json").write_text(json.dumps(engine.stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
