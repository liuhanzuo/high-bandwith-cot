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
  hybrid        (2026-12-08) the turn being written as in mtp-noverify (K tokens per step, fed back as K positions);
                finished turns stay compressed in the history as in compressed --keep-blocks (needs --keep-blocks and
                --reader-weights; --mtp-weights optional, default the pretrained MTP head; Engine(plain_turn=True));
                --write-k 1: the turn written autoregressively, history still in --k blocks (diagnostic)
                --spec-write (2026-12-20, --k 2): the turn written by lossless speculative decoding (pretrained or
                --mtp-weights MTP head as drafter, verified by the backbone on the same compressed history): the output
                distribution of --write-k 1 at ~1/(1 + acceptance) backbone forwards per token (Engine(mode="spec",
                plain_turn=True))
                --plain-recent N: the last N finished turns read as ordinary tokens, older ones as blocks
                --block-lora: the --lora-watch adapter is not merged; it is added only at the history blocks
                --compress-tools: tool response contents join the history as read-only blocks too (2026-12-09)
                --plain-tools [N]: with --compress-tools, the tool responses after the N-th turn from the end
                (default 1: since the last turn) read as ordinary tokens
  --call-guard  (ar, mtp-noverify, hybrid; 2026-12-09) format guard for the fixed end of a native tool call: after
                "</parameter>\\n</" the next token is "function" (see call_guard)

Thinking is off by default (enable_thinking=False), matching how the block checkpoints were trained. Tools are
rendered with the model's own chat template (native XML tool calls). Sampling defaults follow Qwen's non-thinking
recommendation and override the request (applied to all arms).
Writes {"url": ...} to --ready-file once loaded; exits when <ready-file dir>/STOP appears (stats in FINAL_STATS.json).

--lora-watch FILE (async GRPO, 2026-12-07): FILE = {"version": k, "lora": DIR}; one more LoRA on top of the served
weights, applied before READY and swapped in place whenever FILE names another DIR (polled every 15 s): every weight
it touches is reset to its loaded value (base + --lora, CPU copy) plus scale * B @ A (fp32, then the weight dtype),
between two engine steps. Rows and session caches in flight continue with the new weights. Responses carry the version
(hbcot_metrics.lora_version). FILE may also name "mtp": a trained MTP head (scripts/mtp_train.py / GRPO format
{num_layers, state}) loaded into the served head in place (block-decoding GRPO, K > 1).
--keep-blocks (compressed mode, 2026-12-08): every finished assistant turn stays compressed in its session's context
(neural/comp_history.py) instead of being re-read as ordinary tokens at the next call; responses carry
hbcot_metrics.history = fresh | hit | rebuilt (context rebuilt after a cache eviction) | reset (the conversation did
not extend the served one: started over, history as ordinary tokens). Without --checkpoint, compressed mode builds the
block model from --k, --mtp-weights and --reader-weights ({kind, k, state}, the reader without the embedding); with
--lora-watch, FILE may also name "reader" (swapped in place like "mtp").
--return-tokens: responses carry the generated token ids (hbcot_metrics.tokens, without the stop token), so a trainer
can score exactly the sampled tokens and their block slots.
"""
import argparse
import json
import os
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
from neural.masked_lora import HookLoRA
from neural.comp_history import flatten, served_history
from neural.serving import Engine, History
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
    chain = dict(force_after=call_guard(tok)) if getattr(args, "call_guard", False) else {}
    if args.mode == "compressed" and not args.checkpoint:
        k = args.k
        mtp = MTPHead.from_checkpoint(args.model, model, weights=args.mtp_weights).eval()
        saved = torch.load(args.reader_weights, map_location="cpu") if args.reader_weights else {}
        assert saved.get("k", k) == k, (saved.get("k"), k)
        reader = build_reader(saved.get("kind", "mixing"), model.get_input_embeddings(), k, hidden).cuda()
        if saved:
            reader.load_state_dict(saved["state"], strict=False)
        engine = Engine(model, "compressed", k, tok.eos_token_id, mtp=mtp, reader=reader.eval(),
                        **common, **keep_blocks_args(args, tok))
    elif args.mode == "compressed":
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
        engine = Engine(model, "compressed", k, tok.eos_token_id, mtp=writer.mtp, reader=reader.eval(), **common,
                        **keep_blocks_args(args, tok))
    elif args.mode == "hybrid":
        k = args.k
        mtp = MTPHead.from_checkpoint(args.model, model, weights=args.mtp_weights).eval()
        saved = torch.load(args.reader_weights, map_location="cpu")
        assert saved.get("k", k) == k, (saved.get("k"), k)
        reader = build_reader(saved.get("kind", "mixing"), model.get_input_embeddings(), k, hidden).cuda()
        reader.load_state_dict(saved["state"], strict=False)
        engine = Engine(model, "spec" if args.spec_write else "chain", args.write_k or k, tok.eos_token_id, mtp=mtp,
                        reader=reader.eval(), plain_turn=True, block_k=k, plain_recent=args.plain_recent, block_lora=args.block_lora,
                        compress_tools=args.compress_tools, plain_tools=args.plain_tools,
                        keep_head=args.keep_head, keep_tail=args.keep_tail, **common, **chain,
                        **keep_blocks_args(args, tok))
    elif args.mode == "mtp-noverify":
        mtp = MTPHead.from_checkpoint(args.model, model, weights=args.mtp_weights).eval()
        engine = Engine(model, "chain", args.k, tok.eos_token_id, mtp=mtp, **common, **chain)
    elif args.mode == "mtp-adaptive":
        mtp = MTPHead.from_checkpoint(args.model, model, weights=args.mtp_weights).eval()
        engine = Engine(model, "adaptive", args.k, tok.eos_token_id, mtp=mtp, tau=args.tau, **common)
    elif args.mode == "mtp-spec":                            # lossless: same output distribution as AR
        mtp = MTPHead.from_checkpoint(args.model, model, weights=args.mtp_weights).eval()
        engine = Engine(model, "spec", args.k, tok.eos_token_id, mtp=mtp, **common)
    else:
        engine = Engine(model, "chain", 1, tok.eos_token_id, **common, **chain)
    for p in model.parameters():
        p.requires_grad = False
    return tok, engine


CALL_END = "\n</parameter>\n</function>\n</tool_call>"


def call_guard(tok):
    """Engine(force_after=...) rule for the fixed end of a native tool call: after "</parameter>\\n</" the next token is
    "function" (K >= 3 chains wrote a second "parameter" there: 12-09, c3h1 2.2% of the turns, c4h1 most early ends)"""
    ids = tok(CALL_END, add_special_tokens=False)["input_ids"]
    j = next(i for i, t in enumerate(ids) if tok.decode([t]) == "function")
    ctx, forced = ids[j - 5:j], ids[j]
    assert tok.decode(ctx) == "</parameter>\n</" and j >= 5, [tok.decode([t]) for t in ids]
    return [(ctx, forced)]


def keep_blocks_args(args, tok):
    if not args.keep_blocks:
        return {}
    return dict(keep_blocks=True, encode=lambda text: tok(text, add_special_tokens=False)["input_ids"],
                detok=lambda tokens: tok.decode(tokens, skip_special_tokens=True))


class LoraSwap:
    """In-place swap of one extra LoRA adapter (PEFT directory) on top of the loaded weights."""

    def __init__(self, model, engine=None, hooks=None):
        """hooks: a neural/masked_lora.HookLoRA (--block-lora): the adapter is kept apart and added at block
        positions only, instead of being merged into the weights"""
        self.model, self.engine, self.base, self.version, self.path, self.mtp_path = model, engine, {}, None, None, None
        self.reader_path = None
        self.hooks = hooks

    @torch.no_grad()
    def apply_reader(self, path):
        """copy a saved block reader ({kind, k, state}, without the embedding) into the served reader"""
        saved = torch.load(path, map_location="cpu")
        target = {k: v for k, v in self.engine.reader.state_dict().items() if not k.startswith("embedding.")}
        assert set(saved["state"]) == set(target), (sorted(set(saved["state"]) ^ set(target)))[:5]
        for key, value in saved["state"].items():
            target[key].copy_(value.to(target[key].device))
        self.reader_path = str(path)
        return len(target)

    @torch.no_grad()
    def apply_mtp(self, path):
        """copy a saved MTP head state into the served head (same architecture)"""
        saved = torch.load(path, map_location="cpu")
        target = self.engine.mtp.state_dict()
        assert set(saved["state"]) == set(target), (sorted(set(saved["state"]) ^ set(target)))[:5]
        for key, value in saved["state"].items():
            target[key].copy_(value.to(target[key].device))
        self.mtp_path = str(path)
        return len(target)

    @torch.no_grad()
    def apply(self, path, version=None, mtp=None, reader=None):
        if mtp and str(mtp) != self.mtp_path:
            self.apply_mtp(mtp)
        if reader and str(reader) != self.reader_path:
            self.apply_reader(reader)
        if path is None or str(path) == self.path:
            self.version = version
            if self.engine is not None:
                self.engine.lora_version = version
            return 0
        from safetensors.torch import load_file
        cfg = json.loads((Path(path) / "adapter_config.json").read_text())
        assert not cfg.get("use_dora") and not cfg.get("use_rslora"), cfg
        scale = cfg["lora_alpha"] / cfg["r"]
        sd = load_file(str(Path(path) / "adapter_model.safetensors"))
        names = sorted({k[:k.index(".lora_A.")] for k in sd if ".lora_A." in k})
        if self.hooks is not None:
            weights = {}
            for n in names:
                mod = n.removeprefix("base_model.model.")
                dev = self.model.get_submodule(mod).weight.device
                weights[mod] = (sd[n + ".lora_A.weight"].to(dev, torch.float32),
                                scale * sd[n + ".lora_B.weight"].to(dev, torch.float32))
            n_set = self.hooks.set(weights)
            self.path, self.version = str(path), version
            if self.engine is not None:
                self.engine.lora_version = version
            return n_set
        touched = set()
        for n in names:
            mod = n.removeprefix("base_model.model.")
            w = self.model.get_submodule(mod).weight
            if mod not in self.base:
                self.base[mod] = w.detach().to("cpu", copy=True)
            a = sd[n + ".lora_A.weight"].to(w.device, torch.float32)
            b = sd[n + ".lora_B.weight"].to(w.device, torch.float32)
            w.copy_((self.base[mod].to(w.device).float() + scale * (b @ a)).to(w.dtype))
            touched.add(mod)
        for mod in set(self.base) - touched:     # weights the previous adapter touched and this one does not
            w = self.model.get_submodule(mod).weight
            w.copy_(self.base[mod].to(w.device))
        self.path, self.version = str(path), version
        if self.engine is not None:
            self.engine.lora_version = version
        return len(touched)


def watch_lora(args, engine, swap):
    """poll --lora-watch; swap when it names another adapter (a failed swap is retried at the next poll)"""
    while True:
        time.sleep(15)
        try:
            info = json.loads(Path(args.lora_watch).read_text())
        except (OSError, ValueError):
            continue
        if not info.get("lora") or (info["lora"] == swap.path and info.get("mtp") in (None, swap.mtp_path)
                                    and info.get("reader") in (None, swap.reader_path)):
            continue
        t0 = time.monotonic()
        error = engine.run_between_steps(lambda: swap.apply(info["lora"], info.get("version"), info.get("mtp"),
                                                            info.get("reader")))
        print(json.dumps({"lora_swap": info.get("version"), "path": info["lora"], "seconds": round(time.monotonic() - t0, 1),
                          "error": repr(error) if error else None}), flush=True)
        if engine.fatal:
            return


def make_handler(args, tok, engine):
    extra = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {}   # unset: the template's xhigh

    def encode(body):
        text = tok.apply_chat_template(body["messages"], tools=body.get("tools") or None, tokenize=False,
                                       add_generation_prompt=True, enable_thinking=args.thinking, **extra)
        return tok(text, add_special_tokens=False)["input_ids"], text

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
                             "sessions": len(engine.sessions), "lora_version": getattr(engine, "lora_version", None),
                             **engine.stats})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            path = self.path.rstrip("/")
            if path == "/release":
                if body.get("session_id"):
                    engine.release(body["session_id"])
                return self.reply(200, {"ok": True})
            if path == "/restore":
                if not args.keep_blocks:      # nothing kept between calls: a resumed run just sends its messages
                    return self.reply(200, {"ok": True, "restored": False})
                try:
                    info = restore_history(args, tok, engine, body, extra)
                except (ValueError, KeyError, TypeError) as error:
                    return self.reply(400, {"error": f"restore: {type(error).__name__}: {error}"})
                return self.reply(200, {"ok": True, "restored": True, **info})
            if path != "/v1/chat/completions":
                return self.reply(404, {"error": "unknown path"})
            if engine.fatal:
                return self.reply(503, {"error": "server fatal: " + engine.fatal})
            ids, text = encode(body)
            if len(ids) > args.max_context:
                return self.reply(400, {"error": f"context full: {len(ids)} > {args.max_context} tokens"})
            item = {"ids": ids, "text": text, "sid": body.get("session_id"), "event": threading.Event(),
                    "t0": time.monotonic()}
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
                                  "lora_version": getattr(engine, "lora_version", None),
                                  **({"tokens": list(row.tokens)} if args.return_tokens else {}),
                                  **({"history": item.get("history")} if args.keep_blocks else {}),
                                  "queue_seconds": round(row.started - item["t0"], 2),
                                  "request_seconds": round(time.monotonic() - item["t0"], 2)},
            })

    return Handler


def restore_history(args, tok, engine, body, extra):
    """POST /restore (2026-12-20, continuing a run that hit its call cap, run_swe_agent.py --resume-from): rebuild the
    compressed history this kind of server held for the session after its last call (comp_history.served_history,
    from the conversation and each call's recorded tokens, stop flag, history kind and prompt token count), so the
    resumed run's next call reads its earlier turns as blocks ("rebuilt") instead of starting over as ordinary tokens.
    body: {session_id, messages, tools, calls: [[tokens, stopped, history kind, prompt tokens], ...]}"""
    render = lambda m: tok.apply_chat_template(m, tools=body.get("tools") or None, tokenize=False,
                                               add_generation_prompt=True, enable_thinking=args.thinking, **extra)
    encode = lambda text: tok(text, add_special_tokens=False)["input_ids"]
    t0 = time.monotonic()
    text, segments = served_history(encode, engine.detok, render, body["messages"],
                                    [tuple(c) for c in body["calls"]], engine.block_k, engine.eos,
                                    engine.compress_tools, args.keep_head, args.keep_tail)
    sid = body["session_id"]
    error = engine.run_between_steps(lambda: (engine.sessions.pop(sid, None),
                                              engine.histories.__setitem__(sid, History(text, segments))))
    if error:
        raise ValueError(f"engine: {error!r}")
    fl = flatten(segments, engine.block_k)
    return {"segments": len(segments), "fed": len(fl.flat), "flat": len(fl.tokens), "text_chars": len(text),
            "seconds": round(time.monotonic() - t0, 1)}


def on_done(row, error):
    row.item["row"], row.item["error"] = row, error
    row.item["event"].set()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.8-27B")
    parser.add_argument("--mode", choices=("ar", "mtp-noverify", "mtp-adaptive", "mtp-spec", "compressed", "hybrid"),
                        required=True)
    parser.add_argument("--tau", type=float, default=0.9, help="mtp-adaptive: accept slot d while p(token) >= tau")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--write-k", type=int, help="hybrid: tokens written per step (default --k)")
    parser.add_argument("--spec-write", action="store_true",
                        help="hybrid --k 2: write the turn by lossless speculative decoding (= --write-k 1 distribution)")
    parser.add_argument("--block-lora", action="store_true",
                        help="hybrid: the --lora-watch adapter only at history-block positions (neural/masked_lora.py)")
    parser.add_argument("--plain-recent", type=int, default=0,
                        help="hybrid: the last N finished turns of the history read as ordinary tokens")
    parser.add_argument("--compress-tools", nargs="?", const="all", default=None, choices=["all", "reads"],
                        help="hybrid: tool response contents join the history as K-token blocks (comp_history.TBLK); "
                             "'reads' compresses only what is not file content (a cat/sed -n/git show response stays "
                             "ordinary tokens), 2026-12-10")
    parser.add_argument("--plain-tools", type=int, nargs="?", const=1, default=0,
                        help="hybrid + --compress-tools: the tool responses of the last N turns (default 1) read as "
                             "ordinary tokens")
    parser.add_argument("--keep-head", type=int, default=0,
                        help="hybrid + --compress-tools: every compressed tool response keeps its first N tokens as "
                             "ordinary tokens, only the middle becomes blocks (2026-12-10)")
    parser.add_argument("--keep-tail", type=int, default=0,
                        help="hybrid + --compress-tools: likewise its last N tokens (closed calls, assertion lines)")
    parser.add_argument("--call-guard", action="store_true",
                        help="ar / mtp-noverify / hybrid: after '</parameter>\\n</' the next token is 'function'")
    parser.add_argument("--checkpoint")
    parser.add_argument("--keep-blocks", action="store_true", help="compressed: finished turns stay compressed")
    parser.add_argument("--reader-weights", help="compressed without --checkpoint: block reader {kind, k, state}")
    parser.add_argument("--mtp-weights", help="mtp-noverify: trained MTP head from scripts/mtp_train.py")
    parser.add_argument("--lora", help="merge this PEFT LoRA adapter into the backbone before serving (any mode); "
                        "a comma-separated list is merged in order (e.g. DPO r1,r2)")
    parser.add_argument("--lora-watch", help="async GRPO: JSON file {version, lora}; swap that adapter in place "
                        "on top of the served weights whenever it changes")
    parser.add_argument("--return-tokens", action="store_true", help="add the generated token ids to each response")
    parser.add_argument("--port", type=int, default=8711)
    parser.add_argument("--ready-file", required=True)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--reasoning-effort", choices=["xhigh", "medium", "low"],
                        help="with --thinking: Qwen3.8 template reasoning_effort (default: the template's xhigh)")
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
    assert not args.keep_blocks or args.mode in ("compressed", "hybrid"), "--keep-blocks needs --mode compressed/hybrid"
    assert args.mode != "hybrid" or (args.keep_blocks and args.reader_weights), "hybrid needs --keep-blocks and --reader-weights"
    assert not args.block_lora or (args.mode == "hybrid" and args.lora_watch), "--block-lora needs --mode hybrid and --lora-watch"
    assert not (args.compress_tools or args.plain_tools or args.keep_head or args.keep_tail) or args.mode == "hybrid", \
        "--compress/plain-tools/keep-head/keep-tail: hybrid only"
    assert not (args.keep_head or args.keep_tail) or args.compress_tools, "--keep-head/--keep-tail need --compress-tools"
    assert not args.call_guard or args.mode in ("ar", "mtp-noverify", "hybrid"), "--call-guard: ar, mtp-noverify, hybrid"
    assert not args.spec_write or (args.mode == "hybrid" and args.k == 2 and args.write_k in (None, 2)
                                   and not args.call_guard), "--spec-write: hybrid --k 2, no --write-k/--call-guard"
    tok, engine = build_engine(args)
    engine.on_done = on_done
    if args.lora_watch:
        swap = LoraSwap(engine.backbone, engine, hooks=HookLoRA(engine.backbone) if args.block_lora else None)
        info = json.loads(Path(args.lora_watch).read_text()) if Path(args.lora_watch).exists() else {}
        engine.lora_version = info.get("version", 0)          # the policy before the first trained version
        if info.get("lora"):
            t0 = time.monotonic()
            n = swap.apply(info["lora"], info.get("version"), info.get("mtp"), info.get("reader"))
            print(json.dumps({"lora_swap": info.get("version"), "path": info["lora"], "modules": n,
                              "seconds": round(time.monotonic() - t0, 1)}), flush=True)
    threading.Thread(target=engine.loop, daemon=True).start()
    if args.lora_watch:
        threading.Thread(target=watch_lora, args=(args, engine, swap), daemon=True).start()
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
    sys.stdout.flush()
    os._exit(0)          # skip interpreter teardown: with the --lora-watch thread it ended in std::terminate (12-07)


if __name__ == "__main__":
    main()
