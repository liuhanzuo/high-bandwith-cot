#!/usr/bin/env python3
"""OpenAI-compatible front for scripts/swe/block_server.py, for tau2-bench (2026-12-13).

tau2-bench drives models through litellm and expects structured OpenAI `tool_calls`, one endpoint per run.
block_server.py instead returns the model's raw text (Qwen3.8 native XML tool calls) and keys its
compressed-history cache by `session_id`. This shim sits in between:

- routes model names to upstream block_server instances (`--upstream NAME=URL ...`),
- namespaces one session per conversation: the path carries the namespace (`/t/<ns>/v1/chat/completions`,
  one tau2 invocation per task) and a counter separates conversations that start under the same namespace,
- forwards a plain history: strips OpenAI `tool_calls` / `tool_call_id`, rebuilding the XML call text from
  structured calls so the server sees the same kind of text it rendered,
- parses the replies' XML calls back into OpenAI `tool_calls`, with arguments coerced through the request's
  tool schemas (integer/number/boolean/array/object),
- releases sessions idle at the upstream.

Run: python3 scripts/tau/shim.py --port 9100 --upstream k2=http://127.0.0.1:8711 \
        --upstream ar=http://127.0.0.1:8712
tau2: --agent-llm openai/k2 \
      --agent-llm-args '{"api_base":"http://127.0.0.1:9100/t/airline-0/v1","api_key":"x"}'
"""
import argparse
import hashlib
import json
import re
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
FUNC = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.S)
PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)
JSON_TYPES = {"integer", "number", "boolean", "array", "object"}


def visible(text):
    """drop the reasoning part if the server ever enables thinking"""
    return text.rpartition("</think>")[2] if "</think>" in text else text


def coerce(name, args, schemas):
    props = schemas.get(name, {})
    out = {}
    for k, v in args.items():
        t = (props.get(k) or {}).get("type")
        if isinstance(v, str) and t in JSON_TYPES:
            try:
                v = json.loads(v)
            except ValueError:
                if t == "boolean" and v.strip().lower() in ("true", "false"):
                    v = v.strip().lower() == "true"
        out[k] = v
    return out


def parse_calls(text, schemas):
    """OpenAI-style calls out of the model's native text: returns [(name, arguments dict), ...]"""
    text = visible(text)
    calls = []
    blobs = [b for b in CALL.findall(text)]
    if not blobs and "<function=" in text:          # some templates omit the <tool_call> wrapper
        blobs = [text]
    for blob in blobs:
        m = FUNC.search(blob)
        if m:
            name = m.group(1)
            args = dict(PARAM.findall(m.group(2)))
            args = {k: v.strip() for k, v in args.items()}
        else:
            try:
                obj = json.loads(blob)
            except ValueError:
                continue
            if not isinstance(obj, dict) or "name" not in obj:
                continue
            name = obj["name"]
            args = obj.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    continue
        if isinstance(args, dict):
            calls.append((name, coerce(name, args, schemas)))
    return calls


def epoch_ms():
    return int(time.time() * 1000)


def render_call(name, args):
    body = [f"<function={name}>"]
    for k, v in args.items():
        body.append(f"<parameter={k}>{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}</parameter>")
    body.append("</function>")
    return "<tool_call>\n" + "\n".join(body) + "\n</tool_call>"


def sanitize(messages):
    """plain {role, content} history for block_server: structured calls become the XML text the model wrote"""
    out = []
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        if isinstance(content, list):
            content = "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
        content = content or ""
        tcs = m.get("tool_calls") or []
        if role == "assistant" and tcs and "<tool_call>" not in content:
            calls = []
            for tc in tcs:
                fn = tc.get("function") or {}
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                calls.append(render_call(fn.get("name", "?"), args))
            content = (content.rstrip() + "\n" if content.strip() else "") + "\n".join(calls)
        out.append({"role": role, "content": content})
    return out


def schemas_of(body):
    out = {}
    for t in body.get("tools") or []:
        fn = t.get("function") or {}
        if fn.get("name"):
            out[fn["name"]] = (fn.get("parameters") or {}).get("properties") or {}
    return out


def post_json(url, payload, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def fingerprint(m):
    return hashlib.sha1((m.get("role", "") + "\x00" + (m.get("content") or "")).encode()).hexdigest()


class Sessions:
    """one upstream session per conversation; a conversation is the same message prefix growing monotonically"""

    def __init__(self, idle):
        self.lock = threading.Lock()
        self.d = {}          # sid -> {ns, fps, t, upstream}
        self.n = {}          # ns -> next counter
        self.idle = idle

    def get(self, ns, msgs, upstream):
        fps = [fingerprint(m) for m in msgs]
        with self.lock:
            for sid, st in self.d.items():
                if st["ns"] != ns:
                    continue
                old = st["fps"]
                if len(old) <= len(fps) and fps[:len(old)] == old:
                    st.update(fps=fps, t=time.time(), upstream=upstream)
                    return sid
            sid = f"{ns}-{self.n.get(ns, 0)}"
            self.n[ns] = self.n.get(ns, 0) + 1
            self.d[sid] = dict(ns=ns, fps=fps, t=time.time(), upstream=upstream)
            return sid

    def expired(self):
        now = time.time()
        with self.lock:
            gone = [(sid, st["upstream"]) for sid, st in self.d.items() if now - st["t"] > self.idle]
            for sid, _ in gone:
                self.d.pop(sid, None)
            return gone


def reaper(sessions):
    while True:
        time.sleep(60)
        for sid, upstream in sessions.expired():
            try:
                post_json(upstream + "/release", {"session_id": sid}, timeout=30)
            except OSError:
                pass


def make_handler(args, sessions):
    def ns_of(path):
        parts = [p for p in path.split("/") if p]
        return parts[1] if len(parts) >= 2 and parts[0] == "t" else "default"

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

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
            if self.path.rstrip("/").endswith("/v1/models"):
                return self.reply(200, {"object": "list", "data": [
                    {"id": n, "object": "model", "owned_by": "hbcot"} for n in args.upstreams]})
            with sessions.lock:
                n = len(sessions.d)
            return self.reply(200, {"ok": True, "sessions": n})

        def do_POST(self):
            path = self.path.rstrip("/")
            if not path.endswith("/v1/chat/completions"):
                return self.reply(404, {"error": "unknown path " + path})
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            model = body.get("model", "")
            upstream = args.upstreams.get(model) or args.upstreams.get(model.split("/")[-1])
            if upstream is None:
                return self.reply(404, {"error": f"no upstream for model {model!r}; have {sorted(args.upstreams)}"})
            msgs = sanitize(body.get("messages") or [])
            sid = sessions.get(ns_of(path), msgs, upstream)
            payload = dict(model=model, messages=msgs, session_id=sid)
            if body.get("tools"):
                payload["tools"] = body["tools"]
            try:
                v = post_json(upstream + "/v1/chat/completions", payload)
            except urllib.error.HTTPError as e:
                return self.reply(502, {"error": f"upstream {e.code}: {e.read()[:400].decode(errors='replace')}"})
            text = ((v.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            calls = parse_calls(text, schemas_of(body))
            if calls:
                # content keeps the model's own text verbatim: tau2 sends it back as the assistant turn, and a
                # rebuilt/re-serialised call would not extend the tokens block_server rendered (prefix miss -> reset)
                message = {"role": "assistant", "content": text,
                           "tool_calls": [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                           "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}}
                                          for n, a in calls]}
                finish = "tool_calls"
            else:
                message = {"role": "assistant", "content": text}
                finish = "stop"
            usage = v.get("usage") or {}
            return self.reply(200, {
                "id": "chatcmpl-" + uuid.uuid4().hex[:24], "object": "chat.completion", "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": usage.get("prompt_tokens", 0),
                          "completion_tokens": usage.get("completion_tokens", 0),
                          "total_tokens": usage.get("total_tokens", 0)},
                "hbcot_session": sid,
            })

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9100)
    ap.add_argument("--upstream", action="append", required=True, help="NAME=URL, repeatable (e.g. k2=http://127.0.0.1:8711)")
    ap.add_argument("--idle-release", type=int, default=900, help="release upstream sessions idle this many seconds")
    args = ap.parse_args()
    args.upstreams = dict(u.split("=", 1) for u in args.upstream)
    sessions = Sessions(args.idle_release)
    threading.Thread(target=reaper, args=(sessions,), daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(args, sessions))
    print(json.dumps({"shim": args.port, "upstreams": args.upstreams}), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
