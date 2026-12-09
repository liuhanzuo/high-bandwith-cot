"""How much shorter the served context is, split by what the tokens are (2026-12-09, user: report both numbers):
  reply : the model's own finished turns (each turn = its tokens + the stop token), stored as K-token blocks
  tool  : the content of tool responses (between <tool_response>\\n and \\n</tool_response>)
  other : system prompt, tool definitions, the task, chat-template markup
For every call of every recorded conversation the context is laid out as neural/serving.py lays it out (hybrid mode:
finished turns as blocks; --tools all|oldN: tool responses as whole K-token blocks + remainder, with oldN the
responses after the N-th turn from the end as ordinary tokens), and positions / tokens are summed over all calls --
the same weighting as the server's fed_tokens / flat_tokens (FINAL_STATS.json), which `all` should reproduce.

Usage: ctx_ratio.py --k 2 [--tools none|all|oldN] [--plain-recent N] RUN_DIR [RUN_DIR ...]   (RUN_DIR/**/messages.json)
Prints one JSON line per RUN_DIR: tokens and positions per kind, their ratios, and each kind's share of the tokens.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from transformers import AutoTokenizer

from neural.comp_history import TOOL_CLOSE, TOOL_OPEN, closed_text


def split_chunk(encode, text):
    """template text -> (other tokens, [tokens of each tool response's content]), split as template_segments does"""
    other, tools, pos = 0, [], 0
    while True:
        a = text.find(TOOL_OPEN, pos)
        b = text.find(TOOL_CLOSE, a + len(TOOL_OPEN)) if a >= 0 else -1
        if b < 0:
            break
        other += len(encode(text[pos:a + len(TOOL_OPEN)]))
        tools.append(len(encode(text[a + len(TOOL_OPEN):b])))
        pos = b
    return other + len(encode(text[pos:])), tools


def conversation(tok, msgs, agent_tools, k):
    """-> (tokens of the first prompt, [(reply tokens incl. stop, other tokens after it, [tool response tokens])])"""
    def render(m, gen=True):
        return tok.apply_chat_template(m, tools=agent_tools, tokenize=False, add_generation_prompt=gen,
                                       enable_thinking=False)

    def encode(text):
        return tok(text, add_special_tokens=False)["input_ids"]
    turns = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    if not turns:
        return None
    texts = [render(msgs[:i]) for i in turns]
    first, rows = len(encode(texts[0])), []
    for j in range(len(turns) - 1):                      # the last turn is never read back
        if not texts[j + 1].startswith(texts[j]):
            break
        rest = texts[j + 1][len(texts[j]):]
        reply = rest.split("<|im_end|>")[0]
        closed = closed_text(reply)
        if not rest.startswith(closed):                  # the template re-renders this turn differently: stop here
            break
        other, tools = split_chunk(encode, rest[len(closed):])
        rows.append((len(encode(reply)) + 1, other, tools))
    return first, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--tools", default="none", help="none | all | oldN (the last N turns' tool responses plain)")
    parser.add_argument("--plain-recent", type=int, default=0, help="the last N finished turns read as ordinary tokens")
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.8-27B")
    parser.add_argument("--limit", type=int, default=0, help="at most this many conversations per run")
    args = parser.parse_args()
    import run_swe_agent as agent
    tok = AutoTokenizer.from_pretrained(args.model)
    k = args.k
    compress = args.tools != "none"
    window = int(args.tools[3:] or 1) if args.tools.startswith("old") else 0
    for run in args.runs:
        paths = sorted(Path(run).rglob("messages.json"))
        if args.limit:
            paths = paths[:args.limit]
        tokens = {"reply": 0, "tool": 0, "other": 0}
        positions = dict(tokens)
        calls = convs = 0
        for path in paths:
            conv = conversation(tok, json.loads(path.read_text()), agent.TOOLS, k)
            if conv is None:
                continue
            first, rows = conv
            convs += 1
            for j in range(len(rows) + 1):               # call j reads the first prompt and turns 0 .. j-1
                calls += 1
                tokens["other"] += first
                positions["other"] += first
                for t in range(j):
                    reply, other, tools = rows[t]
                    tokens["reply"] += reply
                    positions["reply"] += reply if t >= j - args.plain_recent else -(-reply // k)
                    tokens["other"] += other
                    positions["other"] += other
                    plain = not compress or (window and t >= j - window)
                    for n in tools:
                        tokens["tool"] += n
                        positions["tool"] += n if plain else n // k + n % k
        total_t, total_p = sum(tokens.values()), sum(positions.values())
        print(json.dumps({
            "run": Path(run).name, "k": k, "tools": args.tools, "plain_recent": args.plain_recent, "conversations": convs, "calls": calls,
            "reply": round(positions["reply"] / max(1, tokens["reply"]), 4),
            "tool": round(positions["tool"] / max(1, tokens["tool"]), 4),
            "all": round(total_p / max(1, total_t), 4),
            "share": {kind: round(v / max(1, total_t), 4) for kind, v in tokens.items()},
            "tokens": tokens, "positions": positions}), flush=True)


if __name__ == "__main__":
    main()
