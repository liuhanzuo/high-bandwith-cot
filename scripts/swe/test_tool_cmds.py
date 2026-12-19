"""Tool-response compression must not depend on how the conversation was cut into slices (2026-12-10), CPU only.

Why: with ``compress_tools="reads"`` the decision for each tool response is ``tool_kind(command) == "read"``, and the
command is *not* in the response's own slice -- the server hands ``template_segments`` only the text added since the
last call, and the tool calls were rendered into the previous turn, which the history already holds. The fix is
``pending_commands``: the calls of the prefix that the prefix's own responses did not answer yet. This script checks
that pairing exactly, on real recorded conversations, at every assistant-turn boundary:

  used == _commands(whole)[responses(prefix):]        the slice sees the same calls the whole text would give it
  tblk(prefix) == blocks(response < r0)               the whole-text pass agrees with the ground truth (messages.json)
  tblk(slice)  == blocks(r0 <= response)              so does the sliced pass
  tblk(whole)  == tblk(prefix) + tblk(slice)          and the two compose: slicing changes no decision

tblk(text) = the total number of K-token blocks template_segments put in place of tool responses; blocks(r) over the
responses' ground-truth kinds = sum(len(content) // k for kinds != 'read'). Only the tokenizer is needed.

Usage: test_tool_cmds.py [--runs GLOB] [--n 12] [--k 2] [--max-cuts 4]
"""
import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from transformers import AutoTokenizer

import run_swe_agent as A                                   # noqa: E402
from neural.comp_history import (BLK, TOK, TOOL_CLOSE, TOOL_OPEN, _commands, closed_text,  # noqa: E402
                                 pending_commands, rollout_segments, template_segments, tool_kind,
                                 turn_blocks)

RESULTS = Path('/jfs/liuhanzuo/cot-research/swe/results')


def tool_calls(msg):
    """the commands of an assistant message's tool calls, in order (the agent's own parse)"""
    raw = msg.get('content') or ''
    body = raw.rpartition('</think>')[2] if '</think>' in raw else raw
    out = []
    for blob in A.TOOL_CALL.findall(body.strip()):
        try:
            out.append(A.parse_call(blob).strip())
        except Exception:
            out.append(None)
    return out


def true_kinds(msgs):
    """the kind of every tool response of the conversation, in order, from its message's tool calls (an independent
    source: the layout only sees rendered text)"""
    out, calls = [], []
    for m in msgs:
        if m['role'] == 'assistant':
            calls = tool_calls(m)
        elif m['role'] == 'tool':
            out.append(tool_kind(calls.pop(0) if calls else None))
        else:
            calls = []
    return out


def truth(msgs, W, enc, k, head=0, tail=0):
    """per tool response, in order: (kind from messages, tokens of its content in the rendered text, the blocks it
    should cost). The content length is taken from ``W`` -- the layout encodes exactly that substring alone, and the
    chat template may trim a message's trailing whitespace (450 vs 449 tokens on one django response)."""
    kinds = true_kinds(msgs)
    rows, pos = [], 0
    for kd in kinds:
        a = W.find(TOOL_OPEN, pos)
        b = W.find(TOOL_CLOSE, a + len(TOOL_OPEN)) if a >= 0 else -1
        if b < 0:
            break
        n = len(enc(W[a + len(TOOL_OPEN):b]))
        m = 0 if kd == 'read' else n - min(head, n) - min(tail, max(0, n - head))
        rows.append((kd, n, m // k))
        pos = b + len(TOOL_CLOSE)
    if len(rows) != W.count(TOOL_OPEN):
        raise SystemExit(f'{len(rows)} responses in the messages, {W.count(TOOL_OPEN)} in the text')
    return rows


def reference(tok, msgs, turns, k, eos, render, head=0, tail=0):
    """the same layout rollout_segments builds, but with each slice paired against the *whole* conversation's call list
    (``_commands(prompt_t)[responses(prompt_{t-1}):]``) instead of the accumulator -- the ground truth for the trainer
    path"""
    enc = lambda x: tok(x, add_special_tokens=False)['input_ids']
    where = [i for i, m in enumerate(msgs) if m['role'] == 'assistant']
    prompts = [render(msgs[:i]) for i in where]
    out, done = [], ''
    for t, (toks, stopped) in enumerate(turns):
        if not done:
            out.append((TOK, enc(prompts[t])))
        else:
            r0 = prompts[t - 1].count(TOOL_OPEN)
            out += template_segments(enc, prompts[t][len(done):], k, 'reads', tuple(_commands(prompts[t])[r0:]),
                                     head, tail)
        out.append((BLK,) + turn_blocks(toks, stopped, eos, k))
        done = prompts[t] + closed_text(msgs[where[t]]['content'] or '')
    return out


def tblk(segments):
    return sum(len(s[1]) for s in segments if s[0] == 'tblk')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default=str(RESULTS / 'swe-hybbl-on1-dpo-r2'))
    ap.add_argument('--n', type=int, default=12, help='conversations to check')
    ap.add_argument('--k', type=int, default=2)
    ap.add_argument('--max-cuts', type=int, default=4, help='cut points per conversation (stride over the turns)')
    ap.add_argument('--head', type=int, default=0, help='tokens kept plain at the start of a compressed response')
    ap.add_argument('--tail', type=int, default=0, help='likewise at its end')
    ap.add_argument('--model', default='/jfs/hf/Qwen/Qwen3.8-27B')
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    enc = lambda x: tok(x, add_special_tokens=False)['input_ids']
    render = lambda m: tok.apply_chat_template(m, tools=A.TOOLS, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
    k = args.k
    eos = tok.convert_tokens_to_ids('<|im_end|>')
    files = sorted(glob.glob(str(Path(args.runs) / '*' / 'messages.json')))[:args.n]
    total = dict(conversations=0, rollout=0, pairs=0, pairing=0, prefix=0, suffix=0, compose=0, visits=0, polluted=0)
    bad = []
    for f in files:
        msgs = json.loads(Path(f).read_text())
        where = [i for i, m in enumerate(msgs) if m['role'] == 'assistant']
        if len(where) < 2:
            continue
        full = render(msgs)
        rows = truth(msgs, full, enc, k, args.head, args.tail)
        turns = [(enc(m['content'] or ''), True) for m in msgs if m['role'] == 'assistant']
        got = rollout_segments(tok, msgs, turns, k, eos, render, tools='reads', head=args.head, tail=args.tail)
        total['conversations'] += 1
        ok_roll = got == reference(tok, msgs, turns, k, eos, render, args.head, args.tail)
        total['rollout'] += ok_roll
        # a tool response that prints the call markup itself would add phantom calls to _commands; count them
        total['polluted'] += sum(1 for m in msgs if m['role'] == 'tool' and '<parameter=command>' in (m['content'] or ''))
        stride = max(1, len(where) // (args.max_cuts + 1))
        cuts = where[1::stride][:args.max_cuts]
        fails = []
        for cut in cuts:                                            # cut = index of an assistant message
            hist_text = render(msgs[:cut]) + closed_text(msgs[cut]['content'] or '')
            r0 = hist_text.count(TOOL_OPEN)                         # responses answered before this slice
            ref = _commands(full)[r0:]
            used = list(pending_commands(hist_text)) + _commands(full[len(hist_text):])
            total['pairs'] += 1
            if used != ref:
                fails.append(dict(cut=cut, why='pairing', r0=r0, n=len(ref),
                                  got=[tool_kind(c) for c in used][:8], want=[tool_kind(c) for c in ref][:8]))
                continue
            total['pairing'] += 1
            pre, sl = template_segments(enc, hist_text, k, 'reads', None, args.head, args.tail), \
                template_segments(enc, full[len(hist_text):], k, 'reads', pending_commands(hist_text),
                                  args.head, args.tail)
            want_pre = sum(x[2] for x in rows[:r0])
            want_sl = sum(x[2] for x in rows[r0:])
            whole = template_segments(enc, full, k, 'reads', None, args.head, args.tail)
            ok = (tblk(pre) == want_pre, tblk(sl) == want_sl, tblk(whole) == tblk(pre) + tblk(sl))
            total['prefix'] += ok[0]; total['suffix'] += ok[1]; total['compose'] += ok[2]
            total['visits'] += 1
            if not all(ok):
                fails.append(dict(cut=cut, why='blocks', r0=r0, responses=len(rows),
                                  pre=[tblk(pre), want_pre], sl=[tblk(sl), want_sl],
                                  compose=[tblk(whole), tblk(pre) + tblk(sl)]))
        if not ok_roll:
            fails.append(dict(why='rollout', segments=[len(got), len(reference(tok, msgs, turns, k, eos, render,
                                                                                 args.head, args.tail))]))
        if fails:
            bad.append((Path(f).parent.name, fails[:3]))
    print(json.dumps(total, indent=1))
    for name, fails in bad:
        print(json.dumps(dict(conversation=name, fails=fails)))
    good = (total['pairs'] and total['pairing'] == total['pairs'] and
            total['prefix'] == total['visits'] == total['suffix'] == total['compose'] and
            total['rollout'] == total['conversations'])
    print('OK' if good else 'FAILED', flush=True)
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main())
