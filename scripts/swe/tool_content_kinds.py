"""What the tool responses in a SWE run are made of (2026-12-10), CPU only, no GPU.

Why: with only the model's own replies compressed, the served context is 0.90 of the ordinary one; tool output is
~70% of the context, so `--plain-tools N` (keep the last N turns' tool output verbatim) is the only lever that moves
it much (0.90 -> 0.65 at N=16) -- at the price of ~8 points on SWE-bench Verified, mostly failed edits. This script
measures whether the tokens are the kind a later edit has to reproduce exactly (file reads: cat/sed -n/head/tail/
str_replace_editor view/python printing a file) or not (test runs, grep listings, git, directory listings).
If the file-read share is much smaller than the total tool share, keeping exactly those plain is cheaper than
`--plain-tools N`: context close to the reply-only setting, exactness where the model needs it.

Usage: tool_content_kinds.py RUN [RUN ...]   (/jfs/liuhanzuo/cot-research/swe/results/RUN/**/messages.json)
Prints per RUN: tool tokens by kind, their share, and the served-context ratio (`all` as in ctx_ratio.py) when only
the replies are compressed (--tools none) and when tool responses of kind "read" stay plain and the rest are
compressed (k from the run's RESULT.json hbcot records, default 2).
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from transformers import AutoTokenizer

import run_swe_agent as A
from neural.comp_history import TOOL_CLOSE, TOOL_OPEN, closed_text, tool_kind  # noqa: E402

RESULTS = Path('/jfs/liuhanzuo/cot-research/swe/results')


def kind(cmd):
    """The server's and the trainers' rule (neural/comp_history.tool_kind): 'read', 'write', 'test', 'search',
    'other'. Kept a thin alias so this script measures the kinds the shipped code acts on."""
    return tool_kind(cmd or None)


def tool_calls(msg):
    raw = msg.get('content') or ''
    before, sep, after = raw.rpartition('</think>')
    vis = after.strip() if sep else raw.strip()
    out = []
    for blob in A.TOOL_CALL.findall(vis):
        try:
            out.append(A.parse_call(blob).strip())
        except Exception:
            out.append(None)
    return out


def main(runs):
    tok = AutoTokenizer.from_pretrained('/jfs/hf/Qwen/Qwen3.8-27B')
    enc = lambda x: tok(x, add_special_tokens=False)['input_ids']
    for run in runs:
        R = RESULTS / run
        k = 2
        for f in R.glob('*/RESULT.json'):
            calls = json.loads(f.read_text()).get('calls') or []
            hb = [c.get('hbcot') or {} for c in calls]
            ks = [h['k'] for h in hb if h.get('k')]
            if ks:
                k = ks[0]
                break
        by = {x: 0 for x in ('read', 'search', 'test', 'write', 'other', 'unknown')}
        by_n = {x: 0 for x in by}
        other_tokens = 0           # system prompt, task, template markup, replies (ordinary tokens)
        reply_tokens = 0
        calls_total = 0
        for mp in sorted(R.glob('*/messages.json')):
            msgs = json.loads(mp.read_text())
            done = ''
            for i, m in enumerate(msgs):
                if m['role'] != 'assistant':
                    continue
                cmds = tool_calls(m)
                body = (m.get('content') or '')
                reply_tokens += len(enc(closed_text(body)))
                # the template text this turn appends: tool outputs follow the assistant message
                j = i + 1
                for cmd in cmds:
                    if j >= len(msgs) or msgs[j]['role'] != 'tool':
                        break
                    text = msgs[j].get('content') or ''
                    a = text.find(TOOL_OPEN)
                    b = text.find(TOOL_CLOSE, a + len(TOOL_OPEN)) if a >= 0 else -1
                    content = text[a + len(TOOL_OPEN):b] if b > 0 else text
                    n = len(enc(content))
                    kd = kind(cmd)
                    by[kd] += n
                    by_n[kd] += 1
                    calls_total += 1
                    j += 1
        tool_total = sum(by.values())
        # other = everything that is neither a reply nor tool content (system, task, markup)
        n_msgs = sum(1 for mp in sorted(R.glob('*/messages.json'))
                     for m in json.loads(mp.read_text()) if m['role'] in ('system', 'user'))
        # a cheap stand-in for the fixed part: encode the system prompt + first user message once per conversation
        fixed = 0
        for mp in sorted(R.glob('*/messages.json')):
            msgs = json.loads(mp.read_text())
            for m in msgs[:2]:
                fixed += len(enc(m.get('content') or ''))
        share = {x: (by[x] / tool_total if tool_total else 0) for x in by}
        print(json.dumps(dict(
            run=run, k=k, calls=calls_total,
            reply_tokens=reply_tokens, tool_tokens=tool_total, fixed_tokens_est=fixed,
            tool_by_kind_tokens=by, tool_by_kind_calls=by_n,
            tool_by_kind_share={a: round(b, 3) for a, b in share.items()},
            read_share=round(by['read'] / max(1, tool_total), 3),
        ), ensure_ascii=False))


if __name__ == '__main__':
    main(sys.argv[1:] or ['swe-hybbl-on1-dpo-r2'])
