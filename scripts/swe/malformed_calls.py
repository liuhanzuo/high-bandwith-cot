"""How often a reply's tool call is malformed (2026-12-09): per run, over all assistant turns and over each rollout's
last turn -- duplicated closing tags (</parameter> twice in a row), a <tool_call> that is not closed by
</function>\n</tool_call>, and rollouts that ended (no tool call parsed) with an empty patch.
Usage: malformed_calls.py RUN [RUN ...]   (rollouts/<RUN>/**/messages.json + RESULT.json)"""
import json, re, sys
from pathlib import Path
R = Path('/jfs/liuhanzuo/cot-research/antiloop/rollouts')
dup = re.compile(r'</parameter>\s*</parameter>')
for run in sys.argv[1:]:
    turns = bad_dup = bad_close = 0
    n = ended_dup = ended_bad = empty_submit = 0
    for res in sorted((R / run).rglob('RESULT.json')):
        mp = res.parent / 'messages.json'
        if not mp.exists():
            continue
        r = json.loads(res.read_text()); msgs = json.loads(mp.read_text())
        a = [m.get('content') or '' for m in msgs if m['role'] == 'assistant']
        if not a:
            continue
        n += 1
        for c in a:
            turns += 1
            d = bool(dup.search(c))
            opened = '<tool_call>' in c
            closed = bool(re.search(r'</function>\s*</tool_call>\s*$', c))
            bad_dup += d
            bad_close += opened and not closed
        last = a[-1]
        ended_dup += bool(dup.search(last))
        ended_bad += ('<tool_call>' in last) and not re.search(r'</function>\s*</tool_call>\s*$', last)
        empty_submit += bool(r.get('submitted')) and not r.get('patch_lines')
    print(json.dumps({'run': run, 'rollouts': n, 'turns': turns,
                      'turns_dup_close_pct': round(100 * bad_dup / max(1, turns), 2),
                      'turns_unclosed_call_pct': round(100 * bad_close / max(1, turns), 2),
                      'rollouts_ended_on_dup_close_pct': round(100 * ended_dup / max(1, n), 1),
                      'rollouts_ended_on_unclosed_call_pct': round(100 * ended_bad / max(1, n), 1),
                      'rollouts_submitted_empty_patch_pct': round(100 * empty_submit / max(1, n), 1)}))
