"""Which slot of a K-token step wrote the wrong token when a tool call's closing tags go wrong (2026-12-09).
A reply is written K tokens per backbone step from its first token, so reply token i was written by slot i % K
(slot 0 = backbone, slots 1..K-1 = the MTP chain). For every reply with a duplicated </parameter>, the first token
where the reply departs from the canonical ending "\n</parameter>\n</function>\n</tool_call>" (counted from the first
</parameter>) is located and its slot recorded. Usage: dup_close_slot.py K RUN [RUN ...]"""
import collections, json, re, sys
from pathlib import Path
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/jfs/hf/Qwen/Qwen3.8-27B')
R = Path('/jfs/liuhanzuo/cot-research/antiloop/rollouts')
k = int(sys.argv[1])
canon = "\n</parameter>\n</function>\n</tool_call>"
canon_ids = tok(canon, add_special_tokens=False)["input_ids"]
print('canonical ending tokens:', [tok.decode([t]) for t in canon_ids])
for run in sys.argv[2:]:
    slots, wrote, expected, n_turns, n_bad = collections.Counter(), collections.Counter(), collections.Counter(), 0, 0
    for mp in sorted((R / run).rglob('messages.json')):
        for m in json.loads(mp.read_text()):
            if m['role'] != 'assistant':
                continue
            c = m.get('content') or ''
            n_turns += 1
            if not re.search(r'</parameter>\s*</parameter>', c):
                continue
            n_bad += 1
            cut = c.index('\n</parameter>') if '\n</parameter>' in c else c.index('</parameter>')
            head = tok(c[:cut], add_special_tokens=False)["input_ids"]
            ids = tok(c, add_special_tokens=False)["input_ids"]
            if ids[:len(head)] != head:           # tokenization differs across the cut: skip
                slots['?'] += 1
                continue
            tail = ids[len(head):]
            j = next((i for i, t in enumerate(canon_ids) if i >= len(tail) or tail[i] != t), None)
            if j is None:
                slots['after canonical end'] += 1
                continue
            pos = len(head) + j
            slots[pos % k] += 1
            wrote[tok.decode([tail[j]]) if j < len(tail) else '<stop>'] += 1
            expected[tok.decode([canon_ids[j]])] += 1
    print(json.dumps({'run': run, 'k': k, 'turns': n_turns, 'turns_with_dup_close': n_bad,
                      'slot_of_first_wrong_token': dict(sorted(slots.items(), key=lambda kv: str(kv[0]))),
                      'expected': dict(expected.most_common(4)), 'wrote': dict(wrote.most_common(4))}, ensure_ascii=False))
