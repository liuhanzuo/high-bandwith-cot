"""Report of hyb_kl_where.py (2026-12-08, CPU): the student's KL to the teacher per scored token, hybrid layout (earlier
turns compressed) vs plain layout (same weights, nothing compressed), split by where the target token's trigram
(the token and the two before it) occurs earlier in the conversation:
  hist-only   only inside earlier assistant turns (compressed in the hybrid layout)
  text        in tool output / template text (maybe also in earlier turns)
  turn-only   only earlier in this same turn (ordinary tokens in both layouts)
  novel       nowhere earlier
and, for hist-only, how many turns back the latest occurrence is. Usage: hyb_kl_where_report.py FILE.pt [FILE2.pt ...]
"""
import bisect, collections, sys
import torch


def report(path):
    data = torch.load(path, weights_only=False)
    by = collections.defaultdict(lambda: [0, 0., 0., 0, 0])     # n, kl_hyb, kl_plain, agree_hyb, agree_plain
    back = collections.defaultdict(lambda: [0, 0., 0., 0, 0])
    for rec in data['rollouts']:
        T, starts, n_real = rec['teacher'], rec['starts'], rec['n_real']
        owner = [-1] * len(T)                                  # turn index for assistant-turn tokens, else -1
        for t, (a, n) in enumerate(zip(starts, n_real)):
            for y in range(a, min(len(T), a + n)):
                owner[y] = t
        pos = collections.defaultdict(list)
        for y in range(2, len(T)):
            pos[(T[y - 2], T[y - 1], T[y])].append(y)
        for t, j, slot, x, kh, ah, kp, ap in rec['rows']:
            earlier = pos.get((T[x - 2], T[x - 1], T[x]), []) if x >= 2 else []
            earlier = earlier[:bisect.bisect_left(earlier, x)]
            src = [owner[y] for y in earlier]
            if not earlier:
                cat = 'novel'
            elif any(o == -1 for o in src):
                cat = 'text'
            elif all(o == t for o in src):
                cat = 'turn-only'
            else:
                cat = 'hist-only'
            for key, table in (((slot, cat), by), ((slot, 'all'), by)):
                r = table[key]; r[0] += 1; r[1] += kh; r[2] += kp; r[3] += ah; r[4] += ap
            if cat == 'hist-only':
                gap = t - max(o for o in src if o != t)
                b = back[(slot, '1' if gap == 1 else '2-3' if gap <= 3 else '4-10' if gap <= 10 else '>10')]
                b[0] += 1; b[1] += kh; b[2] += kp; b[3] += ah; b[4] += ap
    print(f'== {path}  ({len(data["rollouts"])} rollouts)')
    for slot in sorted({s for s, _ in by}):
        tot = by[(slot, 'all')]
        excess = tot[1] - tot[2]
        print(f'slot {slot}: {"":11s} {"tokens":>7s} {"share":>6s} {"KL hyb":>8s} {"KL plain":>8s} {"agree hyb":>9s} '
              f'{"agree plain":>11s} {"share of excess KL":>18s}')
        for cat in ('all', 'hist-only', 'text', 'turn-only', 'novel'):
            n, kh, kp, ah, ap = by[(slot, cat)]
            if not n:
                continue
            print(f'         {cat:11s} {n:7d} {n / tot[0]:6.1%} {kh / n:8.4f} {kp / n:8.4f} {ah / n:9.1%} {ap / n:11.1%} '
                  f'{(kh - kp) / excess if excess else 0:18.1%}')
        for g in ('1', '2-3', '4-10', '>10'):
            n, kh, kp, ah, ap = back[(slot, g)]
            if n:
                print(f'         hist-only, latest {g:>4s} turns back: {n:6d} KL hyb {kh / n:.4f} plain {kp / n:.4f} '
                      f'agree {ah / n:.1%} / {ap / n:.1%}')


for p in sys.argv[1:]:
    report(p)
