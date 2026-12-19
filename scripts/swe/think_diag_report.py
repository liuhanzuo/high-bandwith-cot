"""Why does hybrid K=2 + on1 think longer per call in thinking mode? (2026-12-18)

The 100-task runs (experiments/SWE_500.md, last section) gave mean completion tokens per call: hybrid on1 1368,
write-only K=2 (pretrained MTP head, history plain) 660, AR keep 597, AR drop 1105. Two candidate causes:
  (a) reading:  the earlier turns' thinking, stored as K=2 blocks, is read as if it were absent -> it re-thinks each
                turn, like drop
  (b) writing:  the on1 MTP head (trained thinking-off) itself writes longer replies
Diagnostic arm t40d: mtp-noverify K=2 with the on1 MTP head (--mtp-weights comp-swe-k2-on1/mtp_head.pt), history
plain (no blocks, no reader, no block LoRA), thinking keep, on 40 random tasks of the 100 (seed 20261218).
  t40d ~ hybrid           -> the writer explains it (b)
  t40d ~ write-only/keep  -> reading compressed history explains it (a)
Per-call length is compared by call index, because the first calls share the same prompt in every arm (call 1 is
the same text everywhere) and later calls depend on each arm's own history. The main statistic: mean completion
tokens per call over calls 3-30, pooled per arm, as a ratio to the reference arm (AR keep by default since 12-18 14:00; --ref write-only for the old view),
with a task-level bootstrap 95% CI.
Also: resolved, calls, generated tokens per task, calls over 8192 tokens, on the same 40 tasks.
th1 (12-18): hybrid K=2 with the reading side (block LoRA + reader) re-distilled on thinking trajectories of the
other 60 tasks (mtp-train/comp-swe-k2-th1, MTP head = on1's), same 40 tasks, results swe-think-t40h1-p*-keep.
--main th1 compares on the tasks th1 has finished and adds the ratio of th1 to hybrid on1.
Usage: python3 scripts/swe/think_diag_report.py [--main diag|th1]   (CPU only, ~1 min)
"""
import argparse, glob, json, random, statistics as st

R = '/jfs/liuhanzuo/cot-research/swe/results'
IDS = '/jfs/liuhanzuo/cot-research/swe/logs/think/t40d-ids-all.json'
BUCKETS = [(1, 1), (2, 2), (3, 5), (6, 15), (16, 30), (31, 60), (61, 100)]


def load(pattern, ids):
    out = {}
    for f in glob.glob(f'{R}/{pattern}/*/RESULT.json'):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if r['instance_id'] in ids and not r.get('eval_error'):
            out[r['instance_id']] = r
    return out


def ctoks(r, a=1, b=10**9):
    return [(x['usage'] or {}).get('completion_tokens', 0) for j, x in enumerate(r['calls'], 1) if a <= j <= b]


def ratio_ci(A, B, keys, a=3, b=30, n=5000, seed=0):
    keys = [k for k in keys if ctoks(A[k], a, b) and ctoks(B[k], a, b)]
    if not keys:
        return float('nan'), float('nan'), float('nan'), 0
    rng = random.Random(seed)

    def stat(T):
        sa = sum(sum(ctoks(A[k], a, b)) for k in T); na = sum(len(ctoks(A[k], a, b)) for k in T)
        sb = sum(sum(ctoks(B[k], a, b)) for k in T); nb = sum(len(ctoks(B[k], a, b)) for k in T)
        return (sa / na) / (sb / nb)
    bs = sorted(stat([rng.choice(keys) for _ in keys]) for _ in range(n))
    return stat(keys), bs[int(.025 * n)], bs[int(.975 * n)], len(keys)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--main', default='diag', choices=['diag', 'th1'])
    ap.add_argument('--ref', default='keep', choices=['keep', 'write-only'], help='reference arm for the ratios (12-18: AR keep)')
    args = ap.parse_args()
    ids = json.load(open(IDS))
    arms = {'hybrid K=2 + th1 (reader retrained on thinking)': load('swe-think-t40h1-p*-keep', set(ids)),
            'diag: write-only K=2, on1 head': load('swe-think-t40d-p*-keep', set(ids)),
            'hybrid K=2 + on1': load('swe-think-t100h-p*-keep', set(ids)),
            'write-only K=2, pretrained head': load('swe-think-t100w-p*-keep', set(ids)),
            'AR keep': load('swe-think-t100-p*-keep', set(ids)),
            'AR drop': load('swe-think-t100-p*-drop', set(ids))}
    th1 = arms['hybrid K=2 + th1 (reader retrained on thinking)']
    if not th1:
        del arms['hybrid K=2 + th1 (reader retrained on thinking)']
    diag = th1 if args.main == 'th1' else arms['diag: write-only K=2, on1 head']
    done = sorted(diag)
    print(f'{args.main} arm finished {len(done)}/{len(ids)} tasks; every comparison below uses those tasks only\n')
    if not done:
        return
    print('| arm | resolved | calls | gen tok/task | per call | calls > 8192 | ' +
          ' | '.join(f'call {a}' if a == b else f'calls {a}-{b}' for a, b in BUCKETS) + ' |')
    print('|---|---:|---:|---:|---:|---:|' + '---:|' * len(BUCKETS))
    for name, d in arms.items():
        v = [d[k] for k in done if k in d]
        allc = [c for r in v for c in ctoks(r)]
        cells = []
        for a, b in BUCKETS:
            c = [c for r in v for c in ctoks(r, a, b)]
            cells.append(f'{st.mean(c):.0f}' if c else '')
        print(f'| {name} | {sum(r["resolved"] for r in v)}/{len(v)} | {st.mean(r["n_calls"] for r in v):.1f} | '
              f'{st.mean(r["generated_tokens"] for r in v) / 1000:.1f}k | {st.mean(allc):.0f} | '
              f'{sum(c > 8192 for c in allc)} | ' + ' | '.join(cells) + ' |')
    # 12-18 14:00 (user: "我们都和AR keep比吧"): AR keep is the reference by default; --ref write-only gives the old view
    base = arms['AR keep' if args.ref == 'keep' else 'write-only K=2, pretrained head']
    print(f'\nmean tokens per call over calls 3-30, ratio to {"AR keep" if args.ref == "keep" else "write-only K=2 with the pretrained head"} '
          '(task bootstrap 95% CI); resolved minus the reference, paired:')
    for name, d in arms.items():
        if d is base:
            continue
        ks = [k for k in done if k in d and k in base]
        m, lo, hi, n = ratio_ci(d, base, ks)
        diff = [int(d[k]['resolved']) - int(base[k]['resolved']) for k in ks]
        rng = random.Random(0); bs = sorted(sum(rng.choice(diff) for _ in diff) / len(diff) for _ in range(5000))
        print(f'  {name}: {m:.2f} [{lo:.2f}, {hi:.2f}] on {n} tasks; resolved {100 * sum(diff) / len(diff):+.1f} '
              f'[{100 * bs[125]:+.1f}, {100 * bs[4874]:+.1f}]')
    if th1:
        on1 = arms['hybrid K=2 + on1']
        m, lo, hi, n = ratio_ci(th1, on1, [k for k in done if k in th1 and k in on1])
        print(f'\nth1 / hybrid on1, calls 3-30: {m:.2f} [{lo:.2f}, {hi:.2f}] on {n} tasks')
        both = [k for k in done if k in th1 and k in on1]
        a = sum(th1[k]['resolved'] and not on1[k]['resolved'] for k in both)
        b = sum(on1[k]['resolved'] and not th1[k]['resolved'] for k in both)
        print(f'resolved on the same {len(both)} tasks: th1 {sum(th1[k]["resolved"] for k in both)}, '
              f'on1 {sum(on1[k]["resolved"] for k in both)} (only th1 {a}, only on1 {b})')


if __name__ == '__main__':
    main()
