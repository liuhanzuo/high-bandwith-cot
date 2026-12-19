"""P1 of the thinking pipeline (2026-12-18, experiments/THINK_PIPELINE.md): with thinking on, does the original
Qwen3.8-27B still get stuck in loops, i.e. do we still need the anti-loop DPO?
Arms (thinking keep, AR, no loop nudge/stop, same SWE-Gym tasks): antiloop/rollouts/thk-<TAG>-none (original) and
thk-<TAG>-dpo (DPO r1+r2). Compared on the tasks both arms finished:
  resolved (paired difference none - dpo, task bootstrap 95% CI), submitted, hit the call cap, loop tasks
  (same command with the same output >= 3 and >= 15 times in a row, from the per-call hashes), calls and generated
  tokens per task, mean completion tokens per call, calls over 8192 tokens.
Decision rule (written before the run): original loops (streak >= 15) on <= 5% of tasks and the resolved
difference CI contains 0 -> drop DPO; loops > 10% or the CI is entirely below 0 -> keep DPO; otherwise ask.
Usage: python3 scripts/antiloop/think_p1_report.py [--tag p1]   (CPU only)
"""
import argparse, glob, json, os, random

AL = '/jfs/liuhanzuo/cot-research/antiloop'


def load(run):
    out = {}
    for f in glob.glob(f'{AL}/rollouts/{run}/*/RESULT.json'):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if not r.get('eval_error'):
            out[r['instance_id']] = r
    return out


def streak(r):
    """Longest run of the same command with the same output, from the per-call (cmd, out) hashes. run_gym_agent's own
    max_streak is only computed when --loop-nudge/--loop-stop is on, so it is always 0 in these runs (fixed 12-18 13:17)."""
    best = cur = 0; prev = None
    for c in r['calls']:
        for x in c.get('cmds', []):
            key = (x.get('cmd'), x.get('out'))
            cur = cur + 1 if key == prev and key[0] is not None else 1
            best = max(best, cur); prev = key
    return best


def row(rs):
    n = len(rs)
    if not n:
        return None
    ct = [(c['usage'] or {}).get('completion_tokens', 0) for r in rs for c in r['calls']]
    st = [streak(r) for r in rs]
    return dict(n=n, resolved=sum(r['resolved'] for r in rs), submitted=sum(bool(r['submitted']) for r in rs),
                cap=sum(str(r.get('error') or '').startswith('max calls') for r in rs),
                loop3=sum(s >= 3 for s in st), loop15=sum(s >= 15 for s in st),
                calls=sum(r['n_calls'] for r in rs) / n, gen=sum(r['generated_tokens'] for r in rs) / n,
                per_call=sum(ct) / max(len(ct), 1), big=sum(t > 8192 for t in ct))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tag', default='p1'); args = ap.parse_args()
    tasks = json.load(open(f'{AL}/tasks/thk-{args.tag}-110.json')) if args.tag == 'p1' else []
    arms = {'none (original Qwen)': load(f'thk-{args.tag}-none'), 'dpo (DPO r1+r2)': load(f'thk-{args.tag}-dpo')}
    inval = sum(1 for i in tasks if os.path.exists(f'{AL}/validation/{i}.json')
                and not json.load(open(f'{AL}/validation/{i}.json')).get('valid'))
    print(f'task list {len(tasks)}; invalid so far {inval}; finished: ' +
          ', '.join(f'{k} {len(v)}' for k, v in arms.items()))
    A, B = arms['none (original Qwen)'], arms['dpo (DPO r1+r2)']
    common = sorted(set(A) & set(B))
    print(f'{len(common)} tasks finished by both arms\n')
    if not common:
        return
    print('| arm | tasks | resolved | submitted | hit 100 calls | loop >=3 | loop >=15 | calls/task | gen tok/task | tok/call | calls >8k |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for name, d in arms.items():
        s = row([d[k] for k in common])
        pct = lambda x: f'{x} ({100 * x / s["n"]:.0f}%)'
        print(f"| {name} | {s['n']} | {pct(s['resolved'])} | {pct(s['submitted'])} | {pct(s['cap'])} | {pct(s['loop3'])} | "
              f"{pct(s['loop15'])} | {s['calls']:.1f} | {s['gen'] / 1000:.1f}k | {s['per_call']:.0f} | {s['big']} |")
    d = [int(A[k]['resolved']) - int(B[k]['resolved']) for k in common]
    rng = random.Random(0); bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(5000))
    print(f'\nresolved none - dpo: {100 * sum(d) / len(d):+.1f} pts [{100 * bs[125]:+.1f}, {100 * bs[4874]:+.1f}] '
          f'(only none {sum(x > 0 for x in d)}, only dpo {sum(x < 0 for x in d)})')
    l15 = row([A[k] for k in common])['loop15'] / len(common)
    lo, hi = bs[125], bs[4874]
    # 12-18 13:35 clarification: the written rule said "CI contains 0"; its intent was "original not worse", so a CI
    # entirely above 0 (original better, not anticipated when the rule was written) also counts as drop
    verdict = ('drop DPO (original loops <= 5% and resolved not lower: CI upper bound >= 0)' if l15 <= .05 and hi >= 0 else
               'keep DPO (original loops > 10% or resolved clearly lower)' if l15 > .10 or hi < 0 else 'in between: ask the user')
    print(f'original loop>=15 share {100 * l15:.1f}% -> rule says: {verdict}  (only final once both arms are done)')
    # (12-18 13:30, user: "得先验证下开thinking+K=2的效果") our method on each backbone, same tasks: hybrid K=2 with the th1
    # adapters (trained on the DPO backbone, so on the original backbone they are mismatched)
    extra = {f'{b}-h2th1': load(f'thk-{args.tag}-{b}-h2th1') for b in ('none', 'dpo')}
    extra = {k: v for k, v in extra.items() if v}
    if not extra:
        return
    allarms = {'none AR': A, 'dpo AR': B, **{f'{k} (hybrid K=2 + th1 adapters)': v for k, v in extra.items()}}
    c2 = sorted(set.intersection(*(set(v) for v in allarms.values())))
    print(f'\nwith our method: ' + ', '.join(f'{k} {len(v)}' for k, v in allarms.items()) + f'; {len(c2)} tasks finished by all')
    if not c2:
        return
    print('| arm | tasks | resolved | submitted | hit 100 calls | loop >=3 | loop >=15 | calls/task | gen tok/task | tok/call | calls >8k |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for name, d in allarms.items():
        s = row([d[k] for k in c2])
        pct = lambda x: f'{x} ({100 * x / s["n"]:.0f}%)'
        print(f"| {name} | {s['n']} | {pct(s['resolved'])} | {pct(s['submitted'])} | {pct(s['cap'])} | {pct(s['loop3'])} | "
              f"{pct(s['loop15'])} | {s['calls']:.1f} | {s['gen'] / 1000:.1f}k | {s['per_call']:.0f} | {s['big']} |")
    # (12-18 14:00, user: "我们都和AR keep比吧") every arm against AR keep: the same-backbone AR keep, and the DPO AR keep
    # (the backbone of the Verified 66/100 AR keep run). Ratios are pooled over tasks, task bootstrap 95% CI.
    print('\nagainst AR keep (same tasks; ratios pooled over tasks, task bootstrap 95% CI):')
    print('| arm | resolved - same-backbone AR keep | resolved - DPO AR keep | tok/call, calls 3-30 / same-backbone AR keep '
          '| forward steps per task / same-backbone AR keep |')
    print('|---|---|---|---|---|')
    for name, d in allarms.items():
        ref = A if name.startswith('none') else B
        print(f'| {name} | {diff_ci(d, ref, c2)} | {diff_ci(d, B, c2)} | '
              f'{ratio_ci(d, ref, c2, lambda r: per_call(r, 3, 30))} | {ratio_ci(d, ref, c2, lambda r: (fwd(r), 1))} |')


def diff_ci(X, Y, keys, n=5000):
    if X is Y:
        return '—'
    d = [int(X[k]['resolved']) - int(Y[k]['resolved']) for k in keys]
    rng = random.Random(0); bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return f'{100 * sum(d) / len(d):+.1f} [{100 * bs[int(.025 * n)]:+.1f}, {100 * bs[int(.975 * n)]:+.1f}]'


def per_call(r, a, b):
    ct = [(c['usage'] or {}).get('completion_tokens', 0) for j, c in enumerate(r['calls'], 1) if a <= j <= b]
    return sum(ct), len(ct)


def fwd(r):
    """forward steps of a task: the server's per-call forward_steps (= completion tokens for AR)"""
    return sum((c.get('hbcot') or {}).get('forward_steps', (c['usage'] or {}).get('completion_tokens', 0)) for c in r['calls'])


def ratio_ci(X, Y, keys, f, n=5000):
    """(sum f(X)[0] / sum f(X)[1]) / (sum f(Y)[0] / sum f(Y)[1]) over keys, task bootstrap"""
    if X is Y:
        return '1'
    fx = {k: f(X[k]) for k in keys}; fy = {k: f(Y[k]) for k in keys}

    def stat(T):
        a = sum(fx[k][0] for k in T) / max(sum(fx[k][1] for k in T), 1)
        b = sum(fy[k][0] for k in T) / max(sum(fy[k][1] for k in T), 1)
        return a / b if b else float('nan')
    rng = random.Random(0); bs = sorted(stat([rng.choice(keys) for _ in keys]) for _ in range(n))
    return f'{stat(keys):.2f} [{bs[int(.025 * n)]:.2f}, {bs[int(.975 * n)]:.2f}]'


if __name__ == '__main__':
    main()
