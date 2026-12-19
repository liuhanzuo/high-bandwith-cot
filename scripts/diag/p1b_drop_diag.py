"""Where does hybrid K=2 (th1 adapters) lose against same-backbone AR keep on the P1/P1b SWE-Gym tasks?

Arms: thk-p1-none (original AR), thk-p1-dpo (DPO AR), thk-p1-none-h2th1, thk-p1-dpo-h2th1 (hybrid K=2 + th1).
Only tasks finished by all four arms. Per arm:
  - outcome of the tasks AR resolves and hybrid does not (hit 100 calls / stopped without a patch / wrong patch);
  - re-run share: a command whose hash already appeared earlier in the same trajectory (not necessarily
    consecutive), and the same with an identical output; by call index (1-30 vs 31+);
  - tool error share: tool outputs whose exit_code is non-zero;
  - completion tokens per call by call index bucket;
  - on tasks both arms resolve: calls and generated tokens, paired ratio.
Usage: python3 scripts/diag/p1b_drop_diag.py [--arms run ...] [--pairs ar:hybrid ...]
  e.g. the write-K=1 diagnostic (12-19): --arms thk-p1-none thk-p1-none-h2th1 thk-p1-none-w1th1
       --pairs thk-p1-none:thk-p1-none-h2th1 thk-p1-none:thk-p1-none-w1th1 thk-p1-none-w1th1:thk-p1-none-h2th1
"""
import json, os, random, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'antiloop'))
import think_p1_report as T

ARMS = ['thk-p1-none', 'thk-p1-none-h2th1', 'thk-p1-dpo', 'thk-p1-dpo-h2th1']
PAIRS = [('thk-p1-none', 'thk-p1-none-h2th1'), ('thk-p1-dpo', 'thk-p1-dpo-h2th1')]
EXIT = re.compile(r'^exit_code: (-?\d+)')


def cmds(r):
    """(call index, cmd hash, out hash) for every command, call index from 1."""
    return [(i + 1, x.get('cmd'), x.get('out')) for i, c in enumerate(r['calls']) for x in c.get('cmds', [])]


def rerun(r, lo=1, hi=10**9):
    seen, seen_io, n = set(), set(), [0, 0, 0]
    for i, c, o in cmds(r):
        if c is None:
            continue
        if lo <= i <= hi:
            n[0] += 1; n[1] += c in seen; n[2] += (c, o) in seen_io
        seen.add(c); seen_io.add((c, o))
    return n


def tool_errors(run, iid):
    f = f'{T.AL}/rollouts/{run}/{iid}/messages.json'
    try:
        m = json.load(open(f))
    except Exception:
        return 0, 0
    codes = [int(x.group(1)) for x in (EXIT.match(t.get('content') or '') for t in m if t.get('role') == 'tool') if x]
    return len(codes), sum(c != 0 for c in codes)


def per_call(r, lo, hi):
    return [(c['usage'] or {}).get('completion_tokens', 0) for i, c in enumerate(r['calls']) if lo <= i + 1 <= hi]


def boot(d, n=4000):
    rng = random.Random(0); bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return f'{sum(d) / len(d):+.3f} [{bs[int(.025 * n)]:+.3f}, {bs[int(.975 * n)]:+.3f}]'


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', default=ARMS)
    ap.add_argument('--pairs', nargs='+', help='first:second, the second is reported as "hybrid"')
    args = ap.parse_args()
    arms = args.arms
    pairs = [tuple(p.split(':')) for p in args.pairs] if args.pairs else PAIRS
    A = {a: T.load(a) for a in arms}
    keys = sorted(set.intersection(*(set(A[a]) for a in arms)))
    print(f'{len(keys)} tasks finished by all {len(arms)} arms\n')

    print('| arm | re-run cmd (all calls) | re-run cmd+same out | re-run cmd, calls 1-30 | re-run cmd, calls 31+ | tool exit!=0 | tok/call 1-10 | 11-30 | 31-60 | 61-100 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    per_task = {}
    for a in arms:
        tot = [0, 0, 0]; early = [0, 0, 0]; late = [0, 0, 0]; te = [0, 0]; buckets = {b: [] for b in [(1, 10), (11, 30), (31, 60), (61, 100)]}
        per_task[a] = {}
        for k in keys:
            r = A[a][k]
            x = rerun(r); e = rerun(r, 1, 30); l = rerun(r, 31)
            tot = [p + q for p, q in zip(tot, x)]; early = [p + q for p, q in zip(early, e)]; late = [p + q for p, q in zip(late, l)]
            n, bad = tool_errors(a, k); te[0] += n; te[1] += bad
            for b in buckets:
                buckets[b] += per_call(r, *b)
            per_task[a][k] = dict(rerun=x[1] / max(x[0], 1), err=bad / max(n, 1))
        pc = lambda v: f'{100 * v[1] / max(v[0], 1):.1f}%'
        print(f'| {a} | {pc(tot)} | {100 * tot[2] / max(tot[0], 1):.1f}% | {pc(early)} | {pc(late)} | {100 * te[1] / max(te[0], 1):.1f}% | '
              + ' | '.join(f'{sum(v) / max(len(v), 1):.0f} (n={len(v)})' for v in buckets.values()) + ' |')

    for ar, hy in pairs:
        X, Y = A[ar], A[hy]
        print(f'\n## {hy} vs {ar}')
        lost = [k for k in keys if X[k]['resolved'] and not Y[k]['resolved']]
        won = [k for k in keys if Y[k]['resolved'] and not X[k]['resolved']]
        def kind(r):
            if str(r.get('error') or '').startswith('max calls'):
                return 'hit 100 calls'
            if not r.get('submitted'):
                return 'stopped, no patch'
            return 'wrong patch'
        from collections import Counter
        print(f'AR only resolved {len(lost)}: {dict(Counter(kind(Y[k]) for k in lost))}; AR calls on these: {sorted(X[k]["n_calls"] for k in lost)}')
        print(f'hybrid only resolved {len(won)}: AR failure kinds {dict(Counter(kind(X[k]) for k in won))}')
        cap_y = [k for k in keys if kind(Y[k]) == 'hit 100 calls']
        print(f'hybrid hit 100 calls on {len(cap_y)} tasks; AR on the same tasks: resolved {sum(X[k]["resolved"] for k in cap_y)}, '
              f'calls {sorted(X[k]["n_calls"] for k in cap_y)}')
        both = [k for k in keys if X[k]['resolved'] and Y[k]['resolved']]
        rc = sum(Y[k]['n_calls'] for k in both) / sum(X[k]['n_calls'] for k in both)
        rg = sum(Y[k]['generated_tokens'] for k in both) / sum(X[k]['generated_tokens'] for k in both)
        print(f'both resolved {len(both)}: calls hybrid/AR {rc:.2f}, generated tokens {rg:.2f}')
        print('per-task paired diff (hybrid - AR), task bootstrap 95% CI:')
        print('  re-run cmd share', boot([per_task[hy][k]['rerun'] - per_task[ar][k]['rerun'] for k in keys]))
        print('  tool exit!=0 share', boot([per_task[hy][k]['err'] - per_task[ar][k]['err'] for k in keys]))
        print('  calls', boot([Y[k]['n_calls'] - X[k]['n_calls'] for k in keys]))

    # failed tool calls by kind, and syntax errors by command length (lines)
    from collections import Counter
    B = [(1, 5), (6, 20), (21, 60), (61, 10**6)]
    print('\n| arm | exit!=0 per task | syntax err | inline python traceback | script traceback | missing file/cmd | grep no match | edit cmd fails | test run fails | other | '
          + ' | '.join(f'syntax err, cmd lines {lo}-{hi if hi < 10**6 else "+"}' for lo, hi in B) + ' |')
    print('|---|' + '---:|' * (9 + len(B)))
    for a in arms:
        cnt = Counter(); n = {b: 0 for b in B}; s = {b: 0 for b in B}
        for k in keys:
            for c, o in tool_pairs(a, k):
                L = c.count('\n') + 1; b = next(b for b in B if b[0] <= L <= b[1]); n[b] += 1
                mm = EXIT.match(o)
                if mm and int(mm.group(1)) != 0:
                    kd = err_kind(c, o); cnt[kd] += 1; s[b] += kd == 'syntax err'
        cols = ['syntax err', 'inline python traceback', 'script traceback', 'missing file/cmd', 'grep no match', 'edit cmd fails', 'test run fails', 'other']
        print(f'| {a} | {sum(cnt.values()) / len(keys):.1f} | ' + ' | '.join(f'{cnt[c] / len(keys):.2f}' for c in cols) + ' | '
              + ' | '.join(f'{100 * s[b] / max(n[b], 1):.2f}% ({s[b]}/{n[b]})' for b in B) + ' |')


CMD = re.compile(r'<parameter=command>\n?(.*?)\n?</parameter>', re.S)
SYN = re.compile(r'SyntaxError|IndentationError|unterminated|unexpected EOF|syntax error|was never closed|does not match opening')


def tool_pairs(run, iid):
    """(command text, tool output) for every tool message, matched in order to the preceding assistant's tool calls."""
    try:
        m = json.load(open(f'{T.AL}/rollouts/{run}/{iid}/messages.json'))
    except Exception:
        return []
    out, pend = [], []
    for x in m:
        if x.get('role') == 'assistant':
            pend = CMD.findall(x.get('content') or '')
        elif x.get('role') == 'tool' and pend:
            out.append((pend.pop(0), x.get('content') or ''))
    return out


def err_kind(cmd, out):
    o, c = out[:4000], cmd.strip()
    if SYN.search(o):
        return 'syntax err'
    if 'Traceback' in o and re.search(r'python3? -c|python3? - <<|python3? <<', c):
        return 'inline python traceback'
    if re.search(r'pytest|runtests|unittest', c):
        return 'test run fails'
    if 'Traceback' in o:
        return 'script traceback'
    if re.search(r'No such file|cannot access|not found', o):
        return 'missing file/cmd'
    if re.match(r'(cd \S+ && )?(grep|rg|git grep|find|ls)', c):
        return 'grep no match'
    if re.search(r'sed -i|cat >|cat <<|patch|apply|str_replace|>>', c):
        return 'edit cmd fails'
    return 'other'


if __name__ == '__main__':
    main()
