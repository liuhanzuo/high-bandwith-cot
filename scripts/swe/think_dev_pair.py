"""Paired comparison of thinking-mode dev runs on the tasks every arm has finished (12-20).

Each arm is one or more result directories (results/swe-think-<TAG>-keep); a later TAG overrides an earlier one for the
same task, which is how the 500-call results are put together: the original half plus its <TAG>-r500 resume.
Reports per arm: solved, call-cap hits, finish_reason=length, calls per task, generated tokens per call, tool failures
per task and per call, syntax errors, "name not found" exceptions (AttributeError / ImportError / ModuleNotFoundError /
NameError), the failure rate by call index; then paired solve differences with a task-level bootstrap.

    python scripts/swe/think_dev_pair.py                      # the default arms below
    python scripts/swe/think_dev_pair.py --arm AR=dev-none-off-a,dev-none-off-b --arm spec=dev-p3gs-off-a,dev-p3gs-off-b
"""
import argparse, glob, json, os, random, re

R = '/jfs/liuhanzuo/cot-research/swe/results'
CMD = re.compile(r'<parameter=command>\n?(.*?)\n?</parameter>', re.S)
EXIT = re.compile(r'^exit_code: (-?\d+)')
SYN = re.compile(r'SyntaxError|IndentationError|unterminated|unexpected EOF|syntax error|was never closed|does not match opening')
NAME = re.compile(r'\b(AttributeError|ImportError|ModuleNotFoundError|NameError)\b')
BUCKETS = [(1, 3), (4, 15), (16, 30), (31, 10**9)]
DEFAULT = ['AR=dev-none-off-a,dev-none-off-b,dev-none-off-a-r500,dev-none-off-b-r500',
           'P3-G=dev-p3g-off-a,dev-p3g-off-b,dev-p3g-off-a-r500,dev-p3g-off-b-r500',
           'spec=dev-p3gs-off-a,dev-p3gs-off-b']


def load(tags):
    out = {}
    for tag in tags:
        for f in glob.glob(f'{R}/swe-think-{tag}-keep/*/RESULT.json'):
            out[os.path.basename(os.path.dirname(f))] = (os.path.dirname(f), json.load(open(f)))
    return out


def tool_results(d):
    """(call index, command, tool output) for every tool result of a finished task."""
    m = json.load(open(f'{d}/messages.json'))
    out, pend, ci = [], [], 0
    for x in m:
        if x.get('role') == 'assistant':
            ci += 1
            pend = CMD.findall(x.get('content') or '')
        elif x.get('role') == 'tool':
            out.append((ci, pend.pop(0) if pend else None, x.get('content') or ''))
    return out


def summary(name, arm, com):
    s = dict(solved=0, cap=0, length=0, calls=0, gen=0, ncall=0, tool=0, fail=0, syn=0, nm=0)
    bk = {b: [0, 0] for b in BUCKETS}
    for i in com:
        d, r = arm[i]
        s['solved'] += r['resolved']
        s['cap'] += str(r.get('error') or '').startswith('max calls')
        s['length'] += any(c.get('finish') == 'length' for c in r['calls'])
        s['calls'] += r['n_calls']
        s['gen'] += sum((c.get('usage') or {}).get('completion_tokens', 0) for c in r['calls'])
        s['ncall'] += len(r['calls'])
        for ci, _, out in tool_results(d):
            e = EXIT.match(out)
            f = bool(e and int(e.group(1)) != 0) or out.startswith('error: invalid')
            s['tool'] += 1; s['fail'] += f
            s['syn'] += f and bool(SYN.search(out[:4000])); s['nm'] += f and bool(NAME.search(out[:4000]))
            for b in BUCKETS:
                if b[0] <= ci <= b[1]:
                    bk[b][0] += 1; bk[b][1] += f
    n = len(com)
    print(f"{name:8s} solved {s['solved']:3d} | cap {s['cap']:2d} length {s['length']:2d} | calls/task {s['calls']/n:5.1f} "
          f"gen/call {s['gen']/max(1, s['ncall']):6.0f} | tool fails/task {s['fail']/n:5.2f} fail rate {s['fail']/max(1, s['tool']):.3f} "
          f"syntax/task {s['syn']/n:.2f} name-err/task {s['nm']/n:.2f}")
    print('         fail rate by call index: ' + '  '.join(
        f"{lo}-{hi if hi < 10**9 else '':<3}: {v[1]/max(1, v[0]):.3f}" for (lo, hi), v in bk.items()))


def paired(a, b, com, label, n_boot=10000):
    x = [a[i][1]['resolved'] for i in com]
    y = [b[i][1]['resolved'] for i in com]
    d = [p - q for p, q in zip(x, y)]
    n, rng = len(d), random.Random(0)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    print(f'{label}: {sum(x)} vs {sum(y)}, only left {sum(p and not q for p, q in zip(x, y))} / only right '
          f'{sum(q and not p for p, q in zip(x, y))}, diff {100*sum(d)/n:+.1f} pts, '
          f'95% CI [{100*bs[int(.025*n_boot)]:+.1f}, {100*bs[int(.975*n_boot)]:+.1f}]')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', action='append', help='NAME=TAG[,TAG...] (later tags override earlier ones per task)')
    args = ap.parse_args()
    arms = {}
    for spec in args.arm or DEFAULT:
        name, tags = spec.split('=', 1)
        arms[name] = load(tags.split(','))
    com = sorted(set.intersection(*[set(a) for a in arms.values()]))
    capped = {k: sum(str(a[i][1].get('error') or '').startswith('max calls 100') for i in com) for k, a in arms.items()}
    print(f'{len(com)} tasks finished by every arm; still at the 100-call cap (not yet resumed): {capped}')
    for name, arm in arms.items():
        summary(name, arm, com)
    names = list(arms)
    for i, p in enumerate(names):
        for q in names[i + 1:]:
            paired(arms[q], arms[p], com, f'{q} vs {p}')
    first = arms[names[0]]
    print(f'{names[0]} solve rate on these {len(com)}: {sum(first[i][1]["resolved"] for i in com)/max(1, len(com)):.2f}; '
          f'on all its {len(first)}: {sum(r["resolved"] for _, r in first.values())/max(1, len(first)):.2f}')


if __name__ == '__main__':
    main()
