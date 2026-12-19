"""What do the extra calls of hybrid (th1) go to, compared with same-backbone AR keep? (P1b, SWE-Gym, 12-19)

Per command (from messages.json):
  kind:  read (cat/sed -n/head/tail/grep/rg/find/ls/git log|show|diff|status/nl/wc), edit (writes a file under /testbed:
         sed -i, perl -i, cat/tee > file, python that opens a file for writing or calls write_text/replace+write, patch),
         test (pytest / runtests / unittest / mypy's own test runner), script (other python/bash runs), other.
  ok / failed (exit_code != 0); for failed ones the exception type on the last Traceback line, and for syntax errors
  whether the broken code is in the command itself (<string>, <stdin>, /tmp/...) or in a repo file (/testbed/...).
Per task: calls, commands by kind, failed by kind, first call that edits /testbed, number of edit commands,
re-reads (a read command naming a /testbed file that an earlier read already named).
Reported for all common tasks and for the tasks where the hybrid arm hit the 100-call limit.
Usage: python3 scripts/diag/p1b_call_kinds.py [--pairs thk-p1-none:thk-p1-none-h2th1 ...]
"""
import argparse, json, os, re, sys
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'antiloop'))
import think_p1_report as T

CMD = re.compile(r'<parameter=command>\n?(.*?)\n?</parameter>', re.S)
EXIT = re.compile(r'^exit_code: (-?\d+)')
SYN = re.compile(r'SyntaxError|IndentationError|unterminated|unexpected EOF|syntax error|was never closed|does not match opening')
FILE = re.compile(r'/testbed/[\w./-]+\.\w+')


def kind(c):
    s = c.strip()
    s1 = re.sub(r'^(cd \S+ &&\s*)', '', s)
    if re.search(r'pytest|runtests|unittest|pytest_|tox\b|mypy/test|-m mypy.test', s):
        return 'test'
    writes = (re.search(r'sed -i|perl -i|\bpatch\b|git apply', s)
              or re.search(r'(cat|tee|echo|printf)[^|\n]*>\s*/testbed', s)
              or re.search(r">\s*/testbed/\S+", s)
              or (re.search(r'python3?', s) and re.search(r"write_text|\.write\(|open\([^)]*['\"]w", s) and '/testbed' in s))
    if writes:
        return 'edit'
    if re.match(r'(cat|sed -n|head|tail|grep|rg|find|ls|git (log|show|diff|status|grep|blame)|nl|wc|awk)\b', s1):
        return 'read'
    if re.search(r'\bpython3?\b|\bbash\b|\bsh\b|\./', s):
        return 'script'
    return 'other'


def exc_type(out):
    if SYN.search(out[:6000]):
        where = 'repo file' if re.search(r'File "/testbed/', out[:6000]) and not re.search(r'File "<(string|stdin)>"', out[:6000]) else 'command'
        return f'SyntaxError ({where})'
    m = re.findall(r'^(\w+(?:\.\w+)*(?:Error|Exception|Exit|Interrupt))\b', out, re.M)
    if m:
        return m[-1].split('.')[-1]
    if 'Traceback' in out:
        return 'Traceback (other)'
    return 'no traceback'


def pairs(run, iid):
    try:
        m = json.load(open(f'{T.AL}/rollouts/{run}/{iid}/messages.json'))
    except Exception:
        return []
    out, pend, call = [], [], 0
    for x in m:
        if x.get('role') == 'assistant':
            call += 1; pend = CMD.findall(x.get('content') or '')
        elif x.get('role') == 'tool' and pend:
            out.append((call, pend.pop(0), x.get('content') or ''))
    return out


def task_stats(run, iid):
    st = Counter(); seen = set(); first_edit = None; exc = Counter()
    for call, c, o in pairs(run, iid):
        k = kind(c); st[k] += 1
        mm = EXIT.match(o); bad = bool(mm and int(mm.group(1)) != 0)
        if bad:
            st['failed'] += 1; st[f'failed {k}'] += 1; exc[exc_type(o)] += 1
        if k == 'edit' and first_edit is None:
            first_edit = call
        if k == 'read':
            fs = set(FILE.findall(c))
            if fs & seen:
                st['re-read'] += 1
            seen |= fs
    return st, exc, first_edit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', nargs='+', default=['thk-p1-none:thk-p1-none-h2th1', 'thk-p1-dpo:thk-p1-dpo-h2th1'])
    args = ap.parse_args()
    for p in args.pairs:
        ar, hy = p.split(':')
        X, Y = T.load(ar), T.load(hy); keys = sorted(set(X) & set(Y))
        cap = [k for k in keys if str(Y[k].get('error') or '').startswith('max calls')]
        for label, ks in [('all common tasks', keys), (f'tasks where {hy} hit 100 calls', cap)]:
            print(f'\n## {hy} vs {ar}: {label} ({len(ks)})')
            rows = {}
            for run, R in [(ar, X), (hy, Y)]:
                tot = Counter(); exc = Counter(); fe = []
                for k in ks:
                    s, e, f = task_stats(run, k); tot += s; exc += e
                    if f is not None:
                        fe.append(f)
                n = len(ks)
                calls = sum(R[k]['n_calls'] for k in ks) / n
                rows[run] = (tot, exc, fe, calls)
            cols = ['read', 'edit', 'test', 'script', 'other', 'failed', 'failed read', 'failed edit', 'failed test', 'failed script', 're-read']
            print('| per task | calls | ' + ' | '.join(cols) + ' | first edit at call (median) |')
            print('|---|' + '---:|' * (len(cols) + 2))
            for run, (tot, exc, fe, calls) in rows.items():
                fe = sorted(fe)
                med = fe[len(fe) // 2] if fe else None
                print(f'| {run} | {calls:.1f} | ' + ' | '.join(f'{tot[c] / len(ks):.1f}' for c in cols) + f' | {med} |')
            print('failed commands by exception type, per task:')
            types = sorted(set(rows[ar][1]) | set(rows[hy][1]), key=lambda t: -(rows[hy][1][t] - rows[ar][1][t]))
            for t in types[:12]:
                print(f'  {t:28s} AR {rows[ar][1][t] / len(ks):5.2f}   hybrid {rows[hy][1][t] / len(ks):5.2f}')


if __name__ == '__main__':
    main()
