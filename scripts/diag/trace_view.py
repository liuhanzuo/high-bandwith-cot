"""Compact per-call view of one SWE-Gym agent trajectory (antiloop/rollouts/<run>/<iid>/messages.json).

For every assistant turn: call index, reasoning length, the head and tail of the reasoning, each command, and for each
tool response its exit code and the head of its output. Use it to read long trajectories without loading the full text.

Usage: python3 scripts/diag/trace_view.py <run> <instance_id> [--calls 1-100] [--reason 400] [--cmd 600] [--out 300]
       [--full-reason N]   (print the full reasoning of call N)
"""
import argparse, json, re

AL = '/jfs/liuhanzuo/cot-research/antiloop'
CMD = re.compile(r'<parameter=command>\n?(.*?)\n?</parameter>', re.S)


def clip(s, n):
    s = s or ''
    return s if len(s) <= n else s[:n] + f' …[{len(s) - n} more chars]'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run'); ap.add_argument('iid')
    ap.add_argument('--calls', default='1-1000')
    ap.add_argument('--reason', type=int, default=400, help='chars of reasoning shown (half head, half tail)')
    ap.add_argument('--cmd', type=int, default=600)
    ap.add_argument('--out', type=int, default=300)
    ap.add_argument('--full-reason', type=int)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.calls.split('-'))
    m = json.load(open(f'{AL}/rollouts/{a.run}/{a.iid}/messages.json'))
    r = json.load(open(f'{AL}/rollouts/{a.run}/{a.iid}/RESULT.json'))
    print(f"# {a.run} {a.iid}: resolved={r['resolved']} submitted={r.get('submitted')} calls={r['n_calls']} "
          f"gen={r['generated_tokens']} error={r.get('error')}")
    if a.full_reason is None:
        issue = next((x['content'] for x in m if x.get('role') == 'user'), '')
        print('## issue (head)\n' + clip(issue, 1200) + '\n')
    call = 0
    for x in m:
        role = x.get('role')
        if role == 'assistant':
            call += 1
            if a.full_reason is not None:
                if call == a.full_reason:
                    print(x.get('reasoning_content') or ''); print('---- content ----'); print(x.get('content') or '')
                continue
            if not lo <= call <= hi:
                continue
            rc = x.get('reasoning_content') or ''
            h = a.reason // 2
            shown = rc if len(rc) <= a.reason else rc[:h] + f' …[{len(rc) - a.reason} chars]… ' + rc[-h:]
            print(f'\n=== call {call} | reasoning {len(rc)} chars')
            print('  think: ' + shown.replace('\n', ' '))
            cmds = CMD.findall(x.get('content') or '')
            if not cmds:
                print('  content: ' + clip(x.get('content'), a.cmd).replace('\n', ' '))
            for c in cmds:
                print('  $ ' + clip(c, a.cmd).replace('\n', '\n    '))
        elif role == 'tool' and a.full_reason is None and lo <= call <= hi:
            print('  -> ' + clip(x.get('content'), a.out).replace('\n', '\n     '))


if __name__ == '__main__':
    main()
