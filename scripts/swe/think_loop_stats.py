"""Do our compressed arms get stuck in loops with thinking on? (2026-12-18)

Verified thinking runs (all on the DPO r1+r2 backbone): per arm, from messages.json, the sequence of bash calls with
their outputs. A loop step = the same command with the same output as the previous call (the rule of the agent's
--loop-nudge / run_gym_agent's max_streak). Reported per arm, over all tasks of the arm:
  loop>=3 / loop>=15   tasks whose longest run of identical command+output reaches 3 / 15
  repeat cmd           share of calls whose exact command already ran earlier in the task (any output)
  repeat cmd+out       share of calls whose exact command AND output already appeared earlier
  cap                  tasks that hit the 100-call cap
Usage: python3 scripts/swe/think_loop_stats.py   (CPU only)
"""
import glob, json, re

R = '/jfs/liuhanzuo/cot-research/swe/results'
ARMS = [('AR keep', 'swe-think-t100-p*-keep'), ('AR drop', 'swe-think-t100-p*-drop'),
        ('write-only K=2 (pretrained head)', 'swe-think-t100w-p*-keep'), ('diag: on1 head, history plain', 'swe-think-t40d-p*-keep'),
        ('hybrid K=2 + on1', 'swe-think-t100h-p*-keep'), ('hybrid K=2 + th1', 'swe-think-t40h1-p*-keep')]
CMD = re.compile(r'<parameter=command>\n(.*?)\n</parameter>', re.S)


def task_stats(msgs):
    seq, pending = [], []
    for m in msgs:
        if m['role'] == 'assistant':
            pending = [c.strip() for c in CMD.findall(m.get('content') or '')]
        elif m['role'] == 'tool' and pending:
            seq.append((pending.pop(0), (m.get('content') or '').strip()))
    best = cur = 0; prev = None; seen_c, seen_co = set(), set(); rc = rco = 0
    for c, o in seq:
        cur = cur + 1 if (c, o) == prev else 1; best = max(best, cur); prev = (c, o)
        rc += c in seen_c; rco += (c, o) in seen_co; seen_c.add(c); seen_co.add((c, o))
    return best, rc, rco, len(seq)


def main():
    print('| arm | tasks | loop>=3 | loop>=15 | repeat cmd | repeat cmd+out | repeat cmd / task | hit 100 calls |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for name, pat in ARMS:
        n = l3 = l15 = rc = rco = tot = cap = 0
        for f in glob.glob(f'{R}/{pat}/*/RESULT.json'):
            try:
                r = json.load(open(f)); m = json.load(open(f.replace('RESULT.json', 'messages.json')))
            except Exception:
                continue
            if r.get('eval_error'):
                continue
            b, a, c, t = task_stats(m)
            n += 1; l3 += b >= 3; l15 += b >= 15; rc += a; rco += c; tot += t
            cap += str(r.get('error') or '').startswith('max calls')
        print(f'| {name} | {n} | {l3} | {l15} | {100 * rc / max(tot, 1):.1f}% | {100 * rco / max(tot, 1):.1f}% | {rc / max(n, 1):.1f} | {cap} |')


if __name__ == '__main__':
    main()
