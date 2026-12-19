"""What is in the extra thinking when history is read from K=2 blocks? (2026-12-18)

In hybrid mode every finished assistant turn (its thinking, its reply text and its tool-call commands) is stored as
K=2 blocks read back through the reader; tool outputs stay plain. So the model sees what the tools printed but not
exactly what it ran or concluded. This script counts, per arm, on the tasks every arm has finished (calls 3-30):
  words/call          mean thinking length in words
  wait/1k             "Wait" / "Hmm" / "Actually" / "hold on" per 1000 thinking words (self-correction)
  recall/1k           phrases about re-reading or re-checking earlier output ("again", "re-read", "re-run",
                      "earlier", "previous", "misread", "I'm not sure", "hallucinat") per 1000 thinking words
  dup cmd             share of bash commands that exactly repeat a command already run earlier in the same task
  dup cmd (consec.)   share that repeat a command from the immediately preceding call
Arms and paths as in think_diag_report.py. CPU only.
Usage: python3 scripts/swe/think_recheck_stats.py
"""
import glob, json, re

R = '/jfs/liuhanzuo/cot-research/swe/results'
IDS = '/jfs/liuhanzuo/cot-research/swe/logs/think/t40d-ids-all.json'
ARMS = [('AR keep (history plain, thinking kept)', 'swe-think-t100-p*-keep'),
        ('AR drop (history thinking removed)', 'swe-think-t100-p*-drop'),
        ('write-only K=2 (history plain)', 'swe-think-t100w-p*-keep'),
        ('diag: on1 head, history plain', 'swe-think-t40d-p*-keep'),
        ('hybrid K=2 + on1 (history as blocks)', 'swe-think-t100h-p*-keep'),
        ('hybrid K=2 + th1 (reader retrained)', 'swe-think-t40h1-p*-keep')]
WAIT = re.compile(r'\b(wait|hmm+|actually|hold on)\b', re.I)
RECALL = re.compile(r"\b(again|re-?read|re-?run|re-?check|re-?examine|earlier|previous(ly)?|misread|"
                    r"i'?m not sure|not sure (whether|if)|hallucinat\w*)\b", re.I)
CMD = re.compile(r'<parameter=command>\n(.*?)\n</parameter>', re.S)


def load(pattern, ids):
    out = {}
    for f in glob.glob(f'{R}/{pattern}/*/RESULT.json'):
        try:
            r = json.load(open(f))
            if r['instance_id'] not in ids or r.get('eval_error'):
                continue
            m = json.load(open(f.replace('RESULT.json', 'messages.json')))
        except Exception:
            continue
        out[r['instance_id']] = [x for x in m if x['role'] == 'assistant']
    return out


def stats(tasks, a=3, b=30):
    words = wait = recall = calls = cmds = dup = dupc = 0
    for asst in tasks:
        seen, prev = set(), set()
        for j, x in enumerate(asst, 1):
            cur = {c.strip() for c in CMD.findall(x.get('content') or '')}
            if a <= j <= b:
                rc = x.get('reasoning_content') or ''
                words += len(rc.split()); wait += len(WAIT.findall(rc)); recall += len(RECALL.findall(rc))
                calls += 1; cmds += len(cur); dup += len(cur & seen); dupc += len(cur & prev)
            seen |= cur; prev = cur
    return dict(words=words / max(calls, 1), wait=1000 * wait / max(words, 1), recall=1000 * recall / max(words, 1),
                dup=dup / max(cmds, 1), dupc=dupc / max(cmds, 1), calls=calls, cmds=cmds)


def main():
    ids = set(json.load(open(IDS)))
    data = {name: load(p, ids) for name, p in ARMS}
    common = set.intersection(*(set(d) for d in data.values() if d))
    print(f'{len(common)} tasks finished by every arm; calls 3-30\n')
    print('| arm | words/call | wait/1k words | recall/1k words | dup cmd | dup cmd (prev call) | calls | cmds |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for name, d in data.items():
        if not d:
            continue
        s = stats([d[k] for k in sorted(common)])
        print(f"| {name} | {s['words']:.0f} | {s['wait']:.1f} | {s['recall']:.1f} | {100 * s['dup']:.1f}% | "
              f"{100 * s['dupc']:.1f}% | {s['calls']} | {s['cmds']} |")


if __name__ == '__main__':
    main()
