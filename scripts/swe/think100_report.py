"""Thinking-on AR on the 100-task Verified subset (2026-12-16): keep vs drop history thinking, against the
thinking-off AR runs r2 / r2b on the same tasks. Reads results/swe-think-<BASE>-p*-{keep,drop} (all shards; the
aborted first try is swe-think-<BASE>-aborted-* and is not read) and results/swe-ar-dpo-r2{,b}.

Prints, per arm: tasks finished, resolved, mean calls / generated tokens / final prompt tokens / wall, the share of
the final context that is history reasoning (characters; keep only, drop sends none), repeated commands. Then paired
differences in resolve rate on the tasks both sides finished, with a 10k-sample bootstrap 95% interval.
2026-12-17: also the method in thinking mode (keep history thinking): --hybrid BASE (hybrid K=2 + block LoRA, on1) and
--write BASE (write-only K=2 control), read from results/swe-think-<BASE>-p*-keep, and per-arm server stats summed over
the shards' serve/swe-think-<BASE>-p*/ (FINAL_STATS.json, else the last stats line of server.log -- a shard whose
server was restarted counts only its last server): reply ratio = forward_steps / generated_tokens (one forward step
writes one K-token block = one history position), full-context ratio = fed_tokens / flat_tokens, history hit/reset.
Usage: python3 scripts/swe/think100_report.py [--base t100] [--hybrid t100h] [--write t100w]   (CPU only, ~1 min)
"""
import argparse, glob, json, os, random, re, statistics as st

RES = '/jfs/liuhanzuo/cot-research/swe/results'
IDS = '/home/high-bandwith-cot/scripts/swe/ids_100.json'
CMD = re.compile(r'<parameter=command>\n?(.*?)\n?</parameter>', re.S)


def load(pattern, ids):
    out = {}
    for f in glob.glob(f'{RES}/{pattern}/*/RESULT.json'):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if r['instance_id'] not in ids or r.get('eval_error'):
            continue
        d = os.path.dirname(f)
        try:
            m = json.load(open(d + '/messages.json'))
            m = m.get('messages', []) if isinstance(m, dict) else m
        except Exception:
            m = []
        asst = [x for x in m if x.get('role') == 'assistant']
        reason = sum(len(x.get('reasoning_content') or '') for x in asst)   # what the keep arm sends back
        ctx = sum(len(x.get('content') or '') for x in m) + reason
        cmds = [c[0].strip() for c in (CMD.findall(x.get('content') or '') for x in asst) if c]
        reps = len(cmds) - len(set(cmds))
        out[r['instance_id']] = dict(resolved=bool(r['resolved']), calls=r['n_calls'], gen=r.get('generated_tokens') or 0,
                                     prompt=r.get('final_prompt_tokens') or 0, wall=r.get('wall_seconds') or 0,
                                     reason_share=reason / ctx if ctx else 0.0, reps=reps,
                                     cap=(r.get('error') or '') == 'max calls 100')
    return out


SERVE = '/jfs/liuhanzuo/cot-research/swe/serve'
STAT_KEYS = ('generated_tokens', 'forward_steps', 'fed_tokens', 'flat_tokens', 'prefill_tokens', 'prompt_tokens',
             'history_hit', 'history_reset', 'history_rebuilt', 'errors', 'oom_recoveries')


def server_stats(base):
    tot, n = dict.fromkeys(STAT_KEYS, 0), 0
    for d in sorted(glob.glob(f'{SERVE}/swe-think-{base}-p*')):
        st_ = None
        if os.path.exists(d + '/FINAL_STATS.json'):
            st_ = json.load(open(d + '/FINAL_STATS.json'))
        elif os.path.exists(d + '/READY.json') and not os.path.exists(d + '/STOP'):   # still serving: ask it
            try:
                import urllib.request
                url = json.load(open(d + '/READY.json'))['url']
                st_ = json.loads(urllib.request.urlopen(url + '/', timeout=5).read())
            except Exception:
                st_ = None
        if st_ is None and not os.path.exists(d + '/FINAL_STATS.json') and os.path.exists(d + '/server.log'):
            for line in open(d + '/server.log', errors='replace'):
                if line.startswith('{"stats"'):
                    try:
                        st_ = json.loads(line)['stats']
                    except Exception:
                        pass
        if st_:
            n += 1
            for k in STAT_KEYS:
                tot[k] += st_.get(k) or 0
    return tot if n else None


def boot(a, b, keys, n=10000, seed=0):
    rng = random.Random(seed)
    d = [a[k] - b[k] for k in keys]
    if not d:
        return float('nan'), float('nan'), float('nan')
    m = sum(d) / len(d)
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return 100 * m, 100 * bs[int(0.025 * n)], 100 * bs[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='t100')
    ap.add_argument('--hybrid', default='t100h')
    ap.add_argument('--write', default='t100w')
    a = ap.parse_args()
    ids = set(json.load(open(IDS)))
    arms = {'keep': load(f'swe-think-{a.base}-p*-keep', ids), 'drop': load(f'swe-think-{a.base}-p*-drop', ids),
            'hybrid K=2 on1 (keep)': load(f'swe-think-{a.hybrid}-p*-keep', ids),
            'write-only K=2 (keep)': load(f'swe-think-{a.write}-p*-keep', ids),
            'AR r2 (off)': load('swe-ar-dpo-r2', ids), 'AR r2b (off)': load('swe-ar-dpo-r2b', ids)}
    serve = {'keep': a.base, 'hybrid K=2 on1 (keep)': a.hybrid, 'write-only K=2 (keep)': a.write}
    print(f'| arm | finished | resolved | rate | calls | gen tok | final prompt | wall min | reasoning share (chars) | repeats/task | hit 100 calls |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for name, rs in arms.items():
        v = list(rs.values())
        if not v:
            print(f'| {name} | 0 | | | | | | | | | |'); continue
        mean = lambda k: st.mean(x[k] for x in v)
        print(f'| {name} | {len(v)} | {sum(x["resolved"] for x in v)} | {100 * mean("resolved"):.1f}% | {mean("calls"):.1f} | '
              f'{mean("gen") / 1000:.1f}k | {mean("prompt") / 1000:.1f}k | {mean("wall") / 60:.0f} | {100 * mean("reason_share"):.1f}% | '
              f'{mean("reps"):.2f} | {sum(x["cap"] for x in v)} |')
    print('\nserver stats (summed over shards; AR keep shares its servers with drop):')
    print('| arm | gen tok | forward steps | reply ratio | fed / flat | full-context ratio | history hit / reset / rebuilt | errors | OOM recoveries |')
    print('|---|---:|---:|---:|---:|---:|---|---:|---:|')
    for name, base in serve.items():
        t = server_stats(base)
        if not t:
            print(f'| {name} | no stats | | | | | | | |'); continue
        rr = t['forward_steps'] / t['generated_tokens'] if t['generated_tokens'] else float('nan')
        # ar / mtp-noverify servers keep no history blocks and report no fed/flat: every history token is fed (1.0)
        fedflat = f'{t["fed_tokens"] / 1e6:.1f}M / {t["flat_tokens"] / 1e6:.1f}M' if t['flat_tokens'] else 'history plain'
        cr = t['fed_tokens'] / t['flat_tokens'] if t['flat_tokens'] else 1.0
        print(f'| {name} | {t["generated_tokens"] / 1e6:.2f}M | {t["forward_steps"] / 1e6:.2f}M | {rr:.3f} | '
              f'{fedflat} | {cr:.3f} | '
              f'{t["history_hit"]} / {t["history_reset"]} / {t["history_rebuilt"]} | {t["errors"]} | {t["oom_recoveries"]} |')
    ar = {k: (arms['AR r2 (off)'][k]['resolved'] + arms['AR r2b (off)'][k]['resolved']) / 2
          for k in arms['AR r2 (off)'] if k in arms['AR r2b (off)']}
    res = {n: {k: float(x['resolved']) for k, x in rs.items()} for n, rs in arms.items() if 'AR' not in n}
    res['AR off (mean r2/r2b)'] = ar
    H, W = 'hybrid K=2 on1 (keep)', 'write-only K=2 (keep)'
    print('\npaired resolve-rate differences (points, bootstrap 95% CI over tasks both sides finished):')
    for x, y in [('keep', 'drop'), ('keep', 'AR off (mean r2/r2b)'), ('drop', 'AR off (mean r2/r2b)'),
                 (H, 'keep'), (W, 'keep'), (H, W), (H, 'drop'), (H, 'AR off (mean r2/r2b)')]:
        A, B = res[x], res[y]
        if not set(A) & set(B):
            continue
        keys = sorted(set(A) & set(B))
        m, lo, hi = boot(A, B, keys)
        print(f'  {x} - {y}: {m:+.1f} [{lo:+.1f}, {hi:+.1f}] on {len(keys)} tasks')


if __name__ == '__main__':
    main()
