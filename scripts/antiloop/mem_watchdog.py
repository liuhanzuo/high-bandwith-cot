"""Memory watchdog for the SWE-Gym sandboxes on a devbox (2026-12-05).

cgroups are read-only in Einsia containers, so a single sandbox cannot get its own memory limit; on 12-04 a few
sandboxes repeatedly drove whole jobs (256 GiB) into the OOM killer. This loop watches the container's
non-reclaimable memory (anon + shmem from /sys/fs/cgroup/memory.stat; page cache is reclaimable and ignored) and,
while it is above --kill-frac of memory.max, kills the sandbox session with the largest summed RSS.

A sandbox session is a process session whose leader runs `taskset ... singularity exec` (renamed by singularity to
'Singularity runtime parent'; gym_box.Box.run starts every
sandbox command with start_new_session=True, so the session id is the Popen pid). Before killing, a marker
/scratch/gym/oomkills/<sid>.json is written; Box.run sees it and returns exit code 137 with a note, so the agent gets a
normal tool result and the task goes on. Every kill is also appended to --log.

Usage: mem_watchdog.py [--kill-frac 0.85] [--interval 2] [--log /jfs/.../logs/watchdog_<host>.log]
"""
import argparse, json, os, signal, socket, time
from pathlib import Path

MARK = Path('/scratch/gym/oomkills')


def cgroup_limit():
    raw = Path('/sys/fs/cgroup/memory.max').read_text().strip()
    return None if raw == 'max' else int(raw)


def used():
    stat = dict(line.split() for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
    return int(stat.get('anon', 0)) + int(stat.get('shmem', 0))


def sessions():
    """{sid: (rss_bytes, leader cmdline)} for sandbox sessions."""
    page = os.sysconf('SC_PAGE_SIZE')
    rss, leader = {}, {}
    for p in os.listdir('/proc'):
        if not p.isdigit():
            continue
        try:
            stat = Path(f'/proc/{p}/stat').read_text()
            fields = stat[stat.rindex(')') + 2:].split()
            sid, pages = int(fields[3]), int(fields[21])
        except (OSError, ValueError, IndexError):
            continue
        rss[sid] = rss.get(sid, 0) + pages * page
        if int(p) == sid:
            try:
                leader[sid] = Path(f'/proc/{p}/cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
            except OSError:
                pass
    # the leader of a Box.run session starts as `taskset ... singularity exec ...` and singularity renames it to
    # 'Singularity runtime parent' (checked 12-05)
    return {s: (rss.get(s, 0), c) for s, c in leader.items()
            if c.startswith('Singularity runtime parent') or ('singularity' in c and ' exec ' in c)}


def top_procs(sid, n=3):
    """the largest processes of a session: (rss GiB, command line), so a kill record says what blew up"""
    page = os.sysconf('SC_PAGE_SIZE'); out = []
    for p in os.listdir('/proc'):
        if not p.isdigit():
            continue
        try:
            stat = Path(f'/proc/{p}/stat').read_text()
            fields = stat[stat.rindex(')') + 2:].split()
            if int(fields[3]) != sid:
                continue
            cmd = Path(f'/proc/{p}/cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
            out.append((int(fields[21]) * page, cmd))
        except (OSError, ValueError, IndexError):
            continue
    return [(round(r / 2**30, 1), c[:300]) for r, c in sorted(out, reverse=True)[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kill-frac', type=float, default=0.85)
    ap.add_argument('--interval', type=float, default=2.0)
    ap.add_argument('--kill-gib', type=float, help='absolute threshold instead of --kill-frac (tests)')
    ap.add_argument('--log', default=f'/jfs/liuhanzuo/cot-research/antiloop/logs/watchdog_{socket.gethostname()}.log')
    args = ap.parse_args()
    limit = cgroup_limit()
    thresh = args.kill_gib * 2**30 if args.kill_gib else (limit * args.kill_frac if limit else None)
    assert thresh, 'no memory.max and no --kill-gib'
    MARK.mkdir(parents=True, exist_ok=True)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    with open(args.log, 'a') as f:
        f.write(json.dumps(dict(t=time.strftime('%FT%T'), event='start', limit_gib=round((limit or 0) / 2**30, 1),
                                kill_gib=round(thresh / 2**30, 1))) + '\n')
    while True:
        u = used()
        if u > thresh:
            sess = sessions()
            if sess:
                sid, (rss, cmd) = max(sess.items(), key=lambda kv: kv[1][0])
                info = dict(t=time.strftime('%FT%T'), event='kill', sid=sid, rss_gib=round(rss / 2**30, 1),
                            used_gib=round(u / 2**30, 1), cmd=cmd[-300:], top=top_procs(sid))
                (MARK / f'{sid}.json').write_text(json.dumps(info))
                try:
                    os.killpg(sid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                with open(args.log, 'a') as f:
                    f.write(json.dumps(info) + '\n')
                time.sleep(1)
                continue
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
