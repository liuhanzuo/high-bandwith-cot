"""SWE-bench Verified task sandboxes without docker (2026-11-26): the official instance images
(Docker Hub swebench/sweb.eval.x86_64.*) unpacked by singularity into /scratch/swe/img/<id>, run rootless
(--userns --contain --cleanenv: no host /home, /tmp or env; no pid namespace, which userns cannot mount) with a per-run writable overlay directory.
  pull(iid)                       -> image sandbox dir (cached)
  Box(iid, run_dir).run(cmd)      -> (exit_code, output) of `bash -lc cmd` in /testbed, state kept in the overlay
  Box(iid, run_dir, offline=True) -> no network, git history cut back to the base commit's past (STRIP_FUTURE_GIT, 12-19)
  Box.diff()                      -> git diff of /testbed against the image's HEAD (the model's patch)
  evaluate(inst, patch, run_dir)  -> SWE-bench report (fresh overlay: apply patch, run the official eval script, grade)
"""
import hashlib, json, os, re, shutil, signal, subprocess, time
from pathlib import Path

ROOT = Path('/scratch/swe')
IMG, TMP = ROOT/'img', ROOT/'tmp'
ENV = dict(os.environ, SINGULARITY_TMPDIR=str(TMP), SINGULARITY_CACHEDIR=str(ROOT/'cache'))


def image_names(iid):
    # GHCR mirror of the official Verified images (Epoch AI; no Docker Hub anonymous pull limit), Docker Hub as fallback
    return ['docker://ghcr.io/epoch-research/swe-bench.eval.x86_64.' + iid + ':latest',
            'docker://swebench/sweb.eval.x86_64.' + iid.replace('__', '_1776_').lower() + ':latest']


def pull(iid, log=None):
    d = IMG/iid
    if (d/'.ok').exists():
        return d
    tmp = IMG/(iid+'.part')
    shutil.rmtree(tmp, ignore_errors=True)
    TMP.mkdir(parents=True, exist_ok=True)
    for name in image_names(iid):
        r = subprocess.run(['singularity', 'build', '--force', '--sandbox', str(tmp), name], env=ENV,
                           capture_output=True, text=True, timeout=3600)
        if r.returncode == 0:
            break
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        raise RuntimeError(f'pull {iid} failed: {r.stderr[-800:]}')
    (tmp/'.source').write_text(name)
    shutil.rmtree(d, ignore_errors=True)
    tmp.rename(d)
    (d/'.ok').write_text(str(time.time()))
    return d


SANDBOX_CPUS = int(os.environ.get('SWE_SANDBOX_CPUS', '4'))
OOM_MARK = Path('/scratch/gym/oomkills')          # written by scripts/antiloop/mem_watchdog.py


def kill_session(sid):
    """SIGKILL every process of session `sid` (12-06). killpg(sid) is not enough: singularity moves the container's
    processes into a process group of their own inside the same session, so a backgrounded or hanging process there
    survived the group kill and held the stdout pipe open (a `python /tmp/repro.py` blocked a Verified task for an hour)."""
    me = os.getpid()
    for p in os.listdir('/proc'):
        if not p.isdigit() or int(p) == me:
            continue
        try:
            stat = Path(f'/proc/{p}/stat').read_text()
            if int(stat[stat.rindex(')') + 2:].split()[3]) == sid:
                os.kill(int(p), signal.SIGKILL)
        except (OSError, ValueError, IndexError):
            continue


def _cpu_slice(key):
    """A fixed block of SANDBOX_CPUS cores from this process's affinity mask, chosen by hashing `key`."""
    cores = sorted(os.sched_getaffinity(0))
    blocks = max(1, len(cores) // SANDBOX_CPUS)
    b = int(hashlib.sha1(key.encode()).hexdigest(), 16) % blocks
    return ','.join(map(str, cores[b*SANDBOX_CPUS:(b+1)*SANDBOX_CPUS] or cores[:SANDBOX_CPUS]))


# 12-19: offline agent sandboxes (Box(..., offline=True); the agent runners' --offline). Reading trajectories showed the
# agent looking up the upstream fix: GitHub search for the issue number, `git clone` of upstream, a newer sdist from PyPI,
# and `git log --all` in /testbed, whose history goes years past the task's base commit in every image checked (SWE-Gym
# and Verified alike: 284-33200 later commits, newest 2024). Offline, every command runs in its own network namespace
# with only loopback (singularity --net --network none, allowed rootless; local sockets still work), and once per box the
# repository is cut back to the base commit's past in the run's overlay: every ref that is not an ancestor of HEAD is
# deleted (later tags and branches, remotes, stash; old release branches that never merged go too), reflogs expire and
# `git gc --prune=now` drops the unreachable objects. The working tree is not touched. 2-3 s per box (pandas, astropy);
# the overlay grows by the repacked history (100-270 MB), removed with the run dir. Grading (evaluate) stays online:
# official eval scripts may install test dependencies.
STRIP_FUTURE_GIT = r'''set -e; cd /testbed
b=$(git rev-list --all --not HEAD | wc -l); nb=$(git log --all -1 --format=%cs)
for r in $(git remote); do git remote remove "$r"; done
git for-each-ref --no-merged=HEAD --format="delete %(refname)" | git update-ref --stdin
rm -f .git/FETCH_HEAD .git/ORIG_HEAD .git/MERGE_HEAD .git/CHERRY_PICK_HEAD
git reflog expire --expire=now --all
git gc --prune=now --quiet
echo "STRIP future_before=$b future_after=$(git rev-list --all --not HEAD | wc -l) newest_before=$nb newest_after=$(git log --all -1 --format=%cs) head=$(git log -1 --format=%cs) refs_left=$(git for-each-ref | wc -l)"'''


class SetupError(RuntimeError):
    """The sandbox could not be prepared as asked (an infrastructure failure, not the model's)."""


def strip_future_git(box):
    """Run STRIP_FUTURE_GIT in `box` (any Box with .run); returns its counts, raises SetupError unless it left no later commit."""
    code, out = box.run(STRIP_FUTURE_GIT, timeout=900)
    m = re.search(r'^STRIP (.*)$', out or '', re.M)
    info = dict(kv.split('=', 1) for kv in m.group(1).split()) if m else {}
    if code != 0 or info.get('future_after') != '0':
        raise SetupError(f'stripping later git history failed (exit {code}): {(out or "")[-400:]}')
    return info


class Box:
    def __init__(self, iid, run_dir, offline=False):
        self.iid, self.img = iid, pull(iid)
        self.dir = Path(run_dir)
        self.offline = offline
        for sub in ('ov', 'work', 'io'):
            (self.dir/sub).mkdir(parents=True, exist_ok=True)
        self.git_strip = strip_future_git(self) if offline else None

    def run(self, cmd, timeout=600):
        """Same protections as scripts/antiloop/gym_box.Box.run (12-05): pinned to SANDBOX_CPUS cores with thread/build
        parallelism capped (containers report nproc = 192), own session killed as a group on timeout, and a kill by
        scripts/antiloop/mem_watchdog.py is reported as exit 137 with a note."""
        cpus = _cpu_slice(str(self.dir))
        n = SANDBOX_CPUS
        caps = (f'OMP_NUM_THREADS={n},OPENBLAS_NUM_THREADS={n},MKL_NUM_THREADS={n},NUMEXPR_MAX_THREADS={n},MAX_JOBS={n},'
                f'CMAKE_BUILD_PARALLEL_LEVEL={n},MAKEFLAGS=-j{n},'
                # modin starts Ray, which sizes its object store from the host's memory (4 TB here): one modin test
                # run took ~150 GB (12-05). Cap it and Ray's CPU count like the other pools.
                f'MODIN_CPUS={n},MODIN_MEMORY={8 * 2**30},RAY_DISABLE_MEMORY_MONITOR=1')
        argv = ['taskset', '-c', cpus,
                'singularity', 'exec', '--userns', '--contain', '--cleanenv', *(['--net', '--network', 'none'] if self.offline else []),
                '--overlay', str(self.dir/'ov'), '--workdir', str(self.dir/'work'),
                '--bind', f"{self.dir/'io'}:/swe_io", '--pwd', '/testbed', '--env', f'PAGER=cat,GIT_PAGER=cat,TERM=dumb,{caps}',
                str(self.img), 'bash', '-lc', 'source /opt/miniconda3/bin/activate testbed 2>/dev/null; ' + cmd]
        proc = subprocess.Popen(argv, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace',
                                stdin=subprocess.DEVNULL, start_new_session=True)   # one stream: keeps test output between the eval markers
        try:
            out, _ = proc.communicate(timeout=timeout)
            kill_session(proc.pid)     # a backgrounded daemon (e.g. `dmypy run` starts one) keeps the session and
                                       # its stdout pipe alive after bash exits; never let it outlive the command (12-05)
            mark = OOM_MARK/f'{proc.pid}.json'
            if mark.exists():
                try:
                    info = json.loads(mark.read_text())
                finally:
                    mark.unlink(missing_ok=True)
                return 137, (out or '') + (f"\n[command killed: the sandbox used {info.get('rss_gib')} GB of memory, "
                                           f"over the machine's limit]")
            return proc.returncode, out
        except subprocess.TimeoutExpired:
            kill_session(proc.pid)
            try:
                out, _ = proc.communicate(timeout=30)
            except subprocess.TimeoutExpired:       # something outside the session still holds the pipe: give up on it
                proc.kill()
                proc.stdout.close()
                out = ''
            return 124, (out or '') + f'\n[command timed out after {timeout} s]'

    def diff(self):
        # against the image's HEAD: the official images commit their environment setup on top of the base commit
        _, out = self.run('git -c core.fileMode=false add -A >/dev/null 2>&1; git -c core.fileMode=false diff --no-color --cached HEAD', timeout=120)
        return out if out.startswith('diff --git') else ''


# 12-19: some eval scripts reinstall the project first (`python -m pip install -e .` / `.[test]` / `python -m pip
# install .`: astropy, matplotlib, pytest, requests, ...). pip's uninstall renames the old dist-info directory, which the
# per-run overlay refuses for a directory of the image layer (EXDEV, "Invalid cross-device link"; deleting it instead
# fails with EIO), and the half-done uninstall often leaves the package (or pytest itself) unimportable, so the gold
# patch fails (dev validation: 24 of 24 invalid candidates had such a line). The image already has the project installed
# from /testbed at the task's commit (editable for -e), so these lines are dropped; only a patch to compiled extension
# sources would need the rebuild. Lines installing other packages are kept.
REINSTALL = re.compile(r'^\s*python -m pip install (-e )?\.(\[[^\]]*\])?( --verbose)?\s*$')


# 12-19, same overlay: renaming even a new directory under /testbed fails (EXDEV), so pytest's cache plugin crashes at
# session end ("pytest-cache-files-* -> .pytest_cache") after the tests ran, the -rA summary is never printed and every
# test counts as failed (dev: matplotlib gold patches; Verified matplotlib was 0/7 in every arm). The cache plugin is
# turned off through PYTEST_ADDOPTS, except in pytest's own repository, whose tests exercise it.


def eval_script(spec, repo=''):
    lines = [": 'skipped project reinstall, see swe_box.REINSTALL'" if REINSTALL.match(l) else l
             for l in spec.eval_script.split('\n')]
    if repo != 'pytest-dev/pytest':
        at = next((i + 1 for i, l in enumerate(lines) if l.startswith('set ')), 1)
        lines.insert(at, 'export PYTEST_ADDOPTS="-p no:cacheprovider"')
    return '\n'.join(lines)


def evaluate(inst, patch, run_dir, timeout=1800):
    from swebench.harness.test_spec.test_spec import make_test_spec
    from swebench.harness.grading import get_eval_report
    run_dir = Path(run_dir)
    shutil.rmtree(run_dir, ignore_errors=True)
    box = Box(inst['instance_id'], run_dir)
    spec = make_test_spec(inst)
    (box.dir/'io'/'patch.diff').write_text(patch or '')
    (box.dir/'io'/'eval.sh').write_text(eval_script(spec, inst.get('repo', '')))
    code, out = box.run('git apply -v /swe_io/patch.diff || patch --batch --fuzz=5 -p1 -i /swe_io/patch.diff', timeout=300)
    applied = code == 0
    log = run_dir/'test_output.txt'
    if applied:
        code, out2 = box.run('bash /swe_io/eval.sh', timeout=timeout)
        log.write_text(out2)
    else:
        log.write_text('PATCH APPLY FAILED\n' + out)
    rep = get_eval_report(spec, dict(instance_id=inst['instance_id'], model_name_or_path='x', model_patch=patch or None),
                          str(log), include_tests_status=True)[inst['instance_id']]
    rep['patch_applied'] = applied
    return rep
