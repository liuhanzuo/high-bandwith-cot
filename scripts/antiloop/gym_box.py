"""SWE-Gym task sandboxes for anti-loop training data (2026-12-04). Training environments only: SWE-Gym repos
(pandas, MONAI, moto, mypy, dvc, dask, modin, pydantic, conan, hydra, bokeh) share no repository with SWE-bench
Verified (checked in prepare_tasks.py); Verified tasks and trajectories are never used here.

Same interface as scripts/swe/swe_box.py (not modified; other runs import it):
  pull(iid)                       -> image sandbox dir /scratch/gym/img/<iid> (cached)
  Box(iid, run_dir).run(cmd)      -> (exit_code, output) of `bash -lc cmd` in /testbed (rootless singularity, per-run overlay)
  Box.diff()                      -> git diff of /testbed against HEAD (the image's HEAD is the task's base commit)
  evaluate(inst, patch, run_dir)  -> report dict (resolved, FAIL_TO_PASS/PASS_TO_PASS success/failure, patch_applied)

Images: the SWE-Gym instance images on Docker Hub (xingyaoww/sweb.eval.x86_64.<owner>_s_<repo>-<n>, lower case; built by
the SWE-Gym/OpenHands authors; /testbed at base_commit, conda env testbed, repo already installed), pulled through
mirror.gcr.io (anonymous Docker Hub allows 100 manifest requests per hour per IP, ~3 per image, and the whole cluster
shares one IP). Every pulled image is also kept as a SIF on /jfs (SIF_DIR); later pulls unpack that copy.
Useful detail (2026-12-04): on this devbox `singularity build --sandbox` from a SIF (and the SIF's own extraction path)
fails with 'Failed to create container process: Operation not permitted', so a SIF is turned into a sandbox by locating its
squashfs partition (singularity sif list) and running `unsquashfs -o <offset>` (2-3 s, no container needed); a plain sandbox
directory then runs fine with `singularity exec --userns --overlay`. Images are still pulled with `singularity build`.

Grading follows the SWE-Gym fork of the SWE-bench harness (github.com/SWE-Gym/SWE-Bench-Package, swegym/harness
constants.py / test_spec.py / log_parsers.py, read 2026-12-04): reset the test files of test_patch to base_commit, apply
test_patch, run the repo's test command on those files (mypy: `-k "<[case ...] names>"`), parse the pytest -rA lines;
resolved = every FAIL_TO_PASS and PASS_TO_PASS test PASSED or XFAIL. One deliberate difference: the repo's install
command is not re-run before the tests (the image already has it; re-running needs network and minutes per task, and
`pip install -e` fails on the overlay); for pandas, a patch touching compiled sources (.pyx/.pxd/.pxi/.c/.cpp/.h) is
recompiled in place first (ninja for meson builds, else setup.py build_ext --inplace).
"""
import fcntl, hashlib, json, os, re, shutil, signal, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'swe'))
from swe_box import SetupError, strip_future_git  # noqa: E402,F401   (offline boxes, 12-19: see swe_box.STRIP_FUTURE_GIT)

ROOT = Path('/scratch/gym')
IMG, TMP = ROOT/'img', ROOT/'tmp'
SIF_DIR = Path('/jfs/liuhanzuo/cot-research/antiloop/sif')
DATA = Path('/jfs/liuhanzuo/datasets/swe-gym/swe_gym.jsonl')
ENV = dict(os.environ, SINGULARITY_TMPDIR=str(TMP), SINGULARITY_CACHEDIR=str(ROOT/'cache'))
START, END = '>>>>> Start Test Output', '>>>>> End Test Output'
NON_TEST_EXTS = ['.json', '.png', 'csv', '.txt', '.md', '.jpg', '.jpeg', '.pkl', '.yml', '.yaml', '.toml']
COMPILED = re.compile(r'^diff --git a/\S+\.(pyx|pxd|pxi|c|cpp|h) ', re.M)


class RateLimited(RuntimeError):
    pass


def image_names(iid):
    # Google's Docker Hub mirror first (no per-IP Docker Hub quota; 2026-12-04 it served every probed SWE-Gym image),
    # Docker Hub itself as fallback
    tail = 'xingyaoww/sweb.eval.x86_64.' + iid.replace('__', '_s_').lower() + ':latest'
    return ['docker://mirror.gcr.io/' + tail, 'docker://docker.io/' + tail]


def image_name(iid):
    return image_names(iid)[-1]


def load_instances(path=DATA):
    return {r['instance_id']: r for r in map(json.loads, open(path))}


def _build(dst, src, timeout=3600):
    return subprocess.run(['singularity', 'build', '--force', '--disable-cache', '--sandbox', str(dst), src], env=ENV,
                          capture_output=True, text=True, timeout=timeout)


def sif_offset(sif):
    """Byte offset of the squashfs partition in a SIF (singularity sif list), e.g. 36864."""
    r = subprocess.run(['singularity', 'sif', 'list', str(sif)], capture_output=True, text=True, timeout=120)
    m = re.search(r'\|(\d+)-(\d+)\s*\|FS \(Squashfs', r.stdout)
    if not m:
        raise RuntimeError(f'no squashfs partition in {sif}: {r.stdout[-300:]} {r.stderr[-300:]}')
    return int(m.group(1))


def sif_to_sandbox(sif, dst, timeout=1800):
    """sandbox dir at dst from a SIF without container tools: unsquashfs the partition at its offset."""
    off = sif_offset(sif)
    r = subprocess.run(['unsquashfs', '-no-xattrs', '-o', str(off), '-d', str(dst), '-processors', '8', str(sif)],
                       capture_output=True, text=True, timeout=timeout)
    if not (Path(dst)/'testbed').exists() and not (Path(dst)/'opt').exists():
        raise RuntimeError(f'unsquashfs {sif} failed: {r.stderr[-600:]}')
    # unsquashfs exits 2 on recoverable warnings (xattrs); the tree is complete if /testbed and /opt are there
    shutil.rmtree(Path(f'{dst}.xattr'), ignore_errors=True)


def pull(iid, hub=True, keep_sif=True):
    """Image sandbox dir for iid: local copy, else unpack the /jfs SIF, else pull the image (mirror.gcr.io, then Docker
    Hub) and save a SIF. A SIF that does not unpack is deleted and the image pulled again.
    Raises RateLimited on a Docker Hub 429, RuntimeError on other failures."""
    d = IMG/iid
    if (d/'.ok').exists():
        return d
    IMG.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)
    with open(IMG/(iid+'.lock'), 'w') as lk:          # one builder per image across threads and processes
        fcntl.flock(lk, fcntl.LOCK_EX)
        if (d/'.ok').exists():
            return d
        tmp, sif = IMG/(iid+'.part'), SIF_DIR/(iid+'.sif')
        shutil.rmtree(tmp, ignore_errors=True)
        if sif.exists():
            try:
                sif_to_sandbox(sif, tmp)
                source = str(sif)
            except Exception as exc:   # damaged SIF (e.g. build interrupted): drop it and pull the image again
                print(f'[gym_box] {sif} did not unpack ({str(exc)[-300:]}); pulling the image again', flush=True)
                shutil.rmtree(tmp, ignore_errors=True)
                sif.unlink(missing_ok=True)
        if not sif.exists():
            if not hub:
                raise RuntimeError(f'{iid}: no local image or SIF and hub=False')
            for source in image_names(iid):
                r = _build(tmp, source)
                err = r.stderr[-800:]
                if r.returncode == 0 or 'unpack entry' in err:
                    break
                if 'toomanyrequests' in err or '429' in err:
                    raise RateLimited(err)          # the next source would be rate limited the same way
                shutil.rmtree(tmp, ignore_errors=True)
            if r.returncode != 0:
                shutil.rmtree(tmp, ignore_errors=True)
                err = r.stderr[-800:]
                if 'toomanyrequests' in err or '429' in err:
                    raise RateLimited(err)
                if 'unpack entry' not in err:
                    raise RuntimeError(f'pull {iid} failed: {err}')
                # hard link whose target is not in its layer (pandas, dvc images): root-side unpack (manual_pull_gym.py)
                m = subprocess.run(['sudo', '-n', sys.executable, '-u', str(Path(__file__).resolve().parent/'manual_pull_gym.py'), iid,
                                    f'{os.getuid()}:{os.getgid()}'], capture_output=True, text=True, timeout=3600)
                merr = (m.stdout + m.stderr)[-800:]
                if m.returncode != 0 or not tmp.is_dir():
                    shutil.rmtree(tmp, ignore_errors=True)
                    if 'toomanyrequests' in merr or '429' in merr:
                        raise RateLimited(merr)
                    raise RuntimeError(f'pull {iid} failed: {err} | manual_pull_gym: {merr}')
                source += ' (manual_pull_gym.py)'
            if keep_sif:
                SIF_DIR.mkdir(parents=True, exist_ok=True)
                part = SIF_DIR/(iid+'.sif.part')
                r = subprocess.run(['singularity', 'build', '--force', str(part), str(tmp)], env=ENV,
                                   capture_output=True, text=True, timeout=3600)
                if r.returncode == 0:
                    part.rename(sif)
                else:
                    part.unlink(missing_ok=True)
                    print(f'[gym_box] SIF save failed for {iid}: {r.stderr[-300:]}', flush=True)
        if not (tmp/'testbed').exists() and not (tmp/'opt').exists():
            shutil.rmtree(tmp, ignore_errors=True)
            raise RuntimeError(f'{iid}: unpacked sandbox has no /testbed or /opt')
        (tmp/'.source').write_text(source)
        shutil.rmtree(d, ignore_errors=True)
        tmp.rename(d)
        (d/'.ok').write_text(str(time.time()))
    return d


def drop(iid):
    """Delete the local sandbox of iid (the SIF on /jfs stays)."""
    subprocess.run(['chmod', '-R', 'u+rwX', str(IMG/iid)], capture_output=True)   # overlay dirs can lose user bits
    shutil.rmtree(IMG/iid, ignore_errors=True)
    (IMG/(iid+'.lock')).unlink(missing_ok=True)


SANDBOX_CPUS = int(os.environ.get('GYM_SANDBOX_CPUS', '4'))
OOM_MARK = Path('/scratch/gym/oomkills')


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


class Box:
    def __init__(self, iid, run_dir, hub=False, offline=False):
        """offline=True (12-19): no network and git history cut back to the base commit's past, as swe_box.Box."""
        self.iid, self.img = iid, pull(iid, hub=hub)
        self.dir = Path(run_dir)
        self.offline = offline
        for sub in ('ov', 'work', 'io'):
            (self.dir/sub).mkdir(parents=True, exist_ok=True)
        self.git_strip = strip_future_git(self) if offline else None

    def run(self, cmd, timeout=600):
        """Run `cmd` in the sandbox, pinned to SANDBOX_CPUS cores with thread/build parallelism capped to match.
        12-04: containers report nproc = 192 (the whole host), so an unpinned pandas rebuild ran ninja -j194 (~1-2 GB per
        compile job) and every OpenBLAS/OMP pool spawned 192 threads; a few such sandboxes OOM-killed a 256 GiB job (and
        earlier the dev box). The command runs in its own session and the whole group is killed on timeout (without a pid
        namespace, children of a killed `singularity exec` used to survive)."""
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
                '--bind', f"{self.dir/'io'}:/swe_io", '--pwd', '/testbed',
                '--env', f'PAGER=cat,GIT_PAGER=cat,TERM=dumb,PYTEST_XDIST_AUTO_NUM_WORKERS={n},{caps}',
                str(self.img), 'bash', '-lc', 'source /opt/miniconda3/bin/activate testbed 2>/dev/null; ' + cmd]
        proc = subprocess.Popen(argv, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace',
                                stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            out, _ = proc.communicate(timeout=timeout)
            kill_session(proc.pid)     # a backgrounded daemon (e.g. `dmypy run` starts one) keeps the session and
                                       # its stdout pipe alive after bash exits; never let it outlive the command (12-05)
            mark = OOM_MARK/f'{proc.pid}.json'          # mem_watchdog.py killed this session for using too much memory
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
        _, out = self.run('git -c core.fileMode=false add -A >/dev/null 2>&1; git -c core.fileMode=false diff --no-color --cached HEAD', timeout=120)
        return out if out.startswith('diff --git') else ''


# ---- grading (SWE-Gym fork of the SWE-bench harness) ----

def test_cmd(inst):
    repo, v = inst['repo'], inst['version']
    if repo == 'python/mypy':
        base = 'pytest -rA -k' if v in ('1.7', '1.8', '1.9', '1.10', '1.11') else 'pytest -n0 -rA -k'
        keys = re.findall(r'\[case ([^\]]+)\]', inst['test_patch'])
        return base + ' "' + ' or '.join(keys) + '"'
    base = {'getmoto/moto': 'pytest -n0 -rA', 'conan-io/conan': 'pytest -n0 -rA', 'dask/dask': 'pytest -n0 -rA  --color=no',
            'Project-MONAI/MONAI': 'pytest -rA ', 'iterative/dvc': 'pytest -rA', 'bokeh/bokeh': 'pytest -rA -n0',
            'modin-project/modin': 'pytest -n0 -rA',
            'pydantic/pydantic': 'pytest -rA --tb=short -vv -o console_output_style=classic --no-header',
            'pandas-dev/pandas': 'pytest -rA --tb=long', 'facebookresearch/hydra': 'pytest -rA --tb=long'}[repo]
    files = [d for d in re.findall(r'diff --git a/.* b/(.*)', inst['test_patch']) if not any(d.endswith(e) for e in NON_TEST_EXTS)]
    return ' '.join([base, *files])


def eval_script(inst, rebuild=False):
    test_files = re.findall(r'diff --git a/.* b/(.*)', inst['test_patch'])
    reset = f"git checkout {inst['base_commit']} {' '.join(test_files)}"
    lines = ['cd /testbed', 'git config --global --add safe.directory /testbed']
    if inst['repo'] == 'conan-io/conan':
        lines.append('export PYTHONPATH=${PYTHONPATH:-}:$(pwd)')
    if rebuild and inst['repo'] == 'pandas-dev/pandas':
        # recompile in place: meson builds (pandas >= 2.1) with ninja, older ones with setup.py build_ext. Re-running
        # `pip install -e .` as the official harness does fails here (overlay dirs cannot be renamed: EXDEV).
        lines.append('B=$(ls -d /testbed/build/cp3* 2>/dev/null | head -1); if [ -f "$B/build.ninja" ]; then ninja -C "$B" >/dev/null 2>&1; '
                     'else python setup.py build_ext --inplace -j 8 >/dev/null 2>&1; fi; echo "rebuild exit $?"')
    lines += [reset, f"git apply -v - <<'EOF_114329324912'\n{inst['test_patch']}\nEOF_114329324912",
              f'echo "{START}"', test_cmd(inst), f'echo "{END}"', reset]
    return '\n'.join(lines) + '\n'


STATUSES = ('PASSED', 'FAILED', 'SKIPPED', 'ERROR', 'XFAIL')


def parse_log(repo, log):
    sm = {}
    if repo == 'pydantic/pydantic':          # parse_log_pytest_pydantic
        esc = str.maketrans('', '', ''.join(chr(c) for c in range(1, 32)))
        for line in log.split('\n'):
            line = re.sub(r'\[(\d+)m', '', line).translate(esc)
            line = re.sub(r'FAILED\s*\[.*?\]', 'FAILED', line)
            if line.startswith(STATUSES):
                if line.startswith('FAILED'):
                    line = line.replace(' - ', ' ')
                tc = line.split()
                if len(tc) > 1:
                    sm[tc[1]] = tc[0]
            elif line.endswith(STATUSES):
                tc = line.split()
                if len(tc) > 1:
                    sm[tc[0]] = tc[1]
        return sm
    for line in log.split('\n'):                # parse_log_pytest
        if line.startswith(STATUSES):
            if line.startswith('FAILED'):
                line = line.replace(' - ', ' ')
            tc = line.split()
            if len(tc) > 1:
                sm[tc[1]] = tc[0]
    return sm


def _tests(inst, key):
    v = inst[key]
    return json.loads(v) if isinstance(v, str) else list(v)


def grade(inst, log):
    if START not in log or END not in log:
        body, found = '', False
    else:
        body, found = log.split(START, 1)[1].split(END, 1)[0], True
    sm = parse_log(inst['repo'], body)
    # pytest prints non-printable / non-ASCII characters of parametrized ids escaped (\x81), the dataset has them raw
    ok = lambda t: sm.get(t, sm.get(t.encode('unicode_escape').decode('ascii'))) in ('PASSED', 'XFAIL')
    rep = {}
    for key in ('FAIL_TO_PASS', 'PASS_TO_PASS'):
        ts = _tests(inst, key)
        rep[key] = dict(success=[t for t in ts if ok(t)], failure=[t for t in ts if not ok(t)])
    rep['tests_found'] = found
    rep['resolved'] = found and not rep['FAIL_TO_PASS']['failure'] and not rep['PASS_TO_PASS']['failure']
    rep['tests_status'] = sm
    return rep


def evaluate(inst, patch, run_dir, timeout=1800):
    run_dir = Path(run_dir)
    shutil.rmtree(run_dir, ignore_errors=True)
    box = Box(inst['instance_id'], run_dir)
    (box.dir/'io'/'patch.diff').write_text(patch or '')
    (box.dir/'io'/'eval.sh').write_text(eval_script(inst, rebuild=bool(COMPILED.search(patch or ''))))
    applied, out = True, ''
    if patch:
        code, out = box.run('git apply -v /swe_io/patch.diff || patch --batch --fuzz=5 -p1 -i /swe_io/patch.diff', timeout=300)
        applied = code == 0
    log = run_dir/'test_output.txt'
    if applied:
        t0 = time.time()
        code, out2 = box.run('bash /swe_io/eval.sh', timeout=timeout)
        log.write_text(out2)
        rep = grade(inst, out2)
        rep['eval_seconds'] = round(time.time()-t0, 1)
    else:
        log.write_text('PATCH APPLY FAILED\n' + out)
        rep = dict(resolved=False, tests_found=False, tests_status={})
    rep['patch_applied'] = applied
    return rep
