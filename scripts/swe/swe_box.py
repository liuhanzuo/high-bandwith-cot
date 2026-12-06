"""SWE-bench Verified task sandboxes without docker (2026-11-26): the official instance images
(Docker Hub swebench/sweb.eval.x86_64.*) unpacked by singularity into /scratch/swe/img/<id>, run rootless
(--userns --contain --cleanenv: no host /home, /tmp or env; no pid namespace, which userns cannot mount) with a per-run writable overlay directory.
  pull(iid)                       -> image sandbox dir (cached)
  Box(iid, run_dir).run(cmd)      -> (exit_code, output) of `bash -lc cmd` in /testbed, state kept in the overlay
  Box.diff()                      -> git diff of /testbed against the image's HEAD (the model's patch)
  evaluate(inst, patch, run_dir)  -> SWE-bench report (fresh overlay: apply patch, run the official eval script, grade)
"""
import hashlib, json, os, shutil, signal, subprocess, time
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


class Box:
    def __init__(self, iid, run_dir):
        self.iid, self.img = iid, pull(iid)
        self.dir = Path(run_dir)
        for sub in ('ov', 'work', 'io'):
            (self.dir/sub).mkdir(parents=True, exist_ok=True)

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
                'singularity', 'exec', '--userns', '--contain', '--cleanenv', '--overlay', str(self.dir/'ov'), '--workdir', str(self.dir/'work'),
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


def evaluate(inst, patch, run_dir, timeout=1800):
    from swebench.harness.test_spec.test_spec import make_test_spec
    from swebench.harness.grading import get_eval_report
    run_dir = Path(run_dir)
    shutil.rmtree(run_dir, ignore_errors=True)
    box = Box(inst['instance_id'], run_dir)
    spec = make_test_spec(inst)
    (box.dir/'io'/'patch.diff').write_text(patch or '')
    (box.dir/'io'/'eval.sh').write_text(spec.eval_script)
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
