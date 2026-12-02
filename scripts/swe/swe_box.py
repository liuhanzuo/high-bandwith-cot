"""SWE-bench Verified task sandboxes without docker (2026-11-26): the official instance images
(Docker Hub swebench/sweb.eval.x86_64.*) unpacked by singularity into /scratch/swe/img/<id>, run rootless
(--userns --contain --cleanenv: no host /home, /tmp or env; no pid namespace, which userns cannot mount) with a per-run writable overlay directory.
  pull(iid)                       -> image sandbox dir (cached)
  Box(iid, run_dir).run(cmd)      -> (exit_code, output) of `bash -lc cmd` in /testbed, state kept in the overlay
  Box.diff()                      -> git diff of /testbed against the image's HEAD (the model's patch)
  evaluate(inst, patch, run_dir)  -> SWE-bench report (fresh overlay: apply patch, run the official eval script, grade)
"""
import json, os, shutil, subprocess, time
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


class Box:
    def __init__(self, iid, run_dir):
        self.iid, self.img = iid, pull(iid)
        self.dir = Path(run_dir)
        for sub in ('ov', 'work', 'io'):
            (self.dir/sub).mkdir(parents=True, exist_ok=True)

    def run(self, cmd, timeout=600):
        argv = ['singularity', 'exec', '--userns', '--contain', '--cleanenv', '--overlay', str(self.dir/'ov'), '--workdir', str(self.dir/'work'),
                '--bind', f"{self.dir/'io'}:/swe_io", '--pwd', '/testbed', '--env', 'PAGER=cat,GIT_PAGER=cat,TERM=dumb',
                str(self.img), 'bash', '-lc', 'source /opt/miniconda3/bin/activate testbed 2>/dev/null; ' + cmd]
        try:
            r = subprocess.run(argv, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace',
                               timeout=timeout, stdin=subprocess.DEVNULL)   # one stream: keeps test output between the eval markers
            return r.returncode, r.stdout
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b'').decode(errors='replace') if isinstance(e.stdout, bytes) else (e.stdout or '')
            return 124, out + f'\n[command timed out after {timeout} s]'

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
