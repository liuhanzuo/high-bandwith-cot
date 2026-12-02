"""Pull the instance images of an id list into /scratch/swe/img (swe_box.pull), N at a time; an image singularity
cannot unpack (e.g. the pydata__xarray hard-link error) is rebuilt with manual_pull.py under sudo. When all are tried,
writes done_file (if given) with the list of failures. Usage: prefetch_images.py ids.json [N] [done_file]"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import swe_box
ids = json.load(open(sys.argv[1])); n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
done_file = sys.argv[3] if len(sys.argv) > 3 else None
t0, done, fails = time.time(), [], []
def one(i):
    try:
        swe_box.pull(i); ok = 'ok'
    except Exception as e:
        r = subprocess.run(['sudo', '-n', sys.executable, '-u', os.path.join(HERE, 'manual_pull.py'), i, f'{os.getuid()}:{os.getgid()}'],
                           capture_output=True, text=True)
        if r.returncode == 0 and (swe_box.IMG/i/'.ok').exists():
            ok = f'ok (manual_pull; singularity: {str(e)[-120:]})'
        else:
            ok = f'FAIL {str(e)[-200:]} | manual: {(r.stdout+r.stderr)[-200:]}'
            fails.append(i)
    done.append(i); print(f'[{len(done)}/{len(ids)}] {i} {ok} {round(time.time()-t0)}s', flush=True)
with ThreadPoolExecutor(n) as ex:
    list(ex.map(one, ids))
if done_file:
    open(done_file, 'w').write(json.dumps(dict(n=len(ids), fails=fails, seconds=round(time.time()-t0))))
