"""SWE-Gym copy of scripts/swe/manual_pull.py (2026-12-04; the pandas/dvc SWE-Gym images hit the same umoci error:
'unpack entry: opt/miniconda3/pkgs/... link: unpriv.link: unpriv.wrap target: no such file or directory').
Original note (2026-11-26): fallback image pull for instances whose layers singularity/umoci cannot unpack (the
pydata__xarray images have a hard link whose target is not in the layer).
skopeo copies the image into a dir: layout; the layers are applied in order with tarfile (OCI whiteouts honoured,
a hard link with a missing target becomes a plain copy of the same file from a lower layer if there is one, else skipped);
run as root (sudo) so modes and special files extract, then chown to the calling user. Result: gym_box.IMG/<iid>.part
(the caller, gym_box.pull, saves the SIF and moves it into place).
Usage: sudo -n <python> manual_pull_gym.py <iid> <uid>:<gid>"""
import json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gym_box as swe_box  # noqa: E402   (same names: IMG, TMP)

iid, owner = sys.argv[1], sys.argv[2]
d, part, oci = swe_box.IMG/iid, swe_box.IMG/(iid+'.part'), swe_box.TMP/('oci_'+iid)
if (d/'.ok').exists():
    sys.exit(f'{iid} already present')
name = swe_box.image_names(iid)[0]          # mirror.gcr.io
shutil.rmtree(oci, ignore_errors=True); shutil.rmtree(part, ignore_errors=True)
r = subprocess.run(['skopeo', 'copy', '--override-os', 'linux', '--override-arch', 'amd64', name, 'dir:'+str(oci)],
                   capture_output=True, text=True)
if r.returncode != 0:          # stderr shows a Docker Hub 429 (toomanyrequests) to the caller
    shutil.rmtree(oci, ignore_errors=True)
    sys.exit('skopeo copy failed: ' + r.stderr[-600:])
man = json.loads((oci/'manifest.json').read_text())
part.mkdir(parents=True)
skipped = []


def under(p):
    p = os.path.normpath(p.lstrip('/'))
    assert not p.startswith('..'), p
    return part/p


for layer in man['layers']:
    blob = oci/layer['digest'].split(':', 1)[1]
    with tarfile.open(blob, 'r:*') as tf:
        for m in tf:
            base, parent = os.path.basename(m.name), os.path.dirname(m.name)
            if base == '.wh..wh..opq':
                dd = under(parent)
                if dd.is_dir():
                    for c in dd.iterdir():
                        shutil.rmtree(c) if c.is_dir() and not c.is_symlink() else c.unlink()
                continue
            if base.startswith('.wh.'):
                t = under(os.path.join(parent, base[4:]))
                if t.is_dir() and not t.is_symlink():
                    shutil.rmtree(t)
                elif t.exists() or t.is_symlink():
                    t.unlink()
                continue
            t = under(m.name)
            if (t.exists() or t.is_symlink()) and not (m.isdir() and t.is_dir() and not t.is_symlink()):
                shutil.rmtree(t) if t.is_dir() and not t.is_symlink() else t.unlink()
            if m.islnk():
                src = under(m.linkname)
                if src.exists():
                    t.parent.mkdir(parents=True, exist_ok=True)
                    os.link(src, t)
                else:
                    skipped.append(m.name)
                continue
            try:
                tf.extract(m, part, set_attrs=True, numeric_owner=True, filter='fully_trusted')
            except Exception as exc:
                skipped.append(f'{m.name}: {exc}')
(part/'.manual_skipped').write_text('\n'.join(skipped))
subprocess.run(['chown', '-R', '--no-dereference', owner, str(part)], check=True)
shutil.rmtree(oci, ignore_errors=True)
print(iid, 'ok; skipped', len(skipped), skipped[:5])
