"""Fallback image pull for instances whose layers singularity/umoci cannot unpack (2026-11-26: the pydata__xarray images
have a hard link whose target is not in the layer: 'unpack entry ... link: no such file or directory').
skopeo copies the image into a dir: layout; the layers are applied in order with tarfile (OCI whiteouts honoured,
a hard link with a missing target becomes a plain copy of the same file from a lower layer if there is one, else skipped);
run as root (sudo) so modes and special files extract, then chown to the calling user. Result: swe_box.IMG/<iid> with .ok.
Usage: sudo -n <python> manual_pull.py <iid> <uid>:<gid>"""
import json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import swe_box  # noqa: E402

iid, owner = sys.argv[1], sys.argv[2]
d, part, oci = swe_box.IMG/iid, swe_box.IMG/(iid+'.manual'), swe_box.TMP/('oci_'+iid)
if (d/'.ok').exists():
    sys.exit(f'{iid} already present')
name = swe_box.image_names(iid)[0]
shutil.rmtree(oci, ignore_errors=True); shutil.rmtree(part, ignore_errors=True)
subprocess.run(['skopeo', 'copy', '--override-os', 'linux', '--override-arch', 'amd64', name.replace('docker://', 'docker://', 1),
                'dir:'+str(oci)], check=True, capture_output=True)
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
subprocess.run(['chown', '-R', '--no-dereference', owner, str(part)], check=True)
(part/'.source').write_text(name + ' (manual_pull.py)')
(part/'.manual_skipped').write_text('\n'.join(skipped))
shutil.rmtree(d, ignore_errors=True)
part.rename(d)
(d/'.ok').write_text(str(time.time()))
subprocess.run(['chown', owner, str(d/'.ok'), str(d/'.source'), str(d/'.manual_skipped')])
shutil.rmtree(oci, ignore_errors=True)
print(iid, 'ok; skipped', len(skipped), skipped[:5])
