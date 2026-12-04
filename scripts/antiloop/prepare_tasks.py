"""Build the SWE-Gym task pool for anti-loop rollouts (2026-12-04).
1. SWE-Gym/SWE-Gym (HF, 2438 instances) parquet -> gym_box.DATA jsonl (test lists as JSON lists).
2. Drop every instance whose repo (case-insensitive) or instance_id appears in SWE-bench Verified (must be none).
3. Keep instances whose Docker Hub image exists (list from the hub search API, saved by --hub-list).
4. Seeded random order of the eligible pool; the first --n are the rollout list.
Usage: prepare_tasks.py --hub-list sweb_repos.json --n 1000 --seed 20261204 --out tasks/gym1000_s20261204.json
"""
import argparse, collections, json, random
from pathlib import Path

import pandas as pd

import gym_box

ap = argparse.ArgumentParser()
ap.add_argument('--parquet', default='/jfs/liuhanzuo/datasets/swe-gym/train.parquet')
ap.add_argument('--verified', default='/jfs/liuhanzuo/datasets/swebench_verified/test.jsonl')
ap.add_argument('--hub-list', required=True)
ap.add_argument('--n', type=int, default=1000)
ap.add_argument('--seed', type=int, default=20261204)
ap.add_argument('--out', required=True)
args = ap.parse_args()

df = pd.read_parquet(args.parquet)
rows = []
for r in df.to_dict('records'):
    r = {k: (list(v) if hasattr(v, 'tolist') and not isinstance(v, str) else v) for k, v in r.items()}
    rows.append(r)
gym_box.DATA.parent.mkdir(parents=True, exist_ok=True)
with open(gym_box.DATA, 'w') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False, default=str) + '\n')

ver = [json.loads(l) for l in open(args.verified)]
ver_repos, ver_ids = {v['repo'].lower() for v in ver}, {v['instance_id'].lower() for v in ver}
gym_repos = {r['repo'].lower() for r in rows}
overlap_repos = sorted(gym_repos & ver_repos)
clean = [r for r in rows if r['repo'].lower() not in ver_repos and r['instance_id'].lower() not in ver_ids]
hub = set(json.load(open(args.hub_list)))
avail = [r for r in clean if gym_box.image_name(r['instance_id']).split('/')[-1].split(':')[0] in hub]
ids = sorted(r['instance_id'] for r in avail)
random.Random(args.seed).shuffle(ids)
pick = ids[:args.n]
by = {r['instance_id']: r for r in avail}
info = dict(seed=args.seed, n=len(pick), swe_gym=len(rows), gym_repos=sorted(gym_repos), verified_repos=sorted(ver_repos),
            overlap_repos=overlap_repos, dropped_overlap=len(rows)-len(clean), with_image=len(avail),
            missing_image=sorted(r['instance_id'] for r in clean if r['instance_id'] not in by),
            picked_by_repo=dict(collections.Counter(by[i]['repo'] for i in pick).most_common()), order=ids)
out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(pick, indent=0))
out.with_suffix('.info.json').write_text(json.dumps(info, indent=1))
print(json.dumps({k: v for k, v in info.items() if k not in ('order', 'missing_image')}, indent=1))
print('missing images:', len(info['missing_image']))
