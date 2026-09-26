"""python runpod/summarize_episodes.py NAME "runs/eval-NAME-s*/task*/episode.json" OUT.json
Aggregate per-scene episode.json files into the summary format used in results/."""
import glob
import json
import sys

name, pat, out = sys.argv[1], sys.argv[2], sys.argv[3]
eps, errs = [], []
for f in sorted(glob.glob(pat)):
    d = json.load(open(f))
    e = {'scene': d['scene_id'], 'task': d['task_id'], 'ep': d['episode'], 'level': d['level'],
         'success': bool(d['success']), 'steps': d['steps'], 'status': d.get('status')}
    if d.get('status') != 'completed':
        errs.append(e)
    eps.append(e)
by = {}
for e in eps:
    s, n = by.get(str(e['level']), [0, 0])
    by[str(e['level'])] = [s + int(e['success']), n + 1]
res = {'name': name, 'n': len(eps), 'success': sum(e['success'] for e in eps), 'by_level': by,
       'errors': errs, 'episodes': eps}
json.dump(res, open(out, 'w'), indent=1)
print(name, res['success'], '/', res['n'], by)
