"""Score predictions on Lecture-VMR.

Usage:  python evaluate.py predictions.json [--data ../data]
predictions.json: a list of {"video_id": ..., "query_id": ..., "start": seconds, "end": seconds},
one per benchmark question. Prints R1@{0.3,0.5,0.7} and mIoU (%), pooled and per fold, using the
lecture-disjoint folds of data/splits.json (the paper reports the pooled numbers).
"""
import argparse, json, os
import numpy as np


def iou(p, g):
    i = max(0.0, min(p[1], g[1]) - max(p[0], g[0]))
    u = max(p[1], g[1]) - min(p[0], g[0])
    return i / u if u > 0 else 0.0


def report(v):
    v = np.asarray(v, float)
    return {'R1@0.3': 100 * (v >= .3).mean(), 'R1@0.5': 100 * (v >= .5).mean(),
            'R1@0.7': 100 * (v >= .7).mean(), 'mIoU': 100 * v.mean(), 'n': len(v)}


ap = argparse.ArgumentParser()
ap.add_argument('pred')
ap.add_argument('--data', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'))
a = ap.parse_args()
Q = json.load(open(os.path.join(a.data, 'queries_clean.json')))
S = json.load(open(os.path.join(a.data, 'splits.json')))
P = {(r['video_id'], r['query_id']): (float(r['start']), float(r['end'])) for r in json.load(open(a.pred))}
missing = [(q['video_id'], q['query_id']) for q in Q if (q['video_id'], q['query_id']) not in P]
if missing:
    raise SystemExit(f'{len(missing)} questions have no prediction, e.g. {missing[:3]}')
scores = {(q['video_id'], q['query_id']): iou(P[(q['video_id'], q['query_id'])], (q['start'], q['end'])) for q in Q}
print('pooled', {k: round(v, 2) for k, v in report(list(scores.values())).items()})
for f, d in S.items():
    te = set(d['test'])
    print(f, {k: round(v, 2) for k, v in report([s for (v, _), s in scores.items() if v in te]).items()})
