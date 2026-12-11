import os
"""Seed-controlled re-run of the lecture adapter and its channel ablation (camera-ready).

Same model, loss, optimiser, schedule, folds and checkpoint selection as adapter.py. Two changes,
both answering the audit of the submitted version:
  * every configuration is started from the SAME seed (adapter.py seeded once and ran the four
    configurations from an advancing RNG stream, so an ablation was confounded with a different
    initialisation and example order);
  * the script is run for several seeds, and per-query predictions of EVERY configuration are
    written with (video_id, query_id), so results are joined on keys and never on position.
Seed 0 reproduces adapter.py's first configuration ('adapter') up to GPU non-determinism.

usage: python adapter_seeds.py <seed>      -> out/adapter_seed<seed>.json
"""
import json, sys, random, collections, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adapter import load_cache, iou_np, LCAP, OUT

SEED = int(sys.argv[1])
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
Q, vids, ctx, QE, QC, bmrow = load_cache()
print(len(Q), 'queries', len(vids), 'videos', 'seed', SEED, flush=True)


def zs(x):
    return (x - x.mean()) / (x.std() + 1e-6)


items = []
for i, q in enumerate(Q):
    c = ctx[q['video_id']]
    wins = c['wins']; nW = len(wins)
    ts = c['we'] @ QE[i]
    vs = c['cw'] @ QC[i]
    bm = c['bm'][bmrow[i]] if c['bm'].shape[0] else np.zeros(nW, np.float32)
    pos = ((wins[:, 0] + wins[:, 1]) / 2 / max(c['T'], 1)).astype(np.float32)
    side = np.stack([zs(ts), zs(vs), zs(bm), pos, np.log1p(c['nw']) / 5.0], 1).astype(np.float32)
    g = (float(q['start']), float(q['end']))
    items.append(dict(i=i, v=q['video_id'], qid=q['query_id'], we=c['we'], cw=c['cw'], side=side, wins=wins,
                      g=g, ious=iou_np(wins, g).astype(np.float32), T=c['T'], qt=q.get('type', 'NA')))
D = 256


class Adapter(nn.Module):
    def __init__(self, use_visual=True, use_side=True):
        super().__init__()
        self.use_visual, self.use_side = use_visual, use_side
        self.pt = nn.Linear(384, D); self.pv = nn.Linear(512, D)
        self.qt = nn.Linear(384, D); self.qv = nn.Linear(512, D)
        nside = 5 if use_side else 0
        fin = D * 4 + nside if use_visual else D * 2 + nside
        self.fuse = nn.Sequential(nn.Linear(fin, D), nn.GELU(), nn.LayerNorm(D))
        self.pos = nn.Parameter(torch.randn(1, 512, D) * 0.02)
        enc = nn.TransformerEncoderLayer(D, 4, D * 2, dropout=0.1, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(enc, 2)
        self.score = nn.Linear(D, 1)
        self.span = nn.Linear(D, 2)

    def forward(self, we, cw, qe, qc, side):
        wt = self.pt(we); qt = self.qt(qe).unsqueeze(0).expand_as(wt)
        feat = [wt * qt, wt - qt]
        if self.use_visual:
            wv = self.pv(cw); qv = self.qv(qc).unsqueeze(0).expand_as(wv)
            feat += [wv * qv, wv - qv]
        if self.use_side:
            feat.append(side)
        h = self.fuse(torch.cat(feat, -1)).unsqueeze(0)
        h = h + self.pos[:, :h.shape[1]]
        h = self.tr(h)[0]
        return self.score(h).squeeze(-1), self.span(h)


def run_fold(k, cfg, epochs=40):
    test = set(vids[k::5]); val = set(vids[(k + 1) % 5::5]) - test
    tr = [it for it in items if it['v'] not in test and it['v'] not in val]
    va = [it for it in items if it['v'] in val]
    te = [it for it in items if it['v'] in test]
    m = Adapter(cfg['visual'], cfg['side']).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    def batch(it):
        return (torch.from_numpy(it['we']).to(dev), torch.from_numpy(it['cw']).to(dev),
                torch.from_numpy(QE[it['i']]).to(dev), torch.from_numpy(QC[it['i']]).to(dev),
                torch.from_numpy(it['side']).to(dev))

    def evaluate(split):
        m.eval(); out = []
        with torch.no_grad():
            for it in split:
                s, sp = m(*batch(it))
                j = int(s.argmax())
                a, b = it['wins'][j]
                ds, de = sp[j].tolist()
                ps = max(0.0, a - ds * 60.0); pe = min(float(it['T']), b + de * 60.0)
                if pe - ps > LCAP:
                    mid = (ps + pe) / 2; ps, pe = max(0, mid - LCAP / 2), min(it['T'], mid + LCAP / 2)
                if pe <= ps:
                    ps, pe = a, b
                out.append(dict(iou=float(iou_np(np.array([ps, pe]), it['g'])), type=it['qt'], pred=[float(ps), float(pe)],
                                i=it['i'], video=it['v'], qid=it['qid'], fold=k))
        m.train(); return out

    best = (-1, None, -1)
    for ep in range(epochs):
        random.shuffle(tr)
        for it in tr:
            s, sp = m(*batch(it))
            tgt = torch.from_numpy(it['ious']).to(dev)
            if tgt.max() <= 0:
                continue
            soft = (tgt / (tgt.sum() + 1e-9))
            lr_ = -(soft * Fn.log_softmax(s, 0)).sum()
            posm = tgt > 0.1
            if posm.any():
                w = torch.from_numpy(it['wins']).to(dev)
                gs = torch.full_like(w[:, 0], it['g'][0]); ge = torch.full_like(w[:, 1], it['g'][1])
                dts = ((w[:, 0] - gs) / 60.0).clamp(-2, 2); dte = ((ge - w[:, 1]) / 60.0).clamp(-2, 2)
                ls = Fn.smooth_l1_loss(sp[posm, 0], dts[posm]) + Fn.smooth_l1_loss(sp[posm, 1], dte[posm])
            else:
                ls = torch.zeros((), device=dev)
            loss = lr_ + 2.0 * ls
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        sch.step()
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            vm = float(np.mean([r['iou'] for r in evaluate(va)])) if va else 0.0
            if vm > best[0]:
                best = (vm, {k2: v2.detach().clone() for k2, v2 in m.state_dict().items()}, ep + 1)
    if best[1] is not None:
        m.load_state_dict(best[1])
    return evaluate(te), best[2]


def metrics(rows):
    I = np.array([r['iou'] for r in rows])
    return dict(R1_03=float((I >= .3).mean()), R1_05=float((I >= .5).mean()),
                R1_07=float((I >= .7).mean()), mIoU=float(I.mean()), n=len(I))


configs = {
    'adapter':          dict(visual=True,  side=True),
    'adapter_novis':    dict(visual=False, side=True),
    'adapter_noside':   dict(visual=True,  side=False),
    'adapter_textonly': dict(visual=False, side=False),
}
res = {}
for name, cfg in configs.items():
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)   # same start for every configuration
    t0 = time.time(); allrows, folds, eps = [], [], []
    for k in range(5):
        rows, ep = run_fold(k, cfg)
        folds.append(metrics(rows)); allrows += rows; eps.append(ep)
        print(f'seed{SEED} {name} fold{k} R1@0.5 {folds[-1]["R1_05"]:.3f} best-epoch {ep} ({time.time()-t0:.0f}s)', flush=True)
    res[name] = dict(overall=metrics(allrows), folds=folds, best_epochs=eps,
                     by_type={t: metrics([r for r in allrows if r['type'] == t]) for t in sorted({r['type'] for r in allrows})},
                     per_query=allrows)
    print(name, json.dumps(res[name]['overall']), flush=True)
json.dump(dict(seed=SEED, results=res), open(f'{OUT}/adapter_seed{SEED}.json', 'w'))
print('SEED_DONE', SEED, flush=True)
