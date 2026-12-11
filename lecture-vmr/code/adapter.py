"""Lecture adapter: a small trainable module over frozen CLIP + MiniLM features.

Stage 1 (cache): encode every window transcript and every query once with the frozen
backbones and store the raw embeddings, so training is cheap and reproducible.
Stage 2 (train): 5-fold cross-validation by video, identical folds to the baseline
protocol in run_exp.py (test = vids[k::5], val = vids[(k+1)%5::5], rest train).

The adapter takes four frozen vectors per (query, window) pair -- query text (MiniLM),
query text (CLIP text tower), window transcript (MiniLM), window frames (CLIP image
tower, mean-pooled) -- fuses them, runs a 2-layer transformer over the window sequence
of a video so each window sees its neighbours, and predicts
  (a) a relevance score per window  (listwise soft-target cross-entropy)
  (b) a span (start, end) offset per window (L1 on windows that overlap the target)
The span head replaces the hand-tuned score-threshold expansion of the baseline.
"""
import json, os, sys, glob, math, random, collections
import numpy as np

R = os.environ.get('LVMR_ROOT', os.getcwd())
CACHE = f'{R}/adapter_cache.npz'
OUT = f'{R}/out'
STRIDE, WL = 10, 30
LCAP = 120.0

# ---------------------------------------------------------------- stage 1: cache


def build_cache():
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import CLIPModel, CLIPProcessor
    dev = 'cuda'
    Q = json.load(open(f'{R}/data/queries_clean.json'))
    have = {os.path.basename(p)[:-4] for p in glob.glob(f'{R}/feats/*.npz')}
    Q = [q for q in Q if q['video_id'] in have]
    vids = sorted({q['video_id'] for q in Q})
    print(len(Q), 'queries', len(vids), 'videos', flush=True)

    st = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device=dev)
    cm = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(dev).eval()
    cp = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')

    def clip_text(txts):
        out = []
        for i in range(0, len(txts), 64):
            with torch.no_grad():
                x = cp(text=txts[i:i + 64], return_tensors='pt', padding=True, truncation=True).to(dev)
                e = cm.text_projection(cm.text_model(**x).pooler_output)
                out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    def toks(s):
        return [w for w in ''.join(c.lower() if c.isalnum() else ' ' for c in s).split() if len(w) > 1]

    from rank_bm25 import BM25Okapi
    store = {}
    for v in vids:
        z = np.load(f'{R}/feats/{v}.npz')
        T = int(z['T']); C = z['clip'].astype(np.float32)
        segs = json.loads(str(z['segs']))
        wins = [(a, min(a + WL, T)) for a in range(0, max(T - 15, 1), STRIDE) if min(a + WL, T) - a >= 15]
        wt = [' '.join(t for s, t in segs if a <= s < b) or ' ' for a, b in wins]
        we = st.encode(wt, normalize_embeddings=True, batch_size=128).astype(np.float32)
        # mean-pooled, re-normalised CLIP image feature per window
        cw = np.stack([C[a:b].mean(0) for a, b in wins])
        cw /= (np.linalg.norm(cw, axis=1, keepdims=True) + 1e-9)
        store[v] = dict(T=T, wins=np.array(wins, np.float32), we=we, cw=cw.astype(np.float32),
                        wt=wt, nw=np.array([len(t.split()) for t in wt], np.float32),
                        mad=np.load(f'{R}/mad/{v}.npy').astype(np.float32))
        print('ctx', v, T, len(wins), flush=True)

    qtexts = [q['query'] for q in Q]
    qe = st.encode(qtexts, normalize_embeddings=True, batch_size=128).astype(np.float32)
    qc = clip_text(qtexts)
    # BM25 per video, computed once
    bm = {}
    for v in vids:
        b = BM25Okapi([toks(t) or ['_'] for t in store[v]['wt']])
        bm[v] = np.stack([b.get_scores(toks(q['query'])) for q in Q if q['video_id'] == v]).astype(np.float32) \
            if any(q['video_id'] == v for q in Q) else np.zeros((0, len(store[v]['wt'])), np.float32)

    np.savez_compressed(CACHE, Q=json.dumps(Q), vids=json.dumps(vids),
                        qe=qe, qc=qc,
                        store=json.dumps({v: dict(T=store[v]['T'], wt=store[v]['wt']) for v in vids}),
                        **{f'we__{v}': store[v]['we'] for v in vids},
                        **{f'cw__{v}': store[v]['cw'] for v in vids},
                        **{f'wins__{v}': store[v]['wins'] for v in vids},
                        **{f'nw__{v}': store[v]['nw'] for v in vids},
                        **{f'mad__{v}': store[v]['mad'] for v in vids},
                        **{f'bm__{v}': bm[v] for v in vids})
    print('cached ->', CACHE, flush=True)


# ---------------------------------------------------------------- stage 2: train

def load_cache():
    z = np.load(CACHE, allow_pickle=False)
    Q = json.loads(str(z['Q'])); vids = json.loads(str(z['vids']))
    meta = json.loads(str(z['store']))
    ctx = {}
    for v in vids:
        ctx[v] = dict(T=meta[v]['T'], we=z[f'we__{v}'], cw=z[f'cw__{v}'],
                      wins=z[f'wins__{v}'], nw=z[f'nw__{v}'], mad=z[f'mad__{v}'],
                      bm=z[f'bm__{v}'])
    # row index of each query inside its video's bm matrix
    per = collections.defaultdict(list)
    for i, q in enumerate(Q):
        per[q['video_id']].append(i)
    bmrow = {}
    for v, idxs in per.items():
        for r, i in enumerate(idxs):
            bmrow[i] = r
    return Q, vids, ctx, z['qe'], z['qc'], bmrow


def iou_np(p, g):
    i = np.maximum(0, np.minimum(p[..., 1], g[1]) - np.maximum(p[..., 0], g[0]))
    u = np.maximum(p[..., 1], g[1]) - np.minimum(p[..., 0], g[0])
    return np.where(u > 0, i / np.maximum(u, 1e-9), 0.0)


def main():
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    Q, vids, ctx, QE, QC, bmrow = load_cache()
    print(len(Q), 'queries', len(vids), 'videos', flush=True)

    def zs(x):
        return (x - x.mean()) / (x.std() + 1e-6)

    # pre-build per-query tensors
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
        ious = iou_np(wins, g).astype(np.float32)
        items.append(dict(i=i, v=q['video_id'], we=c['we'], cw=c['cw'], side=side,
                          wins=wins, g=g, ious=ious, T=c['T'], qt=q.get('type', 'NA')))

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
                    out.append((float(iou_np(np.array([ps, pe]), it['g'])), it['qt'], ps, pe, it['i']))
            m.train(); return out

        best = (-1, None)
        for ep in range(epochs):
            random.shuffle(tr); tot = 0.0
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
                tot += float(loss)
            sch.step()
            if (ep + 1) % 5 == 0 or ep == epochs - 1:
                vm = float(np.mean([r[0] for r in evaluate(va)])) if va else 0.0
                if vm > best[0]:
                    best = (vm, {k2: v2.detach().clone() for k2, v2 in m.state_dict().items()})
                print(f'  fold{k} ep{ep+1} loss {tot/max(len(tr),1):.3f} val mIoU {vm:.3f}', flush=True)
        if best[1] is not None:
            m.load_state_dict(best[1])
        return evaluate(te)

    def metrics(rows):
        I = np.array([r[0] for r in rows])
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
        print('===', name, flush=True)
        allrows, folds = [], []
        for k in range(5):
            rows = run_fold(k, cfg)
            folds.append(metrics(rows)); allrows += rows
        res[name] = dict(overall=metrics(allrows), folds=folds,
                         by_type={t: metrics([r for r in allrows if r[1] == t])
                                  for t in sorted({r[1] for r in allrows})})
        print(name, json.dumps(res[name]['overall']), flush=True)
        if name == 'adapter':
            json.dump([{'i': r[4], 'iou': r[0], 'pred': [r[2], r[3]]} for r in allrows],
                      open(f'{OUT}/adapter_per_query.json', 'w'))
    json.dump(res, open(f'{OUT}/adapter_results.json', 'w'), indent=1)
    print('wrote', f'{OUT}/adapter_results.json', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'cache':
        build_cache()
    else:
        main()
