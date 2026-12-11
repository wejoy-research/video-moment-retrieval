import os
"""Camera-ready analyses requested by the review. Runs on the node after feats/ exists.

 (1) Matched proposal grid: B2 (visual window) and B3 (transcript window) re-run on the full
     10 s-stride window set that the learned methods search (review W6, audit C2). The original
     30 s-grid B2/B3 are recomputed as a reproduction check against the paper.
 (2) Window self-similarity on all 25 core lectures: CLIP image vs MiniLM transcript embeddings
     (both dense, both cosine) plus TF-IDF, within and across lectures (review W5, audit M1/D5).
 (3) Per-query channel discriminability: ROC-AUC of answer windows against every other window of
     the lecture, and against the +-3 min neighbourhood only. AUC is scale-free, so the different
     anisotropy of the two embedding spaces cancels.
 (4) Question-passage lexical overlap of every query (review W1).

Writes out/cr_analyses.json, out/cr_per_query.json, out/cr_selfsim.npz.
"""
import json, numpy as np, torch
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS

R = os.environ.get('LVMR_ROOT', os.getcwd()); OUT = f'{R}/out'
STRIDE, WL = 10, 30
Q = json.load(open(f'{R}/data/queries_clean.json'))
vids = sorted({q['video_id'] for q in Q})
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
st = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device=dev)
cm = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(dev).eval()
cp = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')


def clip_text(q):                       # one query at a time, exactly as run_exp.py
    with torch.no_grad():
        x = cp(text=[q], return_tensors='pt', padding=True, truncation=True).to(dev)
        e = cm.text_projection(cm.text_model(**x).pooler_output)
        return torch.nn.functional.normalize(e, dim=-1)[0].cpu().numpy().astype(np.float32)


def toks(s):
    return [w for w in ''.join(c.lower() if c.isalnum() else ' ' for c in s).split() if len(w) > 1]


def iou(p, g):                          # identical to run_exp.py
    i = max(0, min(p[1], g[1]) - max(p[0], g[0])); u = max(p[1], g[1]) - min(p[0], g[0])
    return i / u if u > 0 else 0.0


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return None
    d = pos[:, None] - neg[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def upper(M):
    return M[np.triu_indices(len(M), 1)]


CTX = {}
for v in vids:
    z = np.load(f'{R}/feats/{v}.npz'); T = int(z['T']); C = z['clip'].astype(np.float32)
    segs = json.loads(str(z['segs']))
    wins = [(a, min(a + WL, T)) for a in range(0, max(T - 15, 1), STRIDE) if min(a + WL, T) - a >= 15]
    wt = [' '.join(t for s, t in segs if a <= s < b) or ' ' for a, b in wins]
    we = st.encode(wt, normalize_embeddings=True, batch_size=128).astype(np.float32)
    cw = np.stack([C[a:b].mean(0) for a, b in wins]); cw /= np.linalg.norm(cw, axis=1, keepdims=True) + 1e-9
    CTX[v] = dict(T=T, C=C, segs=segs, wins=wins, wt=wt, we=we, cw=cw,
                  bm=BM25Okapi([toks(t) or ['_'] for t in wt]))
    print('ctx', v, T, len(wins), flush=True)

QE = {(q['video_id'], q['query_id']): st.encode([q['query']], normalize_embeddings=True)[0] for q in Q}
QC = {(q['video_id'], q['query_id']): clip_text(q['query']) for q in Q}

# ------------------------------------------------------------------ (2) self-similarity
selfsim, pooled_v, pooled_t, pooled_f = {}, [], [], []
sub = {}
for v in vids:
    c = CTX[v]
    idx = [i for i, (a, b) in enumerate(c['wins']) if a % 30 == 0 and c['wt'][i].strip()]
    V, E = c['cw'][idx], c['we'][idx]
    tf = TfidfVectorizer().fit_transform([c['wt'][i] for i in idx]); F = (tf @ tf.T).toarray()
    sv, stx, sf = upper(V @ V.T), upper(E @ E.T), upper(F)
    pooled_v.append(sv); pooled_t.append(stx); pooled_f.append(sf); sub[v] = (V, E)
    pct = lambda x, p: float(np.percentile(x, p))
    selfsim[v] = dict(n_windows=len(idx), duration_s=c['T'],
                      vis_mean=float(sv.mean()), vis_sd=float(sv.std()), vis_p5=pct(sv, 5), vis_p95=pct(sv, 95),
                      txt_mean=float(stx.mean()), txt_sd=float(stx.std()), txt_p5=pct(stx, 5), txt_p95=pct(stx, 95),
                      tfidf_mean=float(sf.mean()))
across_v, across_t = [], []
for a_, b_ in [(a_, b_) for i, a_ in enumerate(vids) for b_ in vids[i + 1:]]:
    across_v.append(float((sub[a_][0] @ sub[b_][0].T).mean()))
    across_t.append(float((sub[a_][1] @ sub[b_][1].T).mean()))
pv, pt, pf = np.concatenate(pooled_v), np.concatenate(pooled_t), np.concatenate(pooled_f)
np.savez_compressed(f'{OUT}/cr_selfsim.npz', vis=pv.astype(np.float16), txt=pt.astype(np.float16),
                    tfidf=pf.astype(np.float16))

# ------------------------------------------------------- (1) (3) (4) per-query analyses
rows = []
for q in Q:
    k = (q['video_id'], q['query_id']); c = CTX[q['video_id']]
    W = np.array(c['wins'], float); s, e = float(q['start']), float(q['end']); g = (s, e)
    ts = c['we'] @ QE[k]; vs = c['cw'] @ QC[k]
    fr = c['C'] @ QC[k]; vmax = np.array([fr[int(a):int(b)].max() for a, b in W])
    bm = np.asarray(c['bm'].get_scores(toks(q['query'])), np.float32)
    ng = [i for i, (a, b) in enumerate(c['wins']) if a % 30 == 0]
    r = dict(video=q['video_id'], qid=q['query_id'], type=q['type'], gt=[s, e], fold=vids.index(q['video_id']) % 5)
    for name, i in (('B3_30', max(ng, key=lambda i: ts[i])), ('B3_10', int(np.argmax(ts))),
                    ('B2_30', max(ng, key=lambda i: vs[i])), ('B2_10', int(np.argmax(vs)))):
        p = c['wins'][i]; r[name] = dict(pred=[float(p[0]), float(p[1])], iou=iou(p, g))
    ov = np.maximum(0, np.minimum(W[:, 1], e) - np.maximum(W[:, 0], s))
    pos = ov >= 0.5 * (W[:, 1] - W[:, 0]); neg = ov == 0
    mid = W.mean(1); near = neg & (mid >= s - 180) & (mid <= e + 180)
    for name, sc in (('text', ts), ('bm25', bm), ('visual', vs), ('visual_max', vmax)):
        r[f'auc_{name}'] = auc(sc[pos], sc[neg]); r[f'auclocal_{name}'] = auc(sc[pos], sc[near])
    qc_ = {w for w in toks(q['query']) if w not in ENGLISH_STOP_WORDS}
    tgt = set(toks(' '.join(t for s_, t in c['segs'] if s <= s_ < e)))
    lec = set(toks(' '.join(t for _, t in c['segs'])))
    r['n_content'] = len(qc_)
    r['overlap_target'] = (len(qc_ & tgt) / len(qc_)) if qc_ else None
    r['overlap_lecture'] = (len(qc_ & lec) / len(qc_)) if qc_ else None
    rows.append(r)
json.dump(rows, open(f'{OUT}/cr_per_query.json', 'w'))


def met(name):
    I = np.array([r[name]['iou'] for r in rows])
    return dict(R1_03=float((I >= .3).mean()), R1_05=float((I >= .5).mean()), R1_07=float((I >= .7).mean()),
                mIoU=float(I.mean()), n=len(I))


def mean_of(key):
    x = [r[key] for r in rows if r[key] is not None]
    return dict(mean=float(np.mean(x)), n=len(x))


out = dict(
    grid={n: met(n) for n in ('B3_30', 'B3_10', 'B2_30', 'B2_10')},
    selfsim=dict(per_lecture=selfsim,
                 pooled=dict(vis_mean=float(pv.mean()), vis_sd=float(pv.std()), txt_mean=float(pt.mean()),
                             txt_sd=float(pt.std()), tfidf_mean=float(pf.mean()), n_pairs=int(len(pv))),
                 across=dict(vis_mean=float(np.mean(across_v)), txt_mean=float(np.mean(across_t)),
                             n_lecture_pairs=len(across_v))),
    auc={f'{p}{n}': mean_of(f'{p}{n}') for p in ('auc_', 'auclocal_') for n in ('text', 'bm25', 'visual', 'visual_max')},
)
json.dump(out, open(f'{OUT}/cr_analyses.json', 'w'), indent=1)
print(json.dumps(dict(grid=out['grid'], pooled=out['selfsim']['pooled'], across=out['selfsim']['across'],
                      auc=out['auc']), indent=1))
print('ANALYSES_DONE')
