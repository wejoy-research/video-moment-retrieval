"""Zero-shot evaluation of a published VMR checkpoint on Lecture-VMR (camera-ready, review W3).

Model: Moment-DETR (Lei et al., NeurIPS 2021), the public QVHighlights checkpoint that uses CLIP
ViT-B/32 features only (run_on_video/moment_detr_ckpt/model_best.ckpt in the official repository;
53.2 R1@0.5 on QVHighlights val per its bundled metrics). Features follow the official demo
(run_on_video/run.py + data_utils.py): one frame per 2 s clip, short side resized to 224 and
centre-cropped, CLIP image features L2-normalised, temporal-endpoint features appended; query =
CLIP token-level features of the text, L2-normalised. Video and text features are computed with the
repository's own ClipFeatureExtractor (ffmpeg decoding at 0.5 fps) on the downloaded lecture files;
mdetr_check.py verifies the pipeline on the repository's example video.

The checkpoint accepts at most 75 clips (150 s). Lectures are ~45 min, so we slide a 150 s window
(stride 50 s, last window aligned to the lecture end), run the model on every window, map each
window's 10 predicted moments to lecture time and return the single highest-scoring moment
(standard sliding-window use of a short-video grounding model). An ORACLE variant runs only the
150 s window centred on the annotated answer: it separates "finding the region" from "grounding
inside a region". Writes out/mdetr_zeroshot.json.
"""
import json, os, sys, glob, math, numpy as np, torch
import torch.nn.functional as F
from PIL import Image

R = os.environ.get('LVMR_ROOT', os.getcwd())
REPO = f'{R}/ext/moment_detr'
sys.path.insert(0, REPO)
from run_on_video.data_utils import ClipFeatureExtractor      # official demo feature extractor
from run_on_video.model_utils import build_inference_model
from moment_detr.span_utils import span_cxw_to_xx

CLIP_LEN, MAXC, STRIDE_C = 2, 75, 25                            # 2 s clips, 75 clips = 150 s, 50 s stride
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
Q = json.load(open(f'{R}/data/queries_clean.json'))
vids = sorted({q['video_id'] for q in Q})
only = sys.argv[1:] and sys.argv[1] or None                     # optional: one video id for a smoke test
if only:
    vids = [only]; Q = [q for q in Q if q['video_id'] == only]

fe = ClipFeatureExtractor(framerate=1 / CLIP_LEN, size=224, centercrop=True, model_name_or_path='ViT-B/32', device=dev)
model = build_inference_model(f'{REPO}/run_on_video/moment_detr_ckpt/model_best.ckpt').to(dev).eval()


def load_clip_frames(v):
    f = [p for p in sorted(glob.glob(f'{R}/data/videos/{v}.*')) if not p.endswith('.vtt') and not p.endswith('.part')][0]
    with torch.no_grad():
        return F.normalize(fe.encode_video(f).float(), dim=-1, eps=1e-5)    # (n_clips, 512), official decoding


def text_feats(txts):
    with torch.no_grad():
        return [F.normalize(t.float(), dim=-1, eps=1e-5) for t in fe.encode_text(txts)]


def run_windows(vf, starts, tf_list):
    """vf: (n_clips,512); starts: window start clips; tf_list: per-query token feats.
    Returns preds[q] = list of (start_s, end_s, score) over all windows."""
    preds = [[] for _ in tf_list]
    pairs = [(qi, s) for qi in range(len(tf_list)) for s in starts]
    for b in range(0, len(pairs), 256):
        chunk = pairs[b:b + 256]
        vid, vmask, txt, tmask, meta = [], [], [], [], []
        Lq = max(tf_list[qi].shape[0] for qi, _ in chunk)
        for qi, s in chunk:
            seg = vf[s:s + MAXC]; n = seg.shape[0]
            tef_st = torch.arange(0, n, 1.0, device=dev) / n
            v = torch.cat([seg, torch.stack([tef_st, tef_st + 1.0 / n], 1)], 1)
            vpad = torch.zeros(MAXC, v.shape[1], device=dev); vpad[:n] = v
            m = torch.zeros(MAXC, device=dev); m[:n] = 1
            t = tf_list[qi]; tpad = torch.zeros(Lq, t.shape[1], device=dev); tpad[:t.shape[0]] = t
            tm = torch.zeros(Lq, device=dev); tm[:t.shape[0]] = 1
            vid.append(vpad); vmask.append(m); txt.append(tpad); tmask.append(tm); meta.append((qi, s, n))
        with torch.no_grad():
            out = model(src_vid=torch.stack(vid), src_vid_mask=torch.stack(vmask),
                        src_txt=torch.stack(txt), src_txt_mask=torch.stack(tmask))
        prob = F.softmax(out['pred_logits'], -1)[..., 0].cpu()
        spans = out['pred_spans'].cpu()
        for j, (qi, s, n) in enumerate(meta):
            xx = span_cxw_to_xx(spans[j]).clamp(0, 1) * (n * CLIP_LEN)
            for (a, e), sc in zip(xx.tolist(), prob[j].tolist()):
                preds[qi].append((s * CLIP_LEN + a, s * CLIP_LEN + e, sc))
    return preds


def iou(p, g):                                                      # identical to run_exp.py
    i = max(0, min(p[1], g[1]) - max(p[0], g[0])); u = max(p[1], g[1]) - min(p[0], g[0])
    return i / u if u > 0 else 0.0


rows = []
for v in vids:
    vf = load_clip_frames(v); n = vf.shape[0]
    starts = list(range(0, max(n - MAXC, 0) + 1, STRIDE_C))
    if starts[-1] != max(n - MAXC, 0):
        starts.append(max(n - MAXC, 0))
    qs = [q for q in Q if q['video_id'] == v]
    tfs = text_feats([q['query'] for q in qs])
    slide = run_windows(vf, starts, tfs)
    for qi, q in enumerate(qs):
        g = (float(q['start']), float(q['end']))
        best = max(slide[qi], key=lambda r: r[2])
        c = (g[0] + g[1]) / 2 / CLIP_LEN                                 # oracle window centred on the answer
        s0 = int(min(max(round(c - MAXC / 2), 0), max(n - MAXC, 0)))
        orc = max(run_windows(vf, [s0], [tfs[qi]])[0], key=lambda r: r[2])
        rows.append(dict(video=v, qid=q['query_id'], type=q['type'], gt=list(g),
                         pred=[best[0], best[1]], score=best[2], iou=iou(best[:2], g),
                         pred_oracle=[orc[0], orc[1]], iou_oracle=iou(orc[:2], g),
                         len_pred=best[1] - best[0]))
    print(v, n, 'clips', len(starts), 'windows', len(qs), 'queries',
          'R1@0.5 %.3f' % np.mean([r['iou'] >= .5 for r in rows if r['video'] == v]), flush=True)


def met(key):
    I = np.array([r[key] for r in rows])
    return dict(R1_03=float((I >= .3).mean()), R1_05=float((I >= .5).mean()), R1_07=float((I >= .7).mean()),
                mIoU=float(I.mean()), n=len(I))


out = dict(model='Moment-DETR QVHighlights CLIP-only checkpoint (official repo run_on_video/moment_detr_ckpt)',
           protocol=f'sliding {MAXC * CLIP_LEN}s window, stride {STRIDE_C * CLIP_LEN}s, top-1 moment by foreground prob',
           sliding=met('iou'), oracle_window=met('iou_oracle'),
           mean_pred_len=float(np.mean([r['len_pred'] for r in rows])), per_query=rows)
json.dump(out, open(f'{R}/out/mdetr_zeroshot{"_" + only if only else ""}.json', 'w'))
print(json.dumps({k: out[k] for k in ('sliding', 'oracle_window', 'mean_pred_len')}, indent=1))
print('MDETR_DONE')
