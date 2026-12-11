# Lecture-VMR

**Where Was That Explained? A Human-Verified Benchmark and a Lightweight Adapter for Grounding
Student Questions in Lecture Video** (ICVGIP 2026)

Project page: https://wejoy-research.github.io/video-moment-retrieval/lecture-vmr/

Given a student's question about a recorded lecture, return the interval of the lecture that
answers it. Lecture-VMR has **663 question–interval pairs over 25 lectures**, and a human annotator
reviewed every one of them.

## Contents

| Path | What it is |
|---|---|
| `data/queries_clean.json` | The benchmark: `video_id`, `yt` (YouTube id), `query_id`, `query`, `type` (conceptual / definitional / procedural), `start`, `end` (seconds), `verdict` (`Correct` = generated interval kept, `Accept` = boundaries corrected by the annotator) |
| `data/verification_record.csv` | Every reviewed candidate (908) with its outcome: correct, accepted with corrected boundaries, or rejected. `in_benchmark` marks the 663 released pairs. `drop_reason` explains the 5 kept items that were removed: 2 duplicates, 2 with end before start, 1 length outlier |
| `data/splits.json` | The 5 lecture-disjoint folds used in the paper (test / validation / train lectures) |
| `data/videos.csv` | Lecture ids, YouTube ids and durations |
| `code/` | Download, features, baselines and ranker, adapter, camera-ready analyses, Moment-DETR zero-shot, `evaluate.py` |
| `predictions/` | Per-question predictions behind every table in the paper and the supplementary material |
| `supplementary.pdf` | Supplementary material: per-lecture statistics, all method settings, results over folds and seeds, every paired comparison, results by question type and vocabulary overlap, channel diagnostics |

The videos are not redistributed. The 25 lectures are the NPTEL course *Introduction to Database
Systems* (IIT Madras), published on YouTube. `code/prep.sh` downloads them and their English
subtitles. Respect the uploader's terms when you use them.

## Evaluate your own predictions

```bash
python code/evaluate.py my_predictions.json      # [{"video_id", "query_id", "start", "end"}, ...]
```

The script prints R1@{0.3, 0.5, 0.7} and mIoU (%), pooled over all questions (the paper's numbers)
and per fold. A trained method must use the folds in `data/splits.json`: train on a fold's train
lectures, select on its validation lectures, and test on its test lectures.

**Report the constant-length control.** Target lengths are coarse: 99.4% of them are multiples of
15 s and the median is 60 s. A constant-length prior is therefore strong. Re-emitting a learned
ranker's predicted centre at the training lectures' median length (60 s) beats every method in the
paper. When you report a method, also report it with its predicted centre re-emitted at that
constant length.

## Reproduce the paper

Set `LVMR_ROOT` to a work folder and copy `data/queries_clean.json` into `$LVMR_ROOT/data/`. Then
run:

```bash
bash code/prep.sh                   # videos, subtitles, 1 fps frames (yt-dlp, ffmpeg)
python code/feats.py                # CLIP ViT-B/32 frame features + subtitle segments -> feats/
python code/mad.py                  # frame-difference signal for slide snapping -> mad/
python code/run_exp.py              # random, B1, B2, B3, zero-shot pipeline, ranker (+expand, +snap)
python code/adapter.py cache        # cached inputs for the adapter
python code/adapter_seeds.py 0      # adapter + channel ablation for one seed (paper: seeds 0, 1, 2)
python code/rk_seeds.py 0           # ranker with an explicit seed (paper: seeds 0, 1, 2)
python code/cr_analyses.py          # matched grid, channel ROC-AUC, self-similarity, lexical overlap
python code/mdetr_zeroshot.py       # needs github.com/jayleicn/moment_detr cloned to $LVMR_ROOT/ext/moment_detr
```

Python packages: torch, transformers, sentence-transformers (all-MiniLM-L6-v2), lightgbm,
rank_bm25, scikit-learn, yt-dlp and ffmpeg. The paper's runs used torch 2.5.1, transformers 4.46.3,
sentence-transformers 3.3.1, lightgbm 4.7.0 and scikit-learn 1.7.2.

What reproduces exactly:

* **Exactly, from a fresh download (December 2026):** random, B1, B2, B3 and the zero-shot pipeline.
  These match the paper question by question.
* **Not bit-identical:** the LightGBM ranker. Retraining it with another LightGBM version or thread
  count moves R1@0.5 by about a point. `rk_seeds.py` fixes the seed and runs deterministically.
  `predictions/published_*` hold the exact predictions behind Table 3.

## Licence

**To be confirmed by the authors before publishing.** Proposed: annotations under CC BY 4.0, code
under the MIT licence.

## Citation

Add the final ICVGIP 2026 proceedings entry here once the DOI is assigned.
