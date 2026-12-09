# PNI detection: progress

State of the perineural invasion (PNI) candidate detection on the `pni_prostate`
dataset (case 2025_01403, slides -17, -21, -23, -25; -17 and -21 carry the
pathologist's QuPath outlines). Last updated 2026-12-10.

## Pipeline

```
inference_mapping -> tiling (224 px, stride 112, 0.5 mpp) -> tissue_masks -> tissue stats
  -> Virchow2 embeddings -> linear probe predict -> pni.detect -> pni.report
qc (QC Service) -> qc_stats (per-tile residual / folding / blur coverage) ---^
```

`pni.detect` flags tiles where a Nerve detection and an Epithelium detection lie
within `radius` grid steps (one step = 112 px at ~0.486 mpp, ~54 um; currently
radius 1, so tile centres at most ~55 um apart), joins flagged tiles into 8-connected regions of at
least 3 tiles and ranks them by size. The report opens on the nerve part of each
region ("nerve shape").

A tile counts as a detection of a class when **all** of these hold (current
settings in `configs/experiment/preprocessing/pni_prostate_detection.yaml`):

| Filter | Setting | Why |
|---|---|---|
| argmax class | Nerve / Epithelium | original rule |
| `radius` | 1 | pathologist: candidates where epithelium is near but not touching the nerve |
| `epithelium_min_prob` | 0.6 | pathologist: epithelium oversensitive |
| `nerve_min_prob` | 0.6 | edge nerves are unsure; pathologist asked for stricter nerve |
| `min_tissue_coverage` | 0.5 | edge tiles that are mostly background |
| `max_residual_coverage` | 0.1 | QC residual artifacts (ink, dirt, blood) |

## Runs

Metrics on -17 + -21 against 121 annotated PNI polygons. "On PNI" = share of
candidate regions that touch an annotated PNI (a precision proxy; the outlines
may not mark every PNI, so it is a lower bound).

| Detection run | Change | Nerve-shape candidates (-17/-21/-23/-25) | PNI touched (nerve shape) | On PNI (nerve shape) | Full regions (all 4) | PNI touched (full) | On PNI (full) |
|---|---|---|---|---|---|---|---|
| `58480c2d` | argmax only | 171/144/165/140 (620) | 103/121 (85.1 %) | 13.3 % | 945 | 121/121 | 11.0 % |
| `6ac8a2d0` | + epithelium >= 0.6, tissue >= 0.5 | 127/116/171/123 (537) | 99/121 (81.8 %) | 18.1 % | 872 | 116/121 | 13.3 % |
| `c55b44af` | + nerve >= 0.6, residual <= 0.1 | 84/94/114/99 (391) | 97/121 (80.2 %) | 33.1 % | 490 | 109/121 | 30.0 % |
| **`500e662a`** (current) | + radius 2 -> 1 | 95/104/125/118 (442) | 96/121 (79.3 %) | **38.2 %** | 474 | 103/121 | 38.6 % |

Radius 1 splits former radius-2 regions, so the number of nerve-shape candidates
goes *up* (391 -> 442) while more of them sit on PNI. Candidates on annotated
plain nerves (no PNI) fall from 99 to 80 (nerve shape, -17 + -21).

Other run IDs (`configs/data/pni_prostate.yaml`): predictions `5ea2e294`, tissue
stats `952a2b86`, tissue masks `e05a1680`, QC stats `1e69887e`.

## Pathologist feedback

Round 1, on `58480c2d`:

> Works quite well. Epithelium detection is a bit oversensitive, would raise the
> threshold to ~60. Both detections like to catch on the edge of the section
> where the target structure is not, giving false colocalisation signals.

Round 2, on `6ac8a2d0`:

> Better, though not quite good. Maybe raise the nerve threshold further; in
> places it seems too sensitive (= it detects where epithelium is near the nerve
> but not in contact).

The nerve threshold (`c55b44af`) answers the first half; "near but not in
contact" is the contact radius, answered by `500e662a`. `c55b44af` was not sent;
`500e662a` not yet reviewed.

## What we tried

### 1. Epithelium probability threshold 0.6 — works, costs a little recall
- Drops ~3.8-4.7k epithelium tiles per slide (~15 %).
- Lost 5 PNI on -17 (full regions). All 5 lie 224-1207 um inside the tissue and
  were lost to the threshold (nearby epithelium probability 0.37-0.74), not to
  the edge filter.

### 2. Tissue-coverage floor 0.5 — works for half-empty edge tiles, cost-free
- Drops ~1.1-1.5k epithelium and ~200 nerve tiles per slide.
- Candidates within 100 um of the tissue-mask border (nerve shape), `58480c2d` ->
  `6ac8a2d0`: -17 67 -> 38, -21 47 -> 25, -23 59 -> 51, -25 55 -> 30.
- No annotated PNI lost to it.
- Limited by design: 220k of 243k predicted tiles have 100 % tissue coverage, so
  only the outermost tiles are affected.

### 3. Why the model fires on the section edge (analysis)
Class shares of predicted tiles by distance of the tile centre to the tissue edge:

| Distance to edge | Tiles | Nerve % | Epithelium % | Connective % | Mean P(nerve) of nerve tiles |
|---|---|---|---|---|---|
| centre outside mask | 11.8k | 7 | 44 | 1 | 0.47 |
| 0-55 um | 10.1k | 12 | 55 | 4 | 0.52 |
| 55-110 um | 10.3k | 11 | 51 | 8 | 0.57 |
| > 500 um | 138k | 9 | 50 | 20 | 0.68 |

- Connective tissue almost vanishes at the edge (4 % vs 20 %): edge stroma is not
  recognised and is spread over epithelium / nerve / blood.
- Half-empty tiles are called epithelium (44 %).
- Edge nerve calls are low-confidence -> a nerve threshold hits the edge hardest.
- Likely causes: out-of-distribution tiles (the probe was trained only on tiles
  inside annotations, never on prostate, and has no background/artifact class),
  edge artifacts (crush, cautery, staining rim, surgical ink), the tissue mask's
  closing (`disk_factor: 50`) and `tissue_min: 0.0` at prediction.
- Only 6 of 116 annotated PNI areas lie within 100 um of the edge, so a hard edge
  cut would cost little but not nothing.

### 4. QC Service artifacts — residual helps a little, folding/blur do not
QC masks: `/mnt/projects/tissue_classification/qc_masks/pni_prostate`
(`<check>/<output>/<slide>.tiff`). Use the binary `*_per_pixel` masks;
`*_coverage` are smoothed 0-255 maps that `coverage_stats` would over-count
(~12x for residual on -17).

| Check | Flagged share of slide | Verdict |
|---|---|---|
| Residual (`artifacts_per_pixel`) | 0.08-0.33 % | used, cap 0.1 |
| Folding (`folding_per_pixel`) | ~0 (855 px on -17, 0 on -21) | useless here |
| Blur (`blur_score_per_pixel`) | 0.6-1.5 % | +0.5 pt precision, not used |

- Residual flags mostly blood (24 % of blood tiles >= 0.1), epithelium only 1.7 %.
- No tile centred in an annotated PNI reaches residual 0.1 (max 0.08) -> safe.
- Local sweep (full regions, on top of `6ac8a2d0` settings):

| Filter | Regions (all 4) | Edge < 100 um | PNI areas touched | On PNI |
|---|---|---|---|---|
| none | 872 | 286 | 111/116 | 13.3 % |
| residual <= 0.1 | 828 | 244 | 111/116 | 14.0 % |
| residual <= 0.05 | 816 | 231 | 111/116 | 14.4 % |
| residual <= 0.1 + blur <= 0.5 | 823 | 239 | 111/116 | 14.5 % |

- Barely helps -23, which has the most edge candidates but the least residual
  (0.08 %): its edge problem is not ink/dirt.

### 5. Nerve probability threshold — biggest single gain
Local sweep with residual <= 0.1 (full regions; PNI counted as connected areas of
the rasterised annotations, 116):

| `nerve_min_prob` | Regions (all 4) | Regions -23 | Edge < 100 um | PNI areas touched | On PNI |
|---|---|---|---|---|---|
| none | 828 | 272 | 244 | 111/116 | 14.0 % |
| 0.5 | 590 | 195 | 132 | 108/116 | 24.7 % |
| **0.6** | 490 | 150 | 80 | 104/116 | 30.0 % |
| 0.7 | 425 | 115 | 62 | 101/116 | 34.2 % |
| 0.8 | 363 | 92 | 40 | 87/116 | 38.5 % |

0.6 chosen to match the epithelium threshold; 0.7 is the next option if the
pathologist still sees too many nerves. The cluster run `c55b44af` reproduced the
local 490 regions exactly.

### 6. Contact radius 1 — answers "near but not in contact"
Radius 2 accepts nerve and epithelium tiles whose centres are up to ~110 um apart
(diagonal ~154 um); their footprints only abut, so a ~100 um gap still counts.
Radius 1 keeps centres within ~55 um, footprints overlapping by half. Local sweep
with residual <= 0.1 (full regions):

| Setting | Regions (all 4) | Regions -23 | Edge < 100 um | PNI areas touched | On PNI |
|---|---|---|---|---|---|
| radius 2, nerve 0.6 | 490 | 150 | 80 | 104/116 | 30.0 % |
| radius 2, nerve 0.7 | 425 | 115 | 62 | 101/116 | 34.2 % |
| **radius 1, nerve 0.6** | 474 | 138 | 52 | 98/116 | 38.6 % |
| radius 1, nerve 0.7 | 391 | 97 | 38 | 90/116 | 45.2 % |

Radius 1 beats a stricter nerve threshold on precision for 3 more lost PNI areas,
and targets the reported error directly. The cluster run `500e662a` reproduced the
local 474 regions. Tile resolution (~54 um per cell) still cannot resolve actual
touching; contact on the fused map or smaller tiles would be the next step.

## What works / what does not

Works:
- Probability thresholds (epithelium 0.6, nerve 0.6): main precision gain.
- Contact radius 1: fewer "near but not touching" contacts, precision 30 -> 39 %.
- Tissue-coverage floor: removes half-empty edge tiles at no recall cost.
- QC residual cap: small, safe gain (ink, dirt, blood).

Does not (here):
- QC folding (nothing detected), QC blur (negligible gain).
- None of the filters fixes the root causes: tumour vs benign epithelium (48 % of
  all tissue tiles are epithelium, mostly benign glands) and stroma mistaken for
  nerve.

## Open ideas (not tried)

1. Contact-shape features per region: share of the nerve border touched by
   epithelium, number of sides, epithelium inside the nerve; rank by a score
   instead of size.
2. Region-level classifier (logistic regression on those features and/or mean
   Virchow2 embedding), cross-validated train -17 / test -21 and back.
3. Require tumour epithelium: combine with a prostate cancer detector.
4. Background/artifact class in the probe, trained on edge tiles as hard negatives.
5. Edge band: rank regions near the section edge lower (not drop them).
6. Ask the pathologist to mark reviewed candidates as PNI / not PNI: real
   precision and training labels for 2-4.

## Practical notes

- Local MLflow reads work with
  `MLFLOW_TRACKING_URI=https://mlflow.rationai.cloud.trusted.e-infra.cz/`.
- Regenerate the report without `uv run` (it re-syncs and removes kube-jobs):
  `.venv/bin/python -m pni.report --output pni_report.html`.
- `submit_job` silently does nothing if a job with the same name already exists in
  `rationai-jobs-ns`; use a fresh `job_name` or delete the old job.
- `qc_errors.log` is append-only; entries from older QC attempts stay there.
- Submit scripts clone the default branch; add `-b feat/pni-prostate` while this
  work is unmerged.
