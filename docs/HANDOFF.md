# Handoff — tissue-classification, H-Optimus-0 + Graz (state 2026-12-17)

Written for a fresh Claude session. Read this first, then `docs/hoptimus_graz_tracker.md`
(task table, decisions, Graz environment) and `inference/README.md` (Graz CLI).

## 1. Project in one paragraph

Bachelor thesis of Vojtěch Cífka (RationAI / MUNI). 7-class tissue classifier
(order: Nerve, Blood, Connective-Tissue, Fat, Epithelium, Muscle, Other) = **linear probe
on frozen foundation-model tile embeddings** (224 px tiles, stride 112, "0.5 mpp" level).
Commissioned by MUG Graz (lead: Heimo; supervisor in Graz: Jakub Pekar). Virchow2 (V2)
is CC-BY-NC-ND → cannot be deployed, so **H-Optimus-0** (`bioptimus/H-optimus-0`,
Apache-2.0, dim 1536) replaces it. Graz will run our standalone CLI on 15 GT slides
(1× V100 32 GB), later possibly HALO deployment.

## 2. Results (done)

| | Virchow2 | H-Optimus-0 |
|---|---|---|
| Embedding run | (model service) `6dbdc6e5…` sweep | `ec9904fdcaa5494babfe0bfa4f348d52` (train 1 570 445 / test 481 806 tiles, A40 7.6 h) |
| LBFGS sweep best wd (mean val F1) | 1e-4 (0.877) | 1e-3 (0.876) |
| Final LBFGS head run | `a0ec1995d1b1472785d30ccbe15e84ef` (wd 1e-2, from older sweep — known inconsistency) | `9b7a1269c65c4e9780fcad655088be14` (wd 1e-3) |
| Final AdamW run | `2a52372d…` (untested) | `4a5ffaf1b4c74d6b872620d1f3f3bf6d` (untested) |
| Test run | `d604fb19deee4ee093d838902d6000eb` | `10d443de3f5347d4b76729a81ebe6154` |
| Test macro-F1 / acc-macro / slide-acc mean | 0.893 / 0.955 / 0.950 | 0.896 / 0.958 / 0.946 |

- Paired per-slide acc H0−V2 −0.005, 95 % CI [−0.022, +0.010] → **tie**. TCGA +0.002, non-TCGA −0.013.
- Per class: H0 better on Connective-Tissue (0.805 vs 0.746), worse on Blood (0.949 vs 0.972).
- ProvGigaPath: May checkpoints 0.818 / 0.829; Nov finals `03e0b84b` / `f0ea2068` untested.
- Heads exported: `inference/heads/{virchow2,h-optimus-0}.{safetensors,json}` (committed).
- MLflow: old v2 server `http://mlflow.rationai-mlflow:5000`, experiment 104
  (UI https://mlflow.rationai.cloud.trusted.e-infra.cz). Group k-fold run `9c2618576b89453893788a7401fef393`,
  filter_tiles `9a844082b48d47bfa5d3e7a37d7de268`, GT tile-mask run `cfe671a9ca1e4bc99bf4e72d3eb4c5cc`.

### Known limitation: effective resolution (user decided: do NOT retrain now)
`closest_level(0.5)` reads the native level → TCGA SVS (levels 0.25/1/4) are tiled at
**0.25 mpp** (94 % of train tiles); MUG at level 1 = 0.485 mpp; Graz SVS (0.25/1.0) at 0.25
→ consistent with trained heads. Jakub wanted to predict at 0.5 because H0 was pretrained
there; we explained the heads were trained mostly on 0.25-mpp tiles. True-0.5 pipeline
(rescale extent per slide, re-tile, re-embed) ≈ 1 day code + 2–3 days compute — after Graz.

## 3. MUG demo for the Graz/Heimo meeting (2026-12-18)

MUSICA (ASC Vienna, where prostate originals are) is **down** (security incident), so the
demo uses the 4 held-out MUG test slides on our e-INFRA cluster.

- CLI run (A40 kube job, commit `b0f970c`, `inference predict --models virchow2 h-optimus-0`,
  ~45 min): outputs in `/mnt/projects/tissue_classification/inference_demo/mug_test/`.
  CLI reproduces MLflow per-slide test accuracy **exactly**.
- Per slide (annotated tiles: acc H0 / V2; V2–H0 agreement on tissue>0.5):
  thyroid carcinoma 82 tiles 1.000/1.000, 81 % · colitis 687, 1.000/0.997, 82 % ·
  verruca 187, 0.973/0.979, 88 % · **naevus 519, 0.844/0.998, 66 % (H0 weak spot)**.
- Visual: H0 labels tissue edges / loose tissue Fat; V2 labels oedematous thyroid stroma
  Blood; both over-call Nerve in colitis submucosa, lymphoid aggregates → Epithelium;
  tissue mask catches coverslip edge on naevus.
- Static 3-panel figures (original | V2 | H0, tissue>0.5): `<slide>/overlay_compare_tissue50.png`
  + `summary_compare_tissue50.csv` in the demo dir. NOTE: these use CLI palette
  (differs from report palette).

### ReportFast report (xOpat sessions)
- Script: `scripts/report_hoptimus_mug.py` (PEP 723, ReportFast @810c09f, mlflow<3).
  Run on the e-INFRA JupyterHub (needs `/mnt` + MLflow):
  `MLFLOW_TRACKING_URI=http://mlflow.rationai-mlflow:5000 uv run --script scripts/report_hoptimus_mug.py report_hoptimus_mug.html`
- Output copy: `docs/reports/report_hoptimus_mug.html` (English, theme light, thesis colours:
  Nerve #ff0000, Blood #00ff00, CT #0000ff, Fat #ffff00, Epi #ff00ff, Muscle #00ffff, Other #ffffff).
- Section 1: 4 MUG slides. Background = pyramidal TIFF copies of SVS level 1
  (`…/mug_test/xopat/backgrounds/`, made by `scripts/pyramid_mug_backgrounds.sh` because
  the SVS have only 3 levels → slow in xOpat). Layers: H0 classes (visible), V2 classes,
  `Annotation: <class>` GT coverage heatmaps (MLflow run `cfe671a9…`). Maps read from
  `…/mug_test/xopat/{virchow2,h-optimus-0}/<slide>.tiff` (stem-named copies of CLI TIFFs).
- Section 2: 10 prostate slides from October (V2 only, run `30f1f669d79b458aba5c210a41a23897`,
  MUSICA inference on originals, re-rendered onto 1.0-mpp anonymized copies). Grey/speckled
  glass = tiles with near-zero tissue (tissue>0 kept, mask picks dust) — explained in subtitle.
- Verified: coverage MUG 4/4 × 9 layers, prostate 10/10 × 8, all 130 DataIDs → HTTP 200
  (`https://xopat.rationai.cloud.trusted.e-infra.cz/wsi-service/v3/slides/info?slide_id=<urlencoded>`).
- ReportFast allows only prose (title/subtitle/preamble/section/card note) — no tables or
  images; per-class tables & PNG figures go to slides separately.
- **Not published to MLflow** (`publish()` only if user asks). Overlays live on
  `/mnt/projects`, not MLflow — fine for meeting; for durability offer to log them into one
  MLflow run and switch `Drive` → `MlflowRun`.

## 4. Uncommitted working tree (branch `feature/hoptimus-graz-inference`)

- `docs/hoptimus_graz_tracker.md` (M): row 13 done + 2026-12-17 MUG dry-run log entry.
- `scripts/report_hoptimus_mug.py`, `scripts/pyramid_mug_backgrounds.sh`, `docs/reports/` (new).
- `docs/HANDOFF.md` (this file).
- `docs/.Rhistory` — not ours, never commit.
- `scripts/submit_test_linear.py` may carry the user's local experiment edits — never commit.
All earlier work is pushed (last pushed commit `b0f970c`).

## 5. Open / next tasks

- Meeting prep: user reviews the report; maybe publish to MLflow; commit report script + tracker.
- Graz: V100 torch build (sm_70, likely CUDA 12.6 wheels); send Graz questions
  (nvidia-smi, internet, slide format, exhaustive GT); confirm label map
  (`inference/label_maps/graz.yaml`: Tubular/Villous-glands, Lymphatic,
  Abnormal-Epithelium, Blood-Plasma); check overlap of Graz 15 slides with MUG training slides.
- H0 on prostate originals once MUSICA is back (port `scripts/musica` on branch `musica`
  with `--model`, use tissue threshold 0.5).
- Optional: `--resample-mpp 0.5` CLI option, GeoJSON export, data-efficiency curve,
  test remaining finals (H0/V2 AdamW, PGP), merge branch → master.

## 6. Infrastructure notes

- Cluster jobs: `scripts/submit_*.py` via kube-jobs (`submit_job`, A40). Submit scripts
  export the MLflow v2 URI. HF gated models: `HF_HOME=/mnt/projects/tissue_classification/hf_cache`
  (token lives only there — never put tokens in repo/scripts/chat).
- e-INFRA JupyterHub over SSH (local DNS cache was stale; use IPv6 + HostKeyAlias):
  `ssh -o BatchMode=yes -o HostKeyAlias=jupyter-cifkav.dyn.cloud.trusted.e-infra.cz jovyan@2001:718:801:42bf:8:4:0:16`
  (IP changes when the hub restarts; `uv` at `/opt/uv/uv`, `vips` 8.17 available, 1 CPU).
  Long hub jobs: `setsid nohup … < /dev/null & disown`.
- `/mnt/projects` and `/mnt/data` are served directly by the xOpat tile server (DataID =
  path relative to `/mnt`); MLflow artifacts as `mflow/<exp>/<run>/artifacts/<path>`.

## 7. Working rules from the user

- Commit/push **only when explicitly asked**.
- Never commit submit scripts pointing at a feature branch (`-b …`) or a concrete experiment.
- Don't publish to MLflow / external services without asking.
- Effective-resolution issue: acknowledged, not to be fixed now.
- User communicates in Czech or English; reports for Graz in English.
