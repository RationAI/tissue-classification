# H-Optimus-0 vs Virchow2 + Graz inference — tracker

Last updated: 2026-12-19

Single source of truth for this work (it replaces the former `docs/HANDOFF.md`). A fresh
session should read this file, then `inference/README.md` (Graz CLI).

## Project in one paragraph

Bachelor thesis of Vojtěch Cífka (RationAI / MUNI). 7-class tissue classifier
(order: Nerve, Blood, Connective-Tissue, Fat, Epithelium, Muscle, Other) = **linear probe
on frozen foundation-model tile embeddings** (224 px tiles, stride 112, "0.5 mpp" level).
Commissioned by MUG Graz (lead: Heimo; supervisor in Graz: Jakub Pekar). Virchow2 (V2)
is CC-BY-NC-ND → cannot be deployed, so **H-Optimus-0** (`bioptimus/H-optimus-0`,
Apache-2.0, dim 1536) replaces it. Graz will run our standalone CLI on 15 GT slides
(1× V100 32 GB), later possibly HALO deployment.

## Goal

1. Add **H-Optimus-0** as a foundation model and compare it with **Virchow2** on our
   held-out test set.
2. Prepare a **standalone repo/CLI** that the supervisor runs in Graz on **15 slides with
   GT**: inference + evaluation for both models.
3. Later (not now): if H-Optimus-0 is good, Graz deploys it to **HALO** (Indica Labs) for
   routine use by pathologists.

## Results

| | Virchow2 | H-Optimus-0 |
|---|---|---|
| Embedding run | (model service) `6dbdc6e5…` | `ec9904fdcaa5494babfe0bfa4f348d52` (train 1 570 445 / test 481 806 tiles, A40 7.6 h) |
| LBFGS sweep best wd (mean val F1) | 1e-4 (0.877) | 1e-3 (0.876) |
| Final LBFGS head run | `a0ec1995d1b1472785d30ccbe15e84ef` (wd 1e-2, from older sweep — known inconsistency) | `9b7a1269c65c4e9780fcad655088be14` (wd 1e-3) |
| Final AdamW run | `2a52372d…` (untested) | `4a5ffaf1b4c74d6b872620d1f3f3bf6d` (untested) |
| Test run | `d604fb19deee4ee093d838902d6000eb` | `10d443de3f5347d4b76729a81ebe6154` |
| Test macro-F1 / acc-macro / slide-acc mean | 0.893 / 0.955 / 0.950 | 0.896 / 0.958 / 0.946 |

- Paired per-slide acc H0−V2 −0.005, 95 % CI [−0.022, +0.010] → **tie**. TCGA +0.002, non-TCGA −0.013.
- Per-class test F1 H0 / V2: Nerve 0.918 / 0.916, Blood 0.949 / 0.972, Connective-Tissue
  0.805 / 0.746, Fat 0.939 / 0.949, Epithelium 0.747 / 0.759, Muscle 0.930 / 0.927,
  Other 0.985 / 0.980.
- ProvGigaPath: May checkpoints 0.818 / 0.829; Nov finals `03e0b84b` / `f0ea2068` untested.
- Heads exported: `inference/heads/{virchow2,h-optimus-0}.{safetensors,json}` (committed).
- Data: 138 train slides (TCGA 80, FNBrno 22, MOU 18, MUG 18), 35 test slides
  (TCGA 20, FNBrno 6, MOU 5, MUG 4); split run `90d7c88418ae4b879c3febbb70e9e741`.
- MLflow: old v2 server `http://mlflow.rationai-mlflow:5000`, experiment 104
  (UI and read-only REST API https://mlflow.rationai.cloud.trusted.e-infra.cz, reachable
  from a laptop). Group k-fold run `9c2618576b89453893788a7401fef393`, filter_tiles
  `9a844082b48d47bfa5d3e7a37d7de268`, GT tile-mask run `cfe671a9ca1e4bc99bf4e72d3eb4c5cc`.

## Status

Need: **must** = required for the Graz test · **should** = needed for a trustworthy
comparison / thesis, not blocking Graz · **nice** = optional.

| # | Task | Need | Status | Notes |
|---|------|------|--------|-------|
| 1 | Local GPU embedding backend (`backend: local`) | must | ✅ done | `preprocessing/foundation_models.py`, `preprocessing/embeddings.py`, commit `b226ffe` |
| 2 | HF token + gated access (Virchow2, H-Optimus-0) | must | ✅ done | read token in `/mnt/projects/tissue_classification/hf_cache/token` (`HF_HOME`), both repos `auth_check` OK |
| 3 | Parity: local Virchow2 vs model service | must | ✅ PASS | run `49421ae4584147a7bd1f5804037f7a27` vs `6dbdc6e5…`; 4917 tiles, cosine mean 0.999999 / min 0.999989, rel. L2 mean 0.12 %. Parity script/config removed after the check (in git history, commit `b226ffe`) |
| 4 | H-Optimus-0 embeddings (train + test) | must | ✅ done | run `ec9904fdcaa5494babfe0bfa4f348d52`. Rows match `filter_tiles` exactly, no NaN/inf, dim 1536. Runtime 7.6 h (train 95 tiles/s, test 44 tiles/s) |
| 5 | Add `embedding_run_ids.hoptimus0` to `configs/data/dataset.yaml` | must | ✅ done | |
| 6 | H0 ML configs, LBFGS (train/final/test) | must | ✅ done | `configs/experiment/ml/*hoptimus0_lbfgs*`; wd 1e-3 |
| 6b | H0 ML configs, AdamW (train/final/test) | nice | final ✅ / test todo | final `4a5ffaf1…` (wd 1e-3 reused from LBFGS); test `+experiment=ml/test_linear_hoptimus0_adamw` only for a complete table |
| 7 | Group k-fold sweep for H0 (LBFGS) | must | ✅ done | best wd 1e-3 (mean val F1-macro 0.876 ± 0.047); grid `val_fold=0..4`, `weight_decay=0,1e-5,1e-4,1e-3,1e-2` |
| 8 | Final + test for H0 (LBFGS) | must | ✅ done | test `10d443de…` F1-macro 0.896; final LBFGS `9b7a1269…` |
| 9 | Comparison Virchow2 vs H0 on our test set | must | ✅ done | tie, see Results. Tile-level paired bootstrap would need test-mode prediction parquet (not logged yet) |
| 9b | + ProvGigaPath in the comparison | nice | partial | May checkpoints only; Nov finals untested |
| 10 | Export linear heads (ckpt → safetensors + json) | must | ✅ done | `python -m inference.export_head`; must run where MLflow is reachable |
| 11 | Graz CLI: inference (slides → mask → tiles → embed → classify → maps) | must | ✅ done | `python -m inference predict`, see `inference/README.md`; verified on real slides (#13) |
| 11b | Graz CLI: evaluation vs GT + HTML report | must | ✅ implemented | `inference evaluate` / `inference labels`; shared GT parser + training label rule |
| 11c | Graz CLI: GeoJSON export of predictions | should | todo | for QuPath review; HALO later |
| 12 | GT class mapping Graz → our classes | must | provisional | `inference/label_maps/graz.yaml`; TODO confirm Lymphatic, Abnormal-Epithelium, Blood-Plasma, Tubular-/Villous-glands |
| 13 | Dry run of Graz CLI on our test slides | must | ✅ done | 2026-12-17, see MUG demo |
| 14 | Torch build that runs on V100 (sm_70) | must | todo | verify; likely CUDA 12.6 wheels |
| 15 | Send Graz questions (nvidia-smi, internet, slide format, exhaustive GT) | must | todo | see Open questions |
| 16 | Merge into `master` | should | deferred | **after the Graz run** (decided 2026-12-19). Merge `chore/update-final-checkpoints` first or together (this branch is based on it). Leave out one-off MUG demo scripts, switch the clone command in `inference/README.md` to master, optionally add a master link to the HF card |
| 17 | MUG demo report for the Graz meeting | must | ✅ done | 2026-12-18 meeting, see MUG demo |
| 18 | Publish H0 head on Hugging Face | should | ✅ public | `RationAI/tissue-classification-h-optimus-0`, see Hugging Face release. TODO: send link to Graz |
| 19 | H0 on prostate originals | nice | blocked | MUSICA down; port `scripts/musica` (branch `musica`) with `--model`, tissue threshold 0.5 |

## Hugging Face release (decided with Graz, 2026-12-18)

- Repo: https://huggingface.co/RationAI/tissue-classification-h-optimus-0, **MIT**,
  `base_model: bioptimus/H-optimus-0`. Uploaded 2026-12-19 (commits `424093b`, `5e9822d`, card edits
  `a7c2fc9`); **public** since 2026-12-19, not gated.
- Only the H0 linear head. **Not** the Virchow2 head (CC-BY-NC-ND), **not** the backbone
  (Bioptimus hosts it).
- Files: `model.safetensors` (byte-identical to `inference/heads/h-optimus-0.safetensors`,
  keys `weight` (7, 1536), `bias` (7,)), `config.json` (classes, tiling, H0 input
  mean/std, `stain_normalization: null`, no internal MLflow IDs), `README.md` model card
  (LSP-DETR style: usage snippet, research-use notice, input, training data,
  test metrics vs V2, limitations). The 0.25 mpp caveat and the normalization note were
  left out of the card on purpose (user decision 2026-12-19); `config.json` still has both
  the input mean/std and `stain_normalization: null`.
- Code link = git tag **`h-optimus-0-head-v1`** on `de1f255` (pushed 2026-12-19). The tag
  keeps the code reachable without a merge; do not delete it.
- `Normalize` in the card's usage snippet = H0's own input mean/std (`_hoptimus0_normalization`,
  applied in `FoundationModel.embed`); the project uses no stain normalization.
- Update the card with `hf upload RationAI/tissue-classification-h-optimus-0 <file> <file>`
  (write token: fine-grained, RationAI org, kept in `~/.cache/huggingface/token` locally —
  separate from the read token in `hf_cache`).

## Known limitation: effective resolution (decided 2026-11-23, do NOT retrain now)

`closest_level(0.5)` picks level 0 on 0.25 mpp SVS with a 1/4/16 pyramid, so the
"0.5 mpp" pipeline effectively tiles at **0.25 mpp** for TCGA: 93.6 % of train tiles,
96.1 % of test tiles (MUG 0.485, MOU 0.486, FNBrno 0.44 are the rest).
Graz SVS (levels 0.25 / 1.0) are read the same way → consistent with the trained heads.

Jakub wanted to predict at 0.5 because H0 was pretrained there; we explained the heads
were trained mostly on 0.25-mpp tiles. Checked 2026-11-24: H0 does not underperform (test
tie; per-slide H0−V2 TCGA +0.002, non-TCGA −0.013), so closed for now. A true-0.5 pipeline
(rescale extent per slide, re-tile, re-embed) ≈ 1 day code + 2–3 days compute — after Graz.

## MUG demo (Graz/Heimo meeting 2026-12-18)

MUSICA (ASC Vienna, where the prostate originals are) is **down** (security incident), so
the demo used the 4 held-out MUG test slides on our e-INFRA cluster.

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
  + `summary_compare_tissue50.csv` in the demo dir (CLI palette, differs from report palette).
- `--tissue-min` only applies when `tiles.parquet` is first created (cached), so changing
  it needs a fresh `--out` or a re-render from the prediction parquets.

### ReportFast report (xOpat sessions)

- Script: `scripts/report_hoptimus_mug.py` (PEP 723, ReportFast @810c09f, mlflow<3).
  Run on the e-INFRA JupyterHub (needs `/mnt` + MLflow):
  `MLFLOW_TRACKING_URI=http://mlflow.rationai-mlflow:5000 uv run --script scripts/report_hoptimus_mug.py report_hoptimus_mug.html`
- Output copy: `docs/reports/report_hoptimus_mug.html` (English, theme light, thesis colours:
  Nerve #ff0000, Blood #00ff00, CT #0000ff, Fat #ffff00, Epi #ff00ff, Muscle #00ffff, Other #ffffff).
- Section 1: 4 MUG slides. Background = pyramidal TIFF copies of SVS level 1
  (`…/mug_test/xopat/backgrounds/`, made by `scripts/pyramid_mug_backgrounds.sh`; the SVS
  have only 3 levels → slow in xOpat). Layers: H0 classes, V2 classes, `Annotation: <class>`
  GT coverage heatmaps (run `cfe671a9…`). Maps from `…/mug_test/xopat/{virchow2,h-optimus-0}/<slide>.tiff`.
- Section 2: 10 prostate slides from October (V2 only, run `30f1f669d79b458aba5c210a41a23897`,
  MUSICA inference on originals, re-rendered onto 1.0-mpp anonymized copies).
- ReportFast allows only prose (title/subtitle/preamble/section/card note) — no tables or
  images. **Not published to MLflow**; overlays live on `/mnt/projects`. For durability,
  log them into one MLflow run and switch `Drive` → `MlflowRun` (only if asked).

## Working tree (branch `feature/hoptimus-graz-inference`)

- Pushed up to `de1f255` (+ tag `h-optimus-0-head-v1`).
- Uncommitted one-off demo files (not for merge unless asked):
  `scripts/report_hoptimus_mug.py` (M), `docs/reports/report_hoptimus_mug.html` (M),
  `scripts/tissue50_mug_maps.py`, `scripts/disagreement_mug_maps.sh`.
- `docs/.Rhistory` — not ours, never commit.
- `scripts/submit_test_linear.py` may carry local experiment edits — never commit.

## Fair-comparison invariants

Only the foundation model changes. Same `filter_tiles_run_id` tiles, same
`stratified_group_kfold_run_id` folds, same test split, same tile-label thresholds,
same sweep grid.

## Graz environment (known so far)

- Local server in Graz (not MUSICA), **1× V100 32 GB**.
- Unknown: OS / CUDA driver version, internet access (PyPI, GitHub, HuggingFace),
  container support, slide format/scanner.
- GT annotations: **GeoJSON**, more detailed classes than ours → need a mapping.
- HALO: postponed; first test on the 15 slides.

### V100-specific risks

- V100 = compute capability 7.0 (Volta). Recent PyTorch CUDA 12.8+ wheels may have dropped
  Volta kernels → probably need a CUDA 12.6 build of torch on that machine. **Verify.**
- No bf16 on V100 → keep fp16 autocast (already the default on CUDA).
- 32 GB is enough for ViT-g inference in fp16 (weights ~2.2 GB); batch size may need tuning.

## Graz CLI — design (agreed)

```
manifest.csv ─► tissue-mask ─► tile ─► embed[model] ─► classify[model] ─► maps + evaluate ─► compare
```

- Input: manifest CSV `slide_path, annotation_path, slide_id`.
- No Ray / MLflow / kube_jobs; one process, one GPU, DataLoader over openslide.
- Embeddings cached per slide, resumable; offline weights via `HF_HOME` + `HF_HUB_OFFLINE=1`.
- Reuse `preprocessing/foundation_models.py` (verified by parity test).
- Tissue mask: same filter as training (`rationai-masks` @ branch `feature/modular-tissue-mask`, which has
  the Vips filters; Otsu + closing 50 + opening 5 at 2 mpp). Branch pin is intentional.
- GT → tile labels must follow training rules (per-class coverage thresholds, `tissue_prop_min: 0.2`);
  unmapped Graz labels are ignored, never silently counted as Other.
- Outputs per slide: class-map TIFF, tiles parquet (`x, y, probs, pred, gt`), PNG overlay
  (thumbnail + class map, GT / Virchow2 / H0 side by side), GeoJSON (todo).
  Plus an HTML report with metrics (per-class F1, macro F1, confusion matrix, per-slide) and `run.json`.
- No xOpat in Graz → PNG + HTML for quick review, GeoJSON for QuPath (and later HALO).

## Next steps

1. Hugging Face: send the link to Graz (#18).
2. Graz: V100 torch build (#14); send Graz questions (#15); confirm the label map (#12);
   check overlap of the 15 Graz slides with MUG training slides.
3. After the Graz run: merge into master (#16).
4. H0 on prostate originals once MUSICA is back (#19).
5. Optional: `--resample-mpp 0.5` CLI option, GeoJSON export (#11c), data-efficiency curve,
   test remaining finals (H0/V2 AdamW, PGP).

## Open questions

- [ ] Graz: OS / NVIDIA driver / CUDA version on the V100 server (`nvidia-smi`).
- [ ] Graz: internet access from the server (PyPI, GitHub, HuggingFace)? Docker/Apptainer?
- [ ] Graz: slide format + scanner, is mpp metadata correct?
- [ ] Graz: full list of GT label names and the agreed mapping to our 7 classes.
- [ ] Graz: are annotations exhaustive or only ROIs?
- [ ] Graz: can we get one slide + GT to test the CLI?
- [ ] Graz: path to the two sample GeoJSON annotation files (received, not yet in the repo).
- [x] H0 embedding throughput on A40 → 7.6 h for 2.05 M tiles (~75 tiles/s overall).

## Infrastructure notes

- Cluster jobs: `scripts/submit_*.py` via kube-jobs (`submit_job`, A40). Submit scripts
  export the MLflow v2 URI. HF gated models: `HF_HOME=/mnt/projects/tissue_classification/hf_cache`
  (token lives only there — never put tokens in repo/scripts/chat).
- e-INFRA JupyterHub over SSH (local DNS cache was stale; use IPv6 + HostKeyAlias):
  `ssh -o BatchMode=yes -o HostKeyAlias=jupyter-cifkav.dyn.cloud.trusted.e-infra.cz jovyan@<IPv6>`
  (last known `2001:718:801:42bf:8:4:0:16`, timed out on 2026-12-19 — the IP changes when the
  hub restarts; `uv` at `/opt/uv/uv`, `vips` 8.17 available, 1 CPU).
  Long hub jobs: `setsid nohup … < /dev/null & disown`.
- `/mnt/projects` and `/mnt/data` are served directly by the xOpat tile server (DataID =
  path relative to `/mnt`); MLflow artifacts as `mflow/<exp>/<run>/artifacts/<path>`.
  Check a DataID: `https://xopat.rationai.cloud.trusted.e-infra.cz/wsi-service/v3/slides/info?slide_id=<urlencoded>`.

## Working rules

- Commit/push **only when explicitly asked**.
- Never commit submit scripts pointing at a feature branch (`-b …`) or a concrete experiment.
- Don't publish to MLflow / external services without asking.
- Effective-resolution issue: acknowledged, not to be fixed now.
- User communicates in Czech or English; reports for Graz in English.

## Log

- 2026-12-19: H0 head uploaded to Hugging Face `RationAI/tissue-classification-h-optimus-0` (MIT, public), tag `h-optimus-0-head-v1` pushed. Merge into master deferred until after the Graz run. `docs/HANDOFF.md` merged into this tracker and removed.
- 2026-12-18: Graz/Heimo meeting with the MUG demo report. Decided with Graz to publish the H0 head on Hugging Face.
- 2026-12-17: Real-slide dry run of the inference CLI on the 4 MUG test slides (colitis, thyroid carcinoma, verruca, naevus), both models; ~45 min on A40 (V2 77–380 s, H0 110–590 s per slide). CLI accuracy on GT tiles = MLflow test exactly (e.g. naevus V2 0.9981 / H0 0.8439). Whole-slide V2–H0 agreement on tiles >50 % tissue: colitis 82 %, thyroid 81 %, verruca 88 %, naevus 66 %. H0 calls tissue edges and loose / fragmented connective tissue Fat (46–73 % of tiles ≤50 % tissue); V2 calls pale oedematous stroma in the thyroid Blood where H0 says Connective-Tissue.
- 2026-11-24: Code-review cleanup: shared `ml/prediction_maps.py` (class-vote map) and `preprocessing/_tissue_filter.py`, tiling constants in `inference/slides.py` (head JSON validated against them, hidden `--mpp/--tile-size/--stride` removed), `evaluate()` split; submit scripts back to master templates. Verified on synthetic slides: inference outputs identical before/after.
- 2026-11-24: H0 head exported (`inference/heads/h-optimus-0.*`, run `9b7a1269…`); Graz can now run `predict --models virchow2 h-optimus-0`.
- 2026-11-24: V2 LBFGS test of the Graz head `a0ec1995` → run `d604fb19…`: F1-macro 0.893, acc-macro 0.955, slide-acc mean 0.950. **Fair H0 vs V2:** paired per-slide tile accuracy H0−V2 −0.005, 95 % CI [−0.022, +0.010], H0 better on 12/35 slides, worse on 18 → tie.
- 2026-11-24: H0 LBFGS test `10d443de…`: F1-macro 0.896, acc-macro 0.958, slide-acc mean 0.946. Interim V2 counterpart `8dcd1d41…` used the **May** checkpoint `0e2230c7` (embeddings `c325e3a5`, old k-fold), not `a0ec1995`. Test mode logs no tile predictions, so a tile-level paired bootstrap is not possible yet.
- 2026-11-24: H0 final runs done: LBFGS `9b7a1269…`, AdamW `4a5ffaf1…`; ids set in the test configs.
- 2026-11-24: H0 LBFGS sweep done (25/25). Mean val F1-macro by wd: 0=0.835, 1e-5=0.856, 1e-4=0.869, **1e-3=0.876**, 1e-2=0.872 → final wd 1e-3. Virchow2 (same embeddings `6dbdc6e5`) best 0.877 @ 1e-4; paired per-fold diff H0−V2 = −0.0007 (tie). ProvGigaPath 0.833. Note: V2 final `a0ec1995` uses wd 1e-2, picked from the old sweep on embeddings `c325e3a5`.
- 2026-11-23: H-Optimus-0 embeddings finished (run `ec9904fd…`); added to `dataset.yaml`.
- 2026-11-23: Graz: GPU is V100 32 GB; sample GT GeoJSONs received: QuPath GeoJSON (`classification.name`), layered (coarse gland/no-gland + detailed); 40–67 % of annotated area maps to our classes, usable tiles 77–96 % Other; Fat exists in other slides (label name TBD).
- 2026-11-23: `inference embed` added so Graz can compute embeddings (both models) before heads exist.
- 2026-11-23: Inference CLI (`inference/`) implemented: tissue mask, tiles, embeddings (cached), head, class-map TIFF, overlay PNG, summary.csv, run.json.
- 2026-11-23: Parity test PASS (cosine ≈ 1.0); local GPU backend implemented (H0 not on model service).
- 2026-11-23: Supervisor request (H-Optimus-0 vs Virchow2, 15 Graz slides, later HALO).
