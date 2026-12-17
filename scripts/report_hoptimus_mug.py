# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "report-fast[mlflow] @ git+https://github.com/RationAI/ReportFast@810c09f",
#     "mlflow>=2.8,<3",
# ]
# ///
"""ReportFast report for the Graz meeting: H-Optimus-0 vs Virchow2 on MUG slides.

Two sections, one card per slide:

1. The 4 held-out MUG test slides (``/mnt/data/MUG/mixed/tissue_classification``)
   with whole-slide class maps from the standalone inference CLI
   (``python -m inference predict --models virchow2 h-optimus-0``, run
   2026-12-17, commit b0f970c). Layers: H-Optimus-0 classes (shown), Virchow2
   classes, and the ground-truth annotation coverage per class (tile masks run
   cfe671a9, the same overlays as the earlier MUG test report).
   The CLI writes ``<slide>/pred_<model>.tiff``; masks pair with slides by file
   stem, so the maps were copied once to ``xopat/<model>/<slide stem>.tiff``::

       D=/mnt/projects/tissue_classification/inference_demo/mug_test
       for m in virchow2 h-optimus-0; do mkdir -p "$D/xopat/$m"
         for s in "$D"/*/pred_$m.tiff; do
           cp "$s" "$D/xopat/$m/$(basename "$(dirname "$s")").tiff"; done; done

2. The October Virchow2 maps on 10 MUG prostate slides (MLflow run 30f1f669,
   built exactly as ``scripts/musica/report_linkage.py`` on branch ``musica``).

Class colours follow the unified taxonomy of the thesis (as in the earlier MUG
test reports), in both sections. ``theme="light"``: with "auto" the page text
turns light in a dark-mode browser while the page stays white.
The builder never opens a slide; run it where ``/mnt/data``, ``/mnt/projects``
and the MLflow tracking API are visible (JupyterHub), from the repo root:

    MLFLOW_TRACKING_URI=http://mlflow.rationai-mlflow:5000 \\
        uv run --script scripts/report_hoptimus_mug.py report_hoptimus_mug.html
"""

import sys

from report_fast import (
    Drive,
    Mask,
    Mlflow,
    MlflowRun,
    Report,
    Section,
    SlideGrid,
    XopatEndpoint,
    case_matrix,
)


ENDPOINT = XopatEndpoint(image_protocol="wsi_service")
FLOW = Mlflow.from_env()

CLI_MAPS = "/mnt/projects/tissue_classification/inference_demo/mug_test/xopat"
# The MUG SVS have only 3 levels (downsample 1/4/16, smallest ~9k x 12k px), so
# xOpat opens them slowly. Backgrounds are pyramidal TIFF copies of SVS level 1
# (0.485 um/px, the extent of the class maps and GT masks), made with
# scripts/pyramid_mug_backgrounds.sh.
MUG_SLIDES = Drive(f"{CLI_MAPS}/backgrounds", recursive=False)
GT_RUN = "cfe671a9ca1e4bc99bf4e72d3eb4c5cc"  # Tile Masks tissue_classification_mixed
PROSTATE_RUN = "30f1f669d79b458aba5c210a41a23897"  # musica_linkage_predictions

# Unified taxonomy colours used in the thesis and the earlier MUG test reports
# (tissue_classification_lbfgs_mug.yaml).
CLASSES = {
    "Nerve": "#ff0000",
    "Blood": "#00ff00",
    "Connective-Tissue": "#0000ff",
    "Fat": "#ffff00",
    "Epithelium": "#ff00ff",
    "Muscle": "#00ffff",
    "Other": "#ffffff",
}
N = len(CLASSES)
# Class maps store background 0 and class i as round(255 * (i + 1) / 7):
# 8 bins with boundaries halfway between neighbouring values, background unpainted.
CLASS_MAP = {
    "classes": N + 1,
    "palette": ["#000000", *CLASSES.values()],
    "breaks": [round((2 * k + 1) / (2 * N), 4) for k in range(N)],
    "mask": [0] + [1] * N,
    "opacity": 0.5,
}

# Cohort in report order, with the numbers for each card's note
# (accuracy on annotated tiles from test runs 10d443de / d604fb19, reproduced
# exactly by the CLI; agreement = same class on tiles with > 50 % tissue).
MUG_CASES = {
    "61 Follikuläres Schilddrüsenkarzinom": (82, 1.000, 1.000, 81),
    "31 Colitis ulcerosa": (687, 1.000, 0.997, 82),
    "74 Verruca vulgaris": (187, 0.973, 0.979, 88),
    "78 Naevuszell-Naevus": (519, 0.844, 0.998, 66),
}
PROSTATE_CASES = [
    "SLD-ea951570",
    "SLD-62fda854",
    "SLD-bad3116b",
    "SLD-60257199",
    "SLD-cd6665d8",
    "SLD-92b035e0",
    "SLD-06b42b6f",
    "SLD-b0c952af",
    "SLD-0b6d9611",
    "SLD-f25a3c68",
]


def nearest_class_maps(sessions, marker: str) -> None:
    """Sample class maps with gl.NEAREST: linear filtering between two class
    values would paint a third class along every boundary."""
    for session in sessions:
        for entry in session.data:
            if isinstance(entry, dict) and marker in entry["dataID"]:
                entry["imageSmoothingEnabled"] = False


def mug_section() -> tuple[Section, object]:
    masks = [
        Mask(
            "H-Optimus-0 classes",
            Drive(f"{CLI_MAPS}/h-optimus-0"),
            visible=True,
            **CLASS_MAP,
        ),
        Mask("Virchow2 classes", Drive(f"{CLI_MAPS}/virchow2"), **CLASS_MAP),
        *[
            Mask(
                f"Annotation: {name}",
                MlflowRun(GT_RUN, f"tile_masks/test_split/tile_coverage_{name}"),
                color=color,
                opacity=0.5,
            )
            for name, color in CLASSES.items()
        ],
    ]
    matrix = case_matrix(
        MUG_SLIDES,
        masks,
        only=list(MUG_CASES),
        min_layers=2 + N,
        endpoint=ENDPOINT,
        flow=FLOW,
    )
    nearest_class_maps(matrix.sessions, "/inference_demo/mug_test/xopat/")
    grid = SlideGrid(endpoint=ENDPOINT)
    for session in matrix.sessions:
        stem = session.background[0]["name"]
        n, h0, v2, agree = MUG_CASES[stem]
        grid.add(
            session,
            name=stem,
            note=(
                f"annotated tiles {n}: accuracy H0 {h0:.3f} / V2 {v2:.3f}; "
                f"V2-H0 agreement {agree} % of tissue"
            ),
        )
    section = Section(
        "MUG held-out test slides: H-Optimus-0 vs Virchow2",
        [grid],
        subtitle=(
            "H-Optimus-0 shown; Virchow2 and the annotation coverage per class are "
            "layers in the viewer."
        ),
    )
    return section, matrix


def prostate_section() -> tuple[Section, object]:
    matrix = case_matrix(
        MlflowRun(PROSTATE_RUN, "backgrounds"),
        [
            Mask(
                "Virchow2 classes",
                MlflowRun(PROSTATE_RUN, "prediction_maps_tiff/pred"),
                visible=True,
                **CLASS_MAP,
            ),
            *[
                Mask(
                    f"P({name})",
                    MlflowRun(PROSTATE_RUN, f"prediction_maps_tiff/prob/{name}"),
                    color=color,
                )
                for name, color in CLASSES.items()
            ],
        ],
        only=PROSTATE_CASES,
        min_layers=1 + N,
        endpoint=ENDPOINT,
        flow=FLOW,
    )
    nearest_class_maps(matrix.sessions, "/prediction_maps_tiff/pred/")
    section = Section(
        "MUG prostate slides: Virchow2 (October)",
        [SlideGrid(sessions=matrix.sessions, endpoint=ENDPOINT)],
        subtitle=(
            "Organ not in training, no annotations; H-Optimus-0 to follow once "
            "MUSICA is available again. Speckles on the glass are tiles with "
            "almost no tissue: these maps keep every tile the tissue mask touches, "
            "and on these scans the mask also picks up dust and glass noise."
        ),
    )
    return section, matrix


def main(output: str) -> None:
    mug, mug_matrix = mug_section()
    prostate, prostate_matrix = prostate_section()
    legend = ", ".join(f"{name} ({color})" for name, color in CLASSES.items())
    report = Report(
        title="Tissue classification: H-Optimus-0 vs Virchow2",
        subtitle="Linear-probe 7-class tissue maps on MUG slides",
        theme="light",
        preamble=(
            "Both classifiers are linear probes on frozen foundation-model "
            "embeddings, trained on the same tiles; only the model differs. "
            "H-Optimus-0 is Apache-2.0 and can be deployed, Virchow2 (CC-BY-NC-ND) "
            "cannot. On the held-out test set (35 slides, 440k annotated tiles) "
            "macro-F1 is 0.896 for H-Optimus-0 and 0.893 for Virchow2; the paired "
            "per-slide accuracy difference is -0.005 (95 % CI -0.022 to +0.010), "
            "so the two are on par. The MUG maps come from the standalone "
            "inference tool prepared for Graz, which reproduces the test results "
            "exactly on the annotated tiles. Known weak spots: H-Optimus-0 calls "
            "loose or fragmented connective tissue and tissue edges Fat (worst on "
            "the naevus slide); both over-call Nerve in the colitis submucosa and "
            "call lymphoid aggregates Epithelium. Tiles are read from the pyramid "
            "level nearest 0.5 µm/px: about 0.49 µm/px for MUG, 0.25 µm/px for "
            "TCGA (94 % of the training tiles). Maps are model predictions, not "
            f"pathologist annotations. Classes: {legend}."
        ),
    )
    report.add(mug).add(prostate).write(output)

    print(f"wrote {output}")
    for label, matrix in (("mug", mug_matrix), ("prostate", prostate_matrix)):
        print(label, "coverage", matrix.coverage, "dropped", matrix.dropped)
    data_ids = sorted(
        {
            entry["dataID"]
            for matrix in (mug_matrix, prostate_matrix)
            for session in matrix.sessions
            for entry in session.data
            if isinstance(entry, dict)
        }
    )
    print("DATA_IDS")
    print("\n".join(data_ids))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "report_hoptimus_mug.html")
