from kube_jobs import storage, submit_job


submit_job(
    job_name="tissue-classification-qc-stats",
    cpu=2,
    memory="16Gi",
    public=False,
    script=[
        "export MLFLOW_TRACKING_URI=http://mlflow.rationai-mlflow:5000",  # pin MLflow v2 (cluster default is now v3)
        "git clone -b feat/pni-prostate https://github.com/RationAI/tissue-classification workdir",
        "cd workdir",
        "uv sync",
        "uv run -m preprocessing.coverage_stats +experiment=preprocessing/pni_prostate_qc_stats",
    ],
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
)
