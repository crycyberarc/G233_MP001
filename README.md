# City Bus Delay (Lucknow)

SCSE3040 MLOps mini project · Group **G233** · Problem **MP001**

Enrolment numbers: S24CSEU1517, S24CSEU1523, S24CSEU1527, S24CSEU1516.

The model estimates how many minutes late a bus will reach its final stop, using information available when the trip starts. Validation uses mean absolute error in minutes.

## Local setup

Use Python 3.12 and install the pinned dependencies with `python -m pip install -r requirements.txt`. Run `python -m pytest -q` from the repository root. Tests use synthetic inputs.

Extract `train.csv` and `later.csv` from the original ZIP into `data/raw/`. Keep the original CSV bytes intact. DVC tracks the original train and later files through their committed pointers. The holdout features are at `data/raw/holdout_features.csv`.

Run `python -m src.bus_delay.data` to audit the raw data. Run `python -m src.bus_delay.train` with a fresh local tracking database to reproduce v1 from the original train data. The tracked `mlflow.db` records the successful v1 and v2 runs.

## Retraining (v2)

Run `python -m src.bus_delay.retrain` after v1 is registered. It keeps the newest 30% of `later.csv` (from 2026-08-14) as a check window, retrains the same candidates on the original data plus the earlier recent rows, and scores v1 and v2 on that window. v2 is registered as a new version of `G233-MP001-bus-delay`. It becomes `@champion` and replaces `models/model.joblib` only if it beats v1 on the check window. On the check window, v1 scored 6.4313 MAE and v2 scored 3.6419 MAE, so v2 (version 2) is the champion and v1 keeps the `@previous` alias.

## Holdout inference

Run `python -m src.bus_delay.predict` from the repository root to load the exported champion at `models/model.joblib`, validate the holdout identifiers and feature schema, and generate `reports/holdout_predictions.csv`. The output contains `record_id` and `prediction_delay_min` in the original holdout row order. The script rejects duplicate or missing IDs, row-count mismatches, and non-finite predictions. GitHub Actions also generates this file and publishes it as a workflow artifact.

## Serve predictions

The service loads the champion from `models/model.joblib`. Start the API with `python -m uvicorn app.main:app --port 8000`. The interactive API is at `/docs`, the status endpoint is `GET /health`, and the prediction endpoint is `POST /predict`.

Build and run the deployment image with `docker build -t mp001-api:1.0 .` and `docker run --rm -p 8000:8000 mp001-api:1.0`. Kubernetes manifests are in `k8s/`.

Each teammate uses their own GitHub account for commits and pull requests.
