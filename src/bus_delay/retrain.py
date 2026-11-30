"""Retrain v2 on recent data, compare it with v1 on the check window, and pick the champion.

Group G233 - MP001 City Bus Delay (Lucknow)
"""

import hashlib
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

from .data import (
    EXPERIENCE_ZONE,
    FEATURES,
    MONTHS_PER_YEAR,
    TARGET,
    clean_train,
    experience_in_months,
    load_config,
    normalize_weather,
    passenger_sensor_runs,
)
from .train import make_pipeline

PROMOTE = "promote_v2"
KEEP = "keep_v1"


def clean_recent(frame):
    """Apply only the repairs the recent data actually needs."""
    cleaned = frame.loc[:, ["date", *FEATURES, TARGET]].copy()
    cleaned["date"] = pd.to_datetime(cleaned["date"])
    cleaned["weather"] = normalize_weather(cleaned["weather"])
    cleaned["driver_exp_yr"] = cleaned["driver_exp_yr"].astype(float)
    if experience_in_months(frame):
        east = cleaned["depot_zone"].eq(EXPERIENCE_ZONE)
        cleaned.loc[east, "driver_exp_yr"] /= MONTHS_PER_YEAR
    cleaned["passengers"] = cleaned["passengers"].astype(float)
    for start, end in passenger_sensor_runs(frame):
        cleaned.loc[cleaned["date"].between(start, end), "passengers"] = float("nan")
    return cleaned


def split_check(frame, check_fraction):
    """Split by date so every check row is newer than every retraining row."""
    ordered = frame.sort_values("date", kind="stable").reset_index(drop=True)
    cutoff = ordered["date"].iloc[int(len(ordered) * (1 - check_fraction))]
    fit_rows = ordered.loc[ordered["date"] < cutoff]
    check_rows = ordered.loc[ordered["date"] >= cutoff]
    if fit_rows.empty or check_rows.empty:
        raise ValueError("The check split left an empty retraining or check set.")
    return fit_rows, check_rows, cutoff


def mae(model, frame):
    predictions = np.asarray(model.predict(frame[FEATURES]), dtype=float)
    return float(mean_absolute_error(frame[TARGET], predictions))


def mae_by_group(model, frame):
    errors = (frame[TARGET] - np.asarray(model.predict(frame[FEATURES]), dtype=float)).abs()
    return {str(zone): round(float(value), 4) for zone, value in errors.groupby(frame["depot_zone"]).mean().items()}


def choose_champion(mae_v1, mae_v2, min_improvement=0.0):
    """Promote v2 only when it beats v1 on the check window by the required margin."""
    return PROMOTE if mae_v2 < mae_v1 - min_improvement else KEEP


def update_model_findings(path, mae_v1, mae_v2, decision, champion_version):
    """Write only the model-comparison fields and leave every other finding untouched."""
    import yaml

    report = Path(path)
    findings = yaml.safe_load(report.read_text(encoding="utf-8"))
    findings.setdefault("monitoring", {})
    findings["monitoring"]["mae_v1_on_check"] = round(float(mae_v1), 4)
    findings["monitoring"]["mae_v2_on_check"] = round(float(mae_v2), 4)
    findings["monitoring"]["decision"] = decision
    findings.setdefault("tracking", {})["champion_version"] = int(champion_version)
    report.write_text(yaml.safe_dump(findings, sort_keys=False), encoding="utf-8")


def main():
    config = load_config()
    paths = config["data"]
    settings = config["training"]
    retrain = config["retraining"]

    train = clean_train(pd.read_csv(paths["train"]))
    later_path = Path(paths["later"])
    later_sha = hashlib.sha256(later_path.read_bytes()).hexdigest()
    later = clean_recent(pd.read_csv(later_path))
    later_fit, check, check_start = split_check(later, retrain["check_fraction"])

    # v2 learns from the original period plus the recent rows before the check window.
    data = pd.concat([train, later_fit], ignore_index=True).sort_values("date", kind="stable")
    split_at = int(len(data) * (1 - settings["validation_fraction"]))
    cutoff = data["date"].iloc[split_at]
    fit_rows = data.loc[data["date"] < cutoff]
    valid_rows = data.loc[data["date"] >= cutoff]

    v1 = joblib.load(settings["export"])
    mae_v1 = mae(v1, check)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()
    name = settings["registered_model"]
    if client.get_experiment_by_name(retrain["experiment"]) is None:
        client.create_experiment(retrain["experiment"], artifact_location=settings["artifact_location"])
    mlflow.set_experiment(retrain["experiment"])

    results = []
    for candidate in settings["candidates"]:
        with mlflow.start_run(run_name=f"v2-{candidate['name']}") as run:
            pipeline = make_pipeline(candidate, settings["seed"]).fit(fit_rows[FEATURES], fit_rows[TARGET])
            score = mae(pipeline, valid_rows)
            mlflow.log_params({
                **candidate,
                "later_sha256": later_sha,
                "validation_start": cutoff.date().isoformat(),
                "check_start": check_start.date().isoformat(),
                "fit_rows": len(fit_rows),
                "validation_rows": len(valid_rows),
                "check_rows": len(check),
                "random_seed": settings["seed"],
            })
            mlflow.log_metric("mae_validation", score)
            results.append((score, run.info.run_id, pipeline))
            print(f"v2 {candidate['name']}: validation MAE {score:.4f} ({run.info.run_id})")

    _, run_id, pipeline = min(results, key=lambda result: result[0])
    v2 = clone(pipeline).fit(data[FEATURES], data[TARGET])
    mae_v2 = mae(v2, check)
    decision = choose_champion(mae_v1, mae_v2, retrain.get("min_improvement", 0.0))

    example = data[FEATURES].dropna().head(3)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_param("export_fit_rows", len(data))
        mlflow.log_metrics({"mae_check_v1": mae_v1, "mae_check_v2": mae_v2})
        for zone, value in mae_by_group(v1, check).items():
            mlflow.log_metric(f"mae_check_v1_{zone}", value)
        for zone, value in mae_by_group(v2, check).items():
            mlflow.log_metric(f"mae_check_v2_{zone}", value)
        mlflow.set_tag("decision", decision)
        logged = mlflow.sklearn.log_model(
            v2,
            name="v2",
            serialization_format="cloudpickle",
            signature=infer_signature(example, v2.predict(example)),
        )
        version = mlflow.register_model(logged.model_uri, name)

    v1_version = client.get_model_version_by_alias(name, "champion").version
    if decision == PROMOTE:
        client.set_registered_model_alias(name, "champion", version.version)
        client.set_registered_model_alias(name, "previous", v1_version)
        joblib.dump(v2, settings["export"], compress=3)
        champion_version = version.version
    else:
        client.set_registered_model_alias(name, "challenger", version.version)
        champion_version = v1_version

    update_model_findings(paths["findings"], mae_v1, mae_v2, decision, champion_version)
    print(f"Check window from {check_start.date()} ({len(check)} rows)")
    print(f"v1 MAE {mae_v1:.4f} | v2 MAE {mae_v2:.4f} -> {decision}")
    print(f"{name}@champion = version {champion_version}")


if __name__ == "__main__":
    main()
