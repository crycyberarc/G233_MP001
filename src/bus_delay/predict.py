"""Generate final holdout predictions with the registered champion export."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import (
    EXPERIENCE_ZONE,
    FEATURES,
    MONTHS_PER_YEAR,
    experience_in_months,
    load_config,
    normalize_weather,
)


def generate_predictions(model, input_path, output_path):
    """Predict the holdout set and write IDs with finite predictions in source order."""
    holdout = pd.read_csv(input_path)
    required = {"record_id", *FEATURES}
    missing = sorted(required - set(holdout.columns))
    if missing:
        raise ValueError(f"Holdout data is missing required columns: {missing}")
    if holdout["record_id"].isna().any() or holdout["record_id"].duplicated().any():
        raise ValueError("Holdout record_id values must be present and unique.")

    features = holdout.loc[:, FEATURES].copy()
    features["weather"] = normalize_weather(features["weather"])
    features["driver_exp_yr"] = pd.to_numeric(features["driver_exp_yr"], errors="raise").astype(float)
    # The East months-for-years mix-up only exists in the original period.
    # Repair it only when this file still records East experience in months.
    if experience_in_months(features):
        east_rows = features["depot_zone"].eq(EXPERIENCE_ZONE)
        features.loc[east_rows, "driver_exp_yr"] /= MONTHS_PER_YEAR
    predictions = np.asarray(model.predict(features), dtype=float).reshape(-1)
    if len(predictions) != len(holdout):
        raise ValueError(
            f"Model returned {len(predictions)} predictions for {len(holdout)} rows."
        )
    if not np.isfinite(predictions).all():
        raise ValueError("Model returned non-finite holdout predictions.")

    result = pd.DataFrame({
        "record_id": holdout["record_id"],
        "prediction_delay_min": predictions,
    })
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False)
    return result


def main():
    config = load_config()
    model_path = config["training"]["export"]
    holdout_path = config["data"]["holdout"]
    output_path = "reports/holdout_predictions.csv"

    model = joblib.load(model_path)
    predictions = generate_predictions(model, holdout_path, output_path)
    print(
        f"Generated {len(predictions)} holdout predictions "
        f"using {model_path}; saved to {output_path}."
    )


if __name__ == "__main__":
    main()
