import numpy as np
import pandas as pd
import pytest

from src.bus_delay.data import FEATURES
from src.bus_delay.predict import generate_predictions


class FixedModel:
    def __init__(self, predictions):
        self.predictions = predictions
        self.received_features = None

    def predict(self, features):
        self.received_features = features.copy()
        return self.predictions


def holdout_frame():
    return pd.DataFrame([
        {
            "record_id": "R1", "date": "2026-09-01",
            "route_km": 12.0, "stops": 20, "passengers": 40, "hour": 8,
            "temp_c": 28.0, "driver_exp_yr": 72.0,
            "weather": " Cle. ", "depot_zone": "East",
        },
        {
            "record_id": "R2", "date": "2026-09-02",
            "route_km": 14.0, "stops": 22, "passengers": 45, "hour": 9,
            "temp_c": 29.0, "driver_exp_yr": 7.0,
            "weather": "rain", "depot_zone": "North",
        },
    ])


def test_generate_predictions_preserves_ids_order_and_feature_contract(tmp_path):
    source = tmp_path / "holdout.csv"
    destination = tmp_path / "nested" / "predictions.csv"
    holdout_frame().to_csv(source, index=False)
    model = FixedModel([11.5, 13.25])

    result = generate_predictions(model, source, destination)

    assert list(model.received_features.columns) == FEATURES
    assert model.received_features["weather"].tolist() == ["clear", "rain"]
    assert model.received_features["driver_exp_yr"].tolist() == [6.0, 7.0]
    assert result.to_dict("records") == [
        {"record_id": "R1", "prediction_delay_min": 11.5},
        {"record_id": "R2", "prediction_delay_min": 13.25},
    ]
    pd.testing.assert_frame_equal(pd.read_csv(destination), result)


@pytest.mark.parametrize("invalid", ["duplicate", "missing_id"])
def test_generate_predictions_rejects_invalid_record_ids(tmp_path, invalid):
    frame = holdout_frame()
    if invalid == "duplicate":
        frame.loc[1, "record_id"] = frame.loc[0, "record_id"]
    else:
        frame.loc[0, "record_id"] = None
    source = tmp_path / "holdout.csv"
    frame.to_csv(source, index=False)

    with pytest.raises(ValueError, match="record_id"):
        generate_predictions(FixedModel([1.0, 2.0]), source, tmp_path / "out.csv")


def test_generate_predictions_rejects_non_finite_model_output(tmp_path):
    source = tmp_path / "holdout.csv"
    holdout_frame().to_csv(source, index=False)

    with pytest.raises(ValueError, match="non-finite"):
        generate_predictions(FixedModel([1.0, np.nan]), source, tmp_path / "out.csv")


def test_generate_predictions_keeps_east_experience_already_in_years(tmp_path):
    frame = holdout_frame()
    frame.loc[0, "driver_exp_yr"] = 6.0
    source = tmp_path / "holdout.csv"
    frame.to_csv(source, index=False)
    model = FixedModel([11.5, 13.25])

    generate_predictions(model, source, tmp_path / "out.csv")

    assert model.received_features["driver_exp_yr"].tolist() == [6.0, 7.0]
