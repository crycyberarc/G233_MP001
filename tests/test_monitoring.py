"""Unit tests for Stage 4 monitoring (PSI and Group-wise MAE).

Group G233 - MP001 City Bus Delay (Lucknow)
Author: Shailja Srivastav (S24CSEU1527)
"""

import numpy as np
import pandas as pd
import pytest
import yaml

from src.bus_delay.data import FEATURES
from src.bus_delay.monitoring import (
    calculate_group_mae,
    calculate_psi,
    update_monitoring_findings,
)


def test_psi_identical_distributions_is_zero():
    """Identical reference and comparison samples must produce PSI close to 0."""
    rng = np.random.default_rng(233)
    sample = rng.normal(loc=25.0, scale=5.0, size=500)
    score = calculate_psi(sample, sample)
    assert score == pytest.approx(0.0, abs=1e-3)


def test_psi_detects_significant_drift():
    """A clear distribution shift must yield a PSI well above the 0.25 threshold."""
    ref = np.linspace(5, 40, 500)
    shifted = np.linspace(25, 60, 500)  # similar to stops shift
    score = calculate_psi(ref, shifted)
    assert score > 0.25


def test_psi_empty_inputs_raises_value_error():
    """Empty reference or current samples must be rejected."""
    with pytest.raises(ValueError, match="must contain data"):
        calculate_psi([], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="must contain data"):
        calculate_psi([1.0, 2.0, 3.0], [])


def test_calculate_group_mae_computes_correct_values_and_worst_group():
    """Group-wise MAE must correctly calculate mean absolute error per depot zone."""
    class MockModel:
        def predict(self, frame):
            # Predicted values to induce specific errors
            # North target 20 -> pred 18 (error 2)
            # South target 30 -> pred 15 (error 15)
            # East target 25 -> pred 22 (error 3)
            preds = {"North": 18.0, "South": 15.0, "East": 22.0}
            return [preds[zone] for zone in frame["depot_zone"]]

    rows = []
    zones = ["North", "South", "East"]
    targets = {"North": 20.0, "South": 30.0, "East": 25.0}

    for zone in zones:
        for _ in range(5):
            rows.append({
                "route_km": 10.0,
                "stops": 20,
                "passengers": 30,
                "hour": 8,
                "temp_c": 25.0,
                "driver_exp_yr": 5.0,
                "weather": "clear",
                "depot_zone": zone,
                "delay_min": targets[zone],
            })

    frame = pd.DataFrame(rows)
    group_mae, worst = calculate_group_mae(MockModel(), frame)

    assert group_mae["North"] == pytest.approx(2.0, abs=1e-4)
    assert group_mae["South"] == pytest.approx(15.0, abs=1e-4)
    assert group_mae["East"] == pytest.approx(3.0, abs=1e-4)
    assert worst == "South"


def test_update_monitoring_findings_preserves_other_keys(tmp_path):
    """Updating monitoring fields must leave data_issues and tracking untouched."""
    report_file = tmp_path / "findings.yaml"
    initial_content = {
        "group_id": "G233",
        "problem_id": "MP001",
        "data_issues": {"unit_mixup": {"present": True}},
        "tracking": {"best_run_id": "run-123"},
        "monitoring": {
            "psi": None,
            "most_drifted_feature": None,
            "mae_by_group": None,
            "worst_served_group": None,
            "mae_v1_on_check": None,
            "mae_v2_on_check": None,
            "decision": None,
        },
    }
    report_file.write_text(yaml.safe_dump(initial_content), encoding="utf-8")

    psi_sample = {"stops": 6.6195}
    group_sample = {"North": 3.2611, "South": 15.8296, "East": 3.6237}

    update_monitoring_findings(
        report_file,
        psi_results=psi_sample,
        most_drifted="stops",
        group_mae=group_sample,
        worst_group="South",
    )

    updated = yaml.safe_load(report_file.read_text(encoding="utf-8"))
    assert updated["data_issues"] == {"unit_mixup": {"present": True}}
    assert updated["tracking"] == {"best_run_id": "run-123"}
    assert updated["monitoring"]["psi"] == psi_sample
    assert updated["monitoring"]["most_drifted_feature"] == "stops"
    assert updated["monitoring"]["mae_by_group"] == group_sample
    assert updated["monitoring"]["worst_served_group"] == "South"
    assert updated["monitoring"]["mae_v1_on_check"] is None
    assert updated["monitoring"]["mae_v2_on_check"] is None
    assert updated["monitoring"]["decision"] is None
