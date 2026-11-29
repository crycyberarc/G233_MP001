"""Monitoring module for drift detection and group-wise performance (Stage 4).

Group G233 - MP001 City Bus Delay (Lucknow)
Author: Shailja Srivastav (S24CSEU1527)
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import yaml

from .data import (
    FEATURES,
    NUMERIC,
    TARGET,
    clean_train,
    load_config,
)


def calculate_psi(reference, current, buckets=10):
    """Calculate Population Stability Index between reference and current samples
    using the exact 10-quantile (decile) method from course Practical P13.
    """
    ref_clean = pd.Series(reference).dropna().to_numpy()
    cur_clean = pd.Series(current).dropna().to_numpy()

    if len(ref_clean) == 0 or len(cur_clean) == 0:
        raise ValueError("Reference and current samples must contain data.")

    # 10 buckets -> 11 percentile cutoffs: 0%, 10%, ..., 100%
    percentiles = np.linspace(0, 100, buckets + 1)
    edges = np.percentile(ref_clean, percentiles)

    # In discrete columns, duplicate percentiles can occur.
    # Ensure monotonic bin edges for histogram binning:
    edges = np.unique(edges)
    if len(edges) < 2:
        return 0.0

    # Extend outer boundaries to cover all possible incoming values
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_share = np.histogram(ref_clean, bins=edges)[0] / len(ref_clean)
    cur_share = np.histogram(cur_clean, bins=edges)[0] / len(cur_clean)

    # Tiny floor (1e-6 as in P13) to prevent division by zero or log(0)
    ref_share = np.clip(ref_share, 1e-6, None)
    cur_share = np.clip(cur_share, 1e-6, None)

    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def calculate_group_mae(model, later_df):
    """Evaluate the v1 model on later.csv and compute MAE grouped by depot_zone.
    
    Returns:
        tuple: (mae_by_group_dict, worst_served_group_name)
    """
    features = later_df.loc[:, FEATURES].copy()
    predictions = np.asarray(model.predict(features), dtype=float).reshape(-1)

    results = later_df.copy()
    results["prediction"] = predictions
    results["abs_error"] = np.abs(results[TARGET] - results["prediction"])

    # Calculate MAE per depot_zone
    mae_series = results.groupby("depot_zone")["abs_error"].mean()
    mae_by_group = {str(zone): float(round(val, 4)) for zone, val in mae_series.items()}
    worst_served = max(mae_by_group, key=mae_by_group.get)

    return mae_by_group, worst_served


def update_monitoring_findings(findings_path, psi_results, most_drifted, group_mae, worst_group):
    """Update only Shailja's assigned Stage 4 monitoring fields in findings.yaml."""
    report_file = Path(findings_path)
    data = yaml.safe_load(report_file.read_text(encoding="utf-8"))

    if "monitoring" not in data:
        data["monitoring"] = {}

    data["monitoring"]["psi"] = psi_results
    data["monitoring"]["most_drifted_feature"] = most_drifted
    data["monitoring"]["mae_by_group"] = group_mae
    data["monitoring"]["worst_served_group"] = worst_group

    report_file.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def run_monitoring(config_path="params.yaml"):
    """Execute Stage 4 drift monitoring and group fairness auditing."""
    config = load_config(config_path)
    paths = config["data"]
    model_path = config["training"]["export"]

    train_raw = pd.read_csv(paths["train"])
    train_clean = clean_train(train_raw)
    later_df = pd.read_csv(paths["later"])

    # 1. Calculate PSI for all 6 numeric features
    psi_results = {}
    for col in NUMERIC:
        val = calculate_psi(train_clean[col], later_df[col], buckets=10)
        psi_results[col] = float(round(val, 4))
        print(f"PSI [{col}]: {psi_results[col]:.4f}")

    most_drifted = max(psi_results, key=psi_results.get)
    print(f"\nMost drifted feature: {most_drifted} (PSI = {psi_results[most_drifted]:.4f})")

    # 2. Group-wise MAE on later.csv using v1 champion
    model = joblib.load(model_path)
    group_mae, worst_group = calculate_group_mae(model, later_df)

    print("\nGroup-wise MAE on later.csv:")
    for zone, err in group_mae.items():
        print(f"  {zone}: {err:.4f} minutes")
    print(f"Worst-served group: {worst_group}")

    # 3. Update findings.yaml
    update_monitoring_findings(
        paths["findings"],
        psi_results,
        most_drifted,
        group_mae,
        worst_group,
    )
    print(f"\nSuccessfully updated monitoring section in {paths['findings']}.")
    return psi_results, most_drifted, group_mae, worst_group


if __name__ == "__main__":
    run_monitoring()
