import pandas as pd
import pytest
import yaml

from src.bus_delay.retrain import (
    KEEP,
    PROMOTE,
    choose_champion,
    clean_recent,
    experience_in_months,
    split_check,
    update_model_findings,
)


def recent_frame(east_experience):
    rows = []
    for day, date in enumerate(pd.date_range("2026-06-01", periods=10)):
        for zone, experience in (("East", east_experience), ("North", 6.0), ("South", 4.0)):
            rows.append({
                "date": date.date().isoformat(), "route_km": 12.0, "stops": 20,
                "passengers": 30 + day, "hour": 8, "temp_c": 28.0,
                "driver_exp_yr": experience, "weather": " Rai. ",
                "depot_zone": zone, "delay_min": 10.0 + day,
            })
    return pd.DataFrame(rows)


def test_clean_recent_repairs_months_only_when_present():
    in_months = recent_frame(72.0)
    in_years = recent_frame(6.0)
    assert experience_in_months(in_months)
    assert not experience_in_months(in_years)
    assert clean_recent(in_months).query("depot_zone == 'East'")["driver_exp_yr"].eq(6.0).all()
    assert clean_recent(in_years).query("depot_zone == 'East'")["driver_exp_yr"].eq(6.0).all()
    assert clean_recent(in_years)["weather"].eq("rain").all()
    assert in_months["driver_exp_yr"].max() == 72.0


def test_split_check_is_time_ordered_without_overlap():
    frame = clean_recent(recent_frame(6.0)).sample(frac=1, random_state=233)
    fit_rows, check_rows, cutoff = split_check(frame, 0.3)
    assert len(fit_rows) + len(check_rows) == len(frame)
    assert fit_rows["date"].max() < cutoff <= check_rows["date"].min()
    assert len(check_rows) == 9


def test_choose_champion_requires_real_improvement():
    assert choose_champion(5.0, 3.0) == PROMOTE
    assert choose_champion(3.0, 3.0) == KEEP
    assert choose_champion(3.0, 3.5) == KEEP
    assert choose_champion(3.0, 2.9, min_improvement=0.2) == KEEP


def test_update_model_findings_touches_only_model_fields(tmp_path):
    report = tmp_path / "findings.yaml"
    report.write_text(yaml.safe_dump({
        "data_issues": {"unit_mixup": {"present": True}},
        "tracking": {"best_run_id": "run-1", "champion_version": 1},
        "monitoring": {"psi": {"stops": 6.6}, "mae_v1_on_check": None,
                       "mae_v2_on_check": None, "decision": None},
    }), encoding="utf-8")
    update_model_findings(report, 7.123456, 2.5, PROMOTE, 2)
    updated = yaml.safe_load(report.read_text(encoding="utf-8"))
    assert updated["data_issues"] == {"unit_mixup": {"present": True}}
    assert updated["tracking"] == {"best_run_id": "run-1", "champion_version": 2}
    assert updated["monitoring"]["psi"] == {"stops": 6.6}
    assert updated["monitoring"]["mae_v1_on_check"] == pytest.approx(7.1235)
    assert updated["monitoring"]["mae_v2_on_check"] == 2.5
    assert updated["monitoring"]["decision"] == PROMOTE
