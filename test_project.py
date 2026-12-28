"""Small tests without AWS. Run: pytest"""
import sqlite3

import pandas as pd
import pytest
import xgboost as xgb

import monitoring_table
from config import IMAGE_URI
from data_drift import measure_drift
from features import build_features, find_unknown_values
from rules import check_rules
from step7_evaluate_model import add_result
from validation import check_columns, find_problems

REPAIR = {"make": "TOYOTA", "damage_area": "FRONT", "damage_level": "MINOR", "damaged_parts": "HEADLAMP",
          "car_age": 3, "number_of_parts": 1, "quoted_cost": 100.0, "cover": "OD", "sum_insured": 6000,
          "loss_country": "BAHRAIN", "gcc_extension": "N", "loss_cause": "HIT FIXED OBJECT",
          "riot_cover": "N", "windscreen_cover": "N"}


def change(**values):
    return pd.DataFrame([{**REPAIR, **values}])


def test_model_gets_32_columns():
    assert build_features(change()).shape == (1, 32)


def test_known_repair_has_no_message():
    assert find_unknown_values(change()).iloc[0] == ""


def test_unknown_make_part_and_missing_age_are_found():
    assert "make" in find_unknown_values(change(make="TESLA")).iloc[0]
    assert "part" in find_unknown_values(change(damaged_parts="DASHBOARD")).iloc[0]
    assert "missing" in find_unknown_values(change(car_age=None)).iloc[0]


def test_high_normal_low():
    for quotation, expected in {150: "HIGH", 100: "NORMAL", 50: "LOW"}.items():
        repair_df = change(quoted_cost=quotation, expected_cost=100.0)
        assert add_result(repair_df, {"low": 0.81, "high": 1.26})["result"].iloc[0] == expected


def test_rules():
    assert check_rules(REPAIR) == ""
    assert "GCC" in check_rules({**REPAIR, "loss_country": "SAUDI ARABIA"})
    assert "Survey" in check_rules({**REPAIR, "quoted_cost": 501})
    assert "riot" in check_rules({**REPAIR, "loss_cause": "RIOT OR MALICIOUS DAMAGE"})


FULL_REPAIR = {**REPAIR, "claim_id": "1", "claim_number": "T1", "policy_number": "P1", "garage": "GAR001",
               "report_date": pd.Timestamp("2025-01-05"), "deductible": 50}


def problem(**values):
    return find_problems(pd.DataFrame([{**FULL_REPAIR, **values}])).iloc[0]


def test_correct_repair_has_no_problem():
    assert problem() == ""


def test_impossible_values_are_found():
    assert "quoted_cost" in problem(quoted_cost=-50.0)
    assert "quoted_cost" in problem(quoted_cost=999999.0)
    assert "car_age" in problem(car_age=99)
    assert "cover" in problem(cover="XX")


def test_same_repair_twice_is_found():
    problems = find_problems(pd.DataFrame([FULL_REPAIR, FULL_REPAIR]))
    assert problems.str.contains("twice").all()


def test_missing_column_stops_the_file():
    with pytest.raises(ValueError):
        check_columns(pd.DataFrame([FULL_REPAIR]).drop(columns="make"))


def repairs_of_a_month(price=1.0, make="TOYOTA"):
    """1,000 repairs. The makes and the prices can be changed to imitate drift."""
    return pd.DataFrame({
        "make": [make] * 500 + ["KIA"] * 500, "damage_level": "MINOR", "damage_area": "FRONT",
        "number_of_parts": 1, "car_age": [number % 12 for number in range(1000)],
        "quoted_cost": [(50 + number) * price for number in range(1000)]})


def drift_status(now_df, column):
    return measure_drift(repairs_of_a_month(), now_df).set_index("column").loc[column, "status"]


def test_same_repairs_have_no_drift():
    assert (measure_drift(repairs_of_a_month(), repairs_of_a_month())["status"] == "OK").all()


def test_new_make_and_higher_prices_are_found():
    assert drift_status(repairs_of_a_month(make="TESLA"), "make") == "ALERT"
    assert drift_status(repairs_of_a_month(price=1.5), "quoted_cost") == "ALERT"


def test_same_night_is_saved_only_once(tmp_path, monkeypatch):
    database = str(tmp_path / "test.db")
    monkeypatch.setattr(monitoring_table, "DATABASE", database)
    check_df = pd.DataFrame([{"check_name": "test", "compare_with": 1, "current_value": 2, "status": "OK"}])
    for run_date in ["2025-01-01", "2025-01-01", "2025-01-02"]:
        monitoring_table.save_checks(check_df, run_date, "model-1", "step10")
    connection = sqlite3.connect(database)
    saved_df = pd.read_sql(f"SELECT * FROM {monitoring_table.MONITORING_TABLE}", connection)
    connection.close()
    assert len(saved_df) == 2


def test_xgboost_is_the_version_of_the_sagemaker_image():
    # another version once returned costs about 80 times too low, without any error
    assert IMAGE_URI.endswith("3.0-5")
    assert xgb.__version__ == "3.0.5"
