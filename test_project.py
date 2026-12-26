"""Small tests without AWS. Run: pytest"""
import pandas as pd

from features import build_features, find_unknown_values
from rules import check_rules
from step7_evaluate_model import add_result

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
