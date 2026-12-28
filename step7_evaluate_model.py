"""
STEP 7 - FINAL CHECK
1. Sets the normal range on the validation part
2. Marks each quotation HIGH, NORMAL or LOW
3. Opens the test part once and compares the result with the pass marks

Run:    python step7_evaluate_model.py
Output: model/normal_range.json   (used later by Lambda)
        model/test_score.json     (used by step 8 to register the model)
        data/test_result.csv      (one row per test repair)
        MLflow: the test result is added to the run of step 6
"""
import json
import os

import numpy as np
import pandas as pd
import xgboost as xgb

from config import RUN_ID_FILE
from features import build_features

MODEL_FILE = "model/repair_cost_model.json"
RANGE_FILE = "model/normal_range.json"
SCORE_FILE = "model/test_score.json"

# pass marks, fixed before the test part was opened
MAX_ERROR_PERCENT = 12
MIN_PRECISION = 80
MIN_RECALL = 80


def add_expected_cost(repair_df, model):
    repair_df = repair_df.copy()
    repair_df["expected_cost"] = np.exp(model.predict(xgb.DMatrix(build_features(repair_df))))
    return repair_df


def find_normal_range(validation_df):
    """95% of the surveyed repairs were paid between low and high times the expected cost."""
    surveyed_df = validation_df[validation_df["surveyed"] == "Y"]
    ratio = surveyed_df["claims_paid_amt"] / surveyed_df["expected_cost"]
    return {"low": round(ratio.quantile(0.025), 2), "high": round(ratio.quantile(0.975), 2)}


def add_result(repair_df, normal_range):
    repair_df = repair_df.copy()
    repair_df["normal_low"] = repair_df["expected_cost"] * normal_range["low"]
    repair_df["normal_high"] = repair_df["expected_cost"] * normal_range["high"]
    repair_df["result"] = "NORMAL"
    repair_df.loc[repair_df["quoted_cost"] > repair_df["normal_high"], "result"] = "HIGH"
    repair_df.loc[repair_df["quoted_cost"] < repair_df["normal_low"], "result"] = "LOW"
    return repair_df


def measure(repair_df):
    """Surveyed repairs only, because there the surveyor checked the price."""
    surveyed_df = repair_df[repair_df["surveyed"] == "Y"]
    paid = surveyed_df["claims_paid_amt"]
    error_percent = ((surveyed_df["expected_cost"] - paid).abs() / paid).mean() * 100

    flagged = surveyed_df["result"] == "HIGH"
    really_high = surveyed_df["quoted_cost"] > 1.2 * paid       # quoted more than 20% too high
    found = (flagged & really_high).sum()
    return {"repairs": len(surveyed_df),
            "error_percent": round(error_percent, 1),
            "really_high": int(really_high.sum()),
            "flagged_high": int(flagged.sum()),
            "flagged_and_really_high": int(found),
            "precision": round(found / flagged.sum() * 100, 1),
            "recall": round(found / really_high.sum() * 100, 1)}


if __name__ == "__main__":
    model = xgb.Booster()
    model.load_model(MODEL_FILE)

    # 1. Normal range from the validation part
    validation_df = add_expected_cost(pd.read_parquet("data/split/validation.parquet"), model)
    normal_range = find_normal_range(validation_df)
    with open(RANGE_FILE, "w") as file:
        json.dump(normal_range, file)
    print(f"Normal range: {normal_range['low']} to {normal_range['high']} times the expected cost")

    # 2. Final check on the test part
    test_df = add_expected_cost(pd.read_parquet("data/split/test.parquet"), model)
    test_df = add_result(test_df, normal_range)
    score = measure(test_df)

    print("\nTEST RESULT (surveyed repairs, October to December 2024)")
    for name, value in score.items():
        print(f"  {name:<25}{value:>8,}")

    passed = (score["error_percent"] < MAX_ERROR_PERCENT
              and score["precision"] >= MIN_PRECISION and score["recall"] >= MIN_RECALL)
    decision = "PASS" if passed else "FAIL"
    print("\nFINAL:", decision)
    with open(SCORE_FILE, "w") as file:
        json.dump({name: float(value) for name, value in score.items()} | {"decision": decision}, file)

    print("\nAll test repairs, by result")
    print(test_df["result"].value_counts().to_string())

    columns = ["claim_number", "cover", "make", "damage_level", "surveyed", "quoted_cost", "expected_cost",
               "normal_low", "normal_high", "claims_paid_amt", "result"]
    test_df[columns].round(1).to_csv("data/test_result.csv", index=False)
    print("\nSaved data/test_result.csv")

    # add the test result to the MLflow run that made this model
    if os.path.exists(RUN_ID_FILE):
        from mlflow_log import add_to_run       # needed only when this step runs
        with open(RUN_ID_FILE) as file:
            run_id = file.read().strip()
        add_to_run(run_id, files=[RANGE_FILE, SCORE_FILE],
                   scores={f"test_{name}": value for name, value in score.items()}
                          | {"normal_range_low": normal_range["low"], "normal_range_high": normal_range["high"]},
                   tags={"decision": decision})
        print("MLflow: test result added to run", run_id)
    else:
        print("MLflow: nothing saved, because step 6 has not created a run yet")
