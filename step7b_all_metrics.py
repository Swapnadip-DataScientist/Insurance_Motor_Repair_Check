"""
STEP 7b - ALL METRICS
Uses the saved model on the surveyed test repairs. Nothing is trained or changed.

Run:    python step7b_all_metrics.py
"""
import json

import pandas as pd
import xgboost as xgb
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_absolute_percentage_error, mean_squared_error, precision_score,
                             r2_score, recall_score)

from step7_evaluate_model import MODEL_FILE, RANGE_FILE, add_expected_cost, add_result

model = xgb.Booster()
model.load_model(MODEL_FILE)
with open(RANGE_FILE) as file:
    normal_range = json.load(file)

test_df = pd.read_parquet("data/split/test.parquet")
test_df = test_df[test_df["surveyed"] == "Y"]
test_df = add_result(add_expected_cost(test_df, model), normal_range)

# simple guess, for comparison: average cost for the same make and damage level
train_df = pd.read_parquet("data/split/train.parquet")
average_df = train_df.groupby(["make", "damage_level"], as_index=False)["claims_paid_amt"].mean()
simple_guess = test_df[["make", "damage_level"]].merge(
    average_df, on=["make", "damage_level"], how="left")["claims_paid_amt"].to_numpy()

# 1. The amount: how close is the expected cost to the paid cost?
paid = test_df["claims_paid_amt"].to_numpy()
rows = []
for name, predicted in {"XGBoost": test_df["expected_cost"].to_numpy(), "Simple average": simple_guess}.items():
    mse = mean_squared_error(paid, predicted)
    rows.append({"method": name,
                 "MAE": round(mean_absolute_error(paid, predicted), 1),
                 "MSE": round(mse),
                 "RMSE": round(mse ** 0.5, 1),
                 "MAPE_%": round(mean_absolute_percentage_error(paid, predicted) * 100, 1),
                 "R2": round(r2_score(paid, predicted), 3)})
print(f"1. AMOUNT ({len(test_df)} surveyed test repairs, average paid BHD {paid.mean():.0f})")
print(pd.DataFrame(rows).to_string(index=False))

# 2. The flag: is HIGH right?
really_high = test_df["quoted_cost"] > 1.2 * test_df["claims_paid_amt"]
flagged = test_df["result"] == "HIGH"
true_negative, false_positive, false_negative, true_positive = confusion_matrix(really_high, flagged).ravel()
print("\n2. HIGH FLAG")
print(f"  Right flags (TP)       {true_positive}")
print(f"  Wrong flags (FP)       {false_positive}")
print(f"  Missed (FN)            {false_negative}")
print(f"  Right, not flagged (TN) {true_negative}")
print(f"  Precision  {precision_score(really_high, flagged):.1%}")
print(f"  Recall     {recall_score(really_high, flagged):.1%}")
print(f"  F1 score   {f1_score(really_high, flagged):.1%}")
print(f"  Accuracy   {accuracy_score(really_high, flagged):.1%}")
print(f"  Accuracy if nothing is ever flagged   {1 - really_high.mean():.1%}")
