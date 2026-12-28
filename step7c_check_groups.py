"""
STEP 7c - RESULTS FOR DIFFERENT GROUPS
Is the model also good for repairs without a survey, for each car class and each amount?

Here the truth comes from data/quotation_answers.csv, which exists only because the data is synthetic.
It was written in step 1, before any model existed. It is used only for checking, never for training.

Run:    python step7c_check_groups.py
"""
import json

import pandas as pd
import xgboost as xgb

from step7_evaluate_model import MODEL_FILE, RANGE_FILE, add_expected_cost, add_result

LUXURY = ["LEXUS", "BMW", "MERCEDES"]

model = xgb.Booster()
model.load_model(MODEL_FILE)
with open(RANGE_FILE) as file:
    normal_range = json.load(file)

test_df = add_result(add_expected_cost(pd.read_parquet("data/split/test.parquet"), model), normal_range)
answer_df = pd.read_csv("data/quotation_answers.csv", dtype={"CRK_CLM_CLAIM_ID": str})
answer_df = answer_df.rename(columns={"CRK_CLM_CLAIM_ID": "claim_id", "CRK_COVER_CODE": "cover"})
test_df = test_df.merge(answer_df, on=["claim_id", "cover"], validate="one_to_one")

test_df["error"] = (test_df["expected_cost"] - test_df["fair_cost"]).abs() / test_df["fair_cost"] * 100
flagged = test_df["result"] == "HIGH"
overpriced = test_df["quotation_type"] == "HIGH"

groups = {
    "All test repairs": test_df["cover"].notna(),
    "Surveyed claims": test_df["surveyed"] == "Y",
    "Claims without a survey": test_df["surveyed"] == "N",
    "Luxury cars": test_df["make"].isin(LUXURY),
    "Other cars": ~test_df["make"].isin(LUXURY),
    "Quoted up to BHD 100": test_df["quoted_cost"] <= 100,
    "Quoted BHD 100 to 500": test_df["quoted_cost"].between(100, 500, inclusive="right"),
    "Quoted above BHD 500": test_df["quoted_cost"] > 500}

print("| Group | Repairs | Error in % | Precision | Recall |")
print("|---|---|---|---|---|")
for name, rows in groups.items():
    right = (flagged & overpriced & rows).sum()
    print(f"| {name} | {rows.sum():,} | {test_df.loc[rows, 'error'].mean():.1f} "
          f"| {right / (flagged & rows).sum():.0%} ({right} of {(flagged & rows).sum()}) "
          f"| {right / (overpriced & rows).sum():.0%} ({right} of {(overpriced & rows).sum()}) |")
