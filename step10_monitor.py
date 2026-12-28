"""
STEP 10 - MONITOR THE NIGHTLY RESULTS
1. Results: compared with the validation period, because the model did not learn from it
2. Data drift: compared with the training data. Is the model still made for today's repairs?
ALERT means: a person must look. The checks are saved in t_ml_monitoring.

Run:    python step10_monitor.py
"""
import json
import sqlite3

import pandas as pd
import xgboost as xgb

from config import DATABASE
from data_drift import ALERT_LIMIT, measure_drift
from monitoring_table import save_checks
from step7_evaluate_model import MODEL_FILE, RANGE_FILE, add_expected_cost, add_result

MIN_REPAIRS = 200               # fewer repairs change too much by luck

# 1. Normal situation = validation period
model = xgb.Booster()
model.load_model(MODEL_FILE)
with open(RANGE_FILE) as file:
    normal_range = json.load(file)
before_df = add_result(add_expected_cost(pd.read_parquet("data/split/validation.parquet"), model), normal_range)

# 2. Newest nightly results
connection = sqlite3.connect(DATABASE)
now_df = pd.read_sql("""SELECT * FROM t_claim_ml_result
                        WHERE run_date = (SELECT MAX(run_date) FROM t_claim_ml_result)""", connection)
paid_df = pd.read_sql("""SELECT result.expected_cost, SUM(payment.CPT_PAYMENT_AMOUNT) AS claims_paid_amt
                         FROM t_claim_ml_result AS result
                         JOIN t_claim_payment AS payment
                           ON payment.CPT_CLM_CLAIM_ID = result.claim_id
                          AND payment.CPT_IMPACTED_COVER_CODE = result.cover
                         WHERE payment.CPT_PAYMENT_PURPOSE IN ('PARTS', 'LABOUR')
                           AND result.expected_cost IS NOT NULL
                         GROUP BY result.run_date, result.claim_id, result.cover""", connection)
connection.close()

rows = []


def add_check(name, before, now, is_ok):
    rows.append({"check": name, "before": before, "now": now, "status": "OK" if is_ok else "ALERT"})


# 3. Are there too many or too few HIGH flags?
high_before = (before_df["result"] == "HIGH").mean() * 100
high_now = (now_df["result"] == "HIGH").mean() * 100
add_check("HIGH flags in %", round(high_before, 1), round(high_now, 1), 0.5 * high_before <= high_now <= 1.5 * high_before)

# 4. Have prices moved? Usual quotation compared with the expected cost
price_before = (before_df["quoted_cost"] / before_df["expected_cost"]).median()
price_now = (now_df["quoted_cost"] / now_df["expected_cost"]).median()
add_check("Quotation / expected cost", round(price_before, 2), round(price_now, 2), abs(price_now - price_before) <= 0.05)

# 5. New makes or parts the model doesn't know
unknown = (now_df["result"] == "CHECK").mean() * 100
add_check("Unknown make or part in %", 0.0, round(unknown, 1), unknown <= 2)

# 6. The real error, as soon as enough repairs are paid
if len(paid_df) >= MIN_REPAIRS:
    error = ((paid_df["expected_cost"] - paid_df["claims_paid_amt"]).abs() / paid_df["claims_paid_amt"]).mean() * 100
    add_check("Error in % (paid repairs)", 8.7, round(error, 1), error < 12)

# 7. Data drift: is the training data still like today's repairs?
drift_df = measure_drift(pd.read_parquet("data/split/train.parquet"), now_df)

run_date = now_df["run_date"].iloc[0]
check_df = pd.DataFrame(rows)
print(f"Run date {run_date}, {len(now_df):,} repairs\n")
print("1. RESULTS, compared with the validation period")
print(check_df.to_string(index=False))
print("\n2. DATA DRIFT, compared with the training data (PSI: below 0.10 OK, above 0.25 ALERT)")
print(drift_df.to_string(index=False))
if len(now_df) < MIN_REPAIRS:
    print(f"\nFewer than {MIN_REPAIRS} repairs: use several nights together before you decide.")
if len(paid_df) < MIN_REPAIRS:
    print(f"\nReal error: not enough paid repairs yet ({len(paid_df)}). Look again when they are paid.")

# 8. Keep the checks, so that a slow change over many nights can be seen
check_df = check_df.rename(columns={"check": "check_name", "before": "compare_with", "now": "current_value"})
drift_df = drift_df.assign(check_name="Drift " + drift_df["column"], compare_with=ALERT_LIMIT, current_value=drift_df["psi"])
save_checks(pd.concat([check_df, drift_df]), run_date, now_df["model_id"].iloc[0], "step10")
