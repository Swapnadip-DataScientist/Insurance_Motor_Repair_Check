"""
STEP 12b - MODEL PERFORMANCE IN PRODUCTION
Compares last month's answers of the model with what was really paid.
Only repairs checked by a person count, because the others were paid as quoted.
"""
import sqlite3

import pandas as pd

from config import DATABASE
from monitoring_table import save_checks

MAX_ERROR = 12
MIN_PRECISION = 80

connection = sqlite3.connect(DATABASE)
repair_df = pd.read_sql("""
    SELECT result.*, payment.claims_paid_amt, payment.check_reason
    FROM t_claim_ml_result AS result
    JOIN t_claim_payment_new AS payment
      ON payment.claim_id = result.claim_id AND payment.cover = result.cover
    WHERE result.run_date = (SELECT MAX(run_date) FROM t_claim_ml_result)""", connection)
connection.close()

checked_df = repair_df[(repair_df["check_reason"] != "NOT CHECKED") & (repair_df["result"] != "CHECK")].copy()
paid = checked_df["claims_paid_amt"]
checked_df["error"] = (checked_df["expected_cost"] - paid).abs() / paid * 100
checked_df["really_high"] = checked_df["quoted_cost"] > 1.2 * paid

# 1. Is the expected cost still right?
error = checked_df["error"].mean()

# 2. Are the HIGH flags right?
high_df = checked_df[checked_df["result"] == "HIGH"]
right_df = high_df[high_df["really_high"]]
precision = len(right_df) / len(high_df) * 100

# 3. What do we miss? Only the random sample can tell
sample_df = checked_df[checked_df["check_reason"] == "RANDOM 10%"]
missed = sample_df["really_high"].sum()

# 4. Money: quoted minus paid, for the flags that were right
saved = (right_df["quoted_cost"] - right_df["claims_paid_amt"]).sum()

error_status = "OK" if error < MAX_ERROR else "ALERT"
precision_status = "OK" if precision >= MIN_PRECISION else "ALERT"
print(f"Repairs {len(repair_df):,}, checked by a person {len(checked_df):,}\n")
print(f"1. Error in %            {error:5.1f}    limit {MAX_ERROR}    {error_status}")
print(f"2. Precision of HIGH     {precision:5.1f}    limit {MIN_PRECISION}    {precision_status}"
      f"    ({len(right_df)} of {len(high_df)})")
print(f"3. Missed in the sample  {missed} of {len(sample_df)} random repairs were too high but not flagged")
print(f"4. Price reduced by      BHD {saved:,.0f} on {len(right_df)} repairs")

# 5. Keep the result, so that a slow change over the months can be seen
check_df = pd.DataFrame([
    {"check_name": "Real error in %", "compare_with": MAX_ERROR, "current_value": round(error, 1), "status": error_status},
    {"check_name": "Real precision of HIGH in %", "compare_with": MIN_PRECISION, "current_value": round(precision, 1),
     "status": precision_status},
    {"check_name": "Missed in the random sample in %", "compare_with": None,
     "current_value": round(missed / len(sample_df) * 100, 1), "status": "INFO"}])
save_checks(check_df, repair_df["run_date"].iloc[0], repair_df["model_id"].iloc[0], "step12b")
