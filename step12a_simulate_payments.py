"""
STEP 12a - MAKE UP THE PAYMENTS OF THE NEXT WEEKS
In a real company the payments come from the claims system.

A person checks:  every HIGH flag, every quotation above BHD 500, and 10% of the rest by chance.
Checked repair:     paid close to the true cost.
Not checked repair: paid as the garage quoted.

Output: table t_claim_payment_new
"""
import random
import sqlite3

import pandas as pd

from config import DATABASE

random.seed(7)                              # same payments every time

# 1. Read the newest model results
connection = sqlite3.connect(DATABASE)
model_result_df = pd.read_sql("""
    SELECT claim_id, cover, quoted_cost, result
    FROM t_claim_ml_result
    WHERE run_date = (SELECT MAX(run_date) FROM t_claim_ml_result)""", connection)

# 2. Add the true repair cost from the answer file
true_cost_df = pd.read_csv("data/quotation_answers.csv", dtype={"CRK_CLM_CLAIM_ID": str})
true_cost_df = true_cost_df.rename(columns={
    "CRK_CLM_CLAIM_ID": "claim_id", "CRK_COVER_CODE": "cover", "fair_cost": "true_cost"})
repair_df = model_result_df.merge(true_cost_df[["claim_id", "cover", "true_cost"]], on=["claim_id", "cover"])

# 3. Decide for each repair: does a person check it, and what is paid?
payment_rows = []
for repair in repair_df.itertuples():
    if repair.result == "HIGH":
        check_reason = "HIGH FLAG"
    elif repair.quoted_cost > 500:
        check_reason = "ABOVE BHD 500"
    elif random.random() < 0.10:
        check_reason = "RANDOM 10%"
    else:
        check_reason = "NOT CHECKED"

    if check_reason == "NOT CHECKED":
        paid_amount = repair.quoted_cost                                # paid as the garage quoted
    else:
        paid_amount = repair.true_cost * random.uniform(0.97, 1.05)     # corrected by the surveyor

    payment_rows.append({
        "claim_id": repair.claim_id,
        "cover": repair.cover,
        "check_reason": check_reason,
        "claims_paid_amt": round(paid_amount, 3)})

# 4. Save
payment_df = pd.DataFrame(payment_rows)
payment_df.to_sql("t_claim_payment_new", connection, if_exists="replace", index=False)
connection.close()

print(f"Saved in t_claim_payment_new: {len(payment_df):,} payments\n")
print(payment_df["check_reason"].value_counts().to_string())