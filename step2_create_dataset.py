"""
STEP 2 - CREATE THE DATASET
Joins the claim tables into one row per repair (one claim and one cover).

Run:    python step2_create_dataset.py
Input:  the six tables in data/motor_repair.db
Output: two new tables in the same database
        t_ml_paid_repair   (the real cost is known: for training and testing)
        t_ml_open_repair   (not paid yet: used later as new claims)
"""
import sqlite3

import pandas as pd

from config import DATABASE, OPEN_TABLE, PAID_TABLE

# One row per claim and cover, with the policy version active on the loss date
REPAIR_SQL = """
SELECT
    claim.CLM_CLAIM_ID              AS claim_id,
    claim.CLM_CLAIM_NUMBER          AS claim_number,
    claim.CLM_STATUS                AS claim_status,
    claim.CLM_LOSS_DATE             AS loss_date,
    claim.CLM_CLAIM_INTIMATION_DATE AS report_date,

    risk.CRK_COVER_CODE             AS cover,
    risk.CRK_VEHICLE_MAKE           AS make,
    risk.CRK_MODEL_YEAR             AS model_year,
    risk.CRK_DAMAGE_AREA            AS damage_area,
    risk.CRK_DAMAGE_LEVEL           AS damage_level,
    risk.CRK_DAMAGED_PARTS          AS damaged_parts,
    risk.CRK_LOSS_CAUSE             AS loss_cause,
    risk.CRK_LOSS_COUNTRY           AS loss_country,
    risk.CRK_DEDUCTIBLE             AS deductible,
    risk.CRK_QUOTED_PARTS_AMOUNT    AS quoted_parts,
    risk.CRK_QUOTED_LABOUR_HOURS    AS quoted_labour_hours,
    risk.CRK_QUOTED_LABOUR_AMOUNT   AS quoted_labour,

    policy.POL_POLICY_NUMBER        AS policy_number,
    policy.POD_SUM_INSURED_ASSURED  AS sum_insured,
    policy.POD_WINDSCREEN_COVER     AS windscreen_cover,
    policy.POD_RSMD_COVER           AS riot_cover,
    policy.POD_GCC_EXTENSION        AS gcc_extension

FROM t_claim AS claim
JOIN t_claim_risk AS risk
    ON risk.CRK_CLM_CLAIM_ID = claim.CLM_CLAIM_ID
JOIN t_policy_detail AS policy
    ON  policy.POL_POLICY_ID = claim.CLM_POL_POLICY_ID
    AND claim.CLM_LOSS_DATE BETWEEN policy.POD_EFFECTIVE_START_DATE
                                AND policy.POD_EFFECTIVE_END_DATE

WHERE claim.CLM_STATUS <> 'REJECTED'
  AND risk.CRK_COVER_CODE IN ('OD', 'TP', 'WS')
  AND risk.CRK_DAMAGE_LEVEL <> 'TOTAL LOSS'
"""

# real cost = parts and labour paid for this claim and cover
PAYMENT_SQL = """
SELECT
    CPT_CLM_CLAIM_ID        AS claim_id,
    CPT_IMPACTED_COVER_CODE AS cover,
    SUM(CPT_PAYMENT_AMOUNT) AS claims_paid_amt,
    MAX(CPT_APPROVED_DATE)  AS payment_date
FROM t_claim_payment
WHERE CPT_PAYMENT_PURPOSE IN ('PARTS', 'LABOUR')
  AND CPT_PAYMENT_IN_OUT_INDICATOR = 'OUT'
GROUP BY CPT_CLM_CLAIM_ID, CPT_IMPACTED_COVER_CODE
"""

GARAGE_SQL = """
SELECT CPY_CLM_CLAIM_ID AS claim_id, CPY_PTY_PARTY_CODE AS garage
FROM t_stake
WHERE CPY_SHR_STAKE_HOLDER_FN_CODE = 'GARAGE'
"""

SURVEY_SQL = """
SELECT DISTINCT RSH_CLM_CLAIM_ID AS claim_id, 'Y' AS surveyed
FROM t_claim_reserve
WHERE RSH_REASON = 'SURV'
"""


def read_tables():
    connection = sqlite3.connect(DATABASE)
    repair_df = pd.read_sql(REPAIR_SQL, connection)
    payment_df = pd.read_sql(PAYMENT_SQL, connection)
    garage_df = pd.read_sql(GARAGE_SQL, connection)
    survey_df = pd.read_sql(SURVEY_SQL, connection)
    connection.close()
    return repair_df, payment_df, garage_df, survey_df


def join_tables(repair_df, payment_df, garage_df, survey_df):
    # validate stops the script if a join would create extra rows
    dataset_df = repair_df.merge(payment_df, on=["claim_id", "cover"], how="left", validate="one_to_one")
    dataset_df = dataset_df.merge(garage_df, on="claim_id", how="left", validate="many_to_one")
    dataset_df = dataset_df.merge(survey_df, on="claim_id", how="left", validate="many_to_one")
    dataset_df["surveyed"] = dataset_df["surveyed"].fillna("N")
    return dataset_df


def add_columns(dataset_df):
    for column in ["loss_date", "report_date", "payment_date"]:
        dataset_df[column] = pd.to_datetime(dataset_df[column])
    dataset_df["car_age"] = (dataset_df["loss_date"].dt.year - dataset_df["model_year"]).clip(lower=0)
    dataset_df["number_of_parts"] = dataset_df["damaged_parts"].str.split(", ").str.len()
    dataset_df["quoted_cost"] = dataset_df["quoted_parts"] + dataset_df["quoted_labour"]
    return dataset_df


def check_dataset(paid_df, open_df):
    both_df = pd.concat([paid_df, open_df])
    checks = {
        "One row per claim and cover": not both_df.duplicated(["claim_id", "cover"]).any(),
        "Every paid repair has a real cost": (paid_df["claims_paid_amt"] > 0).all(),
        "Every paid repair has a quotation": paid_df["quoted_cost"].notna().all(),
        "Every repair has a garage": both_df["garage"].notna().all(),
        "Open repairs have no real cost": open_df["claims_paid_amt"].isna().all(),
        "No own damage on third party policies":
            not ((both_df["sum_insured"] == 0) & (both_df["cover"] != "TP")).any()}
    print("\nCHECKS")
    for name, result in checks.items():
        print(f"  {'OK  ' if result else 'FAIL'}  {name}")
    if not all(checks.values()):
        raise SystemExit("Stopped: a check failed, tables were not saved.")


def save_table(table_df, table_name):
    table_df = table_df.copy()
    for column in ["loss_date", "report_date", "payment_date"]:
        table_df[column] = table_df[column].dt.strftime("%Y-%m-%d")
    connection = sqlite3.connect(DATABASE)
    table_df.to_sql(table_name, connection, if_exists="replace", index=False)
    connection.close()


if __name__ == "__main__":
    repair_df, payment_df, garage_df, survey_df = read_tables()
    dataset_df = join_tables(repair_df, payment_df, garage_df, survey_df)
    dataset_df = add_columns(dataset_df)

    paid_df = dataset_df[dataset_df["claim_status"] == "CLOSED"]
    # a repair without a quotation cannot be checked yet
    open_df = dataset_df[(dataset_df["claim_status"] == "OPEN") & dataset_df["quoted_cost"].notna()]

    check_dataset(paid_df, open_df)
    save_table(paid_df, PAID_TABLE)
    save_table(open_df, OPEN_TABLE)

    print("\nRESULT")
    print(f"  Paid repairs     {len(paid_df):,}  -> {PAID_TABLE}")
    print(f"  Open repairs     {len(open_df):,}   -> {OPEN_TABLE}")
    print(f"  Paid + surveyed  {(paid_df['surveyed'] == 'Y').sum():,}")
    print("\nAverage paid repair in BHD, by cover")
    print(paid_df.groupby("cover")[["quoted_cost", "claims_paid_amt"]].mean().round(1).to_string())
