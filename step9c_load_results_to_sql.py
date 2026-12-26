"""
STEP 9c - LOAD THE RESULTS INTO SQL
Reads the result file from S3, adds the main reasons (SHAP) and saves it in t_claim_ml_result.

Run:    python step9c_load_results_to_sql.py
"""
import io
import sqlite3

import boto3
import numpy as np
import pandas as pd
import xgboost as xgb

from config import DATABASE, OPEN_FILE, REGION, bucket_name
from features import build_features

RESULT_TABLE = "t_claim_ml_result"


def read_results(run_date):
    s3 = boto3.client("s3", region_name=REGION)
    result_key = f"results/{run_date}/repair_check.parquet"
    file_content = s3.get_object(Bucket=bucket_name(), Key=result_key)["Body"].read()
    return pd.read_parquet(io.BytesIO(file_content))


def add_reasons(result_df):
    """SHAP: how much each detail moves the expected cost up or down, in percent."""
    model = xgb.Booster()
    model.load_model("model/repair_cost_model.json")
    feature_df = build_features(result_df)
    shap_df = pd.DataFrame(model.predict(xgb.DMatrix(feature_df), pred_contribs=True)[:, :-1],
                           columns=feature_df.columns)

    # add up the columns that belong together, for example all makes
    group_df = pd.DataFrame({
        "make": shap_df.filter(like="make_").sum(axis=1),
        "damage level": shap_df.filter(like="damage_level_").sum(axis=1),
        "damaged parts": shap_df.filter(like="part_").sum(axis=1) + shap_df["number_of_parts"]
                         + shap_df.filter(like="damage_area_").sum(axis=1),
        "car age": shap_df["car_age"]})
    percent_df = (np.exp(group_df) - 1) * 100

    reasons = []
    for row in range(len(result_df)):
        if result_df["result"].iloc[row] == "CHECK":
            reasons.append("")
            continue
        values = {"make": result_df["make"].iloc[row], "damage level": result_df["damage_level"].iloc[row],
                  "damaged parts": result_df["number_of_parts"].iloc[row],
                  "car age": int(result_df["car_age"].iloc[row])}
        strongest = group_df.iloc[row].abs().nlargest(2).index
        reasons.append(", ".join(f"{name} {values[name]} ({percent_df[name].iloc[row]:+.0f}%)"
                                 for name in strongest))
    result_df["main_reasons"] = reasons
    return result_df


def save_results(result_df, run_date):
    result_df = result_df.copy()
    result_df["report_date"] = pd.to_datetime(result_df["report_date"]).dt.strftime("%Y-%m-%d")
    connection = sqlite3.connect(DATABASE)
    table_exists = connection.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?", (RESULT_TABLE,)).fetchone()[0]
    if table_exists:                        # running twice must not create duplicates
        connection.execute(f"DELETE FROM {RESULT_TABLE} WHERE run_date = ?", (run_date,))
    result_df.to_sql(RESULT_TABLE, connection, if_exists="append", index=False)
    rows = connection.execute(f"SELECT COUNT(*) FROM {RESULT_TABLE} WHERE run_date = ?", (run_date,)).fetchone()[0]
    connection.commit()
    connection.close()
    print(f"Saved in {RESULT_TABLE}: {rows:,} rows for {run_date}")


if __name__ == "__main__":
    run_date = pd.read_parquet(OPEN_FILE)["report_date"].max().strftime("%Y-%m-%d")
    result_df = add_reasons(read_results(run_date))
    save_results(result_df, run_date)

    print("\n" + result_df["result"].value_counts().to_string())
    print("\nTop 5 for the surveyor")
    columns = ["claim_number", "cover", "garage", "quoted_cost", "normal_low", "normal_high", "main_reasons"]
    print(result_df[columns].head(5).round(0).to_string(index=False))
