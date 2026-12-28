"""
STEP 9c - LOAD THE RESULTS INTO SQL
Reads the newest result file from S3 and adds the main reasons (SHAP),
always with the same model that made the prediction. Saves it in two tables:
    t_claim_ml_result          newest batch of each night, for the surveyor
    t_claim_ml_result_history  every batch ever loaded, for audits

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
HISTORY_TABLE = "t_claim_ml_result_history"


def read_results(run_date):
    s3 = boto3.client("s3", region_name=REGION)
    files = s3.list_objects_v2(Bucket=bucket_name(), Prefix=f"results/{run_date}/").get("Contents", [])
    files = [file for file in files if file["Key"].count("/") == 3]     # results/<date>/<batch id>/<file>
    if not files:
        raise SystemExit("No result found. Run step9b_run_batch.py first.")
    newest = max(files, key=lambda file: file["LastModified"])["Key"]
    print("Reading", newest)
    return pd.read_parquet(io.BytesIO(s3.get_object(Bucket=bucket_name(), Key=newest)["Body"].read()))


def load_model(model_id):
    """The model that made this prediction, not the newest one on the laptop."""
    file_name = "model/shap_model.json"
    boto3.client("s3", region_name=REGION).download_file(
        bucket_name(), f"models/{model_id}/repair_cost_model.json", file_name)
    model = xgb.Booster()
    model.load_model(file_name)
    return model


def add_reasons(result_df, model):
    """SHAP: how much each detail moves the expected cost up or down, in percent."""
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


def replace_rows(connection, table_name, new_df, column):
    """Remove the old rows with the same date or batch id, then add the new ones."""
    tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type = 'table'", connection)["name"].to_list()
    if table_name in tables:
        old_df = pd.read_sql(f"SELECT * FROM {table_name}", connection)
        old_df = old_df[old_df[column] != new_df[column].iloc[0]]
        if len(old_df) > 0:
            new_df = pd.concat([old_df, new_df])
    new_df.to_sql(table_name, connection, if_exists="replace", index=False)
    print(f"{table_name}: {len(new_df):,} rows in total")


def save_results(result_df):
    result_df = result_df.copy()
    result_df["report_date"] = pd.to_datetime(result_df["report_date"]).dt.strftime("%Y-%m-%d")
    connection = sqlite3.connect(DATABASE)
    replace_rows(connection, RESULT_TABLE, result_df, "run_date")
    replace_rows(connection, HISTORY_TABLE, result_df, "batch_id")
    connection.close()


if __name__ == "__main__":
    run_date = pd.read_parquet(OPEN_FILE)["report_date"].max().strftime("%Y-%m-%d")
    result_df = read_results(run_date)
    result_df = add_reasons(result_df, load_model(result_df["model_id"].iloc[0]))
    save_results(result_df)

    print("\n" + result_df["result"].value_counts().to_string())
    print("\nTop 5 for the surveyor")
    columns = ["claim_number", "cover", "garage", "quoted_cost", "normal_low", "normal_high", "main_reasons"]
    print(result_df[columns].head(5).round(0).to_string(index=False))
