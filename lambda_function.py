"""
NIGHTLY BATCH IN LAMBDA
Starts by itself when a new file arrives in S3 under new_claims/.

1. Reads the new repairs from S3
2. Checks the policy rules
3. Asks the SageMaker endpoint for the expected cost
4. Marks each quotation HIGH, NORMAL or LOW and writes a question
   (CHECK = the model doesn't know this make or part, a person must look)
5. Saves the result in S3 under results/
"""
import io
import json
import os
from urllib.parse import unquote_plus

import boto3
import numpy as np
import pandas as pd

from features import build_features, find_unknown_values
from rules import check_rules

ENDPOINT = os.environ["ENDPOINT"]
s3 = boto3.client("s3")
runtime = boto3.client("sagemaker-runtime")

with open("normal_range.json") as file:
    NORMAL_RANGE = json.load(file)

RESULT_COLUMNS = [
    "claim_id", "claim_number", "policy_number", "cover", "report_date", "garage", "make", "car_age",
    "damage_area", "damage_level", "damaged_parts", "number_of_parts", "quoted_cost", "deductible",
    "expected_cost", "normal_low", "normal_high", "result", "above_normal", "question", "rule_message"]


def get_expected_cost(repair_df):
    """Send the model columns to the endpoint. The answer is a log, exp turns it into BHD."""
    response = runtime.invoke_endpoint(
        EndpointName=ENDPOINT, ContentType="text/csv", Accept="text/csv",
        Body=build_features(repair_df).to_csv(index=False, header=False))
    answer = response["Body"].read().decode().replace(",", " ").split()
    if len(answer) != len(repair_df):
        raise ValueError(f"Sent {len(repair_df)} repairs but got {len(answer)} answers")
    return np.exp([float(value) for value in answer])


def write_question(repair):
    if repair["result"] == "CHECK":
        return f"No automatic check possible: {repair['unknown']}. Please check by hand."
    normal = f"the normal range is BHD {repair['normal_low']:.0f} to {repair['normal_high']:.0f}"
    if repair["result"] == "HIGH":
        return f"Quotation is BHD {repair['quoted_cost']:.0f}, {normal}. Can the garage explain the parts and labour?"
    if repair["result"] == "LOW":
        return f"Quotation is BHD {repair['quoted_cost']:.0f}, {normal}. Is any damage missing?"
    return ""


def check_repairs(repair_df):
    repair_df = repair_df.copy()
    # only repairs the model knows go to the endpoint, the others are for a person
    repair_df["unknown"] = find_unknown_values(repair_df)
    is_known = repair_df["unknown"] == ""
    repair_df["expected_cost"] = np.nan
    if is_known.any():
        repair_df.loc[is_known, "expected_cost"] = get_expected_cost(repair_df[is_known])
    repair_df["normal_low"] = repair_df["expected_cost"] * NORMAL_RANGE["low"]
    repair_df["normal_high"] = repair_df["expected_cost"] * NORMAL_RANGE["high"]

    repair_df["result"] = "NORMAL"
    repair_df.loc[repair_df["quoted_cost"] > repair_df["normal_high"], "result"] = "HIGH"
    repair_df.loc[repair_df["quoted_cost"] < repair_df["normal_low"], "result"] = "LOW"
    repair_df.loc[~is_known, "result"] = "CHECK"
    repair_df["above_normal"] = (repair_df["quoted_cost"] - repair_df["normal_high"]).clip(lower=0)

    repair_df["question"] = repair_df.apply(write_question, axis=1)
    repair_df["rule_message"] = repair_df.apply(check_rules, axis=1)

    # the biggest differences come first in the surveyor's list
    result_df = repair_df.sort_values("above_normal", ascending=False)[RESULT_COLUMNS]
    return result_df.round({"expected_cost": 3, "normal_low": 3, "normal_high": 3, "above_normal": 3})


def lambda_handler(event, context):
    # which file started this run?
    record = event["Records"][0]["s3"]
    bucket = record["bucket"]["name"]
    new_key = unquote_plus(record["object"]["key"])         # new_claims/2024-12-31/open_repairs.parquet
    run_date = new_key.split("/")[1]
    print("Reading", new_key)

    file_content = s3.get_object(Bucket=bucket, Key=new_key)["Body"].read()
    repair_df = pd.read_parquet(io.BytesIO(file_content))
    if repair_df.empty:
        print("No new repairs")
        return {"run_date": run_date, "repairs": 0}

    result_df = check_repairs(repair_df)
    result_df.insert(0, "run_date", run_date)

    result_key = f"results/{run_date}/repair_check.parquet"
    output = io.BytesIO()
    result_df.to_parquet(output, index=False)
    s3.put_object(Bucket=bucket, Key=result_key, Body=output.getvalue())

    summary = {"run_date": run_date, "repairs": len(result_df), "result_file": result_key,
               **{name: int(count) for name, count in result_df["result"].value_counts().items()}}
    print(json.dumps(summary))
    return summary
