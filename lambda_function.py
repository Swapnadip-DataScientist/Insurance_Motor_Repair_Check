"""
NIGHTLY BATCH IN LAMBDA
Starts by itself when a new file arrives in S3 under new_claims/.

1. Finds out which model is live, and loads the normal range that belongs to it
2. Reads the new repairs from S3 and checks the input
3. Asks the SageMaker endpoint for the expected cost
4. Marks each quotation HIGH, NORMAL or LOW and writes a question
   (CHECK = wrong or unknown value, a person must look)
5. Checks the policy rules
6. Saves the result in S3 under results/<run date>/<batch id>/
"""
import io
import json
import os
from urllib.parse import unquote_plus

import boto3
import numpy as np
import pandas as pd

from features import build_features
from rules import check_rules
from validation import check_columns, find_problems

ENDPOINT = os.environ["ENDPOINT"]
s3 = boto3.client("s3")
runtime = boto3.client("sagemaker-runtime")
sagemaker = boto3.client("sagemaker")

RESULT_COLUMNS = [
    "claim_id", "claim_number", "policy_number", "cover", "report_date", "garage", "make", "car_age",
    "damage_area", "damage_level", "damaged_parts", "number_of_parts", "quoted_cost", "deductible",
    "expected_cost", "normal_low", "normal_high", "result", "above_normal", "question", "rule_message"]


def load_live_model_info(bucket):
    """The name of the endpoint settings ends with the model id. The same id is used in S3."""
    endpoint = sagemaker.describe_endpoint(EndpointName=ENDPOINT)
    if endpoint["EndpointStatus"] != "InService":
        raise RuntimeError(f"Endpoint is not ready: {endpoint['EndpointStatus']}")
    model_id = endpoint["EndpointConfigName"].removeprefix(ENDPOINT + "-")
    content = s3.get_object(Bucket=bucket, Key=f"models/{model_id}/model_info.json")["Body"].read()
    return json.loads(content)


def get_expected_cost(repair_df, model_info):
    """Send the model columns to the endpoint. The answer is a log, exp turns it into BHD."""
    feature_df = build_features(repair_df)
    if list(feature_df.columns) != model_info["feature_columns"]:
        raise ValueError("The model was trained with other columns than features.py creates")
    response = runtime.invoke_endpoint(
        EndpointName=ENDPOINT, ContentType="text/csv", Accept="text/csv",
        Body=feature_df.to_csv(index=False, header=False))
    answer = response["Body"].read().decode().replace(",", " ").split()
    if len(answer) != len(repair_df):
        raise ValueError(f"Sent {len(repair_df)} repairs but got {len(answer)} answers")
    return np.exp([float(value) for value in answer])


def write_question(repair):
    if repair["result"] == "CHECK":
        return f"No automatic check possible: {repair['problem']}. Please check by hand."
    normal = f"the normal range is BHD {repair['normal_low']:.0f} to {repair['normal_high']:.0f}"
    if repair["result"] == "HIGH":
        return f"Quotation is BHD {repair['quoted_cost']:.0f}, {normal}. Can the garage explain the parts and labour?"
    if repair["result"] == "LOW":
        return f"Quotation is BHD {repair['quoted_cost']:.0f}, {normal}. Is any damage missing?"
    return ""


def check_repairs(repair_df, model_info):
    normal_range = model_info["normal_range"]
    repair_df = repair_df.reset_index(drop=True)
    # only repairs without a problem go to the endpoint, the others are for a person
    repair_df["problem"] = find_problems(repair_df)
    is_fine = repair_df["problem"] == ""
    repair_df["expected_cost"] = np.nan
    if is_fine.any():
        repair_df.loc[is_fine, "expected_cost"] = get_expected_cost(repair_df[is_fine], model_info)
    repair_df["normal_low"] = repair_df["expected_cost"] * normal_range["low"]
    repair_df["normal_high"] = repair_df["expected_cost"] * normal_range["high"]

    repair_df["result"] = "NORMAL"
    repair_df.loc[repair_df["quoted_cost"] > repair_df["normal_high"], "result"] = "HIGH"
    repair_df.loc[repair_df["quoted_cost"] < repair_df["normal_low"], "result"] = "LOW"
    repair_df.loc[~is_fine, "result"] = "CHECK"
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

    # one upload = one batch id. If S3 sends the same event twice, the id is the same,
    # so the same result file is written again. A new upload gets a new id, and the old result stays
    upload_time = event["Records"][0]["eventTime"][:19].replace("-", "").replace(":", "").replace("T", "-")
    batch_id = f"{upload_time}-{record['object']['sequencer'][-6:]}"
    print("Reading", new_key)

    model_info = load_live_model_info(bucket)

    file_content = s3.get_object(Bucket=bucket, Key=new_key)["Body"].read()
    repair_df = pd.read_parquet(io.BytesIO(file_content))
    check_columns(repair_df)
    if repair_df.empty:
        print("No new repairs")
        return {"run_date": run_date, "repairs": 0}

    result_df = check_repairs(repair_df, model_info)
    result_df.insert(0, "run_date", run_date)
    result_df.insert(1, "batch_id", batch_id)
    result_df.insert(2, "model_id", model_info["model_id"])

    result_key = f"results/{run_date}/{batch_id}/repair_check.parquet"
    output = io.BytesIO()
    result_df.to_parquet(output, index=False)
    s3.put_object(Bucket=bucket, Key=result_key, Body=output.getvalue())

    summary = {"run_date": run_date, "batch_id": batch_id, "model_id": model_info["model_id"], "repairs": len(result_df), "result_file": result_key,
               **{name: int(count) for name, count in result_df["result"].value_counts().items()}}
    print(json.dumps(summary))
    return summary
