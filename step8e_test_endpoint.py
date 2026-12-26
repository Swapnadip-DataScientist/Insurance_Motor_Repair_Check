"""
STEP 8e - TEST THE ENDPOINT
Sends 100 repairs to the endpoint and compares the answers with the model on the laptop.
"""
import boto3
import numpy as np
import pandas as pd
import xgboost as xgb

from config import ENDPOINT, REGION
from features import build_features

repair_df = pd.read_parquet("data/split/test.parquet").head(100)
feature_df = build_features(repair_df)

# 1. Ask the endpoint: numbers only, no column names
runtime = boto3.client("sagemaker-runtime", region_name=REGION)
response = runtime.invoke_endpoint(
    EndpointName=ENDPOINT, ContentType="text/csv", Accept="text/csv",
    Body=feature_df.to_csv(index=False, header=False))
answer = response["Body"].read().decode()
endpoint_cost = np.exp([float(value) for value in answer.replace(",", " ").split()])

# 2. Ask the model on the laptop
model = xgb.Booster()
model.load_model("model/repair_cost_model.json")
offline_cost = np.exp(model.predict(xgb.DMatrix(feature_df)))

# 3. Compare
result_df = repair_df[["claim_number", "cover", "make", "damage_level", "quoted_cost"]].copy()
result_df["endpoint_cost"] = endpoint_cost
result_df["offline_cost"] = offline_cost
is_same = (result_df["endpoint_cost"] - result_df["offline_cost"]).abs() < 0.01
print(result_df.head(5).round(2).to_string(index=False))
print(f"\nChecked: {len(result_df)}   Same: {is_same.sum()}")
print("Result:", "MATCH" if is_same.all() else "DIFFERENT - do not use the endpoint")
