"""Does an endpoint give the same cost as the tested model? Used before and after going live."""
import boto3
import numpy as np
import pandas as pd
import xgboost as xgb

from config import REGION
from features import build_features


def endpoint_matches_model(endpoint_name, model):
    repair_df = pd.read_parquet("data/split/test.parquet").head(100)
    feature_df = build_features(repair_df)

    runtime = boto3.client("sagemaker-runtime", region_name=REGION)
    response = runtime.invoke_endpoint(
        EndpointName=endpoint_name, ContentType="text/csv", Accept="text/csv",
        Body=feature_df.to_csv(index=False, header=False))
    answer = response["Body"].read().decode().replace(",", " ").split()

    result_df = repair_df[["claim_number", "cover", "make", "damage_level", "quoted_cost"]].copy()
    result_df["endpoint_cost"] = np.exp([float(value) for value in answer])
    result_df["offline_cost"] = np.exp(model.predict(xgb.DMatrix(feature_df)))
    is_same = (result_df["endpoint_cost"] - result_df["offline_cost"]).abs() < 0.01
    print(result_df.head(5).round(2).to_string(index=False))
    print(f"Checked: {len(result_df)}   Same: {is_same.sum()}")
    return bool(is_same.all())
