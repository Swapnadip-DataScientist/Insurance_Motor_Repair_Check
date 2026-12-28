"""
STEP 8b - UPLOAD AND REGISTER THE MODEL
Everything that belongs to one model gets the same model id and goes to one S3 folder:
    models/<model id>/model.tar.gz            for the SageMaker endpoint
    models/<model id>/repair_cost_model.json  for SHAP and for the endpoint check
    models/<model id>/model_info.json         columns, normal range, versions and test result
"""
import json
import os
import tarfile
from datetime import datetime

import boto3
import pandas as pd
import xgboost as xgb

from config import IMAGE_URI, MODEL_GROUP, REGION, RUN_ID_FILE, bucket_name
from features import build_features

XGBOOST_VERSION = "3.0.5"                   # the version in the SageMaker image
if xgb.__version__ != XGBOOST_VERSION:
    raise SystemExit(f"Use xgboost {XGBOOST_VERSION}, the same version as SageMaker.")

# 1. Did the model pass the final test?
with open("model/test_score.json") as file:
    test_score = json.load(file)
if test_score["decision"] != "PASS":
    raise SystemExit("The model did not pass step 7. Not registered.")
with open("model/normal_range.json") as file:
    normal_range = json.load(file)

model = xgb.Booster()
model.load_model("model/repair_cost_model.json")
feature_columns = list(build_features(pd.read_parquet("data/split/test.parquet").head(1)).columns)
if model.feature_names != feature_columns:
    raise SystemExit("features.py was changed after the training. Run step 6 and 7 again.")

# 2. Write down everything that belongs to this model
model_id = datetime.now().strftime("%Y%m%d-%H%M%S")
mlflow_run_id = ""                          # shows later how this model was trained
if os.path.exists(RUN_ID_FILE):
    with open(RUN_ID_FILE) as file:
        mlflow_run_id = file.read().strip()
model_info = {"model_id": model_id, "xgboost_version": xgb.__version__,
              "mlflow_run_id": mlflow_run_id,
              "feature_columns": feature_columns, "normal_range": normal_range, "test_score": test_score}
with open("model/model_info.json", "w") as file:
    json.dump(model_info, file, indent=2)

# 3. Pack the model. SageMaker expects a file called "xgboost-model" in model.tar.gz
model.feature_names = None                  # SageMaker sends numbers without column names
model.feature_types = None
model.save_model("model/xgboost-model.ubj")
with tarfile.open("model/model.tar.gz", "w:gz") as archive:
    archive.add("model/xgboost-model.ubj", arcname="xgboost-model")

# 4. Upload all three files to one folder
s3 = boto3.client("s3", region_name=REGION)
bucket = bucket_name()
for file_name in ["model.tar.gz", "repair_cost_model.json", "model_info.json"]:
    s3.upload_file(f"model/{file_name}", bucket, f"models/{model_id}/{file_name}")
print(f"Uploaded: s3://{bucket}/models/{model_id}/")

# 5. Create the group once. It holds all versions of this model
sagemaker = boto3.client("sagemaker", region_name=REGION)
groups = sagemaker.list_model_package_groups(NameContains=MODEL_GROUP)["ModelPackageGroupSummaryList"]
if MODEL_GROUP not in [group["ModelPackageGroupName"] for group in groups]:
    sagemaker.create_model_package_group(ModelPackageGroupName=MODEL_GROUP,
                                         ModelPackageGroupDescription="Normal motor repair cost")

# 6. Register the new version
details = {name: str(value) for name, value in test_score.items()}
details.update({"model_id": model_id, "xgboost_version": xgb.__version__,
                "normal_range_low": str(normal_range["low"]), "normal_range_high": str(normal_range["high"])})
if mlflow_run_id:
    details["mlflow_run_id"] = mlflow_run_id
response = sagemaker.create_model_package(
    ModelPackageGroupName=MODEL_GROUP,
    ModelPackageDescription="XGBoost, predicts the log of the normal repair cost",
    ModelApprovalStatus="PendingManualApproval",
    CustomerMetadataProperties=details,
    InferenceSpecification={
        "Containers": [{"Image": IMAGE_URI, "ModelDataUrl": f"s3://{bucket}/models/{model_id}/model.tar.gz"}],
        "SupportedContentTypes": ["text/csv"],
        "SupportedResponseMIMETypes": ["text/csv"]})
print("Registered:", response["ModelPackageArn"].split(":")[-1])
print("Status: PendingManualApproval")
