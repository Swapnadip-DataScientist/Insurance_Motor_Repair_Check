"""
STEP 8b - UPLOAD AND REGISTER THE MODEL
Only a model that passed step 7 is registered. It then waits for approval.
"""
import json
import tarfile
from datetime import datetime

import boto3
import xgboost as xgb
if xgb.__version__ != "3.0.5":
    raise SystemExit("Use xgboost 3.0.5, the same version as SageMaker.")

from config import IMAGE_URI, MODEL_GROUP, REGION, bucket_name

# 1. Did the model pass the final test?
with open("model/test_score.json") as file:
    test_score = json.load(file)
if test_score["decision"] != "PASS":
    raise SystemExit("The model did not pass step 7. Not registered.")
with open("model/normal_range.json") as file:
    normal_range = json.load(file)

# 2. Pack the model. SageMaker expects a file called "xgboost-model" in model.tar.gz
model = xgb.Booster()
model.load_model("model/repair_cost_model.json")
model.feature_names = None                  # SageMaker sends numbers without column names
model.feature_types = None
model.save_model("model/xgboost-model.ubj")
with tarfile.open("model/model.tar.gz", "w:gz") as archive:
    archive.add("model/xgboost-model.ubj", arcname="xgboost-model")

# 3. Upload it
bucket = bucket_name()
s3_key = f"models/{datetime.now():%Y%m%d-%H%M%S}/model.tar.gz"
boto3.client("s3", region_name=REGION).upload_file("model/model.tar.gz", bucket, s3_key)
print(f"Uploaded: s3://{bucket}/{s3_key}")

# 4. Create the group once. It holds all versions of this model
sagemaker = boto3.client("sagemaker", region_name=REGION)
groups = sagemaker.list_model_package_groups(NameContains=MODEL_GROUP)["ModelPackageGroupSummaryList"]
if MODEL_GROUP not in [group["ModelPackageGroupName"] for group in groups]:
    sagemaker.create_model_package_group(ModelPackageGroupName=MODEL_GROUP,
                                         ModelPackageGroupDescription="Normal motor repair cost")
    print("Group created:", MODEL_GROUP)

# 5. Register this model as a new version, with its test result
details = {name: str(value) for name, value in test_score.items()}
details["normal_range_low"] = str(normal_range["low"])
details["normal_range_high"] = str(normal_range["high"])
response = sagemaker.create_model_package(
    ModelPackageGroupName=MODEL_GROUP,
    ModelPackageDescription="XGBoost, predicts the log of the normal repair cost",
    ModelApprovalStatus="PendingManualApproval",
    CustomerMetadataProperties=details,
    InferenceSpecification={
        "Containers": [{"Image": IMAGE_URI, "ModelDataUrl": f"s3://{bucket}/{s3_key}"}],
        "SupportedContentTypes": ["text/csv"],
        "SupportedResponseMIMETypes": ["text/csv"]})
print("Registered:", response["ModelPackageArn"].split(":")[-1])
print("Status: PendingManualApproval")
