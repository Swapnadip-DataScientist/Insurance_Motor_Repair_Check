"""
STEP 8d - CREATE OR UPDATE THE ENDPOINT
Puts the newest approved version live. Serverless: no machine runs all day.
"""
from datetime import datetime

import boto3
from botocore.exceptions import ClientError

from config import ENDPOINT, MODEL_GROUP, REGION, ROLE_NAME

sagemaker = boto3.client("sagemaker", region_name=REGION)
account_id = boto3.client("sts", region_name=REGION).get_caller_identity()["Account"]
model_name = f"{MODEL_GROUP}-{datetime.now():%Y%m%d-%H%M%S}"

# 1. Find the newest approved version
versions = sagemaker.list_model_packages(
    ModelPackageGroupName=MODEL_GROUP, ModelApprovalStatus="Approved",
    SortBy="CreationTime", SortOrder="Descending")["ModelPackageSummaryList"]
if not versions:
    raise SystemExit("No approved model. Run step8c_approve_model.py first.")
print("Deploying version:", versions[0]["ModelPackageVersion"])

# 2. Create the model and the endpoint settings
sagemaker.create_model(
    ModelName=model_name,
    ExecutionRoleArn=f"arn:aws:iam::{account_id}:role/{ROLE_NAME}",
    Containers=[{"ModelPackageName": versions[0]["ModelPackageArn"]}])
sagemaker.create_endpoint_config(
    EndpointConfigName=model_name,
    ProductionVariants=[{"VariantName": "main", "ModelName": model_name,
                         "ServerlessConfig": {"MemorySizeInMB": 2048, "MaxConcurrency": 2}}])

# 3. First time: create the endpoint. Later: change it to the new version
try:
    sagemaker.describe_endpoint(EndpointName=ENDPOINT)
    sagemaker.update_endpoint(EndpointName=ENDPOINT, EndpointConfigName=model_name)
    print("Updating endpoint. This takes a few minutes...")
except ClientError as error:
    if "Could not find" not in str(error):
        raise                               # for example: no permission
    sagemaker.create_endpoint(EndpointName=ENDPOINT, EndpointConfigName=model_name)
    print("Creating endpoint. This takes a few minutes...")

sagemaker.get_waiter("endpoint_in_service").wait(EndpointName=ENDPOINT)
print("Endpoint is live:", ENDPOINT)
