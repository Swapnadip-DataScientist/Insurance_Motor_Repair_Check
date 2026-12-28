"""
STEP 8d - TEST THE APPROVED MODEL, THEN PUT IT LIVE
"""
import boto3
import xgboost as xgb
from botocore.exceptions import ClientError

from config import ENDPOINT, MODEL_GROUP, REGION, ROLE_NAME, bucket_name
from endpoint_check import endpoint_matches_model

TEST_ENDPOINT = ENDPOINT + "-test"
sagemaker = boto3.client("sagemaker", region_name=REGION)
s3 = boto3.client("s3", region_name=REGION)
account_id = boto3.client("sts", region_name=REGION).get_caller_identity()["Account"]
wait_until_ready = sagemaker.get_waiter("endpoint_in_service").wait

# 1. Find the newest approved version
versions = sagemaker.list_model_packages(
    ModelPackageGroupName=MODEL_GROUP, ModelApprovalStatus="Approved",
    SortBy="CreationTime", SortOrder="Descending")["ModelPackageSummaryList"]
version_arn = versions[0]["ModelPackageArn"]
version = sagemaker.describe_model_package(ModelPackageName=version_arn)

# the model file is in s3://bucket/models/<model id>/model.tar.gz
model_id = version["InferenceSpecification"]["Containers"][0]["ModelDataUrl"].split("/")[-2]
name = f"{ENDPOINT}-{model_id}"
print("Model id:", model_id)

# 2. Tell SageMaker which model to use and how much memory it gets
try:
    sagemaker.create_model(
        ModelName=name,
        ExecutionRoleArn=f"arn:aws:iam::{account_id}:role/{ROLE_NAME}",
        Containers=[{"ModelPackageName": version_arn}])
    sagemaker.create_endpoint_config(
        EndpointConfigName=name,
        ProductionVariants=[{"VariantName": "main", "ModelName": name,
                             "ServerlessConfig": {"MemorySizeInMB": 2048, "MaxConcurrency": 2}}])
except ClientError as error:
    print("Not created again:", error)          # normal if this version was deployed before

# 3. Start a test endpoint and compare 100 repairs with the tested model
s3.download_file(bucket_name(), f"models/{model_id}/repair_cost_model.json", "model/check_model.json")
model = xgb.Booster()
model.load_model("model/check_model.json")

print("Starting the test endpoint, please wait a few minutes...")
sagemaker.create_endpoint(EndpointName=TEST_ENDPOINT, EndpointConfigName=name)
try:
    wait_until_ready(EndpointName=TEST_ENDPOINT)
    is_same = endpoint_matches_model(TEST_ENDPOINT, model)
finally:
    sagemaker.delete_endpoint(EndpointName=TEST_ENDPOINT)       # always delete it

if not is_same:
    raise SystemExit("DIFFERENT costs. The live endpoint was not changed.")

# 4. Go live
print("Test passed, changing the live endpoint...")
try:
    sagemaker.update_endpoint(EndpointName=ENDPOINT, EndpointConfigName=name)
except ClientError:                             # the very first time there is no endpoint yet
    sagemaker.create_endpoint(EndpointName=ENDPOINT, EndpointConfigName=name)
wait_until_ready(EndpointName=ENDPOINT)
print("Endpoint is live with model", model_id)