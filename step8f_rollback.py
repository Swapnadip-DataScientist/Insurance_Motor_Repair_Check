"""
STEP 8f - GO BACK TO THE PREVIOUS APPROVED MODEL
1. Finds the live version and the approved version before it
2. A person confirms and writes the reason
3. The live version is marked as Rejected in the registry, so nobody deploys it again by mistake
4. Step 8d tests the older model on a separate endpoint and puts it live
5. The files on the laptop are changed to the older model too

The Lambda needs no change: it always loads the normal range of the live model.

Run:    python step8f_rollback.py
"""
import json
import os
import subprocess
import sys

import boto3
from botocore.exceptions import ClientError

from config import ENDPOINT, MODEL_GROUP, REGION, RUN_ID_FILE, bucket_name

sagemaker = boto3.client("sagemaker", region_name=REGION)
s3 = boto3.client("s3", region_name=REGION)
bucket = bucket_name()

# 1. Read all versions, newest first. The model id is the name of the S3 folder
versions = []
for version in sagemaker.list_model_packages(
        ModelPackageGroupName=MODEL_GROUP, SortBy="CreationTime", SortOrder="Descending",
        MaxResults=100)["ModelPackageSummaryList"]:
    details = sagemaker.describe_model_package(ModelPackageName=version["ModelPackageArn"])
    model_url = details["InferenceSpecification"]["Containers"][0]["ModelDataUrl"]
    versions.append({"arn": version["ModelPackageArn"], "number": version["ModelPackageVersion"],
                     "status": version["ModelApprovalStatus"], "model_id": model_url.split("/")[-2]})

# 2. Which version is live, and which approved version came before it?
live_model_id = sagemaker.describe_endpoint(EndpointName=ENDPOINT)["EndpointConfigName"].removeprefix(ENDPOINT + "-")
live = next((version for version in versions if version["model_id"] == live_model_id), None)
if live is None:
    raise SystemExit(f"The live model {live_model_id} is not in the registry. Nothing was changed.")

approved = [version for version in versions if version["status"] == "Approved"]
if any(version["number"] > live["number"] for version in approved):
    raise SystemExit("A newer approved version is not live yet. Reject it first, or step 8d would deploy it.")
older = [version for version in approved if version["number"] < live["number"]]
if not older:
    raise SystemExit("There is no older approved version. Nothing was changed.")
target = older[0]

# 3. The older model must have its own files, otherwise the Lambda has no normal range for it
try:
    content = s3.get_object(Bucket=bucket, Key=f"models/{target['model_id']}/model_info.json")["Body"].read()
except ClientError:
    raise SystemExit(f"Version {target['number']} has no model_info.json in S3, so it is not safe. Nothing was changed.")
model_info = json.loads(content)

print(f"Live now: version {live['number']}, model {live['model_id']}")
print(f"Go back to: version {target['number']}, model {target['model_id']}")
print("  test result:", model_info["test_score"])
print("  normal range:", model_info["normal_range"])

# 4. Ask the person to decide
if input("\nType ROLLBACK to go back: ") != "ROLLBACK":
    raise SystemExit("Stopped. Nothing was changed.")
reason = input("Reason: ")
sagemaker.update_model_package(ModelPackageArn=live["arn"], ModelApprovalStatus="Rejected",
                               ApprovalDescription=f"Rollback: {reason}")
print(f"Version {live['number']} is now Rejected\n")

# 5. Step 8d takes the newest approved version, which is now the older one. It tests 100 repairs first
if subprocess.run([sys.executable, "step8d_create_endpoint.py"]).returncode != 0:
    raise SystemExit(f"\nStep 8d did not finish. Version {live['number']} is Rejected in the registry but may still "
                     "be live. Fix the problem and run step 8f again.")

# 6. The laptop must use the same model as the endpoint, because steps 8e and 10 read these files
s3.download_file(bucket, f"models/{target['model_id']}/repair_cost_model.json", "model/repair_cost_model.json")
for file_name, values in {"model_info": model_info, "normal_range": model_info["normal_range"],
                          "test_score": model_info["test_score"]}.items():
    with open(f"model/{file_name}.json", "w") as file:
        json.dump(values, file, indent=2)
if os.path.exists(RUN_ID_FILE):
    os.remove(RUN_ID_FILE)
if model_info.get("mlflow_run_id"):
    with open(RUN_ID_FILE, "w") as file:
        file.write(model_info["mlflow_run_id"])

print(f"\nROLLBACK DONE: version {target['number']} is live")
print("Now run step 8e, then 9b and 9c, so the surveyor sees results of this model.")
