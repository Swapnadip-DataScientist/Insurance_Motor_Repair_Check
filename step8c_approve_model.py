"""
STEP 8c - APPROVE THE MODEL
A person reads the test result and approves the newest version.
"""
import boto3

from config import MODEL_GROUP, REGION

sagemaker = boto3.client("sagemaker", region_name=REGION)

# 1. Find the newest version
versions = sagemaker.list_model_packages(
    ModelPackageGroupName=MODEL_GROUP, SortBy="CreationTime", SortOrder="Descending"
)["ModelPackageSummaryList"]
if not versions:
    raise SystemExit("No model is registered. Run step8b_register_model.py first.")
model_arn = versions[0]["ModelPackageArn"]

# 2. Show its details and test result
model_details = sagemaker.describe_model_package(ModelPackageName=model_arn)
print("Version:", model_details["ModelPackageVersion"])
print("Status:", model_details["ModelApprovalStatus"])
for name, value in model_details.get("CustomerMetadataProperties", {}).items():
    print(f"  {name}: {value}")

if model_details["ModelApprovalStatus"] == "Approved":
    raise SystemExit("This version is already approved.")

# 3. Ask the person to decide
answer = input("\nType APPROVE to approve this version: ")
if answer != "APPROVE":
    raise SystemExit("Not approved. Nothing was changed.")
reason = input("Reason for approval: ")

# 4. Save the decision in the registry
sagemaker.update_model_package(
    ModelPackageArn=model_arn,
    ModelApprovalStatus="Approved",
    ApprovalDescription=reason,
)
print("Status: Approved")
