"""STEP 9a - DEPLOY THE LAMBDA. Run it again after every code change."""
import json
import time
import zipfile

import boto3

from config import ENDPOINT, REGION, bucket_name

FUNCTION_NAME = "motor-repair-cost-check"
ROLE_NAME = "motor-repair-cost-lambda-role"
PANDAS_LAYER = f"arn:aws:lambda:{REGION}:336392948345:layer:AWSSDKPandas-Python313:18"

bucket = bucket_name()
account_id = boto3.client("sts", region_name=REGION).get_caller_identity()["Account"]
iam = boto3.client("iam", region_name=REGION)
s3 = boto3.client("s3", region_name=REGION)
lambda_client = boto3.client("lambda", region_name=REGION)


def allow(action, resource):
    return {"Effect": "Allow", "Action": action, "Resource": resource}


# 1. Create the role: what may the Lambda do?
who_can_use_it = {"Version": "2012-10-17", "Statement": [
    {"Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"}, "Action": "sts:AssumeRole"}]}

what_it_can_do = {"Version": "2012-10-17", "Statement": [
    allow("s3:GetObject", [f"arn:aws:s3:::{bucket}/new_claims/*", f"arn:aws:s3:::{bucket}/models/*"]),
    allow("s3:PutObject", f"arn:aws:s3:::{bucket}/results/*"),
    allow(["sagemaker:InvokeEndpoint", "sagemaker:DescribeEndpoint"],
          f"arn:aws:sagemaker:{REGION}:{account_id}:endpoint/{ENDPOINT}"),
    allow(["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
          f"arn:aws:logs:{REGION}:{account_id}:*")]}

try:
    iam.create_role(RoleName=ROLE_NAME, AssumeRolePolicyDocument=json.dumps(who_can_use_it))
    print("Role created, waiting 15 seconds...")
    time.sleep(15)
except iam.exceptions.EntityAlreadyExistsException:
    print("Role exists")
iam.put_role_policy(RoleName=ROLE_NAME, PolicyName="batch-access", PolicyDocument=json.dumps(what_it_can_do))

# 2. Put the code in a zip file
with zipfile.ZipFile("lambda.zip", "w") as zip_file:
    zip_file.write("lambda_function.py")
    zip_file.write("features.py")
    zip_file.write("rules.py")
    zip_file.write("validation.py")
with open("lambda.zip", "rb") as file:
    code = file.read()

# 3. Create the Lambda. If it exists, only replace the code
try:
    lambda_client.create_function(
        FunctionName=FUNCTION_NAME,
        Runtime="python3.13",
        Handler="lambda_function.lambda_handler",
        Role=f"arn:aws:iam::{account_id}:role/{ROLE_NAME}",
        Code={"ZipFile": code},
        Timeout=120,
        MemorySize=1024,
        Layers=[PANDAS_LAYER],
        Environment={"Variables": {"ENDPOINT": ENDPOINT}})
    print("Lambda created")
except lambda_client.exceptions.ResourceConflictException:
    lambda_client.update_function_code(FunctionName=FUNCTION_NAME, ZipFile=code)
    print("Lambda updated")
lambda_client.get_waiter("function_updated_v2").wait(FunctionName=FUNCTION_NAME)
lambda_client.get_waiter("function_active_v2").wait(FunctionName=FUNCTION_NAME)

# 4. Allow S3 to start the Lambda
try:
    lambda_client.add_permission(
        FunctionName=FUNCTION_NAME,
        StatementId="start-from-s3",
        Action="lambda:InvokeFunction",
        Principal="s3.amazonaws.com",
        SourceArn=f"arn:aws:s3:::{bucket}",
        SourceAccount=account_id)
except lambda_client.exceptions.ResourceConflictException:
    pass                                    # S3 is already allowed

# 5. Start the Lambda for every new Parquet file in new_claims/
s3.put_bucket_notification_configuration(
    Bucket=bucket,
    NotificationConfiguration={"LambdaFunctionConfigurations": [{
        "LambdaFunctionArn": f"arn:aws:lambda:{REGION}:{account_id}:function:{FUNCTION_NAME}",
        "Events": ["s3:ObjectCreated:*"],
        "Filter": {"Key": {"FilterRules": [
            {"Name": "prefix", "Value": "new_claims/"},
            {"Name": "suffix", "Value": ".parquet"}]}}}]})
print("Ready: S3 starts the Lambda for new files in new_claims/")
