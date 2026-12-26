"""
STEP 8a - CREATE THE ROLE FOR SAGEMAKER (run once)
SageMaker uses this role to read the model file. It can read only this project's bucket.
"""
import json
import time

import boto3

from config import REGION, ROLE_NAME, bucket_name

bucket = bucket_name()
iam = boto3.client("iam", region_name=REGION)

who_can_use_it = {
    "Version": "2012-10-17",
    "Statement": [{"Effect": "Allow", "Principal": {"Service": "sagemaker.amazonaws.com"},
                   "Action": "sts:AssumeRole"}]}

what_it_can_do = {
    "Version": "2012-10-17",
    "Statement": [
        {"Effect": "Allow", "Action": "s3:GetObject", "Resource": f"arn:aws:s3:::{bucket}/models/*"},
        {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": f"arn:aws:s3:::{bucket}"},
        {"Effect": "Allow", "Resource": "*",
         "Action": ["ecr:GetAuthorizationToken", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer",
                    "ecr:BatchCheckLayerAvailability", "cloudwatch:PutMetricData"]},
        {"Effect": "Allow", "Resource": "arn:aws:logs:*:*:log-group:/aws/sagemaker/*",
         "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents",
                    "logs:DescribeLogStreams"]}]}

try:
    iam.create_role(RoleName=ROLE_NAME, AssumeRolePolicyDocument=json.dumps(who_can_use_it))
    print("Role created:", ROLE_NAME)
    time.sleep(10)                          # a new role needs a few seconds
except iam.exceptions.EntityAlreadyExistsException:
    print("Role exists:", ROLE_NAME)

iam.put_role_policy(RoleName=ROLE_NAME, PolicyName="project-access", PolicyDocument=json.dumps(what_it_can_do))
print("Permissions saved")
