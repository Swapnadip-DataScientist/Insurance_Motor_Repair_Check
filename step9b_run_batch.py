"""
STEP 9b - RUN THE NIGHTLY BATCH
Uploads the open repairs to S3. That starts the Lambda. Then waits for the result file.
"""
import time

import boto3
import pandas as pd

from config import OPEN_FILE, REGION, bucket_name

s3 = boto3.client("s3", region_name=REGION)
bucket = bucket_name()

run_date = pd.read_parquet(OPEN_FILE)["report_date"].max().strftime("%Y-%m-%d")
new_key = f"new_claims/{run_date}/open_repairs.parquet"
result_folder = f"results/{run_date}/"

s3.upload_file(OPEN_FILE, bucket, new_key)
upload_time = s3.head_object(Bucket=bucket, Key=new_key)["LastModified"]
print("Uploaded:", new_key)
print("Waiting for the Lambda, up to 3 minutes...")

for attempt in range(36):
    files = s3.list_objects_v2(Bucket=bucket, Prefix=result_folder).get("Contents", [])
    new_files = [file["Key"] for file in files if file["LastModified"] >= upload_time]
    if new_files:
        print("Result is ready:", new_files[0])
        break
    time.sleep(5)
else:
    raise SystemExit("No result yet. Look in CloudWatch, log group /aws/lambda/motor-repair-cost-check")
