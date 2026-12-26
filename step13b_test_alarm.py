"""
STEP 13b - TEST THE ALARM
Uploads a broken file on purpose. The Lambda fails, and you should get an email.
Confirm the email subscription first.
"""
import boto3

from config import REGION, bucket_name

s3 = boto3.client("s3", region_name=REGION)
s3.put_object(Bucket=bucket_name(), Key="new_claims/test-broken/broken.parquet", Body=b"this is not a parquet file")
print("Broken file uploaded. The alarm email should arrive within about 10 minutes.")
