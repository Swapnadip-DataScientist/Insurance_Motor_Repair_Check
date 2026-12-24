import sqlite3
import pandas as pd  
import numpy as np 
import boto3
from botocore.exceptions import ClientError

from config import REGION, PROJECT, DATABASE, PAID_TABLE,OPEN_TABLE, PAID_FILE, OPEN_FILE,bucket_name
DATE_COLUMNS =["loss_date","report_date", "payment_date"]

def create_parquet(table_name, file_name):
    connection = sqlite3.connect(DATABASE)
    table_df = pd.read_sql(f"select * from {table_name}", connection, parse_dates = (DATE_COLUMNS))
    connection.close()
    table_df["claims_paid_amt"] = table_df["claims_paid_amt"].astype(float)
    table_df.to_parquet(file_name, index=False)
    if len(pd.read_parquet(file_name)) != len(table_df):
        raise SystemExit(f"Stopped:{file_name} does not have all rows")
    print(f"Created {file_name} ({len(table_df):,} rows)")

    return table_df

def create_bucket_if_needed (s3, bucket):
    try:
        s3.head_bucket(Bucket=bucket)
        print("Bucket exists: ", bucket)
    except ClientError as error:
        if error.response["Error"]["Code"] != "404":
            raise
        s3.create_bucket(Bucket= bucket, CreateBucketConfiguration ={"LocationConstraint":REGION})
        print("Bucket created:", bucket)


def upload_file_s3(s3, bucket, file_name, s3_key):
    s3.upload_file(file_name, bucket, s3_key)
    size= s3.head_object(Bucket=bucket, Key=s3_key)["ContentLength"]
    print(f"uploaded s3:// {bucket}/{s3_key} ({size/1024:,.0f} KB)")

if __name__ == "__main__":

    claims_paid_df = create_parquet(PAID_TABLE,PAID_FILE)
    open_claims_df = create_parquet(OPEN_TABLE,OPEN_FILE)

    s3 = boto3.client("s3", region_name =REGION)
    bucket = bucket_name()
    create_bucket_if_needed(s3, bucket)
    last_day = open_claims_df["report_date"].max().strftime("%Y-%m-%d")
    upload_file_s3(s3, bucket, PAID_FILE,"training/paid_repairs.parquet")
    upload_file_s3(s3, bucket, OPEN_FILE, f"new_claims/{last_day}/open_repairs.parquet")




