"""
STEP 5 - SPLIT BY DATE
Old repairs for training, newer ones for validation, the newest for the test.

Run:    python step5_split_by_date.py
Input:  the paid repairs file from step 3
Output: data/split/train.parquet, validation.parquet, test.parquet  (also uploaded to S3)
"""
import os

import boto3
import pandas as pd

from config import PAID_FILE, REGION, bucket_name

SPLIT_FOLDER = "data/split"
TRAIN_END = pd.Timestamp("2024-06-30")
VALIDATION_END = pd.Timestamp("2024-09-30")


def split_by_date(claims_paid_df):
    report_date = claims_paid_df["report_date"]

    # training and validation: reported AND paid before the period ended,
    # because on that day the cost of the unpaid repairs was not known
    train_df = claims_paid_df[(report_date <= TRAIN_END) & (claims_paid_df["payment_date"] <= TRAIN_END)]
    validation_df = claims_paid_df[(report_date > TRAIN_END) & (report_date <= VALIDATION_END)
                                   & (claims_paid_df["payment_date"] <= VALIDATION_END)]
    test_df = claims_paid_df[report_date > VALIDATION_END]
    return {"train": train_df, "validation": validation_df, "test": test_df}


def check_split(split):
    all_df = pd.concat(split.values())
    if all_df.duplicated(["claim_id", "cover"]).any():
        raise SystemExit("Stopped: a repair is in two parts.")
    if split["train"]["report_date"].max() >= split["validation"]["report_date"].min():
        raise SystemExit("Stopped: training and validation dates overlap.")
    if split["validation"]["report_date"].max() >= split["test"]["report_date"].min():
        raise SystemExit("Stopped: validation and test dates overlap.")
    print("Checks OK: no repair is in two parts, dates do not overlap\n")


def show_split(split):
    rows = []
    for name, part_df in split.items():
        rows.append({"part": name,
                     "first_date": part_df["report_date"].min().date(),
                     "last_date": part_df["report_date"].max().date(),
                     "repairs": len(part_df),
                     "surveyed": (part_df["surveyed"] == "Y").sum(),
                     "average_paid": round(part_df["claims_paid_amt"].mean())})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    claims_paid_df = pd.read_parquet(PAID_FILE)
    split = split_by_date(claims_paid_df)
    check_split(split)
    show_split(split)

    left_out = len(claims_paid_df) - sum(len(part_df) for part_df in split.values())
    print(f"\nLeft out: {left_out:,} repairs, not paid yet when their period ended\n")

    os.makedirs(SPLIT_FOLDER, exist_ok=True)
    s3 = boto3.client("s3", region_name=REGION)
    bucket = bucket_name()
    for name, part_df in split.items():
        file_name = f"{SPLIT_FOLDER}/{name}.parquet"
        part_df.to_parquet(file_name, index=False)
        s3.upload_file(file_name, bucket, f"split/{name}.parquet")
        print(f"Saved and uploaded: split/{name}.parquet")
