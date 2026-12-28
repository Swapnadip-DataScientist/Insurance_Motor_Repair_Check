"""
STEP 11 - TEST NEW CLAIMS IN THE LIVE SYSTEM
Sends 6 made-up claims through S3, Lambda and the endpoint, and shows the answers.
They go to their own test folder, so the real results are not changed.

Run:    python step11_test_new_claim.py
"""
import io
import time
from datetime import datetime

import boto3
import pandas as pd

from config import REGION, bucket_name

# 1. One normal claim. The other claims change only a few values
normal_claim = {
    "claim_id": "1", "claim_number": "TEST-1", "policy_number": "TEST-POLICY", "cover": "OD",
    "report_date": pd.Timestamp("2025-01-05"), "garage": "GAR001",
    "make": "TOYOTA", "car_age": 4, "damage_area": "FRONT", "damage_level": "MEDIUM",
    "damaged_parts": "FRONT BUMPER, HEADLAMP", "number_of_parts": 2,
    "quoted_cost": 175.0, "deductible": 50, "sum_insured": 6000,
    "loss_country": "BAHRAIN", "gcc_extension": "N", "loss_cause": "HIT FIXED OBJECT",
    "riot_cover": "N", "windscreen_cover": "Y"}

claims = [
    {**normal_claim, "expected_result": "NORMAL"},
    {**normal_claim, "claim_number": "TEST-2", "quoted_cost": 300.0, "expected_result": "HIGH"},
    {**normal_claim, "claim_number": "TEST-3", "quoted_cost": 90.0, "expected_result": "LOW"},
    {**normal_claim, "claim_number": "TEST-4", "make": "TESLA", "expected_result": "CHECK"},
    {**normal_claim, "claim_number": "TEST-5", "loss_cause": "RIOT OR MALICIOUS DAMAGE", "expected_result": "NORMAL"},
    {**normal_claim, "claim_number": "TEST-6", "quoted_cost": -50.0, "expected_result": "CHECK"}]
claim_df = pd.DataFrame(claims)
claim_df["claim_id"] = claim_df["claim_number"]         # each claim needs its own id

# 2. Upload the file. This starts the Lambda
s3 = boto3.client("s3", region_name=REGION)
bucket = bucket_name()
test_name = datetime.now().strftime("test-%Y%m%d-%H%M%S")
file = io.BytesIO()
claim_df.drop(columns="expected_result").to_parquet(file, index=False)
s3.put_object(Bucket=bucket, Key=f"new_claims/{test_name}/new_claims.parquet", Body=file.getvalue())
print("Uploaded 6 test claims, waiting for the Lambda...")

# 3. Wait for the result
for attempt in range(36):
    files = s3.list_objects_v2(Bucket=bucket, Prefix=f"results/{test_name}/").get("Contents", [])
    if files:
        result_key = files[0]["Key"]
        break
    time.sleep(5)
else:
    raise SystemExit("No result after 3 minutes. Look at the Lambda log in CloudWatch.")
result_df = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=bucket, Key=result_key)["Body"].read()))

# 4. Compare with what we expect
result_df = result_df.merge(claim_df[["claim_number", "expected_result"]], on="claim_number")
result_df = result_df.sort_values("claim_number")
result_df["test"] = (result_df["result"] == result_df["expected_result"]).map({True: "OK", False: "FAIL"})
columns = ["claim_number", "make", "quoted_cost", "expected_cost", "normal_low", "normal_high", "result", "test"]
print("\n" + result_df[columns].round(0).to_string(index=False))

print("\nMessages for the surveyor")
for row in result_df.itertuples():
    message = " | ".join(text for text in [row.question, row.rule_message] if text)
    print(f"  {row.claim_number}: {message or 'nothing to check'}")
print("\nRESULT:", "ALL OK" if (result_df["test"] == "OK").all() else "SOMETHING IS WRONG")
