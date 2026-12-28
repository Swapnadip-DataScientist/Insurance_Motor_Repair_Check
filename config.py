import boto3

REGION = "eu-north-1"
PROJECT = "motor-repair-cost"

DATABASE = "data/motor_repair.db"           # plays the role of SQL Server
PAID_TABLE = "t_ml_paid_repair"             # joined data: real cost is known
OPEN_TABLE = "t_ml_open_repair"             # joined data: not paid yet

PAID_FILE = "data/claims_paid_repairs.parquet"
OPEN_FILE = "data/open_claim_repairs.parquet"


def bucket_name():
    """S3 names must be unique in the world, so the account number is added."""
    account_id = boto3.client("sts", region_name=REGION).get_caller_identity()["Account"]
    return f"{PROJECT}-{account_id}-{REGION}"


# --- SageMaker (added for step 8) ---
ROLE_NAME = "motor-repair-cost-sagemaker-role"
MODEL_GROUP = "motor-repair-cost"
ENDPOINT = "motor-repair-cost"
IMAGE_URI = f"662702820516.dkr.ecr.{REGION}.amazonaws.com/sagemaker-xgboost:3.0-5"

# --- Monitoring and MLflow ---
MONITORING_TABLE = "t_ml_monitoring"        # one row per check and night
MLFLOW_DATABASE = "sqlite:///mlflow.db"     # MLflow keeps its records in this local file
RUN_ID_FILE = "model/mlflow_run_id.txt"     # links the saved model to its MLflow run
