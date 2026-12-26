"""
STEP 13a - EMAIL ALARMS IN CLOUDWATCH
Sends you an email when the nightly job has a technical problem.

Run:    python step13a_create_alarms.py
Then:   open the email from AWS and click "Confirm subscription"
"""
import boto3

from config import ENDPOINT, REGION

FUNCTION_NAME = "motor-repair-cost-check"

sns = boto3.client("sns", region_name=REGION)
cloudwatch = boto3.client("cloudwatch", region_name=REGION)

# 1. Where do the alarms go? To your email
email = input("Your email address: ").strip()
topic_arn = sns.create_topic(Name="motor-repair-alarms")["TopicArn"]
sns.subscribe(TopicArn=topic_arn, Protocol="email", Endpoint=email)
print("AWS sends you an email. Click 'Confirm subscription' in it.\n")

# 2. What do we watch?
lambda_name = [{"Name": "FunctionName", "Value": FUNCTION_NAME}]
endpoint_name = [{"Name": "EndpointName", "Value": ENDPOINT}, {"Name": "VariantName", "Value": "main"}]

alarms = [
    {"name": "motor-repair-lambda-error", "text": "The nightly check failed",
     "namespace": "AWS/Lambda", "metric": "Errors", "dimensions": lambda_name,
     "statistic": "Sum", "limit": 0},
    {"name": "motor-repair-lambda-slow", "text": "The nightly check took more than 90 seconds, it stops at 120",
     "namespace": "AWS/Lambda", "metric": "Duration", "dimensions": lambda_name,
     "statistic": "Maximum", "limit": 90000},                       # milliseconds
    {"name": "motor-repair-endpoint-error", "text": "The SageMaker endpoint returned an error",
     "namespace": "AWS/SageMaker", "metric": "Invocation5XXErrors", "dimensions": endpoint_name,
     "statistic": "Sum", "limit": 0}]

# 3. Create the alarms. Running the script again only updates them
for alarm in alarms:
    cloudwatch.put_metric_alarm(
        AlarmName=alarm["name"],
        AlarmDescription=alarm["text"],
        Namespace=alarm["namespace"],
        MetricName=alarm["metric"],
        Dimensions=alarm["dimensions"],
        Statistic=alarm["statistic"],
        Period=300,                                 # look at 5 minutes together
        EvaluationPeriods=1,
        Threshold=alarm["limit"],
        ComparisonOperator="GreaterThanThreshold",
        TreatMissingData="notBreaching",            # no run = no alarm
        AlarmActions=[topic_arn])
    print("Alarm ready:", alarm["name"])
