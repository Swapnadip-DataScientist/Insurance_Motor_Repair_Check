> **Disclaimer:** All data in this repository is synthetic, so that no personal data has to be processed. No customer, policy, claim or garage data from any insurance company is used. This is not a statement of legal compliance: use with real claims needs its own data protection review, for example under the Personal Data Protection Law (PDPL). The business logic is based on the author's professional experience in motor insurance. This repository is an independent build and is not the code of any employer or client.

# Motor Claims Repair Cost Check & Surveyor Decision Support

A nightly AWS batch that checks garage repair quotations in motor claims. It predicts the normal repair cost, flags quotations that look too high or too low, and gives the surveyor a question to ask.

**The surveyor always decides.** The system does not approve, reject or accuse anyone of fraud.

| Quoted | Expected | Normal range | Result | Question |
|---|---|---|---|---|
| BHD 300 | BHD 177 | BHD 144 to 222 | `HIGH` | Can the garage explain the parts and labour? |

## Contents
1. [Business problem](#1-business-problem)
2. [Results](#2-results)
3. [Architecture](#3-architecture)
4. [Model](#4-model)
5. [Policy rules](#5-policy-rules)
6. [Project structure](#6-project-structure)
7. [Setup](#7-setup)
8. [Run and deploy](#8-run-and-deploy)
9. [Monitoring](#9-monitoring)
10. [Operations](#10-operations)
11. [Security and privacy](#11-security-and-privacy)
12. [Testing](#12-testing)
13. [Known limits](#13-known-limits)

## 1. Business problem
Motor claims are assessed through internal claims review and surveys, depending on the size, complexity and financial exposure of the claim. Smaller claims are often settled without a survey, so an overpriced quotation can go unnoticed.

This project compares every garage quotation with an ML-predicted repair cost before settlement, and supports claims officers and surveyors in their assessment.

| Result | Meaning | Action |
|---|---|---|
| `HIGH` | Quotation is above the normal range | Ask the garage to explain parts and labour |
| `NORMAL` | Quotation is inside the normal range | No price question |
| `LOW` | Quotation is below the normal range | Check whether damage is missing |
| `CHECK` | Unknown make or part, or a missing or impossible value | A person checks it, the model gives no price |

## 2. Results
Final test on 848 surveyed repairs from the latest three months, which the model never saw in training. Synthetic data.

| Expected cost | XGBoost | Simple average |
|---|---|---|
| MAE | **BHD 36.3** | BHD 61.4 |
| RMSE | **BHD 54.8** | BHD 91.0 |
| MAPE | **8.6%** | 19.5% |

| `HIGH` flag | Result |
|---|---|
| Precision | 86.5% (90 of 104 flags were right) |
| Recall | 92.8% (90 of 97 overpriced quotations were found) |
| F1 | 89.6% |

The simple average is the mean cost for the same make and damage level. With only 97 overpriced quotations in this test, the real values could be about 79 to 92% for precision and 86 to 97% for recall.

### What counts as overpriced
| Question | Answer |
|---|---|
| How were overpriced cases created? | Step 1 sets a fair cost for each repair. 10% of the quotations are then made 30 to 80% higher, and 3% are made 30 to 50% lower |
| How is the label set in the final test? | A quotation is overpriced if it is more than 20% above the amount paid after the survey |
| Is the label independent of the model? | Yes. It uses only the quotation and the paid amount. The synthetic cases were created before any model was trained |
| How was the `HIGH` limit set? | From validation: 97.5% of the surveyed repairs were paid below 1.25 to 1.26 times the expected cost. It was fixed before the test |

### Results by group
Most surveyed claims are large, but the system also checks small claims without a survey. So the test period was also measured by group. The truth here is the fair cost from step 1, which exists only for synthetic data. That is why the numbers differ from the final test above.

| Group | Repairs | Error in % | Precision | Recall |
|---|---|---|---|---|
| All test repairs | 4,380 | 8.3 | 94% (409 of 436) | 92% (409 of 444) |
| Surveyed claims | 848 | 7.6 | 93% (97 of 104) | 92% (97 of 105) |
| Claims without a survey | 3,532 | 8.5 | 94% (312 of 332) | 92% (312 of 339) |
| Luxury cars | 641 | 10.0 | 88% (61 of 69) | 91% (61 of 67) |
| Other cars | 3,739 | 8.1 | 95% (348 of 367) | 92% (348 of 377) |
| Quoted up to BHD 100 | 1,660 | 8.8 | 88% (72 of 82) | 83% (72 of 87) |
| Quoted BHD 100 to 500 | 2,207 | 8.2 | 96% (268 of 279) | 95% (268 of 283) |
| Quoted above BHD 500 | 513 | 7.3 | 92% (69 of 75) | 93% (69 of 74) |

With real data, claims without a survey have no reliable truth. A random sample of them must be checked by a person.

## 3. Architecture
```mermaid
flowchart LR
    A["SQL claim tables"] --> B["Join and Parquet file"]
    B --> C["S3 new_claims/"]
    C -->|"upload complete"| D["Lambda"]
    D --> E["Policy rules"]
    D --> F["SageMaker endpoint"]
    D --> G["S3 results/"]
    G --> H["SQL result table with SHAP reasons"]
    H --> I["Surveyor"]
    D --> J["CloudWatch logs and email alarms"]
    K["Training, step 6 and 7"] --> L["MLflow records"]
    K --> M["SageMaker Model Registry, a person approves"]
    M -->|"100 repairs must match"| F
    H --> N["Drift and accuracy checks"]
    N --> O["Grafana"]
    J --> O
```

| Decision | Reason |
|---|---|
| Nightly batch, not real time | Quotations wait for a survey or approval anyway, and a batch is simpler and cheaper |
| S3 event starts the Lambda | It runs exactly when the file is complete, not at a fixed time |
| Rules separate from the model | A policy rule can change without retraining |
| Serverless endpoint | No server runs all day for one batch per night |
| Results go to S3 first | The database does not have to be reachable from the internet |

## 4. Model
- **Data:** 40,000 synthetic claims from 2023 and 2024, of which 28,803 repairs are used for training
- **Algorithm:** XGBoost. A simple average and Random Forest were compared on the validation period
- **Target:** log of the paid parts + labour, before the deductible
- **Inputs:** make, car age, damage area, damage level, damaged parts, number of parts (32 columns)
- **Not used:** the quotation, the garage, and any personal data
- **Split by date:** training to June 2024, validation July to September 2024, test October to December 2024. In training and validation, repairs that were not yet paid when the period ended are left out, because their cost was not known on that day
- **Normal range:** set on validation, so that 95% of the surveyed repairs were paid inside it
- **Explanation:** SHAP gives the two strongest reasons for each expected cost

### Training decisions
| Topic | Decision |
|---|---|
| Model selection | Lowest percentage error on surveyed repairs of the validation period |
| Settings | 400 trees, depth 4, learning rate 0.08, 80% of rows and columns per tree |
| Loss | Absolute error, because some training repairs were paid at an inflated price and should not pull the model |
| Tuning | `step6b` searches 40 settings with Optuna. New settings are used only if they are at least 0.1 percentage points better. The best settings were 0.19 points better (8.11% against 8.30%). They are planned for the next version, because the test period was already used and a fair comparison needs newer months. The live model was not changed |
| Validation method | Final choice on one later period. The Optuna search uses two time windows inside the training period. No random cross-validation, because it would mix past and future |
| Overfitting | Shallow trees, sampling of rows and columns, and a separate test period |
| Experiment records | MLflow saves the data version, settings and scores of every training run. The test result is added in step 7, and the run id is stored with the registered model |
| Same result on every computer | The same settings can give a slightly different model on Windows and on Linux. That is why the tested model file itself is deployed, and why the test server does not train a model |
| Early stopping | Not used. The number of trees is part of the search |

## 5. Policy rules
| Rule | Message for the surveyor |
|---|---|
| Accident outside the home country without GCC extension | Cover question |
| Riot or malicious damage without riot cover | Cover question |
| Windscreen claim without windscreen cover | Cover question |
| Quotation above BHD 500 | Survey needed |
| Sum insured above BHD 20,000 | High-value car |

The policy version that was active **on the accident date** is used, not the latest one. The limits are examples.

## 6. Project structure
All Python files are in one folder, because they import each other. The step number shows the order.

**Shared code**

| File | Purpose |
|---|---|
| `config.py` | Region, names of tables, files, role and endpoint |
| `features.py` | Model columns, shared by training and Lambda |
| `rules.py` | Policy rules |
| `validation.py` | Checks columns, impossible values and duplicates in the nightly file |
| `lambda_function.py` | Nightly check in AWS |
| `endpoint_check.py` | Compares an endpoint with the tested model |
| `data_drift.py` | Compares today's repairs with the training data (PSI) |
| `monitoring_table.py` | Saves the checks of step 10 and step 12b in SQL |
| `mlflow_log.py` | Writes training runs to MLflow |

**Steps**

| Phase | Files | Purpose |
|---|---|---|
| Data | `step1` to `step3` | Create data, join tables, Parquet and S3 |
| | `step4_eda`, `step4_eda_graph` | Data exploration, tables and graphs |
| | `step5` | Split by date |
| Model | `step6`, `step7` | Train and compare, final test |
| | `step6b`, `step7b`, `step7c` | Search settings, all metrics, results by group |
| Release | `step8a` to `step8e` | Role, register, approve, test and go live, check the live endpoint |
| | `step8f` | Go back to the previous approved model |
| Nightly run | `step9a` to `step9c` | Deploy Lambda, run the batch, load results into SQL |
| | `step11` | Send 6 test claims through the live system |
| Monitoring | `step10` | Check the newest results and the data drift |
| | `step12a`, `step12b` | Simulate payments, measure performance after payment |
| | `step12a1` | Change one simulated payment by hand |
| | `step13a`, `step13b` | Create CloudWatch alarms, test them with a broken file |

**Other files**

| File | Purpose |
|---|---|
| `test_project.py`, `pytest.ini` | Tests without AWS |
| `.github/workflows/tests.yml` | Runs the tests at every push |
| `grafana/` | Dashboard, data sources and Docker file |
| `*-policy.json` | IAM permissions for the deploying user |

`data/`, `model/`, `mlflow.db` and `mlruns/` are created by the scripts and are not stored in Git.

## 7. Setup
**You need:** Python, an AWS account, and the AWS CLI configured with a user with the rights below. Docker is needed only for Grafana.

| Rights for | Where |
|---|---|
| Model, S3 and endpoint | `repair-user-policy.json` |
| Lambda | `lambda-user-policy.json` |
| Alarms and Grafana | `sns:CreateTopic`, `sns:Subscribe`, `cloudwatch:PutMetricAlarm`, `cloudwatch:GetMetricData`, `cloudwatch:ListMetrics` |

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pytest
```

> **Important:** `xgboost` must be **3.0.5**, the same version as the SageMaker image. In this project, a model saved with 3.5.0 loaded on the endpoint without an error but returned costs about 80 times too low, because the starting value of the model was not read. `step8e` found it.

## 8. Run and deploy
Run the steps in order.

| Phase | Steps | Check before you go on |
|---|---|---|
| Data | 1 to 5 | All checks show `OK` |
| Model | 6, 7 | `FINAL: PASS` |
| Release | 8a to 8e | `Result: MATCH`, 100 of 100 repairs give the same cost |
| Batch | 9a to 9c | Result file in S3 and rows in SQL |
| Live test | 11 | `RESULT: ALL OK` |
| Monitoring | 10, 12a, 12b | No `ALERT` |
| Alarms | 13a, 13b | The test email arrives |

**Release rules**
- Only a model that passes step 7 can be registered: error below 12%, precision and recall of at least 80%
- A person approves every version in the SageMaker Model Registry
- A separate test endpoint must give the same cost for 100 repairs before the live endpoint is changed
- Model, columns, normal range and test result share one model id and one S3 folder

## 9. Monitoring
| What | Where | When | Act when |
|---|---|---|---|
| Lambda error, slow run, endpoint error | CloudWatch alarm by email | At once | Any alarm |
| Number of repairs and share of HIGH | Lambda log summary | Every run | HIGH far from about 10% for several nights |
| HIGH share, prices, unknown makes | `step10`, compared with validation | Every run | Any `ALERT` |
| Data drift | `step10`, compared with the training data | Every run | PSI above 0.25, look closer from 0.10 |
| Real error and precision | `step12b` | Monthly, when repairs are paid | Error above 12%, precision below 80% |
| Missed cases | Random 10% of unflagged repairs | Monthly | Rising over several months |

CloudWatch shows whether the system runs. It cannot show whether the prices are right, so both kinds of monitoring are needed.

### Data drift
`step10` compares six columns with the training data: make, damage level, damage area, number of parts, car age and quotation. It answers one question: do today's repairs still look like the repairs the model learned from?

**PSI (Population Stability Index)** puts the change into one number. It compares the share of each group in training with the share now. 0 means no change.

```
PSI = sum of (share now - share in training) x ln(share now / share in training)
```

Example: KIA was 10.8% of the repairs in training and is 12.0% now. Its part is (0.120 - 0.108) x ln(0.120 / 0.108) = 0.0013. All makes together give 0.006.

| PSI | Status | Meaning | Example: 50% / 50% in training |
|---|---|---|---|
| Below 0.10 | `OK` | Almost the same | 60% / 40% now gives 0.04 |
| 0.10 to 0.25 | `WATCH` | Some change, take a closer look | 70% / 30% now gives 0.17 |
| Above 0.25 | `ALERT` | Clear change | 80% / 20% now gives 0.42 |

These limits are a common rule of thumb. Car age and quotation have many different values, so they are first put into five groups of about equal size.

Result for the test night of 2,061 repairs:

| Column | PSI | Biggest change | Status |
|---|---|---|---|
| Make | 0.006 | KIA: 10.8% to 12.0% | `OK` |
| Car age | 0.003 | above 10 years: 17.4% to 15.7% | `OK` |
| Damage area | 0.001 | WINDSCREEN: 6.1% to 7.0% | `OK` |
| Damage level | 0.000 | MEDIUM: 32.4% to 32.9% | `OK` |
| Number of parts | 0.000 | 2 parts: 32.4% to 32.9% | `OK` |
| Quotation | 0.000 | above BHD 64 to 103: 20.0% to 20.5% | `OK` |

**Small nights give false alerts.** In a test with random groups of 25 training repairs, 95% had at least one false `ALERT`. With 200 repairs there was none. `step10` warns below 200 repairs. In that case, compare several nights together, for example the last 30 days.

PSI shows that the data is different, not that the model is wrong. After an `ALERT`: see which group changed, check for a data error, then check the real error in `step12b`. Retrain only if the error has increased or the change is permanent.

### History of the checks
`step10` and `step12b` save every check in `t_ml_monitoring`, with the night and the model id. Running a step again for the same night replaces its rows. Step 1 creates a new database and deletes this history.

### Grafana dashboard
Grafana shows the model checks from SQL and the technical metrics from CloudWatch on one screen. It runs in Docker:
```
docker compose -f grafana/docker-compose.yml up -d
```
Open http://localhost:3000 and choose the dashboard **Motor Repair Cost Check**. The first login is `admin` / `admin`, and Grafana asks for a new password. The data sources and the dashboard are files in `grafana/`, so nothing has to be set up by hand.

| Panel | Source | Act when |
|---|---|---|
| Checks with ALERT | SQL | More than 0 |
| Real error | SQL | Above 12% |
| Real precision of HIGH | SQL | Below 80% |
| HIGH flags | SQL | Far from about 10% for several nights |
| Data drift (PSI) | SQL | Above 0.25, look closer from 0.10 |
| All checks of the newest night | SQL | Any `WATCH` or `ALERT` |
| Failed nightly runs | CloudWatch | Any error |
| Run time of the nightly check | CloudWatch | Above 90 seconds, the limit is 120 |
| Endpoint errors | CloudWatch | Any error |

SQL and CloudWatch answer different questions. CloudWatch knows that the run worked. Only the SQL checks know whether the prices were right.

Prometheus is not used. It collects metrics from services that run all the time, but this Lambda runs once a night for a few seconds. It would make sense if the check became an API that is always on.

### MLflow
```
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open http://localhost:5000. `motor-repair-cost` holds the models of step 6, `motor-repair-cost-tuning` holds the Optuna trials.

| Saved for each run | Example |
|---|---|
| Parameters | 400 trees, depth 4, learning rate 0.08, 28,803 training rows, data version |
| Metrics | Validation error 8.7%, test error 8.6%, precision 86.5%, recall 92.8% |
| Artifacts of the saved model | Model file, normal range, test score |

`step8b` stores the MLflow run id in the SageMaker Model Registry. MLflow shows how a model was made. The registry decides which model may go live. Commit the code before training, because MLflow also records the Git commit.

The records are in a local file, so only this computer can see them. A team needs a shared MLflow server with a database, S3 for the files and a login.

## 10. Operations
### What is built, and what is not
| Topic | Status |
|---|---|
| Start of the check | **Built.** The S3 upload starts the Lambda |
| Nightly export from the core system | **Not built.** The export is started by hand. In production a scheduler, such as SQL Server Agent, would do it |
| Same event twice | **Built (idempotent).** The batch id comes from the upload itself, so the same event writes the same file again and creates no duplicate |
| Same file uploaded again | **Built.** It gets a new batch id. The surveyor's table shows only the newest batch, and `t_claim_ml_result_history` keeps all loaded batches |
| Input checks | **Built.** A missing column stops the run and sends the alarm. An impossible value or a duplicate sends only that repair to a person |
| Retry | **Built in AWS.** A failed Lambda run is repeated up to two times. The input file stays in S3 |
| Alarm for errors and slow runs | **Built.** Email through CloudWatch and SNS |
| Alarm when no file arrives | **Not built.** It needs the nightly schedule first |
| Versions | **Built.** The Lambda asks which model is live and loads the normal range of exactly that model. Every result stores its model id, and SHAP uses the same model |
| Data drift and history of all checks | **Built.** A person looks at Grafana, there is no automatic message for drift |
| MLflow and Grafana | **Built**, on one computer |
| Tests at every push | **Built** with GitHub Actions. Deployment stays a manual step with approval |
| Rollback | **Script built and tested with simulated AWS.** Not yet used on the real account |
| Run time | A live run with 5 claims took 13 seconds, most of it waiting for the endpoint. The limit is 120 seconds |
| Cost | Serverless, so there is no charge for an idle server. The cost per run was not measured |

### What to do when
| Situation | What to do |
|---|---|
| A run failed | Read the Lambda log, fix the cause, upload the same file again. The surveyor sees only the newest batch |
| Lambda code, input check or rule changed | Run `step9a` again |
| New model version | Run steps 6 to 8e. The Lambda uses the new model and its normal range by itself |
| Go back to the old model (tested with simulated AWS) | Run `step8f`, then `8e`, `9b` and `9c`. It rejects the live version, tests the older approved one with 100 repairs and puts it live. The normal range goes back with it |
| Many `CHECK` results | A new make or part is common: add it and retrain |

### What is needed for production
This project runs on AWS with synthetic data. Before it is used with real claims, these parts are needed:

| Area | Needed |
|---|---|
| Schedule | A nightly start of the export and the load, and an alarm when no file arrives |
| Environments | Separate AWS accounts for development, test and production |
| Deployment | Automatic deployment after approval, with short-lived AWS access and no stored keys |
| Shared tools | MLflow and Grafana on a server with user login |
| Drift | An automatic message at `ALERT`, and a check over several nights when the volume is small |
| Database | SQL Server with limited rights for each job, instead of the SQLite file |
| Approval | A second person approves the model, not the one who trained it |
| Real data | A silent run next to the surveyors first, then new pass marks and a new normal range |
| Privacy | A data protection review and a decision about the AWS region |

## 11. Security and privacy
- Synthetic data only, created with a fixed random seed
- No names, ID numbers, phone numbers, addresses, plate or chassis numbers
- Nationality, sex, occupation and home area are never used
- Separate IAM roles for SageMaker and Lambda, each with only the rights it needs
- Logs contain counts, not claim details
- No passwords or keys in the code. GitHub Actions stops if it finds an AWS key

Before use with real claims: a data protection review, encryption keys and access rules of the company, an agreed log retention, and model approval by the business owner.

## 12. Testing
| Test | Command |
|---|---|
| Features, input checks, rules, ranges, drift, monitoring table and XGBoost version | `pytest`, also in GitHub Actions at every push |
| Endpoint gives the same cost as the offline model | `python step8e_test_endpoint.py` |
| Whole live system with 6 cases | `python step11_test_new_claim.py` |
| Alarm works | `python step13b_test_alarm.py` |

## 13. Known limits
- Synthetic prices follow a clear pattern, so expect weaker results on real data
- The model trusts the damage level and the list of parts. It cannot see that a garage added a part that is not damaged
- `LOW` flags are right only about half of the time
- "Surveyed" is known per claim, not per cover
- Claims without an active policy are removed in step 2 and must be handled by the claims system
- Total loss and excess of loss are outside this check
- The export is not scheduled, and there is no alarm for a night when no file arrives
- The final model choice uses one validation period