# Motor Repair Cost Check

Checks every night whether a garage's repair quotation is too high or too low, and gives the surveyor a question to ask.
The surveyor decides. Nothing is approved or rejected automatically. All data is synthetic.

## Flow
SQL tables -> join -> Parquet -> S3 `new_claims/` -> Lambda (rules + SageMaker endpoint) -> S3 `results/` -> SQL table `t_claim_ml_result`

## Model
- XGBoost predicts the normal parts + labour cost from make, car age, damage area, damage level and damaged parts
- The quotation, the garage and personal data are not used as model columns
- Split by date: training to June 2024, validation July to September, test October to December
- Normal range: 0.81 to 1.26 times the expected cost, set on validation

## Final test (848 surveyed repairs)
| | XGBoost | Simple average |
|---|---|---|
| MAE | BHD 35.9 | 61.4 |
| Error in % | 8.5 | 19.5 |

HIGH flag: precision 87%, recall 93%, F1 90%.

## Steps
1 create data, 2 join, 3 Parquet and S3, 4 EDA, 5 split by date, 6 train, 7 evaluate,
8a-8e role, register, approve, endpoint, test, 9a-9c Lambda, nightly run, load to SQL, 10 monitor

## Known limits
- Synthetic prices follow a clear pattern, so expect weaker results on real data
- The model trusts the damage level and the list of parts. It can't see that a garage added a part that isn't damaged
- LOW flags are right only about half of the time
- "Surveyed" is known per claim, not per cover
- A claim without an active policy is removed in step 2 and must be handled by the claims system
- Total loss and excess of loss are outside this check
