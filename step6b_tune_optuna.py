"""
STEP 6b - SEARCH FOR BETTER SETTINGS WITH OPTUNA
Uses two time windows inside the training period. Validation and test are not used here:
    learn until December 2023 -> check January to March 2024
    learn until March 2024    -> check April to June 2024

Every trial is saved in MLflow, in the experiment motor-repair-cost-tuning.

Run:    python step6b_tune_optuna.py   (takes several minutes)
"""
import numpy as np
import optuna
import pandas as pd
from xgboost import XGBRegressor

from config import PROJECT
from features import build_features
from mlflow_log import data_version, log_run

NUMBER_OF_TRIALS = 40
MIN_IMPROVEMENT = 0.1                       # percentage points, less is only luck
CURRENT = {"n_estimators": 400, "max_depth": 4, "learning_rate": 0.08, "subsample": 0.8,
           "colsample_bytree": 0.8, "min_child_weight": 1}        # the settings of step 6

TRAIN_FILE = "data/split/train.parquet"
train_df = pd.read_parquet(TRAIN_FILE)
data_details = {"train_rows": len(train_df), "data_version": data_version(TRAIN_FILE)}
feature_df = build_features(train_df)
log_cost = np.log(train_df["claims_paid_amt"])

windows = []
for learn_end, check_end in [("2023-12-31", "2024-03-31"), ("2024-03-31", "2024-06-30")]:
    # as in step 5: only repairs that were already paid when the period ended
    learn = (train_df["report_date"] <= learn_end) & (train_df["payment_date"] <= learn_end)
    check = ((train_df["report_date"] > learn_end) & (train_df["report_date"] <= check_end)
             & (train_df["payment_date"] <= check_end) & (train_df["surveyed"] == "Y"))
    windows.append((learn, check))


def average_error(settings):
    errors = []
    for learn, check in windows:
        model = XGBRegressor(**settings, objective="reg:absoluteerror", random_state=42)
        model.fit(feature_df[learn], log_cost[learn])
        expected = np.exp(model.predict(feature_df[check]))
        paid = train_df.loc[check, "claims_paid_amt"]
        errors.append(((expected - paid).abs() / paid).mean() * 100)
    return np.mean(errors)


def save_in_mlflow(run_name, settings, error):
    log_run(run_name, settings, data_details, {"error_percent": error}, experiment=f"{PROJECT}-tuning")


def try_settings(trial):
    settings = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
        "max_depth": trial.suggest_int("max_depth", 3, 6),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20)}
    error = average_error(settings)
    save_in_mlflow(f"trial {trial.number + 1}", settings, error)
    return error


optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(try_settings, n_trials=NUMBER_OF_TRIALS)

current_error = average_error(CURRENT)
save_in_mlflow("settings of step 6", CURRENT, current_error)
improvement = current_error - study.best_value
print(f"Settings of step 6:   {current_error:.2f}% error")
print(f"Best of {NUMBER_OF_TRIALS} trials:    {study.best_value:.2f}% error")
print("Best settings:", {name: round(value, 3) for name, value in study.best_params.items()})
if improvement < MIN_IMPROVEMENT:
    print(f"\nDECISION: keep step 6. The gain is only {improvement:.2f} points.")
else:
    print(f"\nDECISION: the new settings are {improvement:.2f} points better. "
          "Use them for the next model version, and test it on newer months.")
