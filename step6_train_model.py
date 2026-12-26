"""
STEP 6 - TRAIN AND COMPARE MODELS
Three methods learn the repair cost: a simple average, Random Forest and XGBoost.
Each learns twice: from all paid repairs, and from surveyed repairs only.
They are compared on the validation part. The test part is not used here.

Run:    python step6_train_model.py
Output: model/repair_cost_model.json  (the better XGBoost model)
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from features import build_features

MODEL_FILE = "model/repair_cost_model.json"


def predict_average(train_df, validation_df):
    """Simple guess: average cost for the same make and damage level."""
    average_df = train_df.groupby(["make", "damage_level"], as_index=False)["claims_paid_amt"].mean()
    result_df = validation_df[["make", "damage_level"]].merge(average_df, on=["make", "damage_level"], how="left")
    return result_df["claims_paid_amt"].fillna(train_df["claims_paid_amt"].mean()).to_numpy()


def train(model, train_df):
    """Learn the log of the cost, so 10% error counts the same on small and big repairs."""
    model.fit(build_features(train_df), np.log(train_df["claims_paid_amt"]))
    return model


def predict(model, repair_df):
    """exp turns the log back into BHD."""
    return np.exp(model.predict(build_features(repair_df)))


def measure(paid, predicted):
    error = np.abs(predicted - paid)
    return {"mae_bhd": round(error.mean(), 1), "error_percent": round((error / paid).mean() * 100, 1)}


if __name__ == "__main__":
    all_df = pd.read_parquet("data/split/train.parquet")
    validation_df = pd.read_parquet("data/split/validation.parquet")

    # check only on surveyed repairs, because there the price was checked by a surveyor
    validation_df = validation_df[validation_df["surveyed"] == "Y"]
    paid = validation_df["claims_paid_amt"].to_numpy()
    surveyed_df = all_df[all_df["surveyed"] == "Y"]

    results = []
    xgboost_models = {}
    for data_name, train_df in {"all paid": all_df, "surveyed only": surveyed_df}.items():
        random_forest = train(RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=42), train_df)

        # absolute error is not pulled much by the repairs that were paid too high
        xgboost = train(XGBRegressor(
            n_estimators=400, max_depth=4, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
            objective="reg:absoluteerror", random_state=42), train_df)
        xgboost_models[data_name] = xgboost

        predictions = {"simple average": predict_average(train_df, validation_df),
                       "Random Forest": predict(random_forest, validation_df),
                       "XGBoost": predict(xgboost, validation_df)}
        for method, predicted in predictions.items():
            results.append({"method": method, "learned_from": data_name,
                            "repairs": len(train_df), **measure(paid, predicted)})

    result_df = pd.DataFrame(results).sort_values("error_percent")
    print(f"Checked on {len(validation_df):,} surveyed repairs, July to September 2024\n")
    print(result_df.to_string(index=False))

    best = result_df[result_df["method"] == "XGBoost"].iloc[0]
    os.makedirs("model", exist_ok=True)
    xgboost_models[best["learned_from"]].get_booster().save_model(MODEL_FILE)
    print(f"\nSaved XGBoost, learned from: {best['learned_from']} -> {MODEL_FILE}")
