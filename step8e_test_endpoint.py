"""
STEP 8e - TEST THE LIVE ENDPOINT
Compares 100 answers of the live endpoint with the model on the laptop.
"""
import xgboost as xgb

from config import ENDPOINT
from endpoint_check import endpoint_matches_model

model = xgb.Booster()
model.load_model("model/repair_cost_model.json")
print("Result:", "MATCH" if endpoint_matches_model(ENDPOINT, model) else "DIFFERENT - do not use the endpoint")
