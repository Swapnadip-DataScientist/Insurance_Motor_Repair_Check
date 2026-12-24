"Analyse the data"
import pandas as pd
import numpy as np 
from config import PAID_FILE

def show (title,table):
    print(f"\n{title}")
    print("-"*50)
    print(table.to_string())

def average_claims_paid(claims_paid_df, column):

    table = claims_paid_df.groupby(column)["claims_paid_amt"].agg(["count","mean"]).round(0).astype(int)
    table.columns = ["total_claim_count", "average_claim_cost"]
    return table

claims_paid_df = pd.read_parquet(PAID_FILE)

#1. What does a repair cost
cost_df = claims_paid_df["claims_paid_amt"].describe(percentiles=[0.05, 0.5, 0.95]).round(0).astype(int)
show("1. Real repair cost in BHD", cost_df)


# 2. What changes the cost?
claims_paid_df["age_group"] = pd.cut(claims_paid_df["car_age"], bins=[-1, 3, 7, 20],
                                     labels=["0-3 years", "4-7 years", "8+ years"])

for column in ["make", "damage_level", "damage_area", "age_group", "cover"]:
    table = average_claims_paid(claims_paid_df, column).sort_values("average_claim_cost", ascending=False)
    show(f"2. Average cost by {column}", table)


# 3. How far is the quotation from the paid cost? Surveyed repairs only
surveyed_df = claims_paid_df[claims_paid_df["surveyed"] == "Y"].copy()
surveyed_df["difference_percent"] = (surveyed_df["quoted_cost"] / surveyed_df["claims_paid_amt"] - 1) * 100
groups = pd.cut(surveyed_df["difference_percent"], bins=[-100, -20, 20, 1000],
                labels=["Quoted more than 20% too low", "Within 20%", "Quoted more than 20% too high"])

difference_df = groups.value_counts(sort=False).to_frame("repairs")
difference_df["percent"] = (difference_df["repairs"] / len(surveyed_df) * 100).round(1)
show("3. Quotation compared with paid cost (surveyed only)", difference_df)

# 4. Which garages quote high? Surveyed repairs only
surveyed_df["too_high"] = surveyed_df["difference_percent"] > 20
garage_df = surveyed_df.groupby("garage").agg(repairs=("too_high", "size"),
                                              too_high_percent=("too_high", "mean"))
garage_df["too_high_percent"] = (garage_df["too_high_percent"] * 100).round(1)
garage_df = garage_df.sort_values("too_high_percent", ascending=False)
show("4. Garages with the most high quotations (top 5)", garage_df.head(5))
show("   Garages with the fewest (last 3)", garage_df.tail(3))

# 5. Does the cost change over time?
claims_paid_df["quarter"] = claims_paid_df["report_date"].dt.to_period("Q")
show("5. Average cost by quarter", average_claims_paid(claims_paid_df, "quarter"))