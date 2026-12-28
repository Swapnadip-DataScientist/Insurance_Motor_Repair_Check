"""
DATA DRIFT
Is the training data still like the repairs of today?

PSI (Population Stability Index) compares the share of each group, then and now:
    PSI = sum of (share now - share in training) * log(share now / share in training)
0 = the same. Common limits: below 0.10 is fine, 0.10 to 0.25 is worth a look, above 0.25 is a clear change.
"""
import numpy as np
import pandas as pd

WATCH_LIMIT = 0.10
ALERT_LIMIT = 0.25
COLUMNS = ["make", "damage_level", "damage_area", "number_of_parts", "car_age", "quoted_cost"]
MANY_VALUES = ["car_age", "quoted_cost"]        # these are put into 5 groups first


def make_groups(train_df, now_df, column):
    """Five groups with about the same number of training repairs. Today's repairs use the same limits."""
    if column not in MANY_VALUES:
        return train_df[column], now_df[column]
    limits = train_df[column].quantile([0.2, 0.4, 0.6, 0.8]).round().astype(int).unique()
    bins = [-np.inf, *limits, np.inf]
    names = [f"up to {limits[0]}", *[f"above {low} to {high}" for low, high in zip(limits, limits[1:])],
             f"above {limits[-1]}"]
    return pd.cut(train_df[column], bins, labels=names), pd.cut(now_df[column], bins, labels=names)


def measure_drift(train_df, now_df):
    rows = []
    for column in COLUMNS:
        train_groups, now_groups = make_groups(train_df, now_df, column)
        share_df = pd.DataFrame({"training": train_groups.value_counts(normalize=True),
                                 "now": now_groups.value_counts(normalize=True)}).fillna(0)
        safe_df = share_df.clip(lower=0.0001)           # log of 0 is not possible
        psi = ((safe_df["now"] - safe_df["training"]) * np.log(safe_df["now"] / safe_df["training"])).sum()

        biggest = (share_df["now"] - share_df["training"]).abs().idxmax()
        status = "OK" if psi < WATCH_LIMIT else "WATCH" if psi < ALERT_LIMIT else "ALERT"
        rows.append({"column": column, "psi": round(psi, 3), "status": status,
                     "biggest_change": f"{biggest}: {share_df.loc[biggest, 'training']:.1%}"
                                       f" -> {share_df.loc[biggest, 'now']:.1%}"})
    return pd.DataFrame(rows)
