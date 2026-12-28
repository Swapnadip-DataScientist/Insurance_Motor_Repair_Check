"""Checks the nightly file before the model sees it."""
import pandas as pd

from features import find_unknown_values

REQUIRED_COLUMNS = [
    "claim_id", "claim_number", "policy_number", "cover", "report_date", "garage", "make", "car_age",
    "damage_area", "damage_level", "damaged_parts", "number_of_parts", "quoted_cost", "deductible",
    "sum_insured", "loss_country", "gcc_extension", "loss_cause", "riot_cover", "windscreen_cover"]

# lowest and highest value that makes sense
ALLOWED_RANGE = {"quoted_cost": (1, 20000), "car_age": (0, 40), "number_of_parts": (1, 14),
                 "deductible": (0, 5000), "sum_insured": (0, 200000)}


def check_columns(repair_df):
    """A missing column is a problem of the whole file: stop, so that the alarm is sent."""
    missing = [column for column in REQUIRED_COLUMNS if column not in repair_df.columns]
    if missing:
        raise ValueError(f"Columns missing in the file: {missing}")


def find_problems(repair_df):
    """A wrong value is a problem of one repair. Empty text = no problem."""
    problems = find_unknown_values(repair_df).apply(lambda text: [text] if text else [])

    def add(rows, message):
        for row in repair_df.index[rows]:
            problems[row].append(message)

    for column, (lowest, highest) in ALLOWED_RANGE.items():
        number = pd.to_numeric(repair_df[column], errors="coerce")
        add(number.notna() & ~number.between(lowest, highest), f"{column} is not possible")
    add(~repair_df["cover"].isin(["OD", "TP", "WS"]), "unknown cover")
    add(repair_df.duplicated(["claim_id", "cover"], keep=False), "same repair twice in the file")
    return problems.str.join("; ")
