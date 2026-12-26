"""Turns repairs into model columns. Used in training and later in Lambda, so both do the same."""
import pandas as pd

# fixed lists, so the columns are always the same and in the same order
CATEGORIES = {
    "make": ["TOYOTA", "NISSAN", "HYUNDAI", "KIA", "HONDA", "FORD", "LEXUS", "BMW", "MERCEDES"],
    "damage_area": ["FRONT", "REAR", "SIDE", "WINDSCREEN"],
    "damage_level": ["MINOR", "MEDIUM", "MAJOR"]}

PARTS = ["FRONT BUMPER", "HEADLAMP", "BONNET", "RADIATOR", "FRONT FENDER",
         "REAR BUMPER", "TAIL LAMP", "BOOT LID", "REAR PANEL",
         "FRONT DOOR", "REAR DOOR", "SIDE MIRROR", "SIDE SKIRT", "WINDSCREEN GLASS"]


def build_features(repair_df):
    """One number column for each make, area, level and part (1 = yes, 0 = no), plus the car age."""
    feature_df = pd.DataFrame(index=repair_df.index)
    feature_df["car_age"] = repair_df["car_age"].astype(float)
    feature_df["number_of_parts"] = repair_df["number_of_parts"].astype(float)

    for column, values in CATEGORIES.items():
        for value in values:
            feature_df[f"{column}_{value}"] = (repair_df[column] == value).astype(int)

    part_lists = repair_df["damaged_parts"].fillna("").str.split(", ")
    for part in PARTS:
        feature_df[f"part_{part}"] = [int(part in parts) for parts in part_lists]

    # XGBoost does not like spaces in names
    feature_df.columns = feature_df.columns.str.replace(" ", "_").str.lower()
    return feature_df


def find_unknown_values(repair_df):
    """The model can't judge a make, part or damage level it never learned. Empty text = all known."""
    messages = pd.Series("", index=repair_df.index)
    for column, values in CATEGORIES.items():
        unknown = ~repair_df[column].isin(values)
        messages[unknown] += f"unknown {column}; "
    unknown_part = [not isinstance(parts, str) or any(part not in PARTS for part in parts.split(", "))
                    for parts in repair_df["damaged_parts"]]
    messages[unknown_part] += "unknown part; "
    missing = repair_df[["car_age", "number_of_parts", "quoted_cost"]].isna().any(axis=1)
    messages[missing] += "missing number; "
    return messages.str.removesuffix("; ")
