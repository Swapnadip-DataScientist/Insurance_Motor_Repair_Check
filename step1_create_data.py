"""
STEP 1 - CREATE DATA
Creates six motor claim tables with invented data and saves them in one database.

Run:    python step1_create_data.py
Output: data/motor_repair.db       (the six tables)
        data/quotation_answers.csv (which quotations were made too high or too low.
                                    Use it only for checking, never for training)
"""
import os
import random
import sqlite3
from datetime import timedelta

import numpy as np
import pandas as pd

# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------
DATABASE = "data/motor_repair.db"
ANSWER_FILE = "data/quotation_answers.csv"
LAST_DAY = pd.Timestamp("2024-12-31")       # nothing is known after this day

CLAIMS_PER_YEAR = {2023: 18000, 2024: 22000}
NUMBER_OF_POLICIES = 80000

HIGH_PRICE_SHARE = 0.10                     # quotations that are too high
LOW_PRICE_SHARE = 0.03                      # quotations that are too low
SURVEY_LIMIT = 500                          # BHD, a survey is done above this
SMALL_CLAIM_SURVEY_SHARE = 0.05             # some small claims are surveyed too
TOTAL_LOSS_SHARE = 0.02                     # own damage claims where the car cannot be repaired

random.seed(42)
np.random.seed(42)

# Monday = 0 ... Sunday = 6
DAY_WEIGHT = {0: 1.0, 1: 1.0, 2: 1.0, 3: 0.7, 4: 0.0, 5: 0.28, 6: 1.0}
MONTH_WEIGHT = {1: 0.9, 2: 0.9, 3: 0.9, 4: 0.9, 5: 1.15, 6: 1.0,
                7: 1.15, 8: 0.95, 9: 1.0, 10: 1.05, 11: 1.05, 12: 1.15}
HOLIDAYS = pd.to_datetime([
    "2023-01-01", "2023-04-20", "2023-04-22", "2023-04-23", "2023-05-01",
    "2023-06-27", "2023-06-28", "2023-06-29", "2023-07-19", "2023-09-27",
    "2023-12-16", "2023-12-17",
    "2024-01-01", "2024-04-10", "2024-04-11", "2024-05-01", "2024-06-16",
    "2024-06-17", "2024-06-18", "2024-07-07", "2024-07-16", "2024-09-15",
    "2024-12-16", "2024-12-17"])

# make: (price of a new car in BHD, how expensive its parts are)
CARS = {"TOYOTA": (9000, 1.0), "NISSAN": (8000, 0.95), "HYUNDAI": (7000, 0.9),
        "KIA": (7000, 0.9), "HONDA": (9000, 1.05), "FORD": (12000, 1.3),
        "LEXUS": (22000, 2.0), "BMW": (26000, 2.6), "MERCEDES": (30000, 2.8)}
CAR_SHARE = [25, 18, 14, 11, 10, 8, 6, 4, 4]

# part: (normal price in BHD, labour hours)
PARTS = {
    "FRONT": {"FRONT BUMPER": (70, 3), "HEADLAMP": (85, 1), "BONNET": (110, 4),
              "RADIATOR": (90, 3), "FRONT FENDER": (60, 3)},
    "REAR": {"REAR BUMPER": (65, 3), "TAIL LAMP": (45, 1), "BOOT LID": (120, 4),
             "REAR PANEL": (80, 6)},
    "SIDE": {"FRONT DOOR": (130, 5), "REAR DOOR": (125, 5), "SIDE MIRROR": (40, 1),
             "SIDE SKIRT": (50, 2)},
    "WINDSCREEN": {"WINDSCREEN GLASS": (75, 2)}}

# damage level: (how many parts, how strong the damage is)
DAMAGE = {"MINOR": (1, 0.8), "MEDIUM": (2, 1.0), "MAJOR": (4, 1.5)}
LABOUR_PRICE_PER_HOUR = 8
CAUSES = {1: "HIT ANOTHER CAR", 2: "HIT FROM REAR", 3: "HIT FIXED OBJECT",
          4: "HIT WHILE PARKED", 5: "STONE HIT WINDSCREEN", 6: "RIOT OR MALICIOUS DAMAGE"}
PLACES = ["MANAMA", "MUHARRAQ", "RIFFA", "ISA TOWN", "HAMAD TOWN", "SITRA", "BUDAIYA"]


def make_id(start, number):
    """Long ID saved as text, so Excel and pandas do not round it."""
    return str(start * 10**15 + number)


def yes_no(share_of_yes):
    return "Y" if random.random() < share_of_yes else "N"


def choose_car(year):
    make = random.choices(list(CARS), CAR_SHARE)[0]
    model_year = year - random.randint(0, 12)
    return make, model_year


# ------------------------------------------------------------
# TABLE 1: t_policy_detail (one row for each version of a policy)
# ------------------------------------------------------------
def create_policies():
    start_dates = pd.date_range("2021-12-01", LAST_DAY)
    start_dates = sorted(random.choices(list(start_dates), k=NUMBER_OF_POLICIES))
    policies = []           # one per policy, used only inside this script
    versions = []           # the rows of t_policy_detail
    policies_in_year = {}   # policy numbers start again from 1 every year

    for number, start in enumerate(start_dates, start=1):
        expiry = start + timedelta(days=364)
        make, model_year = choose_car(start.year)
        comprehensive = random.random() < 0.65
        age = start.year - model_year

        if comprehensive:
            sum_insured = round(CARS[make][0] * 0.9**age * random.uniform(0.9, 1.1))
            premium = round(sum_insured * 0.03 + 40, 3)
        else:
            sum_insured = 0                 # normal for third party
            premium = 55.0

        # example: MOT/COM/2024/000123 or MOT/TPL/2024/000124
        policies_in_year[start.year] = policies_in_year.get(start.year, 0) + 1
        policy_type = "COM" if comprehensive else "TPL"
        policy_number = f"MOT/{policy_type}/{start.year}/{policies_in_year[start.year]:06d}"

        row = {
            "POL_POLICY_ID": make_id(100, number),
            "POL_POLICY_NUMBER": policy_number,
            "POL_POLICY_INCEPTION_DATE": start,
            "POL_POLICY_STATUS": "EXPIRED" if expiry < LAST_DAY else "ACTIVE",
            "POD_EFFECTIVE_START_DATE": start,
            "POD_EFFECTIVE_END_DATE": expiry,
            "POD_POLICY_EXPIRY_DATE": expiry,
            "POD_SUM_INSURED_ASSURED": sum_insured,
            "POD_NET_PREMIUM": premium,
            "POD_WINDSCREEN_COVER": yes_no(0.7) if comprehensive else "N",
            "POD_RSMD_COVER": yes_no(0.4) if comprehensive else "N",
            "POD_VEHICLE_REPLACEMENT": yes_no(0.3) if comprehensive else "N",
            "POD_PA_COVER": yes_no(0.5),
            "POD_GCC_EXTENSION": yes_no(0.3)}
        policy_versions = [row]

        # 15% of comprehensive policies change during the year
        change_date = start + timedelta(days=random.randint(60, 300))
        if comprehensive and random.random() < 0.15 and change_date <= LAST_DAY:
            new_row = row.copy()
            row["POD_EFFECTIVE_END_DATE"] = change_date - timedelta(days=1)
            new_row["POD_EFFECTIVE_START_DATE"] = change_date
            new_row["POD_SUM_INSURED_ASSURED"] = round(sum_insured * 0.95)
            new_row["POD_GCC_EXTENSION"] = "Y"
            policy_versions.append(new_row)

        versions.extend(policy_versions)
        policies.append({"start": start, "make": make, "model_year": model_year,
                         "customer": number, "versions": policy_versions})

    policy_detail_df = pd.DataFrame(versions)
    detail_ids = [make_id(200, i) for i in range(1, len(policy_detail_df) + 1)]
    policy_detail_df.insert(4, "POD_POLICY_DETAIL_ID", detail_ids)
    return policies, policy_detail_df


# ------------------------------------------------------------
# DATES: when claims are reported and when the accidents happened
# ------------------------------------------------------------
def create_claim_dates():
    all_days = []
    for year, number_of_claims in CLAIMS_PER_YEAR.items():
        days_df = pd.DataFrame({"report_date": pd.date_range(f"{year}-01-01", f"{year}-12-31")})
        days_df["weight"] = (days_df["report_date"].dt.dayofweek.map(DAY_WEIGHT)
                             * days_df["report_date"].dt.month.map(MONTH_WEIGHT))
        days_df.loc[days_df["report_date"].isin(HOLIDAYS), "weight"] = 0
        share = days_df["weight"] / days_df["weight"].sum()
        days_df["claims"] = np.random.multinomial(number_of_claims, share)
        all_days.append(days_df)

    days_df = pd.concat(all_days, ignore_index=True)
    dates_df = days_df.loc[days_df.index.repeat(days_df["claims"]), ["report_date"]]
    dates_df = dates_df.sort_values("report_date").reset_index(drop=True)

    # half are reported quickly, the other half can take weeks or months
    quick = np.random.exponential(5, len(dates_df))
    slow = np.random.exponential(45, len(dates_df))
    delay = np.where(np.random.random(len(dates_df)) < 0.5, quick, slow)
    delay = np.minimum(delay, 300).astype(int)
    dates_df["loss_date"] = dates_df["report_date"] - pd.to_timedelta(delay, unit="D")
    return dates_df


def choose_policy(loss_date, policies, start_dates):
    """Choose a policy active on the loss date. 1% are wrong on purpose (already expired)."""
    first_day, last_day = loss_date - timedelta(days=364), loss_date
    if random.random() < 0.01 and loss_date > pd.Timestamp("2023-02-01"):
        first_day, last_day = loss_date - timedelta(days=394), loss_date - timedelta(days=365)
    first = start_dates.searchsorted(first_day, side="left")
    last = start_dates.searchsorted(last_day, side="right") - 1
    return policies[random.randint(first, last)]


def find_version(policy, loss_date):
    """The policy version active on the loss date. None = the policy was not active."""
    for version in policy["versions"]:
        if version["POD_EFFECTIVE_START_DATE"] <= loss_date <= version["POD_EFFECTIVE_END_DATE"]:
            return version
    return None


# ------------------------------------------------------------
# REPAIR COST AND GARAGE QUOTATION
# ------------------------------------------------------------
def choose_covers(version):
    """Which covers are used in this claim."""
    if version["POD_SUM_INSURED_ASSURED"] == 0:
        return ["TP"]                                   # never own damage
    covers = random.choices([["OD"], ["OD", "TP"], ["TP"], ["WS"]], [60, 17, 8, 15])[0]
    if covers == ["WS"] and version["POD_WINDSCREEN_COVER"] == "N":
        covers = ["OD"]
    return covers


def create_repair(cover, make, model_year, loss_year):
    """Damage, the fair repair cost and what the garage asks for."""
    if cover == "WS":
        area, level = "WINDSCREEN", "MINOR"
    else:
        area = random.choices(["FRONT", "REAR", "SIDE"], [45, 30, 25])[0]
        level = random.choices(["MINOR", "MEDIUM", "MAJOR"], [50, 35, 15])[0]

    number_of_parts, strength = DAMAGE[level]
    damaged_parts = random.sample(list(PARTS[area]), min(number_of_parts, len(PARTS[area])))
    normal_price = sum(PARTS[area][part][0] for part in damaged_parts)
    normal_hours = sum(PARTS[area][part][1] for part in damaged_parts)

    age = max(loss_year - model_year, 0)
    age_effect = max(1 - 0.03 * age, 0.6)               # older cars use cheaper parts
    fair_parts = normal_price * CARS[make][1] * age_effect * strength * random.gauss(1, 0.12)
    fair_hours = normal_hours * strength * random.gauss(1, 0.10)

    # the garage quotation: most are normal, some too high, a few too low
    number = random.random()
    if number < HIGH_PRICE_SHARE:
        quotation_type, change = "HIGH", random.uniform(1.3, 1.8)
    elif number < HIGH_PRICE_SHARE + LOW_PRICE_SHARE:
        quotation_type, change = "LOW", random.uniform(0.5, 0.7)
    else:
        quotation_type, change = "NORMAL", random.uniform(0.95, 1.10)

    return {"area": area, "level": level, "parts": ", ".join(damaged_parts),
            "fair_parts": round(fair_parts, 3),
            "fair_labour": round(fair_hours * LABOUR_PRICE_PER_HOUR, 3),
            "quoted_parts": round(fair_parts * change, 3),
            "quoted_hours": round(fair_hours * change, 1),
            "quoted_labour": round(round(fair_hours * change, 1) * LABOUR_PRICE_PER_HOUR, 3),
            "quotation_type": quotation_type}


# ------------------------------------------------------------
# THE OTHER FIVE TABLES
# ------------------------------------------------------------
def create_claims(policies, dates_df):
    start_dates = pd.DatetimeIndex([policy["start"] for policy in policies])
    claims, risks, reserves, payments, stakes, answers = [], [], [], [], [], []
    claims_in_year = {}     # claim numbers start again from 1 every year

    def add_stake(claim_id, code, name, role):
        stakes.append({"CPY_CLM_CLAIM_ID": claim_id,
                       "CPY_CLAIM_PARTY_ID": make_id(500, len(stakes) + 1),
                       "CPY_PTY_PARTY_CODE": code, "CPY_PTY_PARTY_NAME": name,
                       "CPY_SHR_STAKE_HOLDER_FN_CODE": role})
        return stakes[-1]["CPY_CLAIM_PARTY_ID"]

    def add_reserve(claim_id, date, cover, subtype, reason, amount, party_code, party_id):
        if date <= LAST_DAY:
            reserves.append({"RSH_CLM_CLAIM_ID": claim_id, "RSH_CREATED_DATE": date,
                             "RSH_RESERVE_TYPE": cover, "RSH_RESERVE_SUBTYPE": subtype,
                             "RSH_REASON": reason, "RSH_RESERVE_AMOUNT": round(amount, 3),
                             "RSH_PARTY_CODE": party_code, "RSH_PARTY_ID": party_id})

    def add_payment(claim_id, date, cover, purpose, amount, in_or_out="OUT", reserve_type=None):
        payments.append({"CPT_CLM_CLAIM_ID": claim_id,
                         "CPT_CLAIM_PAYMENT_ID": make_id(600, len(payments) + 1),
                         "CPT_PAYMENT_AMOUNT": round(amount, 3),
                         "CPT_PAYMENT_IN_OUT_INDICATOR": in_or_out,
                         "CPT_PAYMENT_PURPOSE": purpose,
                         "CPT_RESERVE_TYPE": reserve_type or cover,
                         "CPT_APPROVED_DATE": date, "CPT_IMPACTED_COVER_CODE": cover})

    for number, (report_date, loss_date) in enumerate(
            zip(dates_df["report_date"], dates_df["loss_date"]), start=1):
        claim_id = make_id(300, number)
        year = report_date.year
        claims_in_year[year] = claims_in_year.get(year, 0) + 1
        policy = choose_policy(loss_date, policies, start_dates)
        version = find_version(policy, loss_date)
        policy_is_active = version is not None
        version = version or policy["versions"][-1]

        covers = choose_covers(version)
        if covers == ["WS"]:
            cause_id = 5
        elif covers == ["TP"] or covers == ["OD", "TP"]:
            cause_id = 1                                # our driver hit another car
        else:
            cause_id = random.choices([2, 3, 4, 6], [35, 35, 28, 2])[0]
        country = random.choices(["BAHRAIN", "SAUDI ARABIA"], [97, 3])[0]
        place = random.choice(PLACES) if country == "BAHRAIN" else "KHOBAR"

        # people and companies in the claim
        garage = f"{random.randint(1, 60):03d}"
        supplier = f"{random.randint(1, 15):03d}"
        add_stake(claim_id, f"CUS{policy['customer']:06d}", f"CUSTOMER {policy['customer']:06d}", "INSURED")
        garage_id = add_stake(claim_id, f"GAR{garage}", f"GARAGE {garage}", "GARAGE")
        parts_from_supplier = random.random() < 0.70
        if parts_from_supplier:
            parts_code = f"SUP{supplier}"
            parts_id = add_stake(claim_id, parts_code, f"SUPPLIER {supplier}", "SUPPLIER")
        else:
            parts_code, parts_id = f"GAR{garage}", garage_id

        quotation_date = report_date + timedelta(days=random.randint(0, 4))
        approval_date = quotation_date + timedelta(days=random.randint(1, 10))
        payment_date = approval_date + timedelta(days=random.randint(5, 45))
        is_paid = policy_is_active and payment_date <= LAST_DAY

        estimated_amount = 0
        paid_out, paid_in = 0, 0
        claim_needs_survey = False

        for cover in covers:
            # third party cover = the other car, not the insured car
            if cover == "TP":
                make, model_year = choose_car(loss_date.year)
                sum_insured, deductible = 0, 0
            else:
                make, model_year = policy["make"], policy["model_year"]
                sum_insured = version["POD_SUM_INSURED_ASSURED"]
                deductible = 0 if cover == "WS" else random.choice([25, 50, 100])

            repair = create_repair(cover, make, model_year, loss_date.year)
            total_loss = cover == "OD" and random.random() < TOTAL_LOSS_SHARE
            if total_loss:                      # repair would cost 60% to 90% of the car value
                repair_cost = sum_insured * random.uniform(0.6, 0.9)
                repair["quoted_parts"] = round(repair_cost * 0.8, 3)
                repair["quoted_labour"] = round(repair_cost * 0.2, 3)
                repair["quoted_hours"] = round(repair["quoted_labour"] / LABOUR_PRICE_PER_HOUR, 1)
                repair["fair_parts"] = repair["quoted_parts"]
                repair["fair_labour"] = repair["quoted_labour"]
                repair["quotation_type"] = "TOTAL LOSS"
            quotation = repair["quoted_parts"] + repair["quoted_labour"]
            surveyed = quotation > SURVEY_LIMIT or random.random() < SMALL_CLAIM_SURVEY_SHARE
            claim_needs_survey = claim_needs_survey or surveyed
            quotation_is_known = quotation_date <= LAST_DAY
            estimated_amount += quotation

            risks.append({
                "CRK_CLM_CLAIM_ID": claim_id, "CRK_COVER_CODE": cover,
                "CRK_SUM_INSURED": sum_insured, "CRK_DEDUCTIBLE": deductible,
                "CRK_VEHICLE_MAKE": make, "CRK_MODEL_YEAR": model_year,
                "CRK_DAMAGE_AREA": repair["area"],
                "CRK_DAMAGE_LEVEL": "TOTAL LOSS" if total_loss else repair["level"],
                "CRK_DAMAGED_PARTS": repair["parts"],
                "CRK_QUOTED_PARTS_AMOUNT": repair["quoted_parts"] if quotation_is_known else None,
                "CRK_QUOTED_LABOUR_HOURS": repair["quoted_hours"] if quotation_is_known else None,
                "CRK_QUOTED_LABOUR_AMOUNT": repair["quoted_labour"] if quotation_is_known else None,
                "CRK_LOSS_CAUSE": CAUSES[cause_id], "CRK_LOSS_COUNTRY": country})
            answers.append({"CRK_CLM_CLAIM_ID": claim_id, "CRK_COVER_CODE": cover,
                            "quotation_type": repair["quotation_type"],
                            "fair_cost": round(repair["fair_parts"] + repair["fair_labour"], 3)})

            # a surveyor corrects the price, without a survey the quotation is accepted
            if surveyed:
                approved_parts = repair["fair_parts"] * random.uniform(0.97, 1.05)
                approved_labour = repair["fair_labour"] * random.uniform(0.97, 1.05)
            else:
                approved_parts = repair["quoted_parts"]
                approved_labour = repair["quoted_labour"]

            add_reserve(claim_id, quotation_date, cover, "PARTS", "QUO",
                        repair["quoted_parts"], f"GAR{garage}", garage_id)
            add_reserve(claim_id, quotation_date, cover, "LABOUR", "QUO",
                        repair["quoted_labour"], f"GAR{garage}", garage_id)
            if policy_is_active and not total_loss:
                add_reserve(claim_id, approval_date, cover, "PARTS", "LPO",
                            approved_parts, parts_code, parts_id)
                add_reserve(claim_id, approval_date, cover, "LABOUR", "WO",
                            approved_labour, f"GAR{garage}", garage_id)

            if is_paid:
                if total_loss:
                    cost = sum_insured
                    add_payment(claim_id, payment_date, cover, "TOTAL LOSS", cost)
                else:
                    cost = approved_parts + approved_labour
                    add_payment(claim_id, payment_date, cover, "PARTS", approved_parts)
                    add_payment(claim_id, payment_date, cover, "LABOUR", approved_labour)
                paid_out += cost
                if deductible > 0:                      # the customer pays this part
                    customer_part = min(deductible, cost)
                    add_payment(claim_id, payment_date, cover, "DEDUCTIBLE", customer_part, "IN")
                    paid_in += customer_part

        # extra covers have no repair quotation
        extra_covers = []
        if "OD" in covers and version["POD_VEHICLE_REPLACEMENT"] == "Y" and random.random() < 0.5:
            extra_covers.append(("VR", random.randint(3, 10) * 10))
        if covers != ["WS"] and version["POD_PA_COVER"] == "Y" and random.random() < 0.01:
            extra_covers.append(("PA", random.randint(2, 20) * 50))
        for cover, amount in extra_covers:
            risks.append({"CRK_CLM_CLAIM_ID": claim_id, "CRK_COVER_CODE": cover,
                          "CRK_SUM_INSURED": 0, "CRK_DEDUCTIBLE": 0,
                          "CRK_LOSS_CAUSE": CAUSES[cause_id], "CRK_LOSS_COUNTRY": country})
            if is_paid:
                add_payment(claim_id, payment_date, cover, "BENEFIT", amount)
                paid_out += amount

        if claim_needs_survey:
            surveyor = f"{random.randint(1, 12):03d}"
            surveyor_id = add_stake(claim_id, f"SUR{surveyor}", f"SURVEYOR {surveyor}", "SURVEYOR")
            add_reserve(claim_id, approval_date, "EXPENSE", "SURVEY", "SURV", 25,
                        f"SUR{surveyor}", surveyor_id)
            if is_paid:
                add_payment(claim_id, payment_date, covers[0], "SURVEY FEE", 25, "OUT", "EXPENSE")

        if not policy_is_active:
            status = "REJECTED"
        elif is_paid:
            status = "CLOSED"
        else:
            status = "OPEN"

        claims.append({
            "CLM_CLAIM_ID": claim_id,
            "CLM_CLAIM_NUMBER": f"CLM/MOT/{year}/{claims_in_year[year]:06d}",
            "CLM_POL_POLICY_ID": version["POL_POLICY_ID"],
            "CLM_POL_POLICY_NUMBER": version["POL_POLICY_NUMBER"],
            "CLM_STATUS": status, "CLM_LOSS_DATE": loss_date,
            "CLM_CLAIM_INTIMATION_DATE": report_date, "CLM_CREATED_DATE": report_date,
            "CLM_PRIMARY_CAUSE_ID": cause_id,
            "CLM_ACCIDENT_LOCATION": f"{place} - {'/'.join(covers)} - {CAUSES[cause_id]}",
            "CLM_CLAIM_BRANCH": random.choice(["MAIN", "NORTH", "SOUTH"]),
            "CLM_CLAIM_ESTIMATED_AMOUNT": round(estimated_amount, 3) if quotation_date <= LAST_DAY else None,
            "CLM_CLAIM_SETTLED_AMOUNT": round(paid_out - paid_in, 3) if is_paid else None})

    tables = {"t_claim": pd.DataFrame(claims), "t_claim_risk": pd.DataFrame(risks),
              "t_claim_reserve": pd.DataFrame(reserves), "t_claim_payment": pd.DataFrame(payments),
              "t_stake": pd.DataFrame(stakes)}
    return tables, pd.DataFrame(answers)


# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------
def save_tables(tables, answers_df):
    os.makedirs("data", exist_ok=True)
    connection = sqlite3.connect(DATABASE)
    for table_name, table_df in tables.items():
        table_df = table_df.copy()
        for column in table_df.columns:
            if column.endswith("_DATE"):
                table_df[column] = table_df[column].dt.strftime("%Y-%m-%d")
        table_df.to_sql(table_name, connection, if_exists="replace", index=False)
        print(f"{table_name:<18}{len(table_df):>9,} rows")
    connection.close()
    answers_df.to_csv(ANSWER_FILE, index=False)


if __name__ == "__main__":
    print("Creating data, please wait...")
    policies, policy_detail_df = create_policies()
    dates_df = create_claim_dates()
    tables, answers_df = create_claims(policies, dates_df)
    tables["t_policy_detail"] = policy_detail_df
    save_tables(tables, answers_df)
    print("Saved in", DATABASE)
