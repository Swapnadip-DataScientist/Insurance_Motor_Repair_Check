"""Saves the results of step 10 and step 12b in SQL, so that a change over time can be seen."""
import sqlite3
from datetime import datetime, timezone

from config import DATABASE, MONITORING_TABLE


def save_checks(check_df, run_date, model_id, step):
    """check_df needs the columns check_name, compare_with, current_value and status."""
    new_df = check_df[["check_name", "compare_with", "current_value", "status"]].copy()
    new_df.insert(0, "saved_at", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    new_df.insert(1, "run_date", run_date)
    new_df.insert(2, "model_id", model_id)
    new_df.insert(3, "step", step)

    connection = sqlite3.connect(DATABASE)
    connection.execute(f"""CREATE TABLE IF NOT EXISTS {MONITORING_TABLE} (
        saved_at TEXT, run_date TEXT, model_id TEXT, step TEXT,
        check_name TEXT, compare_with REAL, current_value REAL, status TEXT)""")
    # the same step for the same night again: replace the old rows
    connection.execute(f"DELETE FROM {MONITORING_TABLE} WHERE run_date = ? AND step = ?", (run_date, step))
    new_df.to_sql(MONITORING_TABLE, connection, if_exists="append", index=False)
    connection.commit()
    connection.close()
    print(f"\nSaved {len(new_df)} checks in {MONITORING_TABLE}")
