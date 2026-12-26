import sqlite3

CLAIM_NUMBER = "CLM/MOT/2024/019709"
COVER = "TP"
PAID_AMOUNT = 2300

connection = sqlite3.connect("data/motor_repair.db")
result = connection.execute("""
    UPDATE t_claim_payment_new
    SET claims_paid_amt = ?
    WHERE cover = ?
      AND claim_id = (SELECT CLM_CLAIM_ID FROM t_claim WHERE CLM_CLAIM_NUMBER = ?)""",
    (PAID_AMOUNT, COVER, CLAIM_NUMBER))
connection.commit()
connection.close()
print("Payments changed:", result.rowcount)