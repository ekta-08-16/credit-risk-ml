import json, urllib.request
import pandas as pd, joblib

model = joblib.load("models/model.joblib")
cfg = json.load(open("models/config.json"))
raw = pd.read_csv("data/processed/test.csv", index_col=0)
fe = pd.read_csv("data/processed/test_fe.csv", index_col=0)

late = ["NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTime60-89DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate"]
rows = raw[raw[late].notna().all(axis=1)].head(5)

def num(x):
    return None if pd.isna(x) else float(x)

for idx, r in rows.iterrows():
    body = {
        "utilization": float(r["RevolvingUtilizationOfUnsecuredLines"]),
        "age": int(r["age"]),
        "past_due_30_59": int(r[late[0]]),
        "past_due_60_89": int(r[late[1]]),
        "times_90_days_late": int(r[late[2]]),
        "debt_ratio": float(r["DebtRatio"]),
        "monthly_income": num(r["MonthlyIncome"]),
        "open_credit_lines": int(r["NumberOfOpenCreditLinesAndLoans"]),
        "real_estate_loans": int(r["NumberRealEstateLoansOrLines"]),
        "dependents": None if pd.isna(r["NumberOfDependents"]) else int(r["NumberOfDependents"]),
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8000/predict",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    api_p = json.load(urllib.request.urlopen(req))["default_probability"]
    local_p = round(float(model.predict_proba(fe.loc[[idx], cfg["features"]])[:, 1][0]), 4)
    print(idx, api_p, local_p, "OK" if abs(api_p - local_p) < 1e-4 else "MISMATCH")