import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.responses import FileResponse   # replaces the RedirectResponse import

from app.schemas import Borrower
from src.features import add_features

MODELS = Path(__file__).resolve().parent.parent / "models"
STATIC = Path(__file__).resolve().parent / "static"
model = joblib.load(MODELS / "model.joblib")
cfg = json.load(open(MODELS / "config.json"))
caps = json.load(open(MODELS / "caps.json"))

FIELD_MAP = {
    "utilization": "RevolvingUtilizationOfUnsecuredLines",
    "age": "age",
    "past_due_30_59": "NumberOfTime30-59DaysPastDueNotWorse",
    "past_due_60_89": "NumberOfTime60-89DaysPastDueNotWorse",
    "times_90_days_late": "NumberOfTimes90DaysLate",
    "debt_ratio": "DebtRatio",
    "monthly_income": "MonthlyIncome",
    "open_credit_lines": "NumberOfOpenCreditLinesAndLoans",
    "real_estate_loans": "NumberRealEstateLoansOrLines",
    "dependents": "NumberOfDependents",
}
LATE_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]
GROUPS = {
    "Payment history": LATE_COLS + ["total_late", "weighted_late", "late_code_flag"],
    "Credit utilization": ["RevolvingUtilizationOfUnsecuredLines", "over_limit"],
    "Age": ["age"],
    "Income and household": ["MonthlyIncome", "income_per_dependent",
                             "income_missing", "NumberOfDependents"],
    "Debt burden": ["DebtRatio"],
    "Credit accounts": ["NumberOfOpenCreditLinesAndLoans", "NumberRealEstateLoansOrLines"],
}

app = FastAPI(title="Credit Risk API")

@app.get("/", include_in_schema=False)
def root():
    return FileResponse(STATIC / "index.html")

def prepare(b: Borrower) -> pd.DataFrame:
    row = {col: getattr(b, field) for field, col in FIELD_MAP.items()}
    df = pd.DataFrame([row]).astype(float)           # None -> NaN
    for c in LATE_COLS:                              # same as basic_clean
        df[c] = df[c].replace([96, 98], np.nan)
    for col, cap in caps.items():                    # same train-fitted caps
        df[col] = df[col].clip(upper=cap)
    df = add_features(df)
    return df[cfg["features"]]                       # same column order

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(b: Borrower):
    X = prepare(b)
    p = float(model.predict_proba(X)[:, 1][0])
    contribs = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0][:-1]
    by_feature = dict(zip(X.columns, contribs))
    grouped = {g: sum(by_feature[c] for c in cols) for g, cols in GROUPS.items()}
    top = sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)[:3]
    return {
        "default_probability": round(p, 4),
        "threshold": cfg["threshold"],
        "decision": "decline" if p >= cfg["threshold"] else "approve",
        "top_risk_factors": [
            {"factor": g, "impact": round(float(v), 3)} for g, v in top if v > 0
        ],
    }