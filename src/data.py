import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "SeriousDlqin2yrs"
LATE_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]
CAP_COLS = ["RevolvingUtilizationOfUnsecuredLines", "DebtRatio", "MonthlyIncome"]

def load_raw(path):
    return pd.read_csv(path, index_col=0)

def basic_clean(df):
    df = df[df["age"] >= 18].copy()
    for c in LATE_COLS:
        df[c] = df[c].replace([96, 98], np.nan)
    return df

def split(df):
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

def fit_caps(X_train, q=0.99):
    return X_train[CAP_COLS].quantile(q).to_dict()

def apply_caps(X, caps):
    X = X.copy()
    for col, cap in caps.items():
        X[col] = X[col].clip(upper=cap)
    return X