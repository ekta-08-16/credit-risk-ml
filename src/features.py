import numpy as np
import pandas as pd

LATE_30 = "NumberOfTime30-59DaysPastDueNotWorse"
LATE_60 = "NumberOfTime60-89DaysPastDueNotWorse"
LATE_90 = "NumberOfTimes90DaysLate"
LATE_COLS = [LATE_30, LATE_60, LATE_90]

def add_features(df):
    df = df.copy()
    df["late_code_flag"] = df[LATE_COLS].isna().any(axis=1).astype(int)
    df["total_late"] = df[LATE_COLS].sum(axis=1)  # NaN treated as 0
    df["weighted_late"] = (
        df[LATE_30].fillna(0) * 1
        + df[LATE_60].fillna(0) * 2
        + df[LATE_90].fillna(0) * 3
    )
    df["income_missing"] = df["MonthlyIncome"].isna().astype(int)
    df["income_per_dependent"] = df["MonthlyIncome"] / (df["NumberOfDependents"].fillna(0) + 1)
    df["over_limit"] = (df["RevolvingUtilizationOfUnsecuredLines"] > 1).astype(int)
    return df