"""
features.py - turns raw readings into the numbers the model learns from.
The SAME code is used for training and for live prediction, so they always match.
Input columns needed: loc_id, rain_mm, depth_cm (rows in time order).
"""
import pandas as pd

FEATURES = [
    "depth_cm", "depth_lag1", "depth_lag2",
    "rise_rate", "rain_mm", "rain_sum3", "rain_sum6",
]


def add_features(df):
    df = df.copy()
    g = df.groupby("loc_id")
    df["depth_lag1"] = g["depth_cm"].shift(1)
    df["depth_lag2"] = g["depth_cm"].shift(2)
    df["rise_rate"] = (df["depth_cm"] - df["depth_lag2"]) / 2          # cm per step
    df["rain_sum3"] = g["rain_mm"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["rain_sum6"] = g["rain_mm"].transform(lambda s: s.rolling(6, min_periods=1).sum())
    return df
