"""Data loading, target construction and cleaning.

Every cleaning rule here must be justified in the report.
Cutoffs marked TODO are team decisions made after EDA.
"""
import numpy as np
import pandas as pd

RAW_PATH = "data/historical_data.csv"
TARGET = "delivery_minutes"


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["created_at", "actual_delivery_time"])


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[TARGET] = (df["actual_delivery_time"] - df["created_at"]).dt.total_seconds() / 60
    return df


def drop_bad_rows(df: pd.DataFrame, max_minutes: float = None) -> pd.DataFrame:
    """Remove rows with missing target and extreme targets.

    max_minutes: TODO decide after EDA (99.9% of orders finish within ~166 min).
    """
    df = df.dropna(subset=[TARGET])
    if max_minutes is not None:
        df = df[df[TARGET] <= max_minutes]
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Hour of day and day of week from the order timestamp."""
    df = df.copy()
    df["hour"] = df["created_at"].dt.hour
    df["day_of_week"] = df["created_at"].dt.dayofweek
    return df


# TODO: derived features (decide with team / professor), e.g.
#   available_dashers = total_onshift_dashers - total_busy_dashers
#   avg_item_price    = subtotal / total_items
# Put them in a function so the Streamlit app can apply the same logic.
# Fit imputers/encoders/scalers inside a sklearn Pipeline on TRAIN data only.


def fix_invalid_values(df: pd.DataFrame) -> pd.DataFrame:
    """Set logically impossible values to NaN (imputed later in the pipeline)."""
    df = df.copy()
    for c in ["total_onshift_dashers", "total_busy_dashers",
              "total_outstanding_orders", "min_item_price"]:
        df.loc[df[c] < 0, c] = np.nan
    bad = df["min_item_price"] > df["max_item_price"]
    df.loc[bad, ["min_item_price", "max_item_price"]] = np.nan
    return df
