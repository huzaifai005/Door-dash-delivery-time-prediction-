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
    """Hour and day of week in US/Pacific time (created_at is stored in UTC)."""
    df = df.copy()
    local = df["created_at"].dt.tz_localize("UTC").dt.tz_convert("US/Pacific")
    df["hour"] = local.dt.hour
    df["day_of_week"] = local.dt.dayofweek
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


NUMERIC_FEATURES = [
    "total_items", "num_distinct_items", "subtotal_usd",
    "min_item_price_usd", "max_item_price_usd", "avg_item_price_usd",
    "total_onshift_dashers", "total_busy_dashers", "total_outstanding_orders",
    "orders_per_dasher", "est_order_place_minutes", "est_drive_minutes",
    "hour", "day_of_week",
]
CATEGORICAL_FEATURES = ["market_id", "order_protocol", "store_primary_category"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Fixed transformations only: unit conversion, ratios, time features.
    Imputation, rare-category grouping and encoding happen in the sklearn Pipeline.
    Run fix_invalid_values() first."""
    df = add_time_features(df)
    out = pd.DataFrame(index=df.index)
    out["total_items"] = df["total_items"]
    out["num_distinct_items"] = df["num_distinct_items"]
    out["subtotal_usd"] = df["subtotal"] / 100
    out["min_item_price_usd"] = df["min_item_price"] / 100
    out["max_item_price_usd"] = df["max_item_price"] / 100
    out["avg_item_price_usd"] = out["subtotal_usd"] / df["total_items"].where(df["total_items"] > 0)
    out["total_onshift_dashers"] = df["total_onshift_dashers"]
    out["total_busy_dashers"] = df["total_busy_dashers"]
    out["total_outstanding_orders"] = df["total_outstanding_orders"]
    out["orders_per_dasher"] = df["total_outstanding_orders"] / df["total_onshift_dashers"].where(df["total_onshift_dashers"] > 0)
    out["est_order_place_minutes"] = df["estimated_order_place_duration"] / 60
    out["est_drive_minutes"] = df["estimated_store_to_consumer_driving_duration"] / 60
    out["hour"] = df["hour"]
    out["day_of_week"] = df["day_of_week"]
    out["market_id"] = df["market_id"]
    out["order_protocol"] = df["order_protocol"]
    out["store_primary_category"] = df["store_primary_category"]
    return out[FEATURES]
