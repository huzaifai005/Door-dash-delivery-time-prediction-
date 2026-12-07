"""Builds a quick PLACEHOLDER model plus the input schema, so teammates can start.

Run from the repository root:   python -m src.make_placeholder
The final tuned model will replace artifacts/final_model.joblib with the same interface:
    model.predict(encode(build_features(...), spec))  ->  minutes
The test set is NOT used here.
"""
import json

import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.data import prepare_data
from src.preprocessing import encode, fit_category_spec, save_spec

# Raw fields the app asks the user for (units as typed by a person).
RAW_INPUTS = [
    "total_items", "num_distinct_items", "subtotal_usd",
    "min_item_price_usd", "max_item_price_usd",
    "total_onshift_dashers", "total_busy_dashers", "total_outstanding_orders",
    "est_order_place_minutes", "est_drive_minutes",
]


def make_schema(X_train, spec):
    numeric = {}
    for c in RAW_INPUTS:
        s = X_train[c].dropna()
        numeric[c] = {"min": float(s.min()), "p01": float(s.quantile(0.01)),
                      "p99": float(s.quantile(0.99)), "max": float(s.max())}
    return {
        "numeric_inputs": numeric,
        "valid_hours": [int(X_train["hour"].min()), int(X_train["hour"].max())],
        "day_of_week": {"0": "Monday", "1": "Tuesday", "2": "Wednesday", "3": "Thursday",
                        "4": "Friday", "5": "Saturday", "6": "Sunday"},
        "market_id": spec["market_id"],
        "order_protocol": spec["order_protocol"],
        "store_primary_category": spec["store_primary_category"],
        "note": "Hours are US/Pacific. Data covers 2015-01-21 to 2015-02-18 only.",
    }


def main():
    X_train, y_train, _, _ = prepare_data()
    spec = fit_category_spec(X_train)
    save_spec(spec)
    Xtr = encode(X_train, spec)

    model = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("rf", RandomForestRegressor(n_estimators=50, max_depth=12,
                                     n_jobs=-1, random_state=42)),
    ])
    model.fit(Xtr, y_train)
    joblib.dump(model, "artifacts/final_model.joblib")

    with open("artifacts/schema.json", "w") as f:
        json.dump(make_schema(X_train, spec), f, indent=2)
    print("saved: category_spec.json, final_model.joblib, schema.json")
    print("sample predictions (minutes):", model.predict(Xtr.head(5)).round(1))


if __name__ == "__main__":
    main()
