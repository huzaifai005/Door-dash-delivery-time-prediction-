"""Evaluate the saved final model on the held-out TEST set, exactly once (Ch 4).

Run from the repository root:
    python -m src.evaluate_test            writes experiments/test_results.json
    python -m src.evaluate_test --dry-run  checks the plumbing on 5,000 TRAINING rows; writes nothing

The real run refuses to repeat itself (it stops if experiments/test_results.json already exists),
so the test set cannot be used again to pick or tweak a model by accident.
Reports RMSE and MAE (Ch 13) plus R2, the same metrics as the cross-validation log, and the
training-set scores so you can read the train/test gap (Ch 4: a large gap means overfitting).
"""
import argparse
import json
import os

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data import prepare_data
from src.preprocessing import encode, load_spec

RESULT_PATH = "experiments/test_results.json"


def scores(y_true, y_pred):
    return {"rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
            "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
            "r2": round(float(r2_score(y_true, y_pred)), 4)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.dry_run and os.path.exists(RESULT_PATH):
        raise SystemExit(f"{RESULT_PATH} already exists: the test set has been used. "
                         "Do not evaluate it again to choose between models (Ch 4).")

    model = joblib.load("artifacts/final_model.joblib")
    spec = load_spec()
    with open("artifacts/model_info.json") as f:
        info = json.load(f)

    X_train, y_train, X_test, y_test = prepare_data()
    if args.dry_run:                                  # plumbing check on training rows only
        X_test = X_train.sample(5000, random_state=0)
        y_test = y_train.loc[X_test.index]
    Xte = encode(X_test, spec)
    if list(Xte.columns) != info["feature_columns"]:
        raise SystemExit("column mismatch between the encoded data and the saved model")

    result = {
        "model": info["model"],
        "params": info["params"],
        "evaluated_on": "5,000 training rows (DRY RUN)" if args.dry_run else "held-out test set",
        "n_rows": int(len(Xte)),
        "scores": scores(y_test, model.predict(Xte)),
        "train_scores": scores(y_train, model.predict(encode(X_train, spec))),
        "mean_predictor_rmse": round(float(np.sqrt(np.mean((y_test - y_train.mean()) ** 2))), 3),
        "cv_scores": {"rmse": info["cv_rmse_mean"], "mae": info["cv_mae_mean"], "r2": info["cv_r2_mean"]},
    }
    print(json.dumps(result, indent=2))
    if not args.dry_run:
        with open(RESULT_PATH, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nsaved {RESULT_PATH}")


if __name__ == "__main__":
    main()
