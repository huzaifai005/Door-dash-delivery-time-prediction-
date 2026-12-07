"""Fit the CHOSEN model on the full training set and save it for the app.

Run from the repository root, after run_experiments has produced experiments/best_<model>.json:
    python -m src.finalize lgbm          (or lgbm2, rf, ridge)

What it does
  1. reads the best settings that cross-validation picked (experiments/best_<model>.json)
  2. refits that model on ALL training rows (Ch 4: retrain the winner on the full train+val set)
  3. saves the fitted pipeline (median imputer + model) and the information the app needs

The test set is NOT used here. Evaluate it once, afterwards, with:  python -m src.evaluate_test

Saved files
  artifacts/final_model.joblib   fitted Pipeline; predicts delivery minutes from encode(build_features(...))
  artifacts/category_spec.json   category lists used by encode()
  artifacts/model_info.json      model name, settings, CV scores, and the exact column order the model expects
"""
import argparse
import datetime
import json

import joblib

from src.data import prepare_data
from src.preprocessing import encode, fit_category_spec, save_spec
from src.run_experiments import get_experiment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["ridge", "rf", "lgbm", "lgbm2"])
    args = parser.parse_args()

    with open(f"experiments/best_{args.model}.json") as f:
        best = json.load(f)

    X_train, y_train, _, _ = prepare_data()          # the test part is discarded here
    spec = fit_category_spec(X_train)
    save_spec(spec)
    Xtr = encode(X_train, spec)

    pipe, _, _ = get_experiment(args.model)
    pipe.set_params(**{f"model__{k}": v for k, v in best["params"].items()})
    pipe.fit(Xtr, y_train)
    joblib.dump(pipe, "artifacts/final_model.joblib")

    info = {
        "model": args.model,
        "params": best["params"],
        "cv_folds": best.get("cv_folds"),
        "cv_rmse_mean": best["cv_rmse_mean"],
        "cv_mae_mean": best["cv_mae_mean"],
        "cv_r2_mean": best["cv_r2_mean"],
        "training_rows": int(len(Xtr)),
        "feature_columns": list(Xtr.columns),
        "target": "delivery time in minutes",
        "trained_on": datetime.date.today().isoformat(),
    }
    with open("artifacts/model_info.json", "w") as f:
        json.dump(info, f, indent=2)

    print(f"saved artifacts/final_model.joblib  ({args.model}, {len(Xtr)} training rows, {Xtr.shape[1]} columns)")
    print("settings:", best["params"])
    print("sample predictions (minutes):", pipe.predict(Xtr.head(5)).round(1))


if __name__ == "__main__":
    main()
