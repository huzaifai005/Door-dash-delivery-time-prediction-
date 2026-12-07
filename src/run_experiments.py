"""Cross-validated model comparison (training data only; the test set is never used).

Run from the repository root, one model at a time:
    python -m src.run_experiments ridge
    python -m src.run_experiments lgbm
    python -m src.run_experiments rf
Quick trial on a subset of the rows:   python -m src.run_experiments ridge --sample 20000 --folds 3

Every candidate in each grid is logged to experiments/cv_results.csv
(re-running a model replaces its old rows). Best settings go to experiments/best_<model>.json.

Course references
  Ch 4   Pipeline + GridSearchCV, k-fold CV with k = 10 (the notes' standard default)
  Ch 14  Linear regression; Ch 15 Ridge: standardize inside the Pipeline, log-spaced lambda grid
  Ch 10  Random Forest: tune max_features first, deep trees, larger min_samples_leaf = smoother
  Ch 16  Gradient boosting / LightGBM: small learning rate, tune num_leaves and min_child_samples,
         row subsampling (subsample < 1 needs subsample_freq > 0)
  Ch 13  Metrics: RMSE and MAE (report more than one); R2 is also logged
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import prepare_data
from src.preprocessing import encode, fit_category_spec

DEFAULT_FOLDS = 10
LOG_PATH = "experiments/cv_results.csv"
LOG_COLUMNS = ["experiment_id", "model", "preprocessing", "params", "cv_folds",
               "cv_rmse_mean", "cv_rmse_std", "cv_mae_mean", "cv_r2_mean", "notes"]


def imputer():
    return ("imp", SimpleImputer(strategy="median"))


def get_experiment(name):
    """Return (pipeline, parameter grid, short preprocessing description)."""
    if name == "ridge":
        # Ch 15: standardize, log-spaced lambda. sklearn's Ridge alpha equals the notes' lambda.
        # Ridge also repairs the dependent one-hot columns that break plain least squares (Ch 14/15).
        pipe = Pipeline([imputer(), ("sc", StandardScaler()), ("model", Ridge())])
        grid = {"model__alpha": [float(a) for a in np.logspace(-2, 5, 8)]}
        return pipe, grid, "median impute + standardize"
    if name == "rf":
        # Ch 10: 100 trees; tune max_features first (d/3 is the regression default in the notes);
        # trees grown fully (max_depth=None), larger min_samples_leaf for smoother predictions.
        pipe = Pipeline([imputer(), ("model", RandomForestRegressor(
            n_estimators=100, max_depth=None, n_jobs=-1, random_state=42))])
        grid = {"model__max_features": [0.33, 0.5],
                "model__min_samples_leaf": [20, 50]}
        return pipe, grid, "median impute"
    if name == "lgbm":
        # Ch 16: small fixed learning rate; row subsampling 0.8 (needs subsample_freq=1);
        # tune num_leaves, min_child_samples and the number of trees.
        pipe = Pipeline([imputer(), ("model", LGBMRegressor(
            learning_rate=0.05, subsample=0.8, subsample_freq=1,
            random_state=42, n_jobs=-1, verbose=-1))])
        grid = {"model__num_leaves": [15, 31, 63],
                "model__min_child_samples": [20, 100],
                "model__n_estimators": [300, 800]}
        return pipe, grid, "median impute"
    raise SystemExit(f"unknown model '{name}' (use ridge, rf or lgbm)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["ridge", "rf", "lgbm"])
    parser.add_argument("--sample", type=int, default=None,
                        help="use only this many training rows (quick trial)")
    parser.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    args = parser.parse_args()

    X_train, y_train, _, _ = prepare_data()       # the test part is discarded here
    if args.sample:
        X_train = X_train.sample(args.sample, random_state=42)
        y_train = y_train.loc[X_train.index]
    spec = fit_category_spec(X_train)
    Xtr = encode(X_train, spec)
    print(f"training rows: {len(Xtr)}, encoded columns: {Xtr.shape[1]}, folds: {args.folds}")

    pipe, grid, prep = get_experiment(args.model)
    search = GridSearchCV(
        pipe, grid, cv=KFold(n_splits=args.folds, shuffle=True, random_state=42),
        scoring={"rmse": "neg_root_mean_squared_error",
                 "mae": "neg_mean_absolute_error", "r2": "r2"},
        refit="rmse", n_jobs=1, verbose=1)
    start = time.time()
    search.fit(Xtr, y_train)
    minutes = (time.time() - start) / 60

    r = search.cv_results_
    rows = []
    for i, params in enumerate(r["params"]):
        best = (i == search.best_index_)
        rows.append({
            "experiment_id": f"{args.model}_{i + 1:02d}",
            "model": args.model,
            "preprocessing": prep,
            "params": json.dumps({k.replace("model__", ""): v for k, v in params.items()}),
            "cv_folds": args.folds,
            "cv_rmse_mean": round(-r["mean_test_rmse"][i], 3),
            "cv_rmse_std": round(r["std_test_rmse"][i], 3),
            "cv_mae_mean": round(-r["mean_test_mae"][i], 3),
            "cv_r2_mean": round(r["mean_test_r2"][i], 4),
            "notes": ("BEST; " if best else "") + (f"sample={args.sample}" if args.sample else "full train"),
        })
    os.makedirs("experiments", exist_ok=True)
    old = pd.read_csv(LOG_PATH) if os.path.exists(LOG_PATH) else pd.DataFrame(columns=LOG_COLUMNS)
    log = pd.concat([old[old["model"] != args.model], pd.DataFrame(rows)], ignore_index=True)
    log.to_csv(LOG_PATH, index=False)

    best_row = rows[search.best_index_]
    with open(f"experiments/best_{args.model}.json", "w") as f:
        json.dump({"model": args.model, "params": json.loads(best_row["params"]),
                   "cv_folds": args.folds,
                   "cv_rmse_mean": best_row["cv_rmse_mean"], "cv_rmse_std": best_row["cv_rmse_std"],
                   "cv_mae_mean": best_row["cv_mae_mean"], "cv_r2_mean": best_row["cv_r2_mean"]},
                  f, indent=2)
    print(pd.DataFrame(rows)[["params", "cv_rmse_mean", "cv_rmse_std", "cv_mae_mean", "cv_r2_mean"]]
          .to_string(index=False))
    print(f"\nBEST: {best_row['params']}  RMSE {best_row['cv_rmse_mean']}  "
          f"MAE {best_row['cv_mae_mean']}  R2 {best_row['cv_r2_mean']}")
    print(f"time: {minutes:.1f} min")


if __name__ == "__main__":
    main()
