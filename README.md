# Explainable Delivery-Time Prediction (Project 2, Introduction to Machine Learning)

A regression app that predicts food-delivery time in minutes and explains each
prediction with LIME and SHAP.

**Deployed app:** TODO
**Team:** TODO (names, roll numbers)

## Problem
Predict delivery duration (minutes) = `actual_delivery_time` - `created_at`.

## Dataset
TODO: source, citation, licence, row/feature counts. Place the raw file at
`data/historical_data.csv` (see `data/README.md`).

## Repository layout
| Path | Purpose |
|---|---|
| `notebooks/` | EDA, model experiments, explanation evaluation |
| `src/` | Reusable preprocessing and explanation code |
| `experiments/` | CV results log (one row per experiment) |
| `artifacts/` | Saved pipeline/model and explainer inputs used by the app |
| `app.py` | Streamlit app (loads artifacts, never retrains) |
| `report/` | Final report |

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce
1. Put the data file in `data/`.
2. Run `notebooks/01_eda.ipynb`, then 02 (models), then 03 (explanations).
3. Notebook 02 saves the final model to `artifacts/`.

## Run the app locally
```bash
streamlit run app.py
```

## Experiment records
See `experiments/cv_results.csv`.

## AI tools declaration
TODO: describe which AI tools were used and for what.

## Contributions
TODO: one line per member.
