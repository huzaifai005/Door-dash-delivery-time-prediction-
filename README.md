# Delivery Time Prediction with Explainable ML

Predicts DoorDash delivery time (in minutes) from order, dasher-supply and time features, and explains each prediction with LIME and SHAP in a Streamlit app.

Course project: Introduction to Machine Learning, Project 2 (MLOps and Explainable ML).

**Live app:** TODO: paste the Streamlit Community Cloud link here

## Team

| Member | Role |
| --- | --- |
| Huzaifa Iqbal (Person A) | Data, preprocessing and models |
| Daniyaal Bokhari (Person B) | LIME and SHAP explanations |
| Syeda Fatima Batool (Person C) | Streamlit app and deployment |

## Data

- **Source:** [DoorDash ETA Prediction](https://www.kaggle.com/datasets/dharun4772/doordash-eta-prediction/data) on Kaggle (`historical_data.csv`), downloaded in December 2026.
- **Size:** about 197,000 orders from 21 January to 18 February 2015.
- **Target:** delivery time in minutes (delivery timestamp minus order creation timestamp).
- **Features:** 17 inputs (14 numeric, 3 categorical): item counts and prices, dasher and order load, estimated order-place and drive times, hour and day of week (US Pacific time), market, order protocol and store category.
- The CSV is expected at `data/historical_data.csv`.

## Results

10-fold cross-validation on 157,823 training rows (errors in minutes):

| Model | Role | CV RMSE | CV MAE | CV R2 |
| --- | --- | --- | --- | --- |
| Ridge | Interpretable baseline | 15.46 | 11.31 | 0.267 |
| Random Forest | Black box | 14.80 | 10.83 | 0.328 |
| LightGBM | Black box (final model) | 14.30 | 10.42 | 0.373 |

The final LightGBM model scored RMSE 14.27, MAE 10.37 and R2 0.370 on the held-out test set of 39,460 rows, which was evaluated once. Always predicting the mean gives an RMSE of 17.98.

## Repository layout

```
src/
  preprocessing.py     cleaning, feature building, category encoding
  data.py              prepare_data(): the fixed train/test split
  run_experiments.py   cross-validated comparison of the models
  finalize.py          fits the chosen model on all training rows and saves it
  evaluate_test.py     scores the saved model on the test set, once
artifacts/             saved model, category spec, input schema
experiments/           cross-validation log, best settings, test result
notebooks/             EDA, models, explanations
```

## Setup

```bash
git clone https://github.com/huzaifai005/Door-dash-delivery-time-prediction-
cd Door-dash-delivery-time-prediction-
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put `historical_data.csv` in the `data/` folder.

## Reproduce the results

Run from the repository root.

```bash
python -m src.run_experiments ridge
python -m src.run_experiments rf
python -m src.run_experiments lgbm
python -m src.finalize lgbm
python -m src.evaluate_test
```

`run_experiments` writes `experiments/cv_results.csv` and `experiments/best_<model>.json`. `finalize` writes the files in `artifacts/`. `evaluate_test` refuses to run twice so the test set is not reused for tuning.

## Run the app

```bash
streamlit run TODO_app_file.py
```

The app loads the saved model from `artifacts/` and never retrains.

## Limitations

- The data covers only about four weeks in early 2015, so results may not hold for other periods.
- Dasher columns are mostly missing in one market, and busy dashers exceed onshift dashers in about 20% of rows, which contradicts the data dictionary.
- There is no traffic, weather or restaurant-load information, so the model explains about 37% of the variance and is typically off by about 10 minutes.

## AI tools declaration

Claude (Anthropic) was used for planning the project structure and for writing and debugging code. All modelling choices were checked against the course notes, and the team is responsible for the results and the report.
