# Student Mathematics Performance Prediction

An end-to-end regression project that estimates a student's final Mathematics grade (`G3`, 0–20) from student, family, and school context. The primary model deliberately excludes `G1` and `G2`, the earlier period grades, so the interface represents an early prediction use case.

## Problem and data

The task is to estimate a continuous final grade from the UCI Student Performance dataset. The Mathematics file contains 395 students and 33 columns. Its original UCI form uses semicolons; the loader also supports comma-separated copies. The supplied dataset is kept in `dataset/student-mat.csv` and is never modified by the application.

Dataset attribution: P. Cortez and A. Silva, “Using Data Mining to Predict Secondary School Student Performance,” *Proceedings of 5th Future Business Technology Conference*, 2008. UCI Machine Learning Repository, [Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance). The dataset contains sensitive social and family attributes; predictions should be used carefully and should not determine high stakes outcomes.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Streamlit, and Joblib.

## Architecture

```text
dataset/student-mat.csv     Original input data
src/data_preprocessing.py   Delimiter-aware loader and leakage-safe preprocessing
src/train.py                CV model selection, held-out evaluation, artifacts
src/evaluate.py             Readable metrics report
src/predict.py              Saved-pipeline inference
main.py                     EDA plots and training entry point
app.py                      Streamlit dashboard and prediction form
models/best_model.pkl       Fitted preprocessing + regression pipeline
outputs/                    Metrics and generated visualizations
notebooks/                  Exploratory analysis notebook
```

## Preprocessing and training

The target is `G3`; `G1` and `G2` are dropped. An 80:20 split uses `random_state=42`. Each candidate is evaluated with shuffled five-fold cross-validation on training data using mean absolute error. The candidate with the lowest mean CV MAE is refitted on the training partition and evaluated once on the held-out test partition. Numeric features use median imputation and scaling; categorical features use most-frequent imputation and one-hot encoding. A scikit-learn `ColumnTransformer` keeps this work inside the saved prediction pipeline.

Candidates: Linear Regression, Decision Tree Regressor, Random Forest Regressor, and Gradient Boosting Regressor.

### Metrics

- **MAE**: average absolute grade error, in grade points; lower is better.
- **MSE**: average squared error; it penalizes larger misses more heavily and is in squared grade points.
- **RMSE**: square root of MSE, returned to grade-point units; lower is better.
- **R²**: proportion of test-target variation explained relative to predicting the test mean. It can be negative; closer to 1 is better.

Run training to populate exact test values in `outputs/metrics.json`; results are data-dependent and are not claimed in advance.

## Installation and use

From the project directory in PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
python -m streamlit run app.py
```

If PowerShell blocks activation, run the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The training command prints dataset checks and CV scores, saves the fitted pipeline, held-out metrics, and plots. To print the saved metric report separately, run `python src/evaluate.py`. The model must be trained before starting the dashboard. The dashboard shows the test metrics and accepts all model features except `G1` and `G2`.

## Screenshots

Add application screenshots here after launching Streamlit, for example `![Dashboard](screenshots/dashboard.png)`. Generated analysis charts are saved in `outputs/`.

## Limitations and future improvements

This dataset is small, historical, and specific to two Portuguese schools. Relationships in it may not hold for other schools, cohorts, or countries. The estimated grade is uncertain and can reflect structural disparities in the source data. Future work could add uncertainty intervals, subgroup error analysis, external validation, and a broader consented dataset.
