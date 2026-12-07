# Student Performance Prediction System

An end-to-end machine learning mini-project that predicts a student's final exam score from daily habits and provides an interactive Streamlit dashboard for habit simulation, goal planning, class benchmarking, and scenario comparison.

## Features

- **Model Exploration & Training ([prediction.ipynb](prediction.ipynb))**:
  - Exploratory data analysis (summary statistics and feature correlation heatmap)
  - 5-fold cross-validated comparison of `LinearRegression`, `DecisionTreeRegressor`, and `RandomForestRegressor` using `GridSearchCV`
  - Held-out test evaluation (RMSE, $R^2$), Actual vs. Predicted and Residual diagnostic plots, and model export to `best_model.pkl`
- **Interactive Dashboard ([app.py](app.py))**:
  - **Predictor & Simulator**: Configure attendance, study hours, screen time, sleep, and exercise (or load student presets) with a waterfall impact breakdown, normalized radar chart vs. class average, and tailored recommendations
  - **Goal Planner**: Set a target exam score and simulate habit adjustments toward your goal
  - **Class Benchmark Analytics**: Score distribution histogram, multi-dimensional scatter plot, and dataset viewer
  - **Side-by-Side Comparison**: Compare your current routine against an experimental routine in real time

## Project Files

- `app.py` — Streamlit web application
- `prediction.ipynb` — Data analysis, model comparison, evaluation, and training notebook
- `best_model.pkl` — Serialized best Scikit-Learn regression model trained on `classmate_data.csv`
- `classmate_data.csv` — Primary 80-row anonymized student habit & exam score dataset used for training and benchmarking (`classmates_data.csv` kept as reference)
- `requirements.txt` — Python dependencies

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
