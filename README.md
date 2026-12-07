# 🎓 Student Performance Prediction System

An end-to-end machine learning project that predicts a student's final exam score from daily lifestyle and study habits, then turns those predictions into an interactive **Streamlit** dashboard for habit simulation, target planning, class benchmarking, and A/B routine comparison.

---

## ✨ What This Project Does

Instead of waiting until exam results come out, this system models how five everyday habits relate to academic outcomes:

1. **Attendance Rate (%)**
2. **Daily Study Hours**
3. **Daily Recreational Screen Time (Hours)**
4. **Daily Sleep Hours**
5. **Daily Exercise Hours**

It combines a reproducible **Scikit-Learn** training & diagnostics notebook (`prediction.ipynb`) with a dark-themed interactive **Streamlit + Plotly** web application (`app.py`).

---

## 🚀 Key Features

### Interactive Web Dashboard (`app.py`)

* **Sidebar Quick Habit Presets & Model Insights**
  * Populate sliders instantly with built-in profiles: *Custom Setup*, *Top Scholar*, *Heavy Gamer*, *Balanced Athlete*, and *Late-Night Crammer*.
  * Automatically displays the active model's **Feature Importances** (for tree models like `RandomForestRegressor`) or **Coefficient Weights** (for linear models).

* **🔮 Tab 1 — Predictor & Simulator**
  * Adjust all 5 daily habit sliders with a live **24-hour daily budget warning** if activities exceed 24 hours.
  * View your clamped `0–100%` predicted exam score, letter grade (`A+` through `F`), **Class Rank** percentile, **Habit Efficiency** (`/10`), and counterfactual **Screen Impact**.
  * **Waterfall Impact Breakdown**: Shows how each habit shifts your forecast relative to the class-average baseline up to your Predicted Total.
  * **Normalized Radar Chart**: Compares your 5-habit balance against the class average on a `0–10` scale.
  * **High-Impact Recommendations**: Runs counterfactual model simulations to highlight which habit changes yield the biggest score gains.

* **🎯 Tab 2 — Goal Planner**
  * Set a target exam score (`60%–98%`) and see your exact score gap.
  * Automatically searches feasible single-habit action plans (**Plans A–D**: screen reduction, study boost, exercise synergy, attendance push) within a **24-hour day**.
  * **24-Hour-Capped Interactive Target Simulator**: Experiment with study, screen time, and exercise sliders while session-state callbacks enforce `study + screen + exercise + sleep ≤ 24.0 hrs`.

* **📊 Tab 3 — Class Benchmark Analytics**
  * Displays summary KPIs across the 80-student dataset (`76.8%` mean score, `92.0%` highest score, `3.5 hrs` average daily study).
  * Interactive **Class Score Distribution** histogram (with a live marker for your predicted score), multi-dimensional scatter plot, and full dataset explorer.

* **⚖️ Tab 4 — Side-by-Side Comparison**
  * Lock your current routine as **Scenario A** and test an experimental routine (**Scenario B**) to see the exact score delta (`▲` gain / `▼` drop).

---

## 📊 Dataset & Exploratory Findings

The primary training and benchmark dataset ([classmate_data.csv](classmate_data.csv)) contains **80 anonymized student records** (`Student 1`–`Student 80`) with **0 missing values** and **0 duplicates**. *(An earlier 179-row version, [classmates_data.csv](classmates_data.csv), is kept in the repository for reference.)*

| Feature | Mean | Std Dev | Min | Max | Correlation with Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Attendance (%)` | 81.29% | 9.19 | 50% | 100% | **+0.701** |
| `Daily Study Hours` | 3.48 hrs | 2.09 | 1.0 hrs | 15.0 hrs | **+0.523** |
| `Daily Screen Time (Hours)` | 6.05 hrs | 2.91 | 1.0 hrs | 14.0 hrs | **-0.660** |
| `Daily Sleep (Hours)` | 7.06 hrs | 1.22 | 3.0 hrs | 10.0 hrs | **+0.273** |
| `Daily Exercise (Hours)` | 1.03 hrs | 0.66 | 0.0 hrs | 3.0 hrs | **+0.544** |
| `Final Exam Score (%)` *(Target)* | 76.81% | 8.66 | 40.0% | 92.0% | 1.000 |

---

## 🤖 Model Training & Benchmark Results

In [prediction.ipynb](prediction.ipynb), the data is split **80/20** (`64` training / `16` held-out test samples, `random_state=42`) and tuned with **5-fold `GridSearchCV`** (`scoring="neg_mean_squared_error"`):

| Model | Best Hyperparameters | Test RMSE | Test $R^2$ |
| :--- | :--- | :---: | :---: |
| **Random Forest Regressor** *(Winner)* | `max_depth=10, n_estimators=100` | **2.31%** | **0.887** |
| **Linear Regression** | Default | 3.65% | 0.717 |
| **Decision Tree Regressor** | `max_depth=10, min_samples_split=5` | 4.05% | 0.652 |

The winning estimator is evaluated on the held-out test set (including **Actual vs. Predicted** and **Residuals** diagnostics), then cloned and refit on all 80 rows before exporting to [best_model.pkl](best_model.pkl).

**Final Random Forest Feature Importances:**
* `Attendance (%)`: **44.9%**
* `Daily Screen Time (Hours)`: **24.4%**
* `Daily Study Hours`: **12.5%**
* `Daily Exercise (Hours)`: **11.6%**
* `Daily Sleep (Hours)`: **6.5%**

---

## 📁 Project Structure

```text
├── app.py                                      # Streamlit interactive dashboard (4 tabs)
├── prediction.ipynb                            # EDA, GridSearchCV comparison, diagnostics & model export
├── best_model.pkl                              # Serialized RandomForestRegressor trained on classmate_data.csv
├── classmate_data.csv                          # Primary 80-row anonymized dataset
├── classmates_data.csv                         # Reference 179-row dataset
├── Student_Performance_Prediction_System.pptx  # 10-slide project presentation with charts & speaker notes
├── requirements.txt                            # Python package dependencies
├── .gitignore                                  # Git ignore rules
└── README.md                                   # Project documentation
```

---

## 🛠️ Installation & Local Setup

### 1. Clone the repository
```bash
git clone https://github.com/anuj-0746/class-project.git
cd class-project
```

### 2. (Recommended) Create a virtual environment
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the Streamlit app
```bash
streamlit run app.py
```

*(Optional)* To re-run the analysis and regenerate `best_model.pkl`, open and execute all cells in `prediction.ipynb` using Jupyter or VS Code.

---

## ⚠️ Limitations & Future Improvements

* **Correlation ≠ Causation:** Habits like attendance, study hours, and exercise are correlated with one another (multicollinearity), so model importances reflect statistical associations in this sample rather than direct causal guarantees.
* **Sample Size & Augmented Data:** With 80 records (combining initial class survey entries with nearby generated rows), predictions should be treated as directional habit guidance rather than exact exam guarantees.
* **Unobserved Academic Factors:** Real-world exam performance also depends on prior academic background/GPA, study quality (e.g., active recall), assignment/quiz scores, and course difficulty.
* **Future Roadmap:** Collect a larger longitudinal dataset of genuine student records, incorporate prior-assessment features, experiment with gradient boosting (`XGBoost` / `LightGBM`), and deploy publicly on Streamlit Community Cloud.
